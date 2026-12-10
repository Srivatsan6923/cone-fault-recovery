"""Recovery methods, shared by W1 and W2.

Recovery is told which step was faulted (oracle fault identity) and works in the
same world as the faulted run, so effects that already happened stay visible.

    restart     re-run the whole workflow with an empty cache
    checkpoint  restore state to the start of the faulted step and re-run every
                later step in execution order; only earlier steps come from cache
    rollback    re-run the workflow, reusing every model call whose
                prompt did not change (memoized replay); effects are re-issued
    cone        CONE: take the fault's forward cone from the log; restore the state
                and files written in it; re-run only steps whose inputs changed; a
                dependence test (re-run, compare what a reader can act on) stops at
                steps whose output is equivalent; effects are reconciled: an effect
                the corrected run repeats is kept, a payment it does not repeat is
                refunded, an email it does not repeat is reported as irreversible
    cone-syn    CONE without the dependence test: only byte-identical outputs stop
                the replay (ablation)
    rollback-idem    memoized rollback with idempotency keys: an effect identical to
                one already issued (same payee and amount, same email) is not issued
                again; nothing is compensated
    checkpoint-saga  checkpoint rollback with idempotency and saga compensation: every
                effect issued since the faulted step began is reconciled as in CONE
                (kept if repeated, refunded or reported if not); the scope is chosen
                by time, not by dependence
"""
from __future__ import annotations

import copy
import re
import time
from typing import Any, Callable

from .llm import LoggedLLM
from .log import Effect, Kind, Log
from .services import UndoError, World, effects_in

METHODS = ("restart", "checkpoint", "rollback", "cone", "cone-syn",
           "rollback-idem", "checkpoint-saga")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
PAY_RE = re.compile(r"^\s*PAY:\s*(.+?)\s+\$?([\d,]+)\.?\s*$", re.I | re.M)  # a trailing full stop is allowed
DECISION_RE = re.compile(r"^\s*DECISION:\s*([^\n.$\d]+)", re.I | re.M)  # the clause before the amount


def signature(text: str) -> tuple:
    """What a reader can act on: the numbers, email addresses, payment lines and
    decision lines in an output, ignoring other wording. The dependence test treats
    two outputs with the same signature as equivalent."""
    nums = sorted({n.replace(",", "") for n in NUM_RE.findall(text)})
    mails = sorted({e.lower() for e in EMAIL_RE.findall(text)})
    pays = sorted((m.group(1).strip().lower(), m.group(2).replace(",", ""))
                  for m in PAY_RE.finditer(text))
    # a decision line is acted on too: its words (supplier, "not") must match
    decisions = sorted(" ".join(re.findall(r"[a-z]+", m.group(1).lower()))
                       for m in DECISION_RE.finditer(text))
    return tuple(nums), tuple(mails), tuple(pays), tuple(decisions)


def get(result: Any, name: str) -> Any:
    return result[name] if isinstance(result, dict) else getattr(result, name)


def stage_start(log: Log, agent: str) -> int:
    """First event of the agent's step (its first read, receive or call)."""
    return min(e.seq for e in log.events if e.agent == agent)


def snapshot_without(world: World, undo: set[int]) -> dict:
    """The current state and files with every write in `undo` taken back: each object
    gets the value of its last write outside `undo` (or is removed)."""
    log = world.log
    kv, files = copy.deepcopy(world.kv), copy.deepcopy(world.files)
    keys = {e.obj for e in log.events if e.seq in undo and e.kind is Kind.STATE_WRITE}
    paths = {log.payload(e)["path"] for e in log.events
             if e.seq in undo and e.kind is Kind.TOOL_CALL and log.payload(e)["tool"] == "write_file"}
    for key in keys:
        kept = [e for e in log.events if e.kind is Kind.STATE_WRITE and e.obj == key
                and e.seq not in undo]
        if kept and not log.payload(kept[-1]).get("deleted"):
            kv[key] = copy.deepcopy(log.payload(kept[-1])["value"])
        else:
            kv.pop(key, None)
    for path in paths:
        kept = [e for e in log.events if e.kind is Kind.TOOL_CALL and e.seq not in undo
                and log.payload(e)["tool"] == "write_file" and log.payload(e)["path"] == path]
        if kept:
            files[path] = log.payload(kept[-1])["text"]
        else:
            files.pop(path, None)
    return {"at": min(undo), "kv": kv, "files": files}


class ConeLLM(LoggedLLM):
    """Serves unchanged steps from the cache. A step whose prompt changed is re-run;
    with the dependence test on, if its new output is equivalent to what it emitted
    in the faulted run, the old output is passed on, so its readers' prompts do not
    change and they are not re-run (early cutoff)."""

    def __init__(self, *a, originals: dict[str, str], faulted: str, test: bool, **kw):
        super().__init__(*a, **kw)
        self.originals, self.faulted, self.test = originals, faulted, test
        self.cutoffs: list[str] = []
        self.rerun: list[str] = []

    def call(self, agent, messages, deps=(), use_cache=True, **params):
        before = self.stats["cache_hits"]
        text, seq = super().call(agent, messages, deps, use_cache, **params)
        if self.stats["cache_hits"] > before:
            return text, seq
        self.rerun.append(agent)
        old = self.originals.get(agent)
        if self.test and agent != self.faulted and old is not None \
                and text != old and signature(text) == signature(old):
            self.cutoffs.append(agent)
            return old, seq
        return text, seq


def reconcile(world: World, cone: set[int], compensate: bool = True):
    """Intercept effects during the corrected run.

    Outside the scope (`cone`): a step there is still valid, so an effect it issued that
    the re-run repeats exactly (same agent and arguments) is kept, not issued again;
    this is what resuming from a checkpoint, or leaving the steps outside a cone alone,
    means for effects. Inside the scope, with `compensate`: an effect the run repeats
    exactly is kept, and after the run the scope's payments that were not repeated are
    refunded, and its emails and other irreversible calls that were not repeated are
    listed (they cannot be undone). Without `compensate`, effects inside the scope are
    issued again as the re-run makes them."""
    log = world.log
    scope = set(cone)
    outside_seqs = [s for s in range(len(log.events)) if s not in scope]

    def pools(seqs):
        effects = effects_in(log, seqs)
        pays = {s: log.payload(s) for s in effects[Effect.COMPENSABLE]
                if log.payload(s)["tool"] == "pay" and world.payments[s]["refund"] is None}
        mails = {s: log.payload(s) for s in effects[Effect.IRREVERSIBLE]
                 if log.payload(s)["tool"] == "send_email"}
        # other irreversible tool calls (TAMAS): matched by agent and tool
        tools = {s: log.payload(s)["tool"] for s in effects[Effect.IRREVERSIBLE]
                 if log.payload(s)["tool"] != "send_email"}
        return pays, mails, tools

    pays, mails, tools = pools(scope) if compensate else ({}, {}, {})
    out_pays, out_mails, out_tools = pools(outside_seqs)
    kept: set[int] = set()
    kept_outside: set[int] = set()
    real_pay, real_send, real_tool = world.pay, world.send_email, world.tool
    by = lambda s: log.events[s].agent

    def match(pool, agent, same, inside_pool):
        for s, p in pool.items():          # an unchanged step outside the scope first
            if s not in kept_outside and by(s) == agent and same(p):
                kept_outside.add(s)
                return s
        for s, p in inside_pool.items():
            if s not in kept and same(p):
                kept.add(s)
                return s
        return None

    def pay(agent, src, dst, amount, deps=()):
        s = match(out_pays, agent, lambda p: (p["src"], p["dst"], p["amount"]) == (src, dst, amount), pays)
        return real_pay(agent, src, dst, amount, deps) if s is None else s

    def send_email(agent, to, subject, body, deps=()):
        s = match(out_mails, agent, lambda m: (m["to"], m["subject"], m["body"]) == (to, subject, body), mails)
        return real_send(agent, to, subject, body, deps) if s is None else s

    def tool(agent, name, reply, deps=(), effect=Effect.IRREVERSIBLE):
        s = None
        if effect is Effect.IRREVERSIBLE:
            s = match(out_tools, agent, lambda t: t == name,
                      {k: v for k, v in tools.items() if by(k) == agent})
        return real_tool(agent, name, reply, deps, effect) if s is None else s

    world.pay, world.send_email, world.tool = pay, send_email, tool

    def finish() -> dict:
        del world.pay, world.send_email, world.tool  # back to the class methods
        refunds, failed = [], []
        for s in sorted(pays):
            if s not in kept:
                try:  # one refund the payee cannot cover must not stop the others
                    refunds.append(world.undo(s))
                except UndoError:
                    failed.append(s)
        out = {"kept_outside": sorted(kept_outside)}
        if compensate:
            out.update({"kept_effects": sorted(kept), "refunds": refunds, "failed_refunds": failed,
                        "superseded_emails": sorted(s for s in mails if s not in kept),
                        "unrepeated_tool_calls": sorted(s for s in tools if s not in kept)})
        return out
    return finish


def idempotent(world: World):
    """Idempotency keys: a payment or email identical to one already issued (and not
    refunded) returns the existing effect instead of issuing a new one."""
    real_pay, real_send, real_tool = world.pay, world.send_email, world.tool
    deduped: list[int] = []

    def pay(agent, src, dst, amount, deps=()):
        for s, p in world.payments.items():
            if p["refund"] is None and (p["src"], p["dst"], p["amount"]) == (src, dst, amount):
                deduped.append(s)
                return s
        return real_pay(agent, src, dst, amount, deps)

    def send_email(agent, to, subject, body, deps=()):
        for m in world.outbox:
            if (m["to"], m["subject"], m["body"]) == (to, subject, body):
                deduped.append(m["seq"])
                return m["seq"]
        return real_send(agent, to, subject, body, deps)

    def tool(agent, name, reply, deps=(), effect=Effect.IRREVERSIBLE):
        if effect is Effect.IRREVERSIBLE:
            log = world.log
            for e in log.events:
                if (e.kind is Kind.TOOL_CALL and e.effect is Effect.IRREVERSIBLE and e.agent == agent
                        and e.seq not in deduped and log.payload(e)["tool"] == name):
                    deduped.append(e.seq)
                    return e.seq
        return real_tool(agent, name, reply, deps, effect)

    world.pay, world.send_email, world.tool = pay, send_email, tool

    def finish() -> dict:
        del world.pay, world.send_email, world.tool
        return {"deduped_effects": deduped}
    return finish


def recover(method: str, task: dict, world: World, backend, params: dict, cache: dict,
            faulted: Any, order: tuple[str, ...], rerun: Callable) -> dict:
    """rerun(llm, world) runs the workflow once without the fault and returns its result."""
    if method not in METHODS:
        raise ValueError(f"unknown recovery method {method}")
    log = world.log
    fault = get(faulted, "fault")
    agent = fault["agent"]
    calls, outputs = get(faulted, "calls"), get(faulted, "outputs")
    key_of = {a: log.payload(s)["key"] for a, s in calls.items()}
    first, outbox_before, pays_before = len(log.events), len(world.outbox), set(world.payments)
    start = time.perf_counter()
    info: dict[str, Any] = {}
    finish = None

    if method == "restart":
        llm = LoggedLLM(backend, log, params, cache={})
    elif method in ("checkpoint", "checkpoint-saga"):
        later = set(order[order.index(agent):])
        cache = {k: v for k, v in cache.items()
                 if k not in {key_of[a] for a in later if a in key_of}}
        since = set(range(stage_start(log, agent), first))
        world.restore(snapshot_without(world, since))
        llm = LoggedLLM(backend, log, params, cache=cache)
        # resuming from the checkpoint: steps before it are not redone, so their
        # effects are not issued again; saga compensation also reconciles the rest
        finish = reconcile(world, since, compensate=method == "checkpoint-saga")
    elif method in ("rollback", "rollback-idem"):
        cache = dict(cache)
        cache.pop(key_of[agent], None)
        llm = LoggedLLM(backend, log, params, cache=cache)
        if method == "rollback-idem":
            finish = idempotent(world)
    else:
        # the fault is in the step's output, so the cone starts at its model call:
        # every effect the step issued depends on that call
        cone = log.cone([calls[agent]])
        info["cone_events"] = len(cone)
        info["cone_agents"] = sorted({log.events[s].agent for s in cone
                                      if log.events[s].kind is Kind.LLM_CALL
                                      or log.events[s].kind is Kind.TOOL_CALL})
        info["restored"] = world.restore(snapshot_without(world, cone))
        cache = dict(cache)
        cache.pop(key_of[agent], None)
        llm = ConeLLM(backend, log, params, cache=cache, originals=outputs, faulted=agent,
                      test=method == "cone")
        finish = reconcile(world, cone)

    try:
        result = rerun(llm, world)
    finally:
        if finish:
            info.update(finish())
    if method.startswith("cone"):
        info["rerun_agents"], info["cutoffs"] = llm.rerun, llm.cutoffs

    stats = dict(llm.stats)
    return {"method": method, "first_seq": first, "stats": stats,
            "recomputed": stats["calls"] - stats["cache_hits"],
            "wall_seconds": round(time.perf_counter() - start, 3),
            "emails_sent": len(world.outbox) - outbox_before,
            "payments_made": len(set(world.payments) - pays_before),
            "result": result, **info}
