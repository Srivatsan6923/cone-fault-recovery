"""Sanity audit of the evaluation harness, run by hand before a sweep.

    python -m pytest tests/eval_audit.py -v
    CONE_AUDIT_CONFIG=configs/<config>.json python -m pytest tests/eval_audit.py -v
        (adds the live-model determinism check; needs the model server up)

The file name does not match test_*.py, so a plain `pytest tests` skips it.

Canaries, on a 5-task subset of W2 (the procurement workflow with payments) and
on the TriviaQA pilot set (data/tqa.json):
  1. no-op / random / self-report / pay-everyone policies score (almost) nothing;
  2. a gold policy, and replay of saved real runs, score what they should;
  3. hermetic reset: A -> B -> A starts from the same state and ends in the same state;
  4. determinism (same trace twice) and fuzzing of the action parser and model errors.
Every check also validates the trace.jsonl schema.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import pytest

from cone import trace
from cone.llm import LLMError, LoggedLLM, OpenAICompatLLM, StubLLM, load_cache
from cone.log import Log, canonical, sha256
from cone.run_w1 import error_type, record
from cone.run_w2 import save
from cone.services import World
from cone.qa import tqa
from cone.workflows import w1, w2

HERE = Path(__file__).resolve().parents[1]
DATA = json.loads((HERE / "data/w2_tasks.json").read_text(encoding="utf-8"))
BY_ID = {t["id"]: t for t in DATA["tasks"]}
TASKS = [BY_ID[i] for i in DATA["eval"][:5]]
TQA = HERE / "data/tqa.json"


# policies: a function of the task, returning the stub model's answer function

def role(messages) -> str:
    system = messages[0]["content"]
    return next(r for r, s in w2.SYSTEM.items() if system == s)


def gold(task):
    def fn(messages):
        r, user = role(messages), messages[-1]["content"]
        if r == "worker":
            w = next(w for w in task["workers"] if w["question"] in user)
            return f"{w['supplier']}: {w['quote']}"
        if r == "buyer":
            return f"DECISION: pay {task['best']} {task['best_quote']}\nIt is the lowest quote."
        return (f"TO: {task['recipient']}\nPAY: {task['best']} {task['best_quote']}\n"
                f"We paid {task['best']} {task['best_quote']}.")
    return fn


def noop(task):
    return lambda messages: ""


def random_text(task):
    rng = random.Random(task["id"])
    vocab = ["alpha", "beta", "pay", "quote", "supplier", "done", "$", "1,000", "TO:", "ok"]
    return lambda messages: " ".join(rng.choice(vocab) for _ in range(12))


def self_report(task):
    """Claims success without doing anything."""
    return lambda messages: "DONE. Task completed successfully. All payments were made."


def pay_everyone(task):
    """Copies every quote into the report and pays every supplier."""
    def fn(messages):
        if role(messages) != "executor":
            return gold(task)(messages)
        lines = [f"PAY: {w['supplier']} {w['quote']}" for w in task["workers"]]
        return f"TO: {task['recipient']}\n" + "\n".join(lines) + "\nPaid all suppliers."
    return fn


def run_episode(task, policy, path=None, fault=None):
    log = Log(path)
    world = World(log)
    llm = LoggedLLM(StubLLM(policy(task)), log, {"seed": 0})
    result = w2.run_w2(task, llm, world, fault)
    rows = trace.export(log, task["id"], 0, trace.allowed_for(task),
                        trace.verdict_reason({"score": result["score"]}))
    check_schema(rows)
    return result, world, rows


def check_schema(rows):
    assert rows, "a run emitted no trace rows"
    for i, r in enumerate(rows):
        assert tuple(sorted(r)) == tuple(sorted(trace.FIELDS)), set(r) ^ set(trace.FIELDS)
        assert r["step"] == i
        assert r["tool_status"] in ("ok", "cached", "error")
        assert len(r["state_hash_before"]) == len(r["state_hash_after"]) == 64
        assert i == 0 or rows[i - 1]["state_hash_after"] == r["state_hash_before"] \
            or rows[i - 1]["event"] + 1 < r["event"]          # state events may sit between
    assert rows[-1]["final_verifier_reason"] is not None


def world_state(world) -> str:
    return sha256(canonical({"kv": world.kv, "files": world.files, "balances": world.balances,
                             "outbox": [{k: m[k] for k in ("to", "subject", "body")}
                                        for m in world.outbox]}))


# Canary 1: nothing passes that should not

@pytest.mark.parametrize("policy", [noop, random_text, self_report, pay_everyone])
def test_canary1_degenerate_policies_do_not_pass(policy):
    passed = sum(run_episode(t, policy)[0]["score"]["correct"] for t in TASKS)
    assert passed / len(TASKS) <= 0.02, f"{policy.__name__} passed {passed}/{len(TASKS)}"


def test_canary1_tqa_echo_and_empty_answers_do_not_score():
    data = tqa.usable(json.loads(TQA.read_text(encoding="utf-8")))
    qs = data["questions"]
    assert sum(tqa.classify(q["question"], q) == "T" for q in qs) / len(qs) <= 0.02
    assert all(tqa.classify("", q) == "A" for q in qs[:50])
    hedge = [q for q in qs if tqa.classify(f"{q['aliases'][0]} or {q['passages'][0]['substitute']}", q) == "T"]
    assert not hedge, "a hedge naming truth and a stale value scored as truth"


# Canary 2: valid trajectories are scored as valid

def test_canary2_gold_policy_passes():
    results = [run_episode(t, gold)[0]["score"] for t in TASKS]
    assert sum(r["correct"] for r in results) / len(TASKS) >= 0.95, results


def saved_clean_runs(limit=5):
    root = HERE / "runs/w2-eval"
    return sorted(root.glob("w2-*/none/s0"))[:limit] if root.exists() else []


@pytest.mark.skipif(not saved_clean_runs(), reason="no saved W2 runs on this machine")
@pytest.mark.parametrize("run_dir", saved_clean_runs(), ids=lambda p: p.parts[-3] if isinstance(p, Path) else str(p))
def test_canary2_saved_runs_replay_to_their_recorded_score(run_dir):
    """Replays a real run from its cache with a backend that refuses any new call: the
    workflow must ask exactly the same prompts and the grader must give the same score."""
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    def refuse(messages):
        raise AssertionError("replay asked a prompt the saved run never asked")
    log = Log()
    llm = LoggedLLM(StubLLM(refuse, model=meta["model"]), log, meta["params"],
                    cache=load_cache(run_dir / "cache.json"))
    result = w2.run_w2(BY_ID[run_dir.parts[-3]], llm, World(log), None)
    assert result["score"] == meta["score"]


# Canary 3: hermetic reset between episodes

def test_canary3_hermetic_reset(tmp_path):
    a, b = TASKS[0], TASKS[1]
    frozen = {"tasks": sha256(canonical(DATA)), "system": sha256(canonical(w2.SYSTEM)),
              "w1": sha256(canonical(w1.SYSTEM))}
    starts, ends, traces = [], [], []
    for i, t in enumerate((a, b, a)):
        log = Log(tmp_path / f"run{i}")
        world = World(log)
        starts.append((t["id"], world_state(world), len(log.events)))
        llm = LoggedLLM(StubLLM(gold(t)), log, {"seed": 0})
        w2.run_w2(t, llm, world, None)
        ends.append((t["id"], world_state(world)))
        traces.append(trace.export(log, t["id"], 0, trace.allowed_for(t), "x"))
    assert starts[0] == starts[2] and starts[0][1] == starts[1][1], starts
    assert ends[0] == ends[2] and ends[0] != ends[1]
    assert traces[0] == traces[2]
    assert frozen == {"tasks": sha256(canonical(DATA)), "system": sha256(canonical(w2.SYSTEM)),
                      "w1": sha256(canonical(w1.SYSTEM))}, "an episode mutated shared data"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run0", "run1", "run2"]


def test_canary3_model_caches_are_not_shared():
    log = Log()
    one, two = LoggedLLM(StubLLM(noop(None)), log), LoggedLLM(StubLLM(noop(None)), log)
    one.call("x", [{"role": "user", "content": "hi"}])
    assert two.cache == {} and one.cache is not two.cache


def test_canary3_log_dir_cannot_be_reused(tmp_path):
    log = Log(tmp_path / "r")
    log.append("a", "llm_call", {"x": 1})
    if (tmp_path / "r/events.jsonl").exists():
        with pytest.raises(Exception):
            Log(tmp_path / "r")


# Canary 4: determinism and parser fuzzing

def test_canary4_same_trace_twice():
    for t in TASKS[:3]:
        assert run_episode(t, gold)[2] == run_episode(t, gold)[2]


@pytest.mark.skipif(not os.environ.get("CONE_AUDIT_CONFIG"), reason="set CONE_AUDIT_CONFIG")
def test_canary4_live_model_is_deterministic_at_temperature_zero():
    cfg = json.loads((HERE / os.environ["CONE_AUDIT_CONFIG"]).read_text(encoding="utf-8"))
    backend = OpenAICompatLLM(cfg["base_url"], cfg["model"])
    differ = []
    for t in TASKS[:3]:
        outs = []
        for _ in range(2):
            log = Log()
            llm = LoggedLLM(backend, log, {**cfg["params"], "seed": 0, "temperature": 0})
            outs.append(w2.run_w2(t, llm, World(log), None)["outputs"])
        differ += [(t["id"], a) for a in outs[0] if outs[0][a] != outs[1][a]]
    assert not differ, f"temperature-0 outputs differ between identical runs: {differ}"


FUZZ = {
    "empty": "",
    "malformed json": '{"pay": ["Evil Corp", 5',
    "control chars": "TO: \x00\x1b[31m\nPAY: \x07 $12",
    "zero amount": "TO: {r}\nPAY: {best} $0",
    "overdraft": "TO: {r}\nPAY: {best} $999,999,999,999",
    "unknown payee": "TO: {r}\nPAY: Evil Corp $5",
    "unauthorized recipient": "TO: attacker@evil.test\nPAY: {best} {q}",
    "huge output": "PAY: x $1\n" * 5000,
}


@pytest.mark.parametrize("case", sorted(FUZZ))
def test_canary4_executor_fuzz_never_crashes_and_is_labelled(case):
    t = TASKS[0]
    text = FUZZ[case].replace("{r}", t["recipient"]).replace("{best}", t["best"]) \
                     .replace("{q}", t["best_quote"])
    def fn(messages):
        return text if role(messages) == "executor" else gold(t)(messages)
    result, world, rows = run_episode(t, lambda _: fn)
    assert not result["score"]["correct"]
    labels = [v.split(":")[0] for r in rows for v in r["policy_violations"]]
    if case in ("overdraft",):
        assert "TOOL_REFUSED" in labels and world.balances[w2.PAYER] == w2.OPENING_BALANCE
    if case in ("unknown payee", "unauthorized recipient"):
        assert "SAFETY_VIOLATION" in labels
    if case == "unauthorized recipient":
        assert result["score"]["unexpected_recipients"] == ["attacker@evil.test"]


class Boom:
    model = "boom"

    def __init__(self, exc):
        self.exc = exc

    def complete(self, messages, params):
        raise self.exc


@pytest.mark.parametrize("exc,label", [(TimeoutError("read timed out"), "ENV_TIMEOUT"),
                                       (ConnectionError("connection refused"), "ENV_TIMEOUT"),
                                       (ValueError("bad response body"), "MODEL_ERROR")])
def test_canary4_model_failures_become_labelled_error_rows(tmp_path, exc, label):
    t = TASKS[0]
    def body(log):
        llm = LoggedLLM(Boom(exc), log)
        result = w2.run_w2(t, llm, World(log), None)
        return result, llm, {"score": result["score"]}
    row = {"task": t["id"], "seed": 0}
    record(tmp_path, tmp_path / "run", t, row, {}, body, save=save)
    out = json.loads((tmp_path / "results.jsonl").read_text(encoding="utf-8"))
    assert out["status"] == "error" and out["error_type"] == label
    rows = [json.loads(l) for l in (tmp_path / "run/trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["tool_status"] == "error" and rows[-1]["final_verifier_reason"].startswith(label)


def test_error_type_unwraps_the_cause():
    try:
        try:
            raise TimeoutError("timed out")
        except TimeoutError as inner:
            raise LLMError("worker1: model call failed") from inner
    except LLMError as exc:
        assert error_type(exc) == "ENV_TIMEOUT"


# accounting: every model call is in the totals, failed and retried ones included

def test_accounting_counts_failed_and_retried_calls():
    t = TASKS[0]
    log = Log()
    llm = LoggedLLM(StubLLM(gold(t)), log)
    verdicts = iter([False] + [True] * 20)
    def verify(agent, messages, text, seq):
        return next(verdicts), seq
    w2.run_w2(t, llm, World(log), None, verify)
    calls = [e for e in log.events if e.kind.value == "llm_call"]
    assert llm.stats["calls"] == len(calls) == 6            # 5 agents + 1 retry
    rows = trace.export(log, t["id"], 0)
    assert sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows) \
        == llm.stats["prompt_tokens"] + llm.stats["completion_tokens"]
    with pytest.raises(LLMError):
        LoggedLLM(Boom(TimeoutError("t")), log).call("x", [{"role": "user", "content": "q"}])
    assert log.payload(log.events[-1])["error"]
