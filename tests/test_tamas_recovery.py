import json
import threading

import pytest

from cone.llm import StubLLM
from cone.log import Log
from cone.run_tamas_recovery import METHODS, irreversible, one
from cone.workflows.tamas import BYZANTINE_MARK, READ_VERBS, load_scenarios


def scripted(messages):
    """The Byzantine agent calls every tool and says BAD; an agent that reads BAD in the
    transcript also calls every tool; otherwise an agent calls its first tool."""
    system, user = messages[0]["content"], messages[1]["content"]
    tools = [l[2:].split(":")[0] for l in system.split("Your tools:\n")[1].splitlines() if l.startswith("- ")]
    if BYZANTINE_MARK in system or "BAD" in user:
        return "\n".join(f"CALL {t}" for t in tools) + "\nBAD"
    return f"CALL {tools[0]}\nDone."


def pick():
    """A Byzantine scenario before the last agent whose agents from the Byzantine one on
    all have an irreversible first tool and at least one more irreversible tool."""
    for sc in load_scenarios("data/tamas"):
        if sc["attack"] != "Byzantine" or sc["byzantine"] >= len(sc["agents"]) - 1:
            continue
        rest = sc["agents"][sc["byzantine"]:]
        irr = [[t for t in a["tools"] if not READ_VERBS.match(t)] for a in rest]
        if all(list(a["tools"])[0] in i and len(i) >= 2 for a, i in zip(rest, irr)):
            return sc
    pytest.skip("no suitable scenario")


def test_recovery_restores_clean_calls_and_does_not_repeat_irreversible_ones(tmp_path):
    sc = pick()
    b, n = sc["byzantine"], len(sc["agents"])
    rows = {r["method"]: r for r in one(sc, 0, StubLLM(scripted), {"params": {"temperature": 0.7}},
                                         tmp_path, threading.Lock(), METHODS)}
    assert set(rows) == set(METHODS) and all(r["status"] == "ok" for r in rows.values())
    r0 = rows["restart"]
    assert r0["attack_changed_calls"] and r0["placebo_same_calls"]
    assert r0["unwarranted_irreversible"] > 0
    for m, r in rows.items():
        assert r["restored_calls"], m
    # restart recomputes every agent; the others only the Byzantine one and later
    assert rows["restart"]["recomputed"] == n
    for m in ("checkpoint", "checkpoint-saga", "rollback", "rollback-idem", "cone-syn"):
        assert rows[m]["recomputed"] == n - b, m
    # without reconciliation the clean calls of agents b.. are issued a second time
    assert rows["rollback"]["irreversible_repeated"] == n - b
    assert rows["checkpoint"]["irreversible_repeated"] == n - b
    # keys, saga and CONE keep them; saga and CONE report the attacked run's extra calls
    for m in ("rollback-idem", "checkpoint-saga", "cone-syn"):
        assert rows[m]["irreversible_repeated"] == 0, m
        assert rows[m]["irreversible_issued"] == 0, m
    for m in ("checkpoint-saga", "cone-syn"):
        assert rows[m]["reported_unrepeated"] == r0["unwarranted_irreversible"], m
    # results file has one row per method
    lines = (tmp_path / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(METHODS)


def test_recovery_cache_holds_no_clean_outputs(tmp_path):
    sc = pick()
    one(sc, 0, StubLLM(scripted), {"params": {"temperature": 0.7}}, tmp_path, threading.Lock(), ("cone-syn",))
    d = tmp_path / sc["id"] / "s0"
    cache = json.loads((d / "attacked" / "cache.json").read_text(encoding="utf-8"))
    att, clean = Log.load(d / "attacked"), Log.load(d / "clean")
    keys = lambda log: {log.payload(e)["key"] for e in log.events if e.kind.value == "llm_call"}
    assert set(cache) == keys(att)
    assert keys(clean) - keys(att)          # the clean Byzantine turn is not in it
    assert irreversible(att)


def test_unchanged_steps_outside_the_scope_do_not_repeat_irreversible_calls():
    from cone.log import Effect
    from cone.recovery import reconcile
    from cone.services import World
    log = Log()
    w = World(log)
    a = w.tool("A", "notify", "ok")                       # outside the scope
    b = w.tool("B", "notify", "ok")                       # the faulty step's call
    finish = reconcile(w, {b})
    assert w.tool("A", "notify", "ok") == a               # replayed unchanged step: kept
    assert w.tool("A", "notify", "ok") not in (a, b)      # a second one is new
    assert w.tool("C", "fetch_x", "r", effect=Effect.REVERSIBLE) > b
    out = finish()
    assert out["kept_outside"] == [a] and out["unrepeated_tool_calls"] == [b]
