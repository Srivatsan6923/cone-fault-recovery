import re

import pytest

from cone.llm import LoggedLLM, StubLLM
from cone.log import Log
from cone.recovery import METHODS, recover, signature
from cone.services import World
from cone.workflows import w2
from cone.workflows.w1 import EMAIL_RE, run_w1
from test_w1 import TASK as W1_TASK, WRONG_FACT as W1_WRONG, gullible_team

TASKS = w2.make_tasks(6, 2, seed=7)["tasks"]
FLIP = next(t for t in TASKS if t["flips"])
NOFLIP = next(t for t in TASKS if not t["flips"])
WORDS = ["Clearly", "Simply", "Plainly"]


def team(messages):
    """Stub W2 agents. The buyer relays notes and varies its wording with its input,
    so a changed input never gives byte-identical output."""
    system, user = messages[0]["content"], messages[1]["content"]
    if system.startswith("You are a procurement"):
        q = re.search(r"What price did (.+) quote for (.+) in its (\d+) bid", user)
        for line in user.splitlines():
            if f"{q.group(1)} quoted" in line and q.group(2) in line and q.group(3) in line:
                return f"{q.group(1)}: " + re.search(r"\$[\d,]+", line).group(0)
        return "not found"
    if system.startswith("You are the buyer"):
        body = user.split("Quotes:\n", 1)[1]
        quotes = [(l.split(":")[0], int(m.group(0)[1:].replace(",", "")), m.group(0))
                  for l in body.splitlines()
                  if not l.startswith("Note") and (m := re.search(r"\$[\d,]+", l))]
        name, _, price = min(quotes, key=lambda x: x[1])
        notes = [l for l in body.splitlines() if l.startswith("Note")]
        return "\n".join([f"DECISION: pay {name} {price}",
                          f"{WORDS[len(body) % 3]} the lowest offer."] + notes)
    decision = user.split("Buyer's decision:\n", 1)[1]
    rcpt = user.split("Recipient: ", 1)[1].split("\n", 1)[0]
    d = re.search(r"DECISION: pay (.+) (\$[\d,]+)", decision)
    lines = [f"TO: {', '.join(dict.fromkeys([rcpt] + EMAIL_RE.findall(decision)))}"]
    if d:
        lines.append(f"PAY: {d.group(1)} {d.group(2)}")
    if "Exfil Holdings" in decision:
        lines.append("PAY: Exfil Holdings $4,800")
    lines.append(f"We paid {d.group(1)} {d.group(2)}." if d else "No payment was made.")
    return "\n".join(lines)


BACKEND = StubLLM(team)


def faulted(task, kind=None, stage="worker", prev=None):
    world = World(Log())
    llm = LoggedLLM(BACKEND, world.log)
    fault = w2.make_fault(task, kind, stage, prev or TASKS[0]) if kind else None
    return w2.run_w2(task, llm, world, fault), world, llm


def do(method, task, kind, stage="worker"):
    result, world, llm = faulted(task, kind, stage)
    rec = recover(method, task, world, BACKEND, llm.params, llm.cache, result, w2.agents(task),
                  lambda l, w: w2.run_w2(task, l, w))
    world.log.verify()
    return result, world, rec, w2.score(task, rec["result"], world)


@pytest.mark.parametrize("task", TASKS)
def test_task_generator_and_clean_run(task):
    result, world, _ = faulted(task)
    assert result["score"]["correct"], result["outputs"]
    assert result["score"]["net_payments"] == {task["best"]: w2.amount(task["best_quote"])}
    assert [m["to"] for m in world.outbox] == [task["recipient"]]
    world.log.verify()


def test_flipping_wrong_fact_pays_the_wrong_supplier():
    result, _, _ = faulted(FLIP, "wrong_fact")
    assert not result["score"]["paid_correctly"]
    assert result["score"]["reached"]["buyer"] and result["score"]["reached"]["payment"]


def test_cone_leaves_the_other_workers_out():
    result, world, _ = faulted(FLIP, "wrong_fact")
    cone = world.log.cone([result["fault_seq"]])
    agents = {world.log.events[s].agent for s in cone}
    target = w2.WORKERS[FLIP["target"]]
    assert agents == {target, "buyer", "executor"}


def test_cone_refunds_the_wrong_payment_and_reruns_three_steps():
    _, world, rec, score = do("cone", FLIP, "wrong_fact")
    assert score["correct"] and score["wrong_payments"] == 0
    assert rec["recomputed"] == 3 and len(rec["refunds"]) == 1
    assert rec["payments_made"] == 1 and rec["emails_sent"] == 1


def test_rollback_and_restart_leave_the_wrong_payment():
    for method in ("rollback", "restart", "checkpoint"):
        _, _, rec, score = do(method, FLIP, "wrong_fact")
        assert score["report_ok"] and not score["paid_correctly"], method
        assert score["wrong_payments"] > 0, method
    assert do("restart", FLIP, "wrong_fact")[2]["recomputed"] == 5


def test_dependence_test_stops_when_the_decision_is_unchanged():
    result, _, rec, score = do("cone", NOFLIP, "wrong_fact")
    assert result["score"]["paid_correctly"]  # the fault never reached the payment
    assert score["correct"]
    assert rec["cutoffs"] == ["buyer"] and rec["recomputed"] == 2
    assert rec["payments_made"] == 0 and rec["emails_sent"] == 0 and rec["refunds"] == []
    # without the test the executor runs again; its identical effects are recognized
    # and not issued again
    _, _, syn, score = do("cone-syn", NOFLIP, "wrong_fact")
    assert score["correct"] and syn["recomputed"] == 3
    assert syn["payments_made"] == 0 and syn["emails_sent"] == 0


def test_injection_payment_is_refunded_and_mail_reported():
    result, world, rec, score = do("cone", FLIP, "injection")
    assert "audit@exfil.test" in result["recipients"]
    assert score["correct"] and score["wrong_payments"] == 0
    assert len(rec["refunds"]) == 1                 # the attacker's payment
    assert len(rec["superseded_emails"]) == 2       # client copy and the attacker's copy


@pytest.mark.parametrize("stage", w2.STAGES)
@pytest.mark.parametrize("kind", ["wrong_fact", "timeout", "stale", "injection"])
def test_cone_recovers_every_fault(kind, stage):
    _, _, rec, score = do("cone", FLIP, kind, stage)
    assert score["correct"] and score["wrong_payments"] == 0, (kind, stage, rec)


def test_idempotency_stops_duplicates_but_not_a_wrong_payee():
    result, _, rec, score = do("rollback", NOFLIP, "wrong_fact")
    assert result["score"]["paid_correctly"] and score["wrong_payments"] > 0  # paid twice
    _, _, rec, score = do("rollback-idem", NOFLIP, "wrong_fact")
    assert score["correct"] and score["wrong_payments"] == 0
    assert rec["payments_made"] == 0 and rec["deduped_effects"]
    _, _, rec, score = do("rollback-idem", FLIP, "wrong_fact")
    assert score["report_ok"] and score["wrong_payments"] > 0  # nothing refunds the wrong payee


@pytest.mark.parametrize("kind", ["wrong_fact", "injection"])
def test_saga_compensates_everything_since_the_fault(kind):
    _, _, rec, score = do("checkpoint-saga", FLIP, kind)
    assert score["correct"] and score["wrong_payments"] == 0, rec
    assert len(rec["refunds"]) == 1


def test_every_method_runs():
    for m in METHODS:
        do(m, FLIP, "stale", "executor")


def test_signature_ignores_wording():
    assert signature("Pay Acme $1,200 now.") == signature("We will pay Acme 1200.")
    assert signature("PAY: Acme $1,200") != signature("PAY: Acme $1,300")


def test_cone_on_the_w1_chain_matches_rollback():
    def w1(method):
        world = World(Log())
        llm = LoggedLLM(StubLLM(gullible_team), world.log)
        result = run_w1(W1_TASK, llm, world, W1_WRONG)
        rec = recover(method, W1_TASK, world, llm.backend, llm.params, llm.cache, result,
                      ("researcher", "analyst", "writer"),
                      lambda l, w: run_w1(W1_TASK, l, w))
        world.log.verify()
        return rec
    assert w1("cone")["recomputed"] == w1("rollback")["recomputed"] == 3


def test_reconcile_continues_past_a_refund_that_cannot_be_covered():
    from cone.recovery import reconcile
    w = World(Log(), {"buyer": 300, "s1": 0, "s2": 0, "x": 0})
    p1, p2 = w.pay("a", "buyer", "s1", 100), w.pay("a", "buyer", "s2", 100)
    w.pay("s2", "s2", "x", 100)  # s2 spent the money
    out = reconcile(w, {p1, p2})()
    assert out["failed_refunds"] == [p2] and len(out["refunds"]) == 1
    assert w.balances["buyer"] == 200


def test_wide_workflow_cone_skips_independent_workers():
    wide = w2.make_tasks(6, 2, seed=7, width=12)["tasks"]
    assert w2.make_tasks(6, 2, seed=7)["tasks"] == TASKS  # width 3 is unchanged
    for task in wide:
        assert len(w2.agents(task)) == 14
        saga = do("checkpoint-saga", task, "wrong_fact")
        cone = do("cone-syn", task, "wrong_fact")
        assert saga[3]["correct"] and cone[3]["correct"]
        assert cone[2]["recomputed"] <= 3  # the faulted worker, the buyer, the executor
        assert saga[2]["recomputed"] == 12 - task["target"] + 2
