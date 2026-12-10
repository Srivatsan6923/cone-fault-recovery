import json

from cone.check_reuse import action, report


def test_executor_action_ignores_wording_but_not_payments():
    a = "TO: c@x.test\nPAY: Acme $1,200\n\nDear client, paid."
    assert action("executor", a) == action("executor", "TO: C@x.test\nPAY: Acme $1200\nDone.")
    assert action("executor", a) != action("executor", "TO: c@x.test\nPAY: Acme $1,300")
    assert action("executor", a) != action("executor", "TO: d@x.test\nPAY: Acme $1,200")


def test_report_counts_agreement(tmp_path):
    items = [{"kind": "cutoff", "agent": "executor", "reused": "TO: c@x.test\nPAY: Acme $5"},
             {"kind": "unchanged", "agent": "worker1", "reused": "Acme: $5"}]
    rows = [{"job": 0, "k": 0, "output": "TO: c@x.test\nPAY: Acme $5\nthanks"},
            {"job": 0, "k": 1, "output": "TO: c@x.test\nPAY: Acme $6"},
            {"job": 0, "k": 2, "output": "TO: c@x.test\nPAY: Acme $5"},
            {"job": 1, "k": 0, "output": "Acme: $5"}]
    f = tmp_path / "o.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    r = report(items, f)
    assert r["cutoff"]["same_action_pct"] == round(100 * 2 / 3, 1)
    assert r["cutoff"]["all_samples_agree_pct"] == 0.0
    assert r["cutoff"]["majority_agrees_pct"] == 100.0
    assert r["unchanged"]["same_action_pct"] == 100.0


def test_payment_line_may_end_with_a_full_stop():
    from cone.workflows.w2 import parse_payments
    assert parse_payments("TO: c@x.test\nPAY: Junfen Partners $53,273.\nDear client") == [("Junfen Partners", 53273)]
    assert parse_payments("PAY: Acme $1,200") == [("Acme", 1200)]
