import random

from cone import gate as G
from cone.qa.gate_sim import experiment, make_task


def task(support, roots, checks=None, invalid=False, n=None):
    return {"n": n or len(roots), "support": support, "roots": roots,
            "checks": checks or {}, "invalid": invalid}


def test_calibrate_never_commits_when_alpha_is_below_one_over_n_plus_one():
    assert G.calibrate([[0.0]] * 9, [False] * 9, alpha=0.05) == float("-inf")


def test_calibrate_stops_before_the_bound_is_exceeded():
    scores = [[0.1], [0.2], [0.3], [0.4]] * 25            # 100 calibration tasks
    invalid = [False, False, True, True] * 25
    lam = G.calibrate(scores, invalid, alpha=0.2)
    # committing up to 0.2 costs 0 losses; 0.3 adds 25: (25 + 1) / 101 > 0.2
    assert lam == 0.2


def test_run_commits_at_the_first_stage_below_the_threshold():
    assert G.run([0.5, 0.1, 0.0], 0.2) == (True, 1)
    assert G.run([0.5, 0.4], 0.2) == (False, 1)


def test_lineage_order_refreshes_the_most_shared_source_first():
    t = task([0, 1, 2], ["A", "B", "B"], {"refresh:A": True, "refresh:B": True, "rederive:0": True})
    assert G.lineage_order(t) == ["refresh:B", "refresh:A", "rederive:0"]
    assert G.blind_order(t) == ["rederive:0"]


def test_missing_lineage_completion():
    t = task([0, 1, 2], ["A", None, None])
    assert len(set(G.support_roots(t, G.PESSIMISTIC))) == 2
    assert len(set(G.support_roots(t, G.OPTIMISTIC))) == 3
    # pessimistic never counts more independent sources than the known roots
    assert G.lineage_features(t, [])[2] == 1
    assert G.lineage_features(t, [], G.OPTIMISTIC)[2] == 3
    assert G.lineage_features(task([0, 1, 2], ["A", "A", None]), [])[2] == 1


def test_refreshing_the_shared_source_leaves_no_unverified_root():
    t = task([0, 1], ["A", "A"], {"refresh:A": True})
    assert G.lineage_features(t, [])[3] == 1
    assert G.lineage_features(t, ["refresh:A"])[3] == 0


def test_cell_score_backs_off_to_coarser_cells():
    s = G.CellScore(m=0).fit([((1, 0), True), ((1, 1), False)])
    assert s((1, 0)) == 1.0 and s((1, 1)) == 0.0
    assert s((1, 2)) == 0.5          # unseen cell: its prefix (1,)
    assert s((9,)) == 0.5            # unseen everything: the base rate


def test_simulated_world_is_consistent():
    rng = random.Random(0)
    for _ in range(200):
        t = make_task(rng)
        assert t["support"] and len(t["roots"]) == t["n"]
        assert set(c.split(":")[0] for c in t["checks"]) == {"refresh", "rederive"}


def test_gate_controls_risk_and_lineage_needs_fewer_checks():
    rows = experiment(1, alphas=(0.05,), budgets=(1,), n_train=6000, n_cal=3000, n_test=8000)
    by = {r["gate"]: r for r in rows}
    for name in ("lineage-blind gate", "lineage-aware gate"):
        assert by[name]["invalid_commit"] <= 0.05 + 0.01, by[name]   # sampling slack
    assert by["majority vote"]["invalid_commit"] > 0.05
    blind, aware = by["lineage-blind gate"], by["lineage-aware gate"]
    assert aware["commit"] > blind["commit"] and aware["checks"] < blind["checks"]


def test_grouped_calibration_counts_groups_not_tasks():
    # 20 groups of 10 tasks: 10 groups all-invalid, 10 all-valid. Per task the bad
    # tasks are half; per group the unit count is 20, so the bound is coarser.
    scores = [[0.1]] * 100 + [[0.9]] * 100
    invalid = [False] * 100 + [True] * 100
    groups = [i // 10 for i in range(200)]
    assert G.calibrate(scores, invalid, 0.1, groups) == 0.1
    assert G.calibrate(scores, invalid, 0.04, groups) == float("-inf")   # 1/21 > 0.04
    assert G.calibrate(scores, invalid, 0.04) == 0.1                     # per task: 1/201


def test_blind_refresh_order_ignores_who_read_what():
    t = task([0, 1, 2], ["A", "B", "B"], {"refresh:A": True, "refresh:B": True, "rederive:0": True})
    order = G.blind_refresh_order(t)
    assert set(order[:2]) == {"refresh:A", "refresh:B"} and order[2] == "rederive:0"
    t2 = task([0, 1, 2], ["A", "A", "B"], t["checks"])
    assert G.blind_refresh_order(t2)[:2] == order[:2]      # same order when sharing differs


def test_independent_order_refreshes_outside_sources_first():
    t = {"n": 3, "support": [0, 1], "roots": [0, 0, 1],
         "checks": {"refresh:0": True, "refresh:1": False, "rederive:0": True}}
    assert G.independent_order(t) == ["refresh:1", "refresh:0", "rederive:0"]
    assert G.independent_features(t, ["refresh:1"])[-2:] == (0, 1)
    assert G.independent_features(t, ["refresh:0"])[-2:] == (0, 0)
