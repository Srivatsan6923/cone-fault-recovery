import pytest

from cone.qa.lineage_world import (
    Instance, Params, action_values, best_action, control_pair, grid_search, hidden_upstream,
    lineage_blind_regret, matched_pair, model_regret, outcomes, pessimistic, visible)

SHARED, SEPARATE = matched_pair()
HID = hidden_upstream()


def test_matched_pair_optima_differ():
    assert best_action(SHARED) == "refresh:S1"
    assert best_action(SEPARATE) == "commit"
    r = lineage_blind_regret((SHARED, SEPARATE))
    assert r["mean"] > 0 and r["max"] > 0


def test_control_has_no_regret():
    a, b = control_pair()
    assert best_action(a) == best_action(b)
    r = lineage_blind_regret((a, b))
    assert r["max"] == pytest.approx(0.0, abs=1e-12)


def test_hidden_upstream():
    assert best_action(HID).startswith("refresh") and best_action(SHARED).startswith("refresh")
    assert best_action(visible(HID)) == best_action(SEPARATE)
    a, loss = model_regret(HID, visible(HID))
    assert a == "commit" and loss > 0
    a, loss = model_regret(HID, pessimistic(visible(HID)))
    assert a == best_action(SHARED) and loss == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("eps", [0.0, 0.07])
def test_probabilities_sum_to_one(eps):
    p = Params(eps=eps)
    insts = [*matched_pair(p), *control_pair(p), hidden_upstream(p),
             Instance("three", [["S1"], ["S2"], ["S1", "S3"]], params=p)]
    for inst in insts:
        assert sum(w for w, _, _ in outcomes(inst)) == pytest.approx(1.0, abs=1e-12)
        assert len(action_values(inst)) == 2 + len(inst.sources) + len(inst.reads)


def test_hand_computed_values():
    p, V, H, c_r, c_d = 0.1, 1.0, 10.0, 0.2, 0.2
    q = p * p / (p * p + (1 - p) ** 2)  # P(both stale | agents agree)
    sep = action_values(SEPARATE)
    assert sep["commit"] == pytest.approx((1 - q) * V - q * H, abs=1e-12)
    assert sep["rederive:a1"] == pytest.approx((1 - q) * V - c_d, abs=1e-12)
    sh = action_values(SHARED)
    assert sh["commit"] == pytest.approx((1 - p) * V - p * H, abs=1e-12)
    # observation only: a stale source is found and the gate defers; a fresh one commits
    assert sh["refresh:S1"] == pytest.approx((1 - p) * V - c_r, abs=1e-12)
    from dataclasses import replace
    rep = action_values(replace(SHARED, params=Params(repair=True)))
    assert rep["refresh:S1"] == pytest.approx(V - c_r, abs=1e-12)  # repair: always fixed


def test_grid_region_nontrivial():
    frac, hits = grid_search()
    assert 0 < frac < 1 and Params() in hits
