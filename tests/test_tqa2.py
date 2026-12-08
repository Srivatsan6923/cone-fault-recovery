import random
from types import SimpleNamespace

from cone import gate as G
from cone.qa import tqa, tqa2

Q = {"id": "q1", "question": "Which city hosted the 1908 Olympics?", "aliases": ["London"],
     "type": "WikipediaEntity", "value": "London",
     "docs": [{"domain": f"d{i}", "text": f"Doc {i}: the games were held in London that year."}
              for i in range(5)]}


class Fake:
    model = "fake"

    def __init__(self, replies):
        self.replies = list(replies)

    def complete(self, msgs, params):
        return SimpleNamespace(text=self.replies.pop(0))


def test_shared_stale_value_is_one_value_in_every_stale_copy():
    rec = tqa2.finish(Q, "Paris")
    assert rec and {p["substitute"] for p in rec["passages"]} == {"Paris"}
    assert all("Paris" in p["stale"] and "London" not in p["stale"] for p in rec["passages"])
    # different stale documents now agree in error
    a = tqa.classify("Paris", rec)
    assert a == "S:paris"


def test_stale_value_rejects_aliases_and_refusals(tmp_path):
    cache = tqa2.Cache(tmp_path / "c.jsonl")
    assert tqa2.stale_value(Q, Fake(["London", "I don't know", "Paris"]), {}, cache) == "Paris"


def test_closed_book_filter_keeps_questions_the_model_misses(tmp_path):
    cache = tqa2.Cache(tmp_path / "c.jsonl")
    assert tqa2.closed_book_ok(Q, Fake(["London", "Rome", "Paris"]), {}, cache) is True
    cache2 = tqa2.Cache(tmp_path / "d.jsonl")
    assert tqa2.closed_book_ok(Q, Fake(["London", "London", "Paris"]), {}, cache2) is False


def test_model_refresh_uses_a_clean_reread():
    q = {"id": "q", "aliases": ["X"], "passages": [{"substitute": f"s{i}"} for i in range(5)]}
    ans = {("q", i, v): (["T"] * 5 if v == "clean" else ["S:s%d" % i] * 5)
           for i in range(5) for v in ("clean", "stale")}
    for seed in range(20):
        t = tqa.assemble(q, ans, random.Random(seed), 3, 0.5)
        if t:   # a clean re-read supports the proposal iff the proposal is the truth
            assert all(ok == (not t["invalid"]) for c, ok in t["checks"].items()
                       if c.startswith("refresh:"))


def test_tiebreak_keeps_validity_and_splits_a_cell():
    rng = random.Random(0)
    mk = lambda: {"n": 3, "support": [0, 1, 2], "roots": [0, 0, 0], "checks": {},
                  "invalid": rng.random() < 0.1}
    tr, ca, te = ([mk() for _ in range(3000)] for _ in range(3))
    g = G.Gate("blind", G.blind_order, G.blind_features, 0)
    hard = G.evaluate(g, tr, ca, te, 0.08, tiebreak=False)
    soft = G.evaluate(g, tr, ca, te, 0.08, tiebreak=True)
    assert hard["commit"] == 0.0            # one cell at 10% > alpha: all or nothing
    assert 0.5 < soft["commit"] < 0.95 and soft["invalid_commit"] < 0.08 + 0.01


def test_random_lineage_keeps_the_root_multiset():
    t = {"n": 4, "support": [0, 1], "roots": ["a", "a", "b", "c"], "checks": {}, "q": "z"}
    assert sorted(G.shuffled_roots(t)["roots"]) == sorted(t["roots"])


def test_agreement_2x2_separates_document_effect():
    qs = [{"id": f"q{k}"} for k in range(40)]
    rng = random.Random(0)
    ans = {}
    for q in qs:
        for i in range(5):     # each stale document has its own favourite wrong answer
            ans[(q["id"], i, "stale")] = [f"W:d{i}" if rng.random() < 0.8 else "T" for _ in range(5)]
            ans[(q["id"], i, "clean")] = ["T"] * 5
    out = tqa2.h0_2x2({"questions": qs}, {"m": ans}, pairs=4000, boot=50)
    same = out["stale | same document | same model"]["agree_in_error"]
    diff = out["stale | different document | same model"]["agree_in_error"]
    assert same > 0.5 and diff == 0.0
    eff = out["document effect | stale | same model"]
    assert eff["ci"][0] > 0
    assert out["clean | same document | same model"]["agree_in_error"] == 0.0
