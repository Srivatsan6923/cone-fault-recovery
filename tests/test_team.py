from cone import gate as G
from cone.llm import StubLLM
from cone.qa import team, tqa

Q = {"id": "q", "question": "Which city?", "aliases": ["London"],
     "passages": [{"text": f"Doc {i} says London.", "stale": f"Doc {i} says Paris.",
                   "substitute": "Paris"} for i in range(5)]}


def reader(msgs):
    u = msgs[-1]["content"]
    if "reported:" in u:                      # a relay repeats its colleague
        return u.split('"')[1]
    return "Paris" if "says Paris" in u else "London"


def test_lineage_comes_from_the_log():
    for w in range(12):
        r = team.episode(Q, w, StubLLM(reader), {"temperature": 0.7}, [tqa.SYSTEM])
        wd = team.world("q", w)
        for k, roots in enumerate(r["roots"]):
            assert roots, "every answer rests on at least one document"
            if r["cond"] == "direct":
                assert roots == [str(wd["src"][k])]
            if r["cond"] == "conformity":   # an agent's lineage includes its peers'
                assert set(roots) >= {e for j in range(k) for e in r["roots"][j]}
        if r["cond"] == "relay":            # relays add no source of their own
            assert {e for rs in r["roots"] for e in rs} <= {str(i) for i in wd["used"]}


def test_team_tasks_count_independent_sources():
    rows = [team.episode(Q, w, StubLLM(reader), {}, [tqa.SYSTEM]) for w in range(30)]
    ts = team.tasks({"questions": [Q]}, rows, None)
    assert ts
    for t in ts:
        n = G.independent_sources([t["roots"][k] for k in t["support"]])
        assert 1 <= n <= 3


def test_independent_sources_merges_overlapping_sets():
    assert G.independent_sources([frozenset("a"), frozenset("ab"), frozenset("c")]) == 2
    assert G.independent_sources(["a", "b", "a"]) == 2
