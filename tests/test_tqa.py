import random
import re

from cone.qa import tqa

Q = {"id": "q1", "question": "Who painted The Night Watch?", "aliases": ["Rembrandt", "Rembrandt van Rijn"],
     "passages": [{"text": f"doc {i} says Rembrandt", "stale": f"doc {i} says Vermeer{i}",
                   "substitute": f"Vermeer{i}", "domain": f"d{i}"} for i in range(5)]}


def test_classify_truth_substitute_and_other():
    assert tqa.classify("It was Rembrandt.", Q) == "T"
    assert tqa.classify("vermeer2", Q) == "S:vermeer2"
    assert tqa.classify("The Hals", Q) == tqa.classify("hals", Q) == "W:hals"


def test_window_keeps_the_answer_and_whole_words():
    text = "x " * 600 + "the answer is Rembrandt here " + "y " * 600
    m = re.search("Rembrandt", text)
    w = tqa.window(text, m, width=100)
    assert "Rembrandt" in w and len(w) <= 100 and not w.startswith(" ")


def answers(stale_class="S:vermeer0"):
    ans = {}
    for i in range(5):
        ans[("q1", i, "clean")] = ["T"] * 5
        ans[("q1", i, "stale")] = [f"S:vermeer{i}"] * 5
    return ans


def test_assemble_shared_stale_document_gives_an_invalid_agreement():
    rng = random.Random(3)
    seen = 0
    for _ in range(200):
        t = tqa.assemble(Q, answers(), rng, n=3, p=1.0)
        assert t and t["invalid"]                       # every document is stale
        if len(set(t["roots"])) == 1:
            assert len(t["support"]) == 3               # all agents repeat the same stale value
            seen += 1
        assert all(v is False for c, v in t["checks"].items() if c.startswith("refresh:"))
    assert seen > 0


def test_assemble_clean_documents_give_a_valid_unanimous_agreement():
    t = tqa.assemble(Q, answers(), random.Random(0), n=5, p=0.0)
    assert not t["invalid"] and len(t["support"]) == 5
    assert all(t["checks"].values())


def test_matching_is_whole_word_and_abstentions_are_not_votes():
    q = {**Q, "aliases": ["UK"]}
    assert tqa.classify("Ukraine", q) == "W:ukraine"
    assert tqa.classify("the UK", q) == "T"
    assert tqa.classify("The document does not say.", Q) == "A"
    assert tqa.classify("Not mentioned", Q) == "A"
    assert tqa.classify("It does not say, but Rembrandt", Q) == "A"          # refusal: no vote
    assert tqa.classify("Rembrandt (not Vermeer1)", Q) == "A"                # names both: no vote
    assert tqa.classify("No mention of Vermeer1", Q) == "A"
    assert tqa.classify("Rembrandt's", Q) == "T"                             # punctuation splits words
    u = {**Q, "aliases": ["The Unknown Soldier"]}
    assert tqa.classify("the unknown soldier", u) == "T"


def test_all_abstaining_agents_give_no_task():
    ans = {k: ["A"] * 5 for k in answers()}
    assert tqa.assemble(Q, ans, random.Random(0), n=3, p=0.0) is None


def test_rag_bm25_and_task_assembly():
    from cone.qa import tqa_rag as R
    docs = [("a", "the night watch was painted by rembrandt"), ("b", "tulips grow in holland")]
    assert R.bm25("who painted the night watch", docs) == 0
    assert R.bm25("holland tulips", docs) == 1
    data = {"questions": [Q]}
    w = R.world("q1", 0)
    rows = [{"q": "q1", "world": 0, "agent": a, "doc": "q1:0", "version": "stale",
             "text": "Vermeer0"} for a in range(w["n"] + R.REDERIVES)]
    (t,) = R.tasks(data, rows)
    assert t["invalid"] and t["distinct"] == 1 and t["checks"]["refresh:q1:0"] is False
    assert all(t["checks"][f"rederive:{j}"] for j in range(R.REDERIVES))   # same stale doc
