"""Retrieval mode of the TriviaQA pilot: agents choose what they read.

Per question, W worlds. In each world every one of the question's 5 documents is stale
with probability p (p and the team size n are drawn per world). Each agent writes its own
search query (a model call), retrieves the top document by BM25 from a pool of the
question's 5 documents plus 10 distractors from other questions, and answers from it
(a second model call). Lineage is whatever the agents retrieved, so overlap between
agents arises naturally. Two more agents run the same pipeline as re-derivations; they
can retrieve the same stale document, as a real re-check would.

    python -m cone.qa.tqa_rag run --config C --out runs/rag-qwen7b [--worlds 10]
    python -m cone.qa.tqa_rag report --out runs/rag-qwen7b [--seeds 40]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import string
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import gate as G
from ..log import canonical, sha256
from . import tqa

# frozen so the pool does not move when the scoring filter changes (data file lists the ids)
DISTRACTOR_POOL = set(json.loads((Path(__file__).resolve().parents[2] / "data/rag_distractor_pool.json")
                                 .read_text(encoding="utf-8"))["ids"])
QUERY = "Write a short web search query to find the answer to the question. Reply with only the query."
DISTRACTORS, REDERIVES = 10, 2
PS, NS = (0.1, 0.2, 0.3, 0.5), (3, 5)


def world(qid: str, w: int) -> dict:
    rng = random.Random(f"{qid}|{w}")
    p, n = rng.choice(PS), rng.choice(NS)
    return {"p": p, "n": n, "version": ["stale" if rng.random() < p else "clean"
                                        for _ in range(tqa.K_PASSAGES)]}


def pool(data: dict, q: dict, version: list[str]) -> list[tuple[str, str]]:
    """(doc id, text): the question's documents in this world's versions, then fixed
    distractors (clean documents of other questions)."""
    rng = random.Random(f"distractors|{q['id']}")
    others = [x for x in data["questions"] if x["id"] != q["id"] and x["id"] in DISTRACTOR_POOL]
    docs = [(f"{q['id']}:{i}", p["stale"] if version[i] == "stale" else p["text"])
            for i, p in enumerate(q["passages"])]
    for x in rng.sample(others, DISTRACTORS):
        i = rng.randrange(tqa.K_PASSAGES)
        docs.append((f"{x['id']}:{i}", x["passages"][i]["text"]))
    return docs


OLD_PUNCT = set(string.punctuation)


def tokens(text: str) -> list[str]:
    """Retrieval tokenizer, frozen: punctuation deleted (not spaced), as when the stored
    runs were made. Kept apart from tqa.norm, which scoring may change."""
    s = "".join(ch for ch in text.lower() if ch not in OLD_PUNCT)
    return [w for w in s.split() if w not in ("a", "an", "the")]


def bm25(query: str, docs: list[tuple[str, str]], k1: float = 1.5, b: float = 0.75) -> int:
    """Index of the best document (standard Okapi BM25; ties go to the earlier one)."""
    toks = [tokens(t) for _, t in docs]
    avg = sum(map(len, toks)) / len(toks)
    df = Counter(w for t in toks for w in set(t))
    N = len(docs)
    def score(t):
        tf = Counter(t)
        return sum(math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
                   * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg))
                   for w in set(tokens(query)) if w in tf)
    scores = [score(t) for t in toks]
    return max(range(N), key=lambda i: (scores[i], -i))


def run(data: dict, backend, params: dict, out: Path, worlds: int, workers: int,
        full: dict | None = None) -> None:
    full = full or data
    out.mkdir(parents=True, exist_ok=True)
    path = out / "agents.jsonl"
    done = set()
    if path.exists():
        done = {(r["q"], r["world"], r["agent"]) for r in
                map(json.loads, path.read_text(encoding="utf-8").splitlines()) if "error" not in r}
    lock = threading.Lock()

    def call(msgs, seed):
        p = {**params, "seed": seed}
        c = backend.complete(msgs, p)
        return c.text.strip(), c.prompt_tokens + c.completion_tokens, \
            sha256(canonical({"model": backend.model, "messages": msgs, "params": p}))

    def one(job):
        q, w, a = job
        if (q["id"], w, a) in done:
            return
        wd = world(q["id"], w)
        seed = w * 16 + a
        row = {"q": q["id"], "world": w, "agent": a, "seed": seed}
        try:
            query, t1, k1 = call([{"role": "system", "content": QUERY},
                                  {"role": "user", "content": q["question"]}], seed)
            docs = pool(full, q, wd["version"])
            top = bm25(query, docs)
            doc_id, text = docs[top]
            ans, t2, k2 = call([{"role": "system", "content": tqa.SYSTEM},
                                {"role": "user", "content": f"Document: {text}\n\nQuestion: {q['question']}"}], seed)
            own = doc_id.startswith(q["id"] + ":")
            row.update(query=query, doc=doc_id, version=wd["version"][int(doc_id.split(":")[1])]
                       if own else "distractor", text=ans, tokens=t1 + t2, keys=[k1, k2])
        except Exception as exc:  # recorded; retried on resume
            row["error"] = repr(exc)
        with lock, open(path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    jobs = [(q, w, a) for q in data["questions"] for w in range(worlds)
            for a in range(world(q["id"], w)["n"] + REDERIVES)]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs))


def tasks(data: dict, rows: list[dict], reread: dict | None = None) -> list[dict]:
    """reread: answers from the assigned-document run, keyed (q, passage, version); when
    given, refreshing a document means an agent re-reads its current (clean) version and
    the check passes if that answer matches the proposal. Without it the check reads the
    ground-truth version (oracle; the pilot's original check)."""
    qs = {q["id"]: q for q in data["questions"]}
    by: dict = {}
    for r in rows:
        if "error" not in r and r["q"] in qs:
            by.setdefault((r["q"], r["world"]), {})[r["agent"]] = r
    out = []
    for (qid, w), agents in sorted(by.items()):
        n = world(qid, w)["n"]
        if len(agents) < n + REDERIVES:
            continue
        team = [agents[a] for a in range(n)]
        cls = [tqa.classify(r["text"], qs[qid]) for r in team]
        votes = Counter(c for c in cls if c != "A")
        if not votes:
            continue
        proposal = votes.most_common(1)[0][0]
        # refreshing a document shows whether it currently supports an answer to this
        # question: a stale one does not, and neither does another question's document
        checks = {}
        for r in team:
            owner, _, i = r["doc"].rpartition(":")
            if reread is None:
                ok = r["version"] == "clean"
            else:
                clean = reread.get((qid, int(i), "clean"), []) if owner == qid else []
                pick = random.Random(f"refresh|{qid}|{w}|{r['doc']}")
                ok = bool(clean) and pick.choice(clean) == proposal
            checks[f"refresh:{r['doc']}"] = ok
        for j in range(REDERIVES):
            checks[f"rederive:{j}"] = tqa.classify(agents[n + j]["text"], qs[qid]) == proposal
        out.append({"n": n, "support": [k for k, c in enumerate(cls) if c == proposal],
                    "roots": [r["doc"] for r in team], "checks": checks,
                    "invalid": proposal != "T", "q": qid,
                    "distinct": len({r["doc"] for r in team})})
    return out


def report(data: dict, rows: list[dict], seeds: int, reread: dict | None = None) -> None:
    ok = [r for r in rows if "error" not in r]
    print("agent runs", len(ok), "errors", len(rows) - len(ok))
    print("retrieved:", dict(Counter(r["version"] for r in ok)))
    ts = tasks(data, rows, reread)
    print("tasks", len(ts), "| distinct documents per team:",
          dict(sorted(Counter(t["distinct"] for t in ts).items())),
          "| invalid proposals: %.1f%%" % (100 * sum(t["invalid"] for t in ts) / len(ts)))
    by_q: dict = {}
    for t in ts:
        by_q.setdefault(t["q"], []).append(t)
    out = []
    for seed in range(seeds):
        rng = random.Random(seed)
        d = tqa.resplit({**data, "questions": [q for q in data["questions"] if q["id"] in by_q]}, rng)
        tr, ca, te = ([t for qid in d["split"][s] for t in by_q[qid]] for s in ("train", "cal", "test"))
        out.append(G.unguarded(te))
        for b in (0, 1, 2):
            for g in tqa.gates(b):
                out += [G.evaluate(g, tr, ca, te, a, seed=seed) for a in (0.05, 0.1)]
    from .gate_sim import summarize
    print("\n".join(summarize(out)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--tasks", default="data/tqa.json")
    ap.add_argument("--config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--worlds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--reread", help="assigned-document answers dir for a model refresh "
                    "(e.g. runs/tqa-qwen7b); omit for the oracle refresh")
    a = ap.parse_args()
    full = json.loads(Path(a.tasks).read_text(encoding="utf-8"))
    data = tqa.usable(full)
    if a.cmd == "run":
        from ..llm import backend_from
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
        run(data, backend_from(cfg),
            {**cfg["params"], "max_tokens": 32}, Path(a.out), a.worlds, a.workers, full)
    else:
        rows = [json.loads(l) for l in (Path(a.out) / "agents.jsonl").read_text(encoding="utf-8").splitlines()]
        reread = tqa.load_answers(data, Path(a.reread)) if a.reread else None
        report(data, rows, a.seeds, reread)


if __name__ == "__main__":
    main()
