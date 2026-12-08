"""TriviaQA task set v2: rc.web questions with a shared, plausible stale value.

Changes from the pilot (tqa.py), each fixing a flaw found in an audit of it:
- one stale value per question, used in every stale copy (a stale fact spreads by
  copying), so two different stale documents can agree in error;
- the stale value is written by a model asked for a plausible wrong answer of the same
  type, and checked at the word level (not an alias, not in any passage);
- closed-book filter: a question is kept only if the agent model, without a document,
  answers it correctly in at most CB_MAX_CORRECT of CB_SAMPLES samples, so answers
  depend on the document;
- the defect filter runs inside the builder, before any agent answers;
- fresh questions (pilot ids excluded) split once into dev (tuning), main (random
  resplits) and holdout (evaluated once, with a configuration fixed in advance);
- agents get one of several equivalent system prompts, so two agents reading the same
  document do not send byte-identical prompts.

Model calls in the build are cached in <out>.cache.jsonl, so an interrupted build resumes.

    python -m cone.qa.tqa2 build --parquet P [P ...] --config C --out data/tqa2.json
    python -m cone.qa.tqa2 closedbook --tasks data/tqa2.json --config C --run runs/tqa2-<model>
    python -m cone.qa.tqa2 h0 --tasks data/tqa2.json --config C --answers runs/tqa2-<model> [...]

h0 prints how often two agents agree on the same wrong answer (same vs different
document, same vs different model), with chance rates and bootstrap intervals.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import threading
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

from . import tqa
from ..log import canonical, sha256

SYSTEMS = [
    "Answer the question using the document. Reply with only the answer, in a few words.",
    "Use the document to answer the question. Give only the answer, as briefly as possible.",
    "Read the document and answer the question. Respond with just the answer, a few words at most.",
    "Based on the document, what is the answer? Reply with only the answer, in a few words.",
    "You are given a document and a question. Answer from the document with only a short answer.",
]
CB_SYSTEM = "Answer the question. Reply with only the answer, in a few words."
SUB_SYSTEM = ("You write plausible but wrong answers for quiz questions. Reply with only the "
              "wrong answer, nothing else.")
CB_SAMPLES, CB_MAX_CORRECT, SUB_TRIES = 3, 1, 3
REFUSE = re.compile(r"\b(don'?t|sorry|not sure|i am|i'm|answer|wrong|correct)\b", re.I)
SPLIT = {"dev": 0.1, "holdout": 0.2}          # the rest is main


def candidates(parquets: list[str], exclude: set[str]) -> list[dict]:
    """Questions with K_PASSAGES passages from distinct domains that name the answer.
    A question whose normalized text was already taken (or is excluded) is skipped."""
    import pyarrow.parquet as pq
    out, seen_q = [], set()
    for path in parquets:
        rows = pq.read_table(path, columns=["question_id", "question", "search_results",
                                            "answer"]).to_pylist()
        for r in rows:
            if r["question_id"] in exclude or tqa.norm(r["question"]) in seen_q:
                continue
            q = {"id": r["question_id"], "question": r["question"],
                 "aliases": r["answer"]["aliases"], "type": r["answer"]["type"],
                 "value": tqa.display(r["answer"])}
            if tqa.leaky(q):
                continue
            rx, seen, docs = tqa.alias_re(q["aliases"]), set(), []
            sr = r["search_results"]
            for ctx, url in zip(sr["search_context"], sr["url"]):
                dom, m = urlparse(url).netloc, rx.search(ctx)
                if m and dom not in seen:
                    seen.add(dom)
                    docs.append({"domain": dom, "text": tqa.window(ctx, m)})
            if len(docs) >= tqa.K_PASSAGES:
                seen_q.add(tqa.norm(r["question"]))
                out.append({**q, "origin": Path(path).name, "docs": docs[:tqa.K_PASSAGES]})
    return out


class Cache:
    """Model calls keyed by request hash, appended to a JSONL file."""

    def __init__(self, path: Path):
        self.path, self.lock, self.rows = path, threading.Lock(), {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if "error" not in r:
                    self.rows[r["key"]] = r["text"]

    def call(self, backend, msgs: list[dict], params: dict) -> str | None:
        key = sha256(canonical({"model": backend.model, "messages": msgs, "params": params}))
        if key in self.rows:
            return self.rows[key]
        try:
            text = backend.complete(msgs, params).text.strip()
            row = {"key": key, "text": text}
        except Exception as exc:  # recorded; retried on the next run
            text, row = None, {"key": key, "error": repr(exc)}
        with self.lock, open(self.path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            if text is not None:
                self.rows[key] = text
        return text


def closed_book_ok(q: dict, backend, params: dict, cache: Cache) -> bool | None:
    """True if the model mostly fails without a document (keep); None on call errors."""
    msgs = [{"role": "system", "content": CB_SYSTEM},
            {"role": "user", "content": f"Question: {q['question']}"}]
    texts = [cache.call(backend, msgs, {**params, "seed": s}) for s in range(CB_SAMPLES)]
    if None in texts:
        return None
    return sum(any(tqa.contains(t, a) for a in q["aliases"]) for t in texts) <= CB_MAX_CORRECT


def stale_value(q: dict, backend, params: dict, cache: Cache) -> str | None:
    """A model-written wrong answer of the same type that the word-level checks accept."""
    user = (f"Question: {q['question']}\nCorrect answer: {q['value']}\n"
            f"Give one different answer of the same kind (same type of entity, place, "
            f"person, date or number) that a reader could believe, but that is wrong.")
    msgs = [{"role": "system", "content": SUB_SYSTEM}, {"role": "user", "content": user}]
    for s in range(SUB_TRIES):
        sub = cache.call(backend, msgs, {**params, "seed": s})
        if not sub:
            continue
        sub = sub.strip().strip(".\"'").strip()
        if not (1 < len(sub) <= 60) or len(sub.split()) > 6 or tqa.ABSTAIN.search(sub) or REFUSE.search(sub):
            continue
        if any(tqa.contains(sub, a) or tqa.contains(a, sub) for a in q["aliases"]):
            continue
        if any(tqa.contains(d["text"], sub) for d in q["docs"]):
            continue
        return sub
    return None


def finish(q: dict, sub: str) -> dict | None:
    """Question record with clean and stale passages, or None if it has a defect."""
    rx = tqa.alias_re(q["aliases"])
    passages = [{"domain": d["domain"], "text": d["text"], "stale": rx.sub(sub, d["text"]),
                 "substitute": sub} for d in q["docs"]]
    rec = {"id": q["id"], "question": q["question"], "aliases": q["aliases"],
           "type": q["type"], "origin": q.get("origin"), "passages": passages}
    # one shared substitute "contains" itself; every other pilot check applies
    bad = [d for d in tqa.defects(rec) if d != "one substitute contains another"]
    return None if bad else rec


def split_of(qid: str, seed: int) -> str:
    u = zlib.crc32(f"{seed}|{qid}".encode()) / 2 ** 32
    return "dev" if u < SPLIT["dev"] else "holdout" if u < SPLIT["dev"] + SPLIT["holdout"] else "main"


def build(parquets: list[str], backend, params: dict, out: Path, target: int,
          seed: int, workers: int, exclude: set[str], extend: list[str] = ()) -> dict:
    """parquets are used first (shuffled with seed); extend shards (e.g. the train split)
    are appended after them (shuffled with seed + 1), so adding them does not change
    which of the first shards' questions are taken."""
    cands = candidates(parquets, exclude)
    random.Random(seed).shuffle(cands)
    if extend:
        more = candidates(list(extend), exclude | {q["id"] for q in cands})
        taken = {tqa.norm(q["question"]) for q in cands}
        more = [q for q in more if tqa.norm(q["question"]) not in taken]
        random.Random(seed + 1).shuffle(more)
        cands += more
    cache = Cache(out.with_suffix(".cache.jsonl"))
    stats = {"candidates": len(cands), "call_error": 0, "known_closed_book": 0,
             "no_stale_value": 0, "defect": 0}

    def one(q):
        ok = closed_book_ok(q, backend, params, cache)
        if ok is None:
            return "call_error", None
        if not ok:
            return "known_closed_book", None
        sub = stale_value(q, backend, params, cache)
        if sub is None:
            return "no_stale_value", None
        rec = finish(q, sub)
        return ("defect", None) if rec is None else ("kept", rec)

    kept: list[dict] = []
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(cands), 200):           # batches, to stop near the target
            for why, rec in ex.map(one, cands[i:i + 200]):
                if rec:
                    kept.append(rec)
                else:
                    stats[why] += 1
            if len(kept) >= target:
                break
    kept = kept[:target]
    parts = {k: [q for q in kept if split_of(q["id"], seed) == k] for k in ("dev", "main", "holdout")}
    main = parts["main"]
    ids = [q["id"] for q in main]
    a, b = int(0.6 * len(ids)), int(0.8 * len(ids))
    stats.update({k: len(v) for k, v in parts.items()})
    import hashlib
    files = list(parquets) + list(extend)
    return {"source": {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files},
            "hf_dataset": "mandarjoshi/trivia_qa (rc.web, parquet conversion)", "seed": seed, "version": 2,
            "build_model": backend.model, "build_params": params, "stats": stats,
            "systems": SYSTEMS, "questions": main,
            "split": {"train": ids[:a], "cal": ids[a:b], "test": ids[b:]},
            "dev": parts["dev"], "holdout": parts["holdout"]}


def closedbook(data: dict, backend, params: dict, out: Path, workers: int) -> None:
    """Every kept question without a document, CB_SAMPLES samples, for one model; rows in
    out/closedbook.jsonl (resumable). Used as a per-model covariate."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "closedbook.jsonl"
    done = set()
    if path.exists():
        done = {(r["q"], r["sample"]) for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())
                if "error" not in r}
    lock = threading.Lock()
    pool = data["questions"] + data.get("dev", []) + data.get("holdout", [])

    def one(job):
        q, s = job
        if (q["id"], s) in done:
            return
        msgs = [{"role": "system", "content": CB_SYSTEM},
                {"role": "user", "content": f"Question: {q['question']}"}]
        row = {"q": q["id"], "sample": s}
        try:
            text = backend.complete(msgs, {**params, "seed": s}).text.strip()
            row.update(text=text, correct=any(tqa.contains(text, a) for a in q["aliases"]))
        except Exception as exc:
            row["error"] = repr(exc)
        with lock, open(path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, [(q, s) for q in pool for s in range(CB_SAMPLES)]))


def h0_2x2(data: dict, answers: dict[str, dict], seed: int = 0, pairs: int = 40000,
           boot: int = 1000) -> dict:
    """Agreement in error between two agents, matched on staleness: both read stale
    copies (which carry the same stale value) or both read clean copies, of the same
    document or of different documents, answered by the same model or by two models.

    Per cell: observed rate; chance = the rate if the two answers were independent draws
    from each model's answers to that question and version pooled over all documents;
    95% bootstrap interval over questions. The document effect is same - different."""
    rng = random.Random(seed)
    models = sorted(answers)
    qids = [q["id"] for q in data["questions"]]
    pooled: dict = {}
    for m, ans in answers.items():
        for (q, i, v), cs in ans.items():
            pooled.setdefault((m, q, v), []).extend(cs)
    dist = {k: {c: n / len(cs) for c, n in Counter(cs).items()} for k, cs in pooled.items()}
    wrong = lambda c: c not in ("T", "A")
    cells: dict = {}
    for v in ("stale", "clean"):
        for same_doc in (True, False):
            for same_model in (True, False) if len(models) > 1 else (True,):
                per_q: dict = {}
                for _ in range(pairs):
                    q = rng.choice(qids)
                    m1 = rng.choice(models)
                    m2 = m1 if same_model else rng.choice([m for m in models if m != m1])
                    i = rng.randrange(tqa.K_PASSAGES)
                    j = i if same_doc else rng.choice([k for k in range(tqa.K_PASSAGES) if k != i])
                    a, b = answers[m1].get((q, i, v)), answers[m2].get((q, j, v))
                    if not a or not b or (same_doc and same_model and len(a) < 2):
                        continue
                    if same_doc and same_model:
                        x, y = (a[k] for k in rng.sample(range(len(a)), 2))
                    else:
                        x, y = rng.choice(a), rng.choice(b)
                    d1, d2 = dist[(m1, q, v)], dist[(m2, q, v)]
                    ch = sum(p * d2.get(c, 0.0) for c, p in d1.items() if wrong(c))
                    t = per_q.setdefault(q, [0, 0, 0.0])
                    t[0] += 1
                    t[1] += wrong(x) and x == y
                    t[2] += ch
                cells[(v, same_doc, same_model)] = per_q
    def rate(per_q, keys, idx):
        n = sum(per_q[k][0] for k in keys)
        return sum(per_q[k][idx] for k in keys) / n if n else float("nan")
    brng = random.Random(seed + 1)
    boots = [[brng.choice(qids) for _ in qids] for _ in range(boot)]
    def ci(f):
        xs = sorted(f(b) for b in boots)
        return [round(xs[int(0.025 * boot)], 4), round(xs[int(0.975 * boot)], 4)]
    out = {}
    for (v, sd, sm), per_q in cells.items():
        keys = [k for k in qids if k in per_q]
        name = f"{v} | {'same' if sd else 'different'} document | {'same' if sm else 'different'} model"
        out[name] = {"pairs": sum(per_q[k][0] for k in keys),
                     "agree_in_error": round(rate(per_q, keys, 1), 4),
                     "chance": round(rate(per_q, keys, 2), 4),
                     "ci": ci(lambda b, p=per_q: rate(p, [k for k in b if k in p], 1))}
    for v in ("stale", "clean"):
        for sm in (True, False) if len(models) > 1 else (True,):
            s_, d_ = cells[(v, True, sm)], cells[(v, False, sm)]
            diff = lambda b, s_=s_, d_=d_: (rate(s_, [k for k in b if k in s_], 1)
                                            - rate(d_, [k for k in b if k in d_], 1))
            out[f"document effect | {v} | {'same' if sm else 'different'} model"] = {
                "same_minus_different": round(diff(qids), 4), "ci": ci(diff)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "closedbook", "h0"])
    ap.add_argument("--answers", nargs="*", default=[], help="h0 (agreement in error): answer dirs, one per model")
    ap.add_argument("--parquet", nargs="+")
    ap.add_argument("--extend", nargs="*", default=[], help="shards appended after --parquet")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="data/tqa2.json")
    ap.add_argument("--target", type=int, default=2200)
    ap.add_argument("--seed", type=int, default=2028)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--exclude", default="data/tqa.json", help="pilot questions to leave out")
    ap.add_argument("--tasks", default="data/tqa2.json")
    ap.add_argument("--run", help="closedbook: output dir, e.g. runs/tqa2-qwen32b")
    a = ap.parse_args()
    if a.cmd == "h0":
        data = json.loads(Path(a.tasks).read_text(encoding="utf-8"))
        answers = {Path(d).name: tqa.load_answers(data, Path(d)) for d in a.answers}
        print(json.dumps(h0_2x2(data, answers), indent=1))
        return
    from ..llm import backend_from
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    if a.cmd == "closedbook":
        data = json.loads(Path(a.tasks).read_text(encoding="utf-8"))
        closedbook(data, backend_from(cfg), {**cfg["params"], "max_tokens": 32}, Path(a.run), a.workers)
        return
    pilot = json.loads(Path(a.exclude).read_text(encoding="utf-8"))
    data = build(a.parquet, backend_from(cfg), {**cfg["params"], "max_tokens": 32},
                 Path(a.out), a.target, a.seed, a.workers, {q["id"] for q in pilot["questions"]},
                 a.extend)
    Path(a.out).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(data["stats"]))


if __name__ == "__main__":
    main()
