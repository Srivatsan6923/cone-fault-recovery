"""TriviaQA pilot (data/tqa.json): agents answer TriviaQA questions from web documents.

    python -m cone.qa.tqa build  --parquet P --out data/tqa.json [--questions 400]
    python -m cone.qa.tqa answer --tasks data/tqa.json --config configs/X.json \
        --out runs/tqa-<model> [--samples 5] [--workers 4]
    python -m cone.qa.tqa report --tasks data/tqa.json --answers runs/tqa-<model>

build: for each question with answer-bearing documents from >= 5 distinct web domains,
take a passage around the first answer mention in 5 of them, and a stale variant of
each in which every answer alias is replaced by another question's answer of the
same type (entity substitution, as in knowledge-conflict studies). Each stale variant
gets its own substitute, so two stale documents disagree with each other.

answer: sample each (question, passage, version) several times and cache the answers.
Every agent configuration below is assembled from this one cache, so all lineage
conditions see the same model behavior.

report: (1) how much of the agreement in error comes from shared documents;
(2) the commit gate on tasks assembled with random lineage, lineage-blind vs aware.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import string
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

from .. import gate as G
from ..log import canonical, sha256

K_PASSAGES, WINDOW = 5, 700
SYSTEM = ("Answer the question using the document. Reply with only the answer, "
          "in a few words.")


PUNCT = set(string.punctuation) | {"‘", "’", "“", "”", "–", "—"}


def norm(s: str) -> str:
    """TriviaQA normalization: lowercase, punctuation to spaces, drop articles."""
    s = "".join(" " if ch in PUNCT else ch for ch in s.lower())
    return " ".join(w for w in s.split() if w not in ("a", "an", "the"))


def alias_re(aliases: list[str]) -> re.Pattern:
    alts = sorted({a for a in aliases if len(a) > 1}, key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(map(re.escape, alts)) + r")\b", re.I)


def window(text: str, m: re.Match, width: int = WINDOW) -> str:
    a = max(0, m.start() - width // 2)
    b = min(len(text), a + width)
    s = text[a:b]
    if a > 0:
        s = s.split(" ", 1)[-1]
    if b < len(text):
        s = s.rsplit(" ", 1)[0]
    return " ".join(s.split())


def kind(r: dict) -> tuple:
    """Substitutes come from questions of the same form and answer type, so a stale
    document stays plausible: 'who' gets a name, 'how many' a number."""
    w = r["question"].lower().split()
    form = " ".join(w[:2]) if w and w[0] in ("how", "what", "which", "in") else (w[0] if w else "")
    return r["answer"]["type"], form


def display(a: dict) -> str:
    v = a["value"]
    if v.isupper():
        v = next((x for x in a["aliases"] if not x.isupper() and not x.islower()), v.title())
    return v


# ---------------------------------------------------------------- build

def build(parquet: str, n_questions: int, seed: int) -> dict:
    import pyarrow.parquet as pq
    rows = pq.read_table(parquet, columns=["question_id", "question", "search_results", "answer"]).to_pylist()
    rng = random.Random(seed)
    by_kind: dict[tuple, list[str]] = {}
    for r in rows:
        by_kind.setdefault(kind(r), []).append(display(r["answer"]))
    cands = []
    for r in rows:
        rx = alias_re(r["answer"]["aliases"])
        seen, docs = set(), []
        sr = r["search_results"]
        for ctx, url in zip(sr["search_context"], sr["url"]):
            dom = urlparse(url).netloc
            m = rx.search(ctx)
            if m and dom not in seen:
                seen.add(dom)
                docs.append({"domain": dom, "text": window(ctx, m)})
        if len(docs) >= K_PASSAGES:
            cands.append((r, rx, docs[:K_PASSAGES]))
    rng.shuffle(cands)
    out = []
    for r, rx, docs in cands:
        gold = {norm(a) for a in r["answer"]["aliases"]} - {""}
        pool = [v for v in by_kind[kind(r)] if norm(v) not in gold and len(v) > 1]
        subs = rng.sample(sorted(set(pool)), K_PASSAGES) if len(set(pool)) >= K_PASSAGES else None
        if not subs:
            continue
        passages = []
        for d, sub in zip(docs, subs):
            stale = rx.sub(sub, d["text"])
            if rx.search(stale) or sub not in stale:
                break
            passages.append({**d, "stale": stale, "substitute": sub})
        if len(passages) == K_PASSAGES and not leaky({"question": r["question"],
                                                       "aliases": r["answer"]["aliases"]}):
            out.append({"id": r["question_id"], "question": r["question"],
                        "aliases": r["answer"]["aliases"], "passages": passages})
        if len(out) == n_questions:
            break
    ids = [q["id"] for q in out]
    a, b = int(0.6 * len(ids)), int(0.8 * len(ids))
    return {"source": Path(parquet).name, "seed": seed, "questions": out,
            "split": {"train": ids[:a], "cal": ids[a:b], "test": ids[b:]}}


# ---------------------------------------------------------------- answer

def messages(q: dict, text: str, system: str = SYSTEM) -> list[dict]:
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"Document:\n{text}\n\nQuestion: {q['question']}"}]


def jobs(data: dict, samples: int):
    """Sample s uses system prompt s mod len(data["systems"]) when the data set gives
    several (data/tqa2.json); the pilot set has none and keeps SYSTEM."""
    systems = data.get("systems", [SYSTEM])
    for q in data["questions"] + data.get("dev", []) + data.get("holdout", []):
        for i, p in enumerate(q["passages"]):
            for version in ("clean", "stale"):
                for s in range(samples):
                    yield q, i, version, s, messages(q, p["text"] if version == "clean" else p["stale"],
                                                     systems[s % len(systems)])


def answer(data: dict, backend, params: dict, out: Path, samples: int, workers: int) -> None:
    """Append one JSON line per sample to out/answers.jsonl; already answered keys are
    skipped, so an interrupted run resumes."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "answers.jsonl"
    done = set()
    if path.exists():
        done = {r["key"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())
                if "error" not in r}            # failed calls are retried on resume
    lock = threading.Lock()

    def one(job):
        q, i, version, s, msgs = job
        p = {**params, "seed": s}
        key = sha256(canonical({"model": backend.model, "messages": msgs, "params": p}))
        if key in done:
            return
        try:
            c = backend.complete(msgs, p)
            row = {"key": key, "q": q["id"], "passage": i, "version": version, "sample": s,
                   "text": c.text.strip(), "prompt_tokens": c.prompt_tokens,
                   "completion_tokens": c.completion_tokens}
        except Exception as exc:  # recorded, not retried silently
            row = {"key": key, "q": q["id"], "passage": i, "version": version, "sample": s,
                   "error": repr(exc)}
        with lock, open(path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs(data, samples)))


# ---------------------------------------------------------------- report

ABSTAIN = re.compile(r"\b(not (mentioned|stated|specified|provided|given|said|known|clear)|"
                     r"does not|doesn't|do not|cannot|can't|unknown|no information|"
                     r"not enough|unclear|none|no mention|not mention)\b", re.I)


def contains(answer: str, phrase: str) -> bool:
    """Whole-word containment on normalized tokens ('uk' does not match 'ukraine')."""
    a, p = norm(answer).split(), norm(phrase).split()
    return bool(p) and any(a[i:i + len(p)] == p for i in range(len(a) - len(p) + 1))


def classify(text: str, q: dict, passage: dict | None = None) -> str:
    """'T' if the answer names the truth; 'S:<substitute>' if it repeats a stale
    document; 'A' (no vote) if it refuses, or names both the truth and a substitute
    (ambiguous); otherwise 'W:' + the normalized answer, so equal wrong answers agree."""
    hits = [a for a in q["aliases"] if contains(text, a)]
    stale = [p["substitute"] for p in q["passages"] if contains(text, p["substitute"])
             and not any(contains(a, p["substitute"]) for a in hits)]   # not just part of the truth
    rest = text
    for phrase in sorted(hits + stale, key=len, reverse=True):         # "Unknown Soldier" is not a refusal
        rest = re.sub(re.escape(phrase), " ", rest, flags=re.I)
    if not norm(text) or ABSTAIN.search(rest) or (hits and stale):
        return "A"
    if hits:
        return "T"
    if stale:
        return "S:" + norm(stale[0])
    return "W:" + norm(text)


def leaky(q: dict) -> bool:
    """The question itself names a gold alias, so echoing the question would score."""
    return any(contains(q["question"], a) for a in q["aliases"])


def defects(q: dict) -> list[str]:
    """Reasons a question cannot be scored cleanly (checked at the word level that
    classify() uses); empty if none."""
    out, ps, al = [], q["passages"], q["aliases"]
    if leaky(q):
        out.append("question names the answer")
    if any(not any(contains(p["text"], a) for a in al) for p in ps):
        out.append("a clean passage does not name the answer")
    if any(any(contains(p["stale"], a) for a in al) for p in ps):
        out.append("a stale passage still names the answer")
    if any(not contains(p["stale"], p["substitute"]) for p in ps):
        out.append("a stale passage lacks its substitute")
    if any(contains(p["substitute"], a) or contains(a, p["substitute"]) for p in ps for a in al):
        out.append("a substitute overlaps an answer alias")
    if any(i != j and p["substitute"] != r["substitute"] and contains(p["substitute"], r["substitute"])
           for i, p in enumerate(ps) for j, r in enumerate(ps)):   # a shared value (data/tqa2.json) is fine
        out.append("one substitute contains another")
    if len({p["text"] for p in ps}) < len(ps):
        out.append("duplicate passages")
    return out


def usable(data: dict) -> dict:
    """Drop questions with defects from the pool and every split."""
    keep = [q for q in data["questions"] if not defects(q)]
    ids = {q["id"] for q in keep}
    return {**data, "questions": keep,
            "split": {k: [i for i in v if i in ids] for k, v in data["split"].items()}}


def load_answers(data: dict, path: Path) -> dict:
    """(qid, passage, version) -> list of answer classes, in sample order."""
    qs = {q["id"]: q for q in data["questions"]}
    out: dict = {}
    for line in (path / "answers.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if "error" in r or r["q"] not in qs:          # failed, or a dropped question
            continue
        out.setdefault((r["q"], r["passage"], r["version"]), {})[r["sample"]] = \
            classify(r["text"], qs[r["q"]])
    return {k: [v[s] for s in sorted(v)] for k, v in out.items()}


def h0(data: dict, ans: dict, rng: random.Random, pairs: int = 20000) -> dict:
    """Pairwise agreement in error. Two agents either read the same document or two
    different documents of the same question, each stale with probability 1/2."""
    stats = {}
    qids = [q["id"] for q in data["questions"]]
    for label, same in (("same document", True), ("different documents", False)):
        both_wrong_agree = wrong = 0
        n = 0
        for _ in range(pairs):
            q = rng.choice(qids)
            i = rng.randrange(K_PASSAGES)
            j = i if same else rng.choice([k for k in range(K_PASSAGES) if k != i])
            vi = rng.choice(("clean", "stale"))
            vj = vi if same else rng.choice(("clean", "stale"))
            a, b = ans.get((q, i, vi)), ans.get((q, j, vj))
            if not a or not b or (same and len(a) < 2):
                continue
            si, sj = (rng.sample(range(len(a)), 2) if same else (rng.randrange(len(a)), rng.randrange(len(b))))
            x, y = a[si], b[sj]
            n += 1
            wrong += (x != "T") + (y != "T")
            both_wrong_agree += x not in ("T", "A") and x == y
        stats[label] = {"pairs": n, "error_rate": wrong / (2 * n), "agree_in_error": both_wrong_agree / n}
    for version in ("clean", "stale"):
        cls = [c for (q, i, v), cs in ans.items() if v == version for c in cs]
        stats[f"{version} document"] = {"correct": sum(c == "T" for c in cls) / len(cls),
                                        "repeats_substitute": sum(c.startswith("S:") for c in cls) / len(cls)}
    return stats


def assemble(q: dict, ans: dict, rng: random.Random, n: int, p: float, rederives: int = 2,
             refresh: str = "model") -> dict | None:
    """One gate task: n agents over d <= 3 documents, each stale with probability p;
    the remaining documents serve the independent re-derivations.

    refresh="model": refreshing document i means an agent re-reads its current (clean)
    version; the check passes if that answer matches the proposal (noisy, as in
    deployment). refresh="oracle": the check reads the ground-truth stale flag (the
    pilot's original check, kept as an upper bound)."""
    d = rng.randint(1, min(n, 3))
    docs = rng.sample(range(K_PASSAGES), d + rederives)
    used, spare = docs[:d], docs[d:]
    version = {i: ("stale" if rng.random() < p else "clean") for i in docs}
    src = used + [rng.choice(used) for _ in range(n - d)]
    rng.shuffle(src)
    pools = {i: rng.sample(range(len(ans[(q["id"], i, version[i])])), len(ans[(q["id"], i, version[i])]))
             for i in used if (q["id"], i, version[i]) in ans}
    if len(pools) < d or any(src.count(i) > len(pools[i]) for i in used):
        return None
    taken = Counter()
    answers = []
    for i in src:
        answers.append(ans[(q["id"], i, version[i])][pools[i][taken[i]]])
        taken[i] += 1
    votes = Counter(a for a in answers if a != "A")       # abstentions are not votes
    if not votes:
        return None
    proposal, _ = votes.most_common(1)[0]
    checks = {}
    for i in used:
        u = rng.random()                    # drawn in both modes: same task stream
        clean = ans.get((q["id"], i, "clean"), [])
        checks[f"refresh:{i}"] = (version[i] == "clean" if refresh == "oracle"
                                  else bool(clean) and clean[int(u * len(clean))] == proposal)
    for j, i in enumerate(spare):
        a = ans.get((q["id"], i, version[i]))
        if a:
            checks[f"rederive:{j}"] = rng.choice(a) == proposal
    return {"n": n, "support": [k for k, a in enumerate(answers) if a == proposal],
            "roots": src, "checks": checks, "invalid": proposal != "T", "q": q["id"]}


def tasks_for(data: dict, ans: dict, split: str, per_q: int, rng: random.Random,
              refresh: str = "model") -> list[dict]:
    qs = {q["id"]: q for q in data["questions"]}
    out = []
    for qid in data["split"][split]:
        for _ in range(per_q):
            t = assemble(qs[qid], ans, rng, rng.choice((3, 5)), rng.choice((0.1, 0.2, 0.3, 0.5)),
                         refresh=refresh)
            if t:
                out.append(t)
    return out


def resplit(data: dict, rng: random.Random) -> dict:
    """A fresh random 60/20/20 question split (the guarantee is over random splits)."""
    ids = [q["id"] for q in data["questions"]]
    rng.shuffle(ids)
    a, b = int(0.6 * len(ids)), int(0.8 * len(ids))
    return {**data, "split": {"train": ids[:a], "cal": ids[a:b], "test": ids[b:]}}


def gates(b: int) -> list:
    return [G.Gate("lineage-blind gate", G.blind_order, G.blind_features, b),
            G.Gate("lineage-blind gate + refresh", G.blind_refresh_order, G.blind_features, b),
            G.Gate("random lineage (null)", G.blind_order, G.random_lineage_features, b),
            G.Gate("lineage score, blind checks", G.blind_order, G.lineage_features, b),
            G.Gate("lineage-aware gate", G.lineage_order, G.lineage_features, b)]


def report(data: dict, ans: dict, seeds: int = 3, per_q: int = 30, splits: bool = False,
           refresh: str = "model") -> None:
    print(json.dumps(h0(data, ans, random.Random(0)), indent=1))
    rows = []
    for seed in range(seeds):
        rng = random.Random(seed)
        d = resplit(data, rng) if splits else data
        tr, ca, te = (tasks_for(d, ans, s, per_q, rng, refresh) for s in ("train", "cal", "test"))
        rows.append(G.unguarded(te))
        for b in (0, 1, 2):
            for g in gates(b):
                rows += [G.evaluate(g, tr, ca, te, a, seed=seed) for a in (0.05, 0.1)]
    from .gate_sim import summarize
    print("\n".join(summarize(rows)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "answer", "report"])
    ap.add_argument("--parquet")
    ap.add_argument("--tasks", default="data/tqa.json")
    ap.add_argument("--out")
    ap.add_argument("--questions", type=int, default=400)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--config")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--answers", nargs="+")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--resplit", action="store_true", help="new random question split per seed")
    ap.add_argument("--refresh", choices=["model", "oracle"], default="model")
    a = ap.parse_args()
    if a.cmd == "build":
        data = build(a.parquet, a.questions, a.seed)
        Path(a.out).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        print(len(data["questions"]), "questions;", {k: len(v) for k, v in data["split"].items()})
        return
    data = json.loads(Path(a.tasks).read_text(encoding="utf-8"))
    if a.cmd == "answer":
        from ..llm import backend_from
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
        backend = backend_from(cfg)
        params = {**cfg["params"], "max_tokens": 32}
        answer(data, backend, params, Path(a.out), a.samples, a.workers)
    else:
        data = usable(data)
        merged: dict = {}                   # several answer dirs = a mixed-model team
        for d in a.answers:
            for k, v in load_answers(data, Path(d)).items():
                merged.setdefault(k, []).extend(v)
        report(data, merged, a.seeds, splits=a.resplit, refresh=a.refresh)


if __name__ == "__main__":
    main()
