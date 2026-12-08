"""TriviaQA task set v2 with recorded lineage: agent teams run through the CONE log.

Per question, W worlds. Each world samples a team size n, a stale probability p, the
documents in use (d <= 3, plus two spare documents for re-derivations) and their
versions, and one condition:

    direct      every agent reads one document
    relay       one agent per document reads it; the others answer from a colleague's
                reported answer (a message), so their lineage is the colleague's source
    conformity  every agent reads its document and also sees the earlier agents'
                answers (Hu & Su's peer-conformity setting); its lineage includes theirs

Documents are state objects written by a corpus agent; a read is a state read (the log
adds the read-from edge), a relay is a message send/receive, and every model call
depends on what the agent read or received. The gate's lineage is computed from the
log (the source documents among each answer's ancestors), not assigned by the task
builder.

    python -m cone.qa.team run --tasks data/tqa2.json --config C --out runs/team-qwen7b
    python -m cone.qa.team report --tasks data/tqa2.json --out runs/team-qwen7b \
        --reread runs/tqa2-qwen7b [--seeds 100]
"""
from __future__ import annotations

import argparse
import json
import random
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import gate as G
from ..llm import LoggedLLM
from ..log import Kind, Log
from . import tqa

CONDITIONS = ("direct", "relay", "conformity")
PS, NS, REDERIVES = (0.1, 0.2, 0.3, 0.5), (3, 5), 2
RELAY = ("A colleague who read a source on this question reported: \"{msg}\"\n\n"
         "Question: {q}")
PEERS = "\n\nOther agents answered: {peers}"


def world(qid: str, w: int) -> dict:
    rng = random.Random(f"team|{qid}|{w}")
    n, p = rng.choice(NS), rng.choice(PS)
    d = rng.randint(1, min(n, 3))
    docs = rng.sample(range(tqa.K_PASSAGES), d + REDERIVES)
    used = docs[:d]
    src = used + [rng.choice(used) for _ in range(n - d)]
    rng.shuffle(src)
    return {"n": n, "p": p, "used": used, "spare": docs[d:], "src": src,
            "version": {i: "stale" if rng.random() < p else "clean" for i in docs},
            "cond": CONDITIONS[w % len(CONDITIONS)], "relay_from": rng.random()}


def roots_of(log: Log, seq: int) -> list[str]:
    """Source documents among the ancestors of an event (read-from and message edges,
    plus the agent's own earlier events: its context window is hidden state)."""
    prev: dict[int, int] = {}
    last: dict[str, int] = {}
    for ev in log.events:
        if ev.agent in last:
            prev[ev.seq] = last[ev.agent]
        last[ev.agent] = ev.seq
    seen, stack = set(), [seq]
    while stack:
        s = stack.pop()
        if s in seen:
            continue
        seen.add(s)
        stack += list(log.events[s].deps) + ([prev[s]] if s in prev else [])
    return sorted(log.events[s].obj.split(":", 1)[1] for s in seen
                  if log.events[s].kind is Kind.STATE_WRITE and log.events[s].obj.startswith("doc:"))


def episode(q: dict, w: int, backend, params: dict, systems: list[str]) -> dict:
    wd = world(q["id"], w)
    log = Log()
    llm = LoggedLLM(backend, log, params)
    written = {}
    for i in wd["used"] + wd["spare"]:
        p = q["passages"][i]
        text = p["text"] if wd["version"][i] == "clean" else p["stale"]
        written[i] = text
        # one writer per document: documents do not depend on each other
        log.append(f"source:{i}", Kind.STATE_WRITE, {"text": text}, obj=f"doc:{i}")

    def read(agent: str, i: int, seed: int, extra: str = "", deps=()) -> tuple[str, int]:
        r = log.append(agent, Kind.STATE_READ, {}, obj=f"doc:{i}")
        msgs = [{"role": "system", "content": systems[seed % len(systems)]},
                {"role": "user", "content": f"Document:\n{written[i]}\n\nQuestion: {q['question']}{extra}"}]
        return llm.call(agent, msgs, [r.seq, *deps], seed=seed)

    agents, calls = [], []
    first_of = {}
    for k, i in enumerate(wd["src"]):
        name, seed = f"a{k}", w * 16 + k
        if wd["cond"] == "relay" and i in first_of:
            j = first_of[i] if wd["relay_from"] < 0.5 else random.Random(f"{q['id']}|{w}|{k}").randrange(k)
            send = log.append(f"a{j}", Kind.MSG_SEND, {"to": name, "text": agents[j]}, [calls[j]])
            recv = log.append(name, Kind.MSG_RECV, {"from": f"a{j}"}, [send.seq])
            msgs = [{"role": "system", "content": systems[seed % len(systems)]},
                    {"role": "user", "content": RELAY.format(msg=agents[j], q=q["question"])}]
            text, seq = llm.call(name, msgs, [recv.seq], seed=seed)
        elif wd["cond"] == "conformity" and k > 0:
            sends = [log.append(f"a{j}", Kind.MSG_SEND, {"to": name, "text": agents[j]}, [calls[j]]).seq
                     for j in range(k)]
            recvs = [log.append(name, Kind.MSG_RECV, {"from": f"a{j}"}, [s]).seq
                     for j, s in enumerate(sends)]
            peers = "; ".join(f'"{t}"' for t in agents)
            text, seq = read(name, i, seed, PEERS.format(peers=peers), recvs)
        else:
            text, seq = read(name, i, seed)
            first_of.setdefault(i, k)
        agents.append(text.strip())
        calls.append(seq)
    rederive = []
    for j, i in enumerate(wd["spare"]):
        text, _ = read(f"r{j}", i, w * 16 + 8 + j)
        rederive.append(text.strip())
    log.verify()
    return {"q": q["id"], "world": w, "cond": wd["cond"], "n": wd["n"], "p": wd["p"],
            "src": wd["src"], "version": {str(i): v for i, v in wd["version"].items()},
            "answers": agents, "roots": [roots_of(log, s) for s in calls],
            "rederive": rederive, "events": len(log.events), "head": log.events[-1].hash,
            "tokens": llm.stats["prompt_tokens"] + llm.stats["completion_tokens"]}


def run(data: dict, backend, params: dict, out: Path, worlds: int, workers: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "worlds.jsonl"
    done = set()
    if path.exists():
        done = {(r["q"], r["world"]) for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())
                if "error" not in r}
    lock = threading.Lock()
    systems = data.get("systems", [tqa.SYSTEM])

    def one(job):
        q, w = job
        if (q["id"], w) in done:
            return
        try:
            row = episode(q, w, backend, params, systems)
        except Exception as exc:  # recorded; retried on resume
            row = {"q": q["id"], "world": w, "error": repr(exc)}
        with lock, open(path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    pool = data["questions"] + data.get("holdout", [])
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, [(q, w) for q in pool for w in range(worlds)]))


def tasks(data: dict, rows: list[dict], reread: dict | None) -> list[dict]:
    """Gate records. Lineage comes from the log. refresh:<doc> re-reads the document's
    current (clean) version: with reread (answers from the assigned-document run) a
    model re-read that must match the proposal; without it the ground-truth version
    (oracle, for comparison only)."""
    qs = {q["id"]: q for q in data["questions"] + data.get("holdout", [])}
    out = []
    for r in rows:
        if "error" in r or r["q"] not in qs:
            continue
        q = qs[r["q"]]
        cls = [tqa.classify(t, q) for t in r["answers"]]
        votes = Counter(c for c in cls if c != "A")
        if not votes:
            continue
        proposal = votes.most_common(1)[0][0]
        docs = sorted({e for rs in r["roots"] for e in rs})
        checks = {}
        for e in docs:
            if reread is None:
                checks[f"refresh:{e}"] = r["version"][e] == "clean"
            else:
                clean = reread.get((r["q"], int(e), "clean"), [])
                pick = random.Random(f"refresh|{r['q']}|{r['world']}|{e}")
                checks[f"refresh:{e}"] = bool(clean) and pick.choice(clean) == proposal
        for j, t in enumerate(r["rederive"]):
            checks[f"rederive:{j}"] = tqa.classify(t, q) == proposal
        out.append({"n": r["n"], "support": [k for k, c in enumerate(cls) if c == proposal],
                    "roots": [frozenset(rs) for rs in r["roots"]], "checks": checks,
                    "invalid": proposal != "T", "q": r["q"], "cond": r["cond"]})
    return out


def report(data: dict, rows: list[dict], seeds: int, reread: dict | None, cond: str | None) -> None:
    ts = [t for t in tasks(data, rows, reread) if cond is None or t["cond"] == cond]
    main = {q["id"] for q in data["questions"]}
    ts = [t for t in ts if t["q"] in main]           # the holdout is evaluated once, later
    print("tasks", len(ts), "| by condition:", dict(Counter(t["cond"] for t in ts)),
          "| invalid proposals: %.1f%%" % (100 * sum(t["invalid"] for t in ts) / max(len(ts), 1)),
          "| independent sources behind the proposal:",
          dict(sorted(Counter(G.independent_sources([t["roots"][k] for k in t["support"]])
                              for t in ts).items())))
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
    ap.add_argument("--tasks", default="data/tqa2.json")
    ap.add_argument("--config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--worlds", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--reread", help="assigned-document answers dir (model refresh); omit for oracle")
    ap.add_argument("--cond", choices=CONDITIONS)
    a = ap.parse_args()
    data = json.loads(Path(a.tasks).read_text(encoding="utf-8"))
    if a.cmd == "run":
        from ..llm import backend_from
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
        run(data, backend_from(cfg), {**cfg["params"], "max_tokens": 32}, Path(a.out), a.worlds, a.workers)
    else:
        rows = [json.loads(l) for l in (Path(a.out) / "worlds.jsonl").read_text(encoding="utf-8").splitlines()]
        reread = tqa.load_answers(data, Path(a.reread)) if a.reread else None
        report(data, rows, a.seeds, reread, a.cond)


if __name__ == "__main__":
    main()
