"""Evaluate /career-paths on the 586 Kaggle resumes (weak labels).

A career path is labelled by the majority LinkedIn function of its postings; it is relevant to a
resume when that function matches the resume category (same graded map as eval/evaluate.py).
Baseline: recommend the largest career paths regardless of the resume ("popular paths").

  python eval/career_paths.py      -> eval/results/career_paths.json
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.engine import JobFitEngine, career_title  # noqa: E402
from app.schemas import RankRequest  # noqa: E402
from eval.evaluate import RELEVANCE  # noqa: E402

K = 3


def main():
    E = JobFitEngine()
    resumes = [json.loads(l) for l in gzip.open(ROOT / "data/processed/resumes.jsonl.gz", "rt", encoding="utf-8")]

    groups = defaultdict(list)
    for i, m in enumerate(E.meta):
        groups[career_title(m.get("title") or "Other").lower()].append(i)
    eligible = {k: v for k, v in groups.items() if len(v) >= 3}
    func_of = {}
    for k, idx in eligible.items():
        c = Counter(f for i in idx for f in E.meta[i]["functions"])
        func_of[k] = c.most_common(1)[0][0]

    def rel(cat, title):
        return RELEVANCE[cat].get(func_of.get(title.lower(), ""), 0)

    popular = [k for k, _ in sorted(eligible.items(), key=lambda kv: -len(kv[1]))[:K]]
    rows, lat, distinct = [], [], Counter()
    for r in resumes:
        t = time.perf_counter()
        res = E.career_paths(RankRequest(resume_text=r["text"], top_k=K))
        lat.append((time.perf_counter() - t) * 1000)
        g = [rel(r["category"], p.title) for p in res.paths]
        b = [RELEVANCE[r["category"]].get(func_of[k], 0) for k in popular]
        distinct.update(p.title for p in res.paths)
        rows.append({"cat": r["category"], "p": np.mean([x > 0 for x in g]), "strict": np.mean([x == 2 for x in g]),
                     "top1": float(g[0] > 0) if g else 0.0,
                     "base_p": np.mean([x > 0 for x in b]), "base_strict": np.mean([x == 2 for x in b]),
                     "gaps": np.mean([len(p.missing_skills) for p in res.paths]) if res.paths else 0})

    def agg(rs):
        return {"n": len(rs), f"P@{K}": float(np.mean([x["p"] for x in rs])),
                f"P@{K}_strict": float(np.mean([x["strict"] for x in rs])),
                "top1_relevant": float(np.mean([x["top1"] for x in rs])),
                f"popular_baseline_P@{K}": float(np.mean([x["base_p"] for x in rs])),
                f"popular_baseline_P@{K}_strict": float(np.mean([x["base_strict"] for x in rs]))}

    out = {
        "k": K,
        "coverage": {"postings": len(E.meta), "distinct_titles": len({m["title"] for m in E.meta}),
                     "career_labels": len(groups), "eligible_paths(>=3 postings)": len(eligible),
                     "postings_in_eligible_paths": sum(len(v) for v in eligible.values())},
        "overall": agg(rows),
        "per_category": {c: agg([x for x in rows if x["cat"] == c]) for c in RELEVANCE},
        "distinct_paths_recommended": len(distinct),
        "most_recommended": distinct.most_common(10),
        "popular_baseline_paths": popular,
        "mean_gaps_per_path": float(np.mean([x["gaps"] for x in rows])),
        "latency_ms_p50": float(np.percentile(lat, 50)), "latency_ms_p95": float(np.percentile(lat, 95)),
    }
    (ROOT / "eval/results/career_paths.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
