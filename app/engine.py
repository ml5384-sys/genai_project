"""JobFit engine: loads the pre-built job index and serves /match and /rank."""
from __future__ import annotations

import gzip
import json
import logging
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .config import settings
from .embed import get_embedder
from .explain import explain
from .extract import RuleExtractor, get_extractor
from .schemas import (CareerExample, CareerPathResult, CareerPathsResponse, JDProfile,
                      MatchResult, RankRequest, RankResponse, ResumeProfile)
from .scoring import BatchScorer, ResumeContext, score_pair
from .skills import embed_text, group_of

log = logging.getLogger(__name__)

HISTORICAL_NOTICE = ("Career paths are estimated from a historical 2023–2024 LinkedIn postings dataset. "
                     "The example postings may be closed and are provided as evidence, not current openings.")


def career_title(title: str) -> str:
    """Normalize posting titles into a conservative career-path label."""
    t = re.sub(r"\([^)]*\)|\[[^]]*\]", " ", title or "")
    t = re.sub(r"\b(?:sr\.?|senior|jr\.?|junior|lead|principal|entry[- ]level|internship)\b", " ", t,
               flags=re.I)
    t = re.sub(r"\b(?:i{1,3}|iv|[1-4])\b", " ", t, flags=re.I)
    t = re.split(r"\s[-–—|/]\s", t, maxsplit=1)[0]
    t = re.sub(r"[^A-Za-z0-9&+/# ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip() or (title or "Other")


def _rule_extract(args) -> JDProfile:
    return RuleExtractor().extract_jd(*args)


def build_index(jobs: list[dict], out_dir: Path, extractor=None, embedder=None, log_every: int = 500,
                workers: int = 1) -> dict:
    """Extract every posting once, embed unique requirement texts + titles, and save."""
    extractor = extractor or RuleExtractor()
    emb = embedder or get_embedder()
    out_dir.mkdir(parents=True, exist_ok=True)
    profiles: list[JDProfile] = []
    t0 = time.time()
    if workers > 1 and not isinstance(extractor, RuleExtractor):
        # LLM extraction is I/O bound: threads, results cached so re-runs are free
        from concurrent.futures import ThreadPoolExecutor

        def one(j):
            return extractor.extract_jd(j["description"], j["title"], j["job_id"])

        with ThreadPoolExecutor(workers) as pool:
            for i, p in enumerate(pool.map(one, jobs)):
                profiles.append(p)
                if log_every and (i + 1) % log_every == 0:
                    log.info("extracted %d/%d (%.0fs)", i + 1, len(jobs), time.time() - t0)
    elif workers > 1 and isinstance(extractor, RuleExtractor):
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers) as pool:
            profiles = list(pool.map(_rule_extract, [(j["description"], j["title"], j["job_id"]) for j in jobs],
                                     chunksize=64))
    else:
        for i, j in enumerate(jobs):
            profiles.append(extractor.extract_jd(j["description"], j["title"], j["job_id"]))
            if log_every and (i + 1) % log_every == 0:
                log.info("extracted %d/%d (%.0fs)", i + 1, len(jobs), time.time() - t0)
    log.info("extraction done in %.0fs", time.time() - t0)
    req_texts = sorted({embed_text(r.text, r.skill) for p in profiles for r in p.requirements})
    req_emb = emb.encode(req_texts) if req_texts else np.zeros((0, emb.dim), np.float32)
    title_emb = emb.encode([j["title"] for j in jobs])
    with gzip.open(out_dir / "profiles.jsonl.gz", "wt", encoding="utf-8") as f:
        for j, p in zip(jobs, profiles):
            meta = {k: j.get(k) for k in ("job_id", "title", "company", "location", "level", "work_type", "remote",
                                          "salary", "url", "functions")}
            f.write(json.dumps({"meta": meta, "profile": p.model_dump()}) + "\n")
    (out_dir / "req_texts.json").write_text(json.dumps(req_texts))
    np.save(out_dir / "req_emb.npy", req_emb.astype(np.float16))
    np.save(out_dir / "title_emb.npy", title_emb.astype(np.float16))
    manifest = {"n_jobs": len(jobs), "n_unique_requirements": len(req_texts), "embed_model": emb.model_name,
                "extractor": extractor.name, "built_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


class JobFitEngine:
    def __init__(self, index_dir: Path | None = None, data_dir: Path | None = None):
        self.index_dir = Path(index_dir or settings.index_dir)
        self.data_dir = Path(data_dir or settings.data_dir)
        self.emb = get_embedder()
        self.extractor = get_extractor()
        self.rule = RuleExtractor()
        self._descriptions: dict[str, str] | None = None
        self._load()

    # ------------------------------------------------------------------ loading
    def _load(self) -> None:
        d = self.index_dir
        self.manifest = json.loads((d / "manifest.json").read_text())
        self.meta, self.profiles = [], []
        with gzip.open(d / "profiles.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                self.meta.append(rec["meta"])
                self.profiles.append(JDProfile(**rec["profile"]))
        self.req_texts = json.loads((d / "req_texts.json").read_text())
        self.req_emb = np.load(d / "req_emb.npy").astype(np.float32)
        self.title_emb = np.load(d / "title_emb.npy").astype(np.float32)
        self.req_row = {t: i for i, t in enumerate(self.req_texts)}
        self.by_id = {m["job_id"]: i for i, m in enumerate(self.meta)}
        self.batch = BatchScorer(self.profiles, self.req_texts, self.req_emb, self.title_emb)
        self._levels = np.array([m.get("level") or "" for m in self.meta])
        self._funcs = [set(m.get("functions") or []) for m in self.meta]
        log.info("loaded index: %s", self.manifest)

    def description(self, job_id: str) -> str | None:
        if self._descriptions is None:
            self._descriptions = {}
            p = self.data_dir / "jobs.jsonl.gz"
            if p.exists():
                with gzip.open(p, "rt", encoding="utf-8") as f:
                    for line in f:
                        j = json.loads(line)
                        self._descriptions[j["job_id"]] = j["description"]
        return self._descriptions.get(job_id)

    # --------------------------------------------------------------- operations
    def resume_context(self, resume_text: str, profile: ResumeProfile | None = None) -> ResumeContext:
        profile = profile or self.extractor.extract_resume(resume_text)
        return ResumeContext.build(profile, resume_text, self.emb)

    def _req_emb_for(self, jd: JDProfile) -> np.ndarray:
        keys = [embed_text(r.text, r.skill) for r in jd.requirements]
        rows = [self.req_row.get(k) for k in keys]
        if all(r is not None for r in rows):
            return self.req_emb[rows] if rows else np.zeros((0, self.emb.dim), np.float32)
        return self.emb.encode(keys)

    def score_job(self, idx: int, ctx: ResumeContext, with_explanation: bool = False) -> MatchResult:
        jd = self.profiles[idx]
        m = score_pair(jd, ctx, self._req_emb_for(jd), self.title_emb[idx], self.meta[idx])
        if with_explanation:
            m.explanation, m.explanation_source = explain(m, jd.min_years_experience, ctx.profile.years_experience)
        return m

    def match(self, resume_text: str, jd_text: str, title: str = "", explain_it: bool = True) -> tuple[MatchResult, JDProfile, ResumeProfile]:
        jd = self.extractor.extract_jd(jd_text, title)
        ctx = self.resume_context(resume_text)
        title_emb = self.emb.encode([title or jd_text[:200]])[0]
        m = score_pair(jd, ctx, self._req_emb_for(jd), title_emb, {"title": title})
        if explain_it:
            m.explanation, m.explanation_source = explain(m, jd.min_years_experience, ctx.profile.years_experience)
        return m, jd, ctx.profile

    def filter_mask(self, req: RankRequest) -> np.ndarray:
        mask = np.ones(len(self.meta), dtype=bool)
        if req.levels:
            mask &= np.isin(self._levels, req.levels)
        if req.functions:
            want = set(req.functions)
            mask &= np.array([bool(f & want) for f in self._funcs])
        if req.remote_only:
            mask &= np.array([bool(m.get("remote")) for m in self.meta])
        if req.location_contains:
            q = req.location_contains.lower()
            mask &= np.array([q in (m.get("location") or "").lower() for m in self.meta])
        return mask

    def rank(self, req: RankRequest, ctx: ResumeContext | None = None) -> RankResponse:
        t0 = time.perf_counter()
        ctx = ctx or self.resume_context(req.resume_text)
        overall, _ = self.batch.score_all(ctx)
        mask = self.filter_mask(req)
        cand = np.flatnonzero(mask)
        order, seen = [], set()
        for i in cand[np.lexsort((-self.title_emb[cand] @ ctx.head_emb, -overall[cand]))]:
            key = (self.meta[i]["title"].lower(), (self.meta[i].get("company") or "").lower())
            if key in seen:  # LinkedIn has many re-posts of the same role
                continue
            seen.add(key)
            order.append(int(i))
            if len(order) >= req.top_k:
                break
        results = [self.score_job(int(i), ctx, with_explanation=r < req.explain_top) for r, i in enumerate(order)]
        return RankResponse(resume=ctx.profile, total_postings_scored=int(mask.sum()),
                            elapsed_ms=round((time.perf_counter() - t0) * 1000, 1), results=results)

    def career_paths(self, req: RankRequest, ctx: ResumeContext | None = None) -> CareerPathsResponse:
        """Recommend durable career directions; historical postings are supporting evidence only."""
        t0 = time.perf_counter()
        ctx = ctx or self.resume_context(req.resume_text)
        overall, _ = self.batch.score_all(ctx)
        mask = self.filter_mask(req)
        cand = np.flatnonzero(mask)
        groups: dict[str, list[int]] = defaultdict(list)
        labels: dict[str, Counter] = defaultdict(Counter)
        for i in cand:
            label = career_title(self.meta[int(i)].get("title") or "Other")
            key = label.lower()
            groups[key].append(int(i))
            labels[key][label] += 1

        ranked_groups = []
        for key, indices in groups.items():
            # Multiple postings are required so a one-off noisy title cannot become a career recommendation.
            if len(indices) < 3:
                continue
            best = sorted(indices, key=lambda i: (-float(overall[i]), self.meta[i].get("title") or ""))[:5]
            path_score = float(np.mean([overall[i] for i in best]))
            ranked_groups.append((path_score, len(indices), key, best))
        ranked_groups.sort(key=lambda x: (-x[0], -x[1], x[2]))

        paths = []
        for path_score, count, key, best in ranked_groups[:req.top_k]:
            detailed = [self.score_job(i, ctx, with_explanation=False) for i in best]
            by_status = {"matched": Counter(), "partial": Counter(), "missing": Counter()}
            for match in detailed:
                for requirement in match.requirements:
                    by_status[requirement.status][requirement.requirement] += 1

            def common(status: str, limit: int = 6) -> list[str]:
                return [name for name, _ in by_status[status].most_common(limit)]

            # A skill gap is only worth recommending if it recurs across the examples and is not a
            # generic soft skill that nearly every posting lists.
            min_count = 2 if len(detailed) >= 2 else 1
            gaps = [name for name, n in by_status["missing"].most_common()
                    if n >= min_count and group_of(name) != "soft"][:5]

            examples = [CareerExample(job_id=m.job_id, title=m.title, company=m.company,
                                      location=m.location, score=m.score, url=m.url)
                        for m in detailed[:3]]
            paths.append(CareerPathResult(
                title=labels[key].most_common(1)[0][0], score=round(path_score, 1),
                historical_postings=count, matched_skills=common("matched"),
                partial_skills=common("partial", 4), missing_skills=gaps,
                examples=examples,
            ))
        return CareerPathsResponse(
            resume=ctx.profile, total_postings_scored=int(mask.sum()),
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
            dataset_notice=HISTORICAL_NOTICE, paths=paths,
        )

    def scores_for(self, resume_text: str, profile: ResumeProfile | None = None) -> np.ndarray:
        """Overall score for every posting (used by evaluation)."""
        return self.batch.score_all(self.resume_context(resume_text, profile))[0]
