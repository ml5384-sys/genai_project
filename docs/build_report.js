// Builds docs/JobFit_Final_Report.docx from eval/results/*.json and docs/figures/*.png
//   node docs/build_report.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, ImageRun, LevelFormat, PageBreak, Footer, PageNumber,
  TableOfContents,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const R = (f) => JSON.parse(fs.readFileSync(path.join(ROOT, "eval/results", f), "utf8"));
const rank = R("ranking.json"), para = R("paraphrase.json"), cf = R("counterfactual.json"), st = R("stability.json");
const lb = R("llm_baseline.json"), lx = R("llm_extraction.json"), cp = R("career_paths.json");
const cpo = cp.overall, cpc = cp.coverage;
const cal = JSON.parse(fs.readFileSync(path.join(ROOT, "eval/calibration.json"), "utf8"));
const calB = JSON.parse(fs.readFileSync(path.join(ROOT, "eval/calibration_bge.json"), "utf8"));
const M = rank.methods;
const f3 = (x) => x.toFixed(3), pct = (x) => `${Math.round(x * 100)}%`;
const mini = para.models["sentence-transformers/all-MiniLM-L6-v2"], bge = para.models["BAAI/bge-small-en-v1.5"];

const FONT = "Arial", INK = "1D1D1B", MUTED = "5F5E5A", ACC = "2F5D8A", HEAD_BG = "E8EEF5", LINE = "C9C8C2";
const W = 9360; // content width (US Letter, 1" margins)

// ------------------------------------------------------------------ helpers
const runs = (text, base = {}) => {
  // **bold** and *italic* inline markup
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else if (t.startsWith("`")) out.push(new TextRun({ text: t.slice(1, -1), font: "Courier New", size: 19, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
};
const P = (text, opts = {}) => new Paragraph({ children: runs(text), spacing: { after: 140, line: 288 }, ...opts });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const B = (t, level = 0) => new Paragraph({ numbering: { reference: "bullets", level }, children: runs(t), spacing: { after: 70, line: 276 } });
const N = (t) => new Paragraph({ numbering: { reference: "numbers", level: 0 }, children: runs(t), spacing: { after: 70, line: 276 } });
const EQ = (t) => new Paragraph({ children: [new TextRun({ text: t, font: "Cambria Math", size: 21 })], indent: { left: 540 }, spacing: { after: 60 } });
const CAP = (t) => new Paragraph({ children: runs(t, { size: 18, color: MUTED, italics: true }), alignment: AlignmentType.LEFT, spacing: { before: 60, after: 220 } });
const NOTE = (t) => new Paragraph({
  children: runs(t, { size: 20 }), spacing: { before: 80, after: 200, line: 276 },
  shading: { type: ShadingType.CLEAR, fill: "FBF1D9", color: "auto" },
  border: { left: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" } }, indent: { left: 120, right: 120 },
});

function IMG(file, widthIn) {
  const buf = fs.readFileSync(path.join(ROOT, "docs/figures", file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const wpx = widthIn * 96, hpx = Math.round((wpx * h) / w);
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 40 },
    children: [new ImageRun({ type: "png", data: buf, transformation: { width: wpx, height: hpx },
      altText: { title: file, description: file, name: file } })] });
}

const border = { style: BorderStyle.SINGLE, size: 4, color: LINE };
const borders = { top: border, bottom: border, left: border, right: border };
function TABLE(header, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (text, i, isHead, hl) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, borders,
    shading: isHead ? { type: ShadingType.CLEAR, fill: HEAD_BG, color: "auto" } : hl ? { type: ShadingType.CLEAR, fill: "F1F6FC", color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ alignment: i > 0 && opts.numeric ? AlignmentType.RIGHT : AlignmentType.LEFT,
      children: runs(String(text), { size: 18, bold: isHead }) })],
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, i, true)) }),
      ...rows.map((r) => new TableRow({ children: r.map((c, i) => cell(c, i, false, opts.highlight && opts.highlight(r))) }))],
  });
}
const SP = () => new Paragraph({ children: [], spacing: { after: 80 } });

// ------------------------------------------------------------------ content
const ab = (name) => M[name]["nDCG@10"] - M["JobFit (full)"]["nDCG@10"];
const children = [];

// Title page
children.push(
  new Paragraph({ spacing: { before: 2400, after: 200 }, children: [new TextRun({ text: "JobFit", bold: true, size: 72, color: ACC })] }),
  new Paragraph({ spacing: { after: 400 }, children: [] }),
  new Paragraph({ spacing: { after: 120 }, children: [new TextRun({ text: "Final Project Report — Generative AI", size: 24, color: MUTED })] }),
  new Paragraph({ spacing: { after: 120 }, children: [new TextRun({ text: "Group members: Mengjie Liu, Zhixin Zhang", size: 24, color: MUTED })] }),
  new Paragraph({ spacing: { after: 120 }, children: [new TextRun({ text: "Code: https://github.com/zz3416/genai_project", size: 24, color: MUTED })] }),
  new Paragraph({ spacing: { after: 120 }, children: [new TextRun({ text: "December 2026", size: 24, color: MUTED })] }),
  new Paragraph({ children: [new PageBreak()] }),
);

// Abstract
children.push(H1("Abstract"),
  P(`Entry-level candidates typically mass-apply with one generic resume and get no feedback on why applications fail. Pasting a resume and a job description into a chatbot helps for one posting at a time, but its scores vary between runs, it does not show what a score is based on, and it cannot rank thousands of postings. **JobFit** is an API with a web demo that answers one question: *given my resume, which entry-level career directions and roles fit me best?* It (1) converts every job description and the resume into a fixed structured schema (LLM extraction with a JSON schema, or a deterministic rule-based fallback), (2) links each stated requirement to the closest resume evidence with exact taxonomy matching plus calibrated sentence-embedding similarity, (3) combines requirement coverage, experience, education and role alignment with an explicit formula into a 0–100 score with sub-scores, (4) explains the top results using only the structured match output, and (5) groups similar historical postings into **career paths** that summarise common strengths and recurring skill gaps. The pipeline is served by FastAPI in a Docker container and scores a resume against all ${rank.n_jobs.toLocaleString()} LinkedIn postings in our database in ${Math.round(st.latency_ms_p50)} ms (median) on a CPU.`),
  P(`On ${rank.n_resumes} Kaggle resumes with weak relevance labels, JobFit reaches nDCG@10 = ${f3(M["JobFit (full)"]["nDCG@10"])}, above keyword TF-IDF (${f3(M["TF-IDF (keyword)"]["nDCG@10"])}) and exact skill overlap (${f3(M["Skill Jaccard (exact)"]["nDCG@10"])}) but below whole-document embedding similarity (${f3(M["Embedding doc-cosine"]["nDCG@10"])}); a hybrid of the two reaches ${f3(M["Hybrid: JobFit + doc-cosine (z-avg)"]["nDCG@10"])}. Semantic matching raises recall on paraphrased evidence from ${pct(para.keyword.recall)} (keywords) to ${pct(mini["with descriptor"].combined_recall)} with no false positives on hard negatives; scores are identical across repeated runs and move in the expected direction in ${pct(cf.remove_matched_skill.pct_decreased)} of counterfactual edits. Against a plain-LLM baseline (Gemini, five runs per pair) the LLM changed its score in ${pct(lb.pct_pairs_score_changed)} of pairs and would need ~${lb.llm_hours_to_rank_8000.toFixed(0)} hours to rank the database under free-tier limits, while agreeing with JobFit’s ordering (Spearman ${lb.spearman_llm_vs_jobfit.toFixed(2)}). Its top-3 career-path recommendations are in a relevant function for ${pct(cpo["P@3"])} of resumes, versus ${pct(cpo["popular_baseline_P@3"])} for recommending the most common paths. We discuss what the weak labels can and cannot measure, and the limitations of the system, including a compressed absolute score scale.`),
);

// 1 Introduction
children.push(H1("1. Introduction"),
  P("Graduate students in campus recruiting see the same pattern: the entry-level market is competitive, so most students send one generic resume to as many postings as possible. This takes hours each week, produces few responses and gives no feedback. Generic resumes are also more likely to be filtered by applicant-tracking systems. A better strategy is **targeted applying**: concentrating effort on roles where the candidate is a realistic fit."),
  P("The common shortcut — pasting a resume and a job description (JD) into ChatGPT — has three structural problems: it handles **one posting at a time**, its **scores change between runs**, and it **does not show what the score is based on**. JobFit is designed around these gaps. Its score is defined as *how well the resume covers the posting’s stated requirements*; it is explicitly **not** a probability of getting an interview."),
  P("**Technical contributions.**"),
  B("A structured-extraction layer with a fixed schema (requirements with category and required/preferred importance, minimum years, minimum degree and fields), implemented twice: with an LLM constrained by a JSON schema at temperature 0 and cached, and with a deterministic 115-skill taxonomy plus section heuristics that runs offline."),
  B("A requirement-to-evidence matcher that combines exact taxonomy matches with calibrated sentence-embedding similarity, upgrading the word-vector approach from the course (Module 2) to sentence-level embeddings; descriptor-augmented requirement embeddings raise positive/negative separability (AUC) from 0.920 to 0.947."),
  B("A transparent, repeatable scoring formula, implemented both per pair (with evidence) and vectorised over the whole job database for ranking at scale, with a test that guarantees both agree."),
  B("Career-path recommendations: similar job titles are normalised into career paths, each summarised by its best-fitting historical examples, the strengths the resume already shows and the skill gaps that recur across them."),
  B("A FastAPI service (`/career-paths`, `/rank`, `/match`, uploads, …) extending the Module 3 service, a web demo, and a Docker image that runs fully offline."),
  B("An evaluation with baselines, ablations, a paraphrase benchmark, counterfactual behaviour tests, stability/latency measurements, a measured comparison with the plain-LLM approach, and an LLM-vs-rule extraction study."),
);

// 2 Data
children.push(H1("2. Data"),
  H2("2.1 Job postings"),
  P(`The job database comes from the Kaggle **LinkedIn Job Postings (2023–2024)** dataset (123,849 postings, with a companion table of LinkedIn job-function tags). We kept postings whose experience level is *Entry level*, *Associate* or *Internship* (47,983), then postings tagged with at least one target function — Finance (FIN), Accounting/Auditing (ACCT), Information Technology (IT), Consulting (CNSL) or Analyst (ANLS) — and with a description longer than 300 characters (12,065). Because IT accounts for about two thirds of these, we kept every posting with a non-IT target tag and filled the remainder with randomly sampled IT-only postings (seed 42), giving **8,000 postings**: 5,079 entry level, 2,596 associate and 325 internships. Function counts (multi-label): IT 4,147, FIN 2,559, ACCT 1,620, ANLS 1,179, CNSL 573.`),
  IMG("data_funnel.png", 6.3), CAP("Figure 1. Construction of the 8,000-posting job database."),
  P("Descriptions were lightly normalised (whitespace, and re-inserting the sentence breaks LinkedIn often drops, e.g. “transactions.Oversee” → “transactions. Oversee”); an optional `skills_desc` field is appended. We store title, company, location, level, work type, remote flag, salary and URL for filtering and display."),
  H2("2.2 Resumes"),
  P(`The **Kaggle Resume Dataset** contains 2,484 resumes in 24 categories. We use the 586 resumes in the five categories that correspond to our job functions — ACCOUNTANT (118), FINANCE (118), BANKING (115), INFORMATION-TECHNOLOGY (120) and CONSULTANT (115) — for testing and evaluation only; nothing is trained on them. The raw text encodes bullet and section boundaries as runs of spaces, which we convert to line breaks so that each bullet becomes an evidence unit. Two properties matter for interpreting results: most resumes describe **experienced** professionals rather than students (median parsed experience is well above entry level), and categories are coarse (many CONSULTANT resumes are IT consultants).`),
  H2("2.3 Data preparation is reproducible"),
  P("`scripts/download_data.sh` → `scripts/prepare_data.py` → `scripts/build_index.py` regenerate everything from the public datasets. The processed database and the pre-built index (~19 MB) are committed so the API and Docker image work without Kaggle access."),
);

// 3 System
children.push(H1("3. System design"),
  IMG("architecture.png", 6.5), CAP("Figure 2. JobFit architecture. JD extraction and embedding run once; per request only the resume is processed and every posting is scored."),
  H2("3.1 Structured extraction"),
  P("Both the JD and the resume are mapped onto fixed pydantic schemas (Table 1). The schema is the contract between components: matching, scoring, explanations and the API depend only on it, so the extractor can be swapped without touching the rest."),
  TABLE(["Object", "Fields"], [
    ["Requirement", "text (≤12 words) · category (skill / tool / certification / domain / other) · importance (required / preferred) · canonical skill"],
    ["JD profile", "requirements[] · min_years_experience · education_level (none … doctorate) · education_fields[]"],
    ["Resume profile", "skills[] (canonical) · evidence[] (bullets / sentences) · years_experience · education_level · education_fields[]"],
  ], [1900, 7460]),
  CAP("Table 1. Extraction schema (app/schemas.py)."),
  P("**LLM extractor.** The LLM (Gemini 3.5 Flash-Lite through the native Gemini API; any OpenAI-compatible model can be substituted) receives the posting and an instruction to list only qualifications — not duties or benefits — with importance *required* unless the posting marks it preferred, and to put years and degrees in their own fields. Output is constrained by a response JSON schema, temperature is 0, and every (model, prompt) pair is cached in SQLite, so each JD is extracted exactly once. Free-text skill names are canonicalised onto the taxonomy so exact matching still applies. Any failure falls back to the rule-based extractor."),
  P("**Rule-based extractor.** A 115-skill taxonomy over finance, accounting, banking, IT, data, consulting and soft skills (each with aliases, e.g. *SQL* ← postgresql, t-sql) is matched on word boundaries. Each JD segment is labelled by section — requirement, preferred, duty, benefit, other — from heading cues (“Requirements”, “Preferred qualifications”, “What you’ll do”, “Benefits”) and inline cues (“… is a plus”). Skills in a requirement list are required; skills only in duties are preferred when an explicit requirement list exists; if that would leave no required skill, duty skills are promoted. Minimum years come from patterns such as “3+ years of … experience”; resume years are the union of employment date ranges with overlaps merged. Degrees and fields are parsed with regular expressions. On the 8,000 postings the extractor finds on average about 9 requirements; 129 postings (1.6%) yield none and receive the prior coverage."),
  H2("3.2 Semantic matching"),
  P("For each requirement we look for the strongest resume evidence. Resume evidence units are bullets/sentences (at least 3 words) plus the canonical skills found in the resume. An **exact** taxonomy hit gives strength 1. Otherwise we take the maximum cosine similarity between the requirement and any evidence unit, using `all-MiniLM-L6-v2` sentence embeddings run on ONNX Runtime (no GPU or PyTorch needed), and map it through a linear ramp:"),
  EQ("semantic(r) = s_max · clip((max_e cos(r, e) − lo) / (hi − lo), 0, 1),   s_max = 0.85"),
  P("Related evidence is therefore worth at most 85% of direct evidence, and certifications/licences (CPA, CFA, Series 7) are exact-only — a licence is either held or not. Two design details matter:"),
  B(`**Descriptor-augmented requirements.** A bare tool name carries little meaning for a sentence encoder: “Power BI” vs “Built interactive Tableau dashboards” has cosine 0.15. Embedding “Power BI (business intelligence dashboards and data visualization)” raises it to 0.55. Every skill is embedded with a short descriptor (hand-written for 33 tools, aliases otherwise).`),
  B(`**Data-driven calibration.** lo and hi are set from ${cal.n_pos.toLocaleString()} positive pairs (a skill and a resume sentence that mentions it) and ${cal.n_neg.toLocaleString()} negative pairs (a skill and a sentence with no skill from the same group): lo = 95th percentile of negatives (${cal.sim_lo}), hi = max(75th percentile of positives, lo + 0.2) (${cal.sim_hi}).`),
  TABLE(["Embedding model", "Bare skill name AUC", "With descriptor AUC", "Calibrated lo / hi"], [
    ["all-MiniLM-L6-v2 (selected)", "0.920", f3(cal.auc), `${cal.sim_lo} / ${cal.sim_hi}`],
    ["bge-small-en-v1.5", "0.855", f3(calB.auc), `${calB.sim_lo} / ${calB.sim_hi}`],
  ], [3200, 2000, 2000, 2160], { numeric: true }),
  CAP("Table 2. Calibration: probability that a positive pair scores higher than a negative pair (AUC)."),
  H2("3.3 Scoring formula"),
  P("All constants are in `app/config.py`; nothing is learned, so every number in the output can be traced back to the formula."),
  EQ("w_i = importance_weight(r_i) × (0.5 if r_i is a soft skill else 1),   importance_weight: required 1, preferred 0.5"),
  EQ("coverage(S) = ( Σ over i in S of w_i · strength_i  +  k · p ) ÷ ( Σ over i in S of w_i  +  k ),   k = 2, p = 0.3"),
  EQ("experience = min(1, years_resume / years_JD);   education = 0.6 · level_fit + 0.4 · field_fit"),
  EQ("role = ramp(0.5 · cos(title, resume headline) + 0.5 · mean top-3 cos(title, evidence))"),
  EQ("overall = 100 · ( Σ_c W_c · sub_c ) ÷ ( Σ_c W_c ),   summing only over sub-scores that are defined"),
  P("Smoothing (*k* pseudo-requirements at prior *p*) prevents a posting with a single matched requirement from scoring 100. Soft skills are down-weighted because nearly every resume claims them. Sub-scores that do not apply (a JD with no stated years) are dropped and the weights renormalised, rather than counted as zero. Over-qualification is not penalised. Education level fit is 1 if the resume meets the minimum degree, 0.5 if one level below; field fit gives partial credit (0.7) within a family (e.g. accounting ↔ finance)."),
  TABLE(["Component", "Weight W_c", "What it measures"], [
    ["Required coverage", "0.45", "Weighted, smoothed strength of evidence for required qualifications"],
    ["Preferred coverage", "0.10", "Same, for nice-to-have qualifications"],
    ["Experience", "0.15", "Resume years vs. the posting’s minimum years"],
    ["Education", "0.10", "Degree level and field vs. the posting’s minimum"],
    ["Role alignment", "0.20", "Similarity between the job title and the resume’s headline/evidence"],
  ], [2300, 1300, 5760]),
  CAP("Table 3. Sub-scores and weights."),
  P("Each requirement is reported with status **matched** (strength ≥ 0.75), **partial** (≥ 0.35) or **missing**, the method (exact / semantic) and the resume sentence used as evidence (Figure 3)."),
  H2("3.4 Ranking at scale"),
  P(`The per-pair scorer is clear but slow in Python. For ranking, all requirements of all ${rank.n_jobs.toLocaleString()} postings are laid out in compressed-sparse-row arrays; the requirement texts are deduplicated (110 unique texts with the rule extractor), so one matrix product between the unique requirement embeddings and the resume evidence embeddings gives every requirement’s best similarity, and per-posting coverage is computed with \`bincount\`. Ranking all postings takes ${Math.round(st.latency_ms_p50)} ms median (p95 ${Math.round(st.latency_ms_p95)} ms) including resume parsing and embedding; only the top-k are then re-scored in detail for evidence and explanations. Re-posts with the same title and company are de-duplicated in the results. A test asserts that the vectorised and per-pair scores agree for random postings.`),
  H2("3.5 Explanations"),
  P("The top results receive a short explanation. The primary design uses an LLM whose prompt contains **only the structured match output** (requirements, status, evidence snippet, sub-scores) — not the raw resume or JD — so it can only talk about requirements that were actually matched or missed. The deterministic fallback composes the same information with a template: band and score, how many required qualifications are covered (naming the strongest), related-but-not-exact evidence with a quoted snippet, missing requirements, and the experience comparison. The template is free, consistent and is what the Docker image uses by default when no API key is configured."),
  IMG("demo_match.png", 5.9), CAP("Figure 3. Web demo, “Score one job” mode: score, sub-score bars, explanation, colour-coded requirements and the “Why this score?” evidence table. “Power BI” is supported semantically by the Tableau bullet; CPA is a certification and therefore exact-only."),
  H2("3.6 API and deployment"),
  P("The pipeline is served by FastAPI (extending the Module 3 service). Interactive documentation is generated at `/docs`."),
  TABLE(["Endpoint", "Purpose"], [
    ["GET /health", "Service status, index manifest, active extractor / LLM / embedding model"],
    ["POST /career-paths", "Recommend career directions with common strengths, recurring skill gaps and historical examples"],
    ["POST /career-paths/upload", "Same, with a PDF / DOCX / TXT upload"],
    ["POST /rank", "Rank all postings for a resume; filters: level, function, remote, location; top_k; number of explanations"],
    ["POST /rank/upload", "Same, with a PDF / DOCX / TXT upload (5 MB limit; 415 for unsupported types)"],
    ["POST /match", "One resume vs one pasted JD; returns match, JD profile and resume profile"],
    ["POST /jobs/{id}/match", "Score a resume against a stored posting"],
    ["GET /jobs/{id}", "Posting metadata, extracted profile and description"],
    ["POST /extract/jd, /extract/resume", "Structured extraction only"],
  ], [3000, 6360]),
  CAP("Table 4. API endpoints."),
  P("The Docker image (Python 3.12-slim, ~316 MB compressed) installs pinned dependencies, downloads the embedding model at build time and copies the pre-built index, so the container starts and runs offline as a non-root user with a health check. `docker compose up --build` serves the API and demo on port 8000; setting `GEMINI_API_KEY` enables the LLM extractor/explainer, with the LLM cache on a volume. The test suite (29 tests) covers parsing, extraction, the formula, title normalisation, batch/pair agreement, determinism and every endpoint."),
);

// 4 Evaluation
const methodsOrder = ["Random", "TF-IDF (keyword)", "Embedding doc-cosine", "Skill Jaccard (exact)", "Coverage only (required+preferred)", "JobFit (full)", "Hybrid: JobFit + doc-cosine (z-avg)"];
children.push(H2("3.7 Career-path recommendations"),
  P("Feedback from early testers was that a list of individual postings is fragile: the LinkedIn data are a 2023–2024 snapshot, so most specific postings are already closed. What stays useful is the *direction* — which kinds of roles a resume fits and what those roles keep asking for. The default view of the demo (`/career-paths`) therefore uses the postings as evidence for career directions rather than as openings:"),
  N("**Title normalisation.** Each posting title is mapped to a career label by removing seniority words (Senior, Jr., Lead, Entry-level), level numbers (I–IV, 1–4), bracketed notes and suffixes after a dash or slash: “Senior Financial Analyst II” and “Financial Analyst (Remote)” both become *Financial Analyst*."),
  N(`**Grouping.** Labels with at least three postings become career paths (${cpc["eligible_paths(>=3 postings)"]} paths covering ${cpc.postings_in_eligible_paths.toLocaleString()} of the ${cpc.postings.toLocaleString()} postings); one-off titles are excluded so that a single noisy posting cannot become a recommendation.`),
  N("**Scoring.** Every posting is scored with the formula of §3.3; a path’s score is the mean of its five best-fitting postings, and paths are ranked by that score."),
  N("**Summary.** The five best postings are re-scored in detail; the path lists the requirements most often *matched* (common strengths), *partially* matched (related evidence) and *missing* (skills to consider developing). A gap is shown only if it is missing in at least two of the examples and is not a generic soft skill. Up to three historical examples are shown with their saved description and a notice that they may be closed."),
  IMG("demo_career.png", 6.2), CAP("Figure 4. Career-path view for the sample resume: path score, number of historical postings behind it, common strengths, related evidence, recurring skill gaps, and expandable past examples."));
children.push(H1("4. Results"),
  H2("4.1 Set-up and weak labels"),
  P(`There is no public ground truth of resume–posting fit, so we use **weak labels**: a posting is relevant to a resume if its LinkedIn function tags match the resume’s category (ACCOUNTANT → ACCT = 2, FIN = 1; FINANCE → FIN = 2, ACCT/ANLS = 1; BANKING → FIN = 2; INFORMATION-TECHNOLOGY → IT = 2; CONSULTANT → CNSL = 2, ANLS/IT = 1). For each of the ${rank.n_resumes} resumes every one of the ${rank.n_jobs.toLocaleString()} postings is scored, and we report nDCG@10 (graded), P@10 (any relevance), strict P@10 (grade 2) and MRR of the first grade-2 posting, with 95% confidence intervals over resumes. ${pct(rank.base_rate_relevant)} of resume–posting pairs are relevant (${pct(rank.base_rate_strict)} strictly).`),
  NOTE("**What the weak labels measure.** They reward *topical/category alignment*. They do not know whether a candidate meets a specific posting’s requirements, so a method that only measures topic similarity is not disadvantaged, and a method that measures coverage is not rewarded for being right about requirements. We therefore complement them with targeted tests of the matcher (§4.4–4.6)."),
  H2("4.2 Ranking quality"),
  TABLE(["Method", "nDCG@10", "P@10", "Strict P@10", "MRR"],
    methodsOrder.filter((n) => M[n]).map((n) => [n, `${f3(M[n]["nDCG@10"])} ± ${f3(M[n]["nDCG@10_ci"])}`, f3(M[n]["P@10"]), f3(M[n]["P@10_strict"]), f3(M[n].MRR)]),
    [3560, 1650, 1250, 1450, 1450], { numeric: true, highlight: (r) => r[0].startsWith("JobFit") }),
  CAP("Table 5. Ranking over all 8,000 postings for 586 resumes (weak labels)."),
  IMG("ranking_ndcg.png", 6.2), CAP("Figure 5. nDCG@10 with 95% confidence intervals."),
  P(`JobFit (${f3(M["JobFit (full)"]["nDCG@10"])}) improves clearly on its closest structured baseline, exact skill overlap (${f3(M["Skill Jaccard (exact)"]["nDCG@10"])}), and on the proposal’s coverage-only formula (${f3(M["Coverage only (required+preferred)"]["nDCG@10"])}); it is on par with TF-IDF (${f3(M["TF-IDF (keyword)"]["nDCG@10"])}, within the confidence interval). **It is below whole-document embedding similarity** (${f3(M["Embedding doc-cosine"]["nDCG@10"])}). We report this plainly: a dense document embedding is an excellent *topic* retriever and the weak labels are topic labels. Combining the two (average of per-resume z-scores) recovers ${f3(M["Hybrid: JobFit + doc-cosine (z-avg)"]["nDCG@10"])}, indistinguishable from doc-cosine, while keeping JobFit’s per-requirement evidence. The doc-cosine score, however, has no notion of requirements: it cannot say which qualifications are missing, does not change when a required skill is removed from a resume that stays on-topic, and its absolute value is not interpretable. In a deployed system we would use document similarity as a first-stage retrieval prior and JobFit’s coverage score for ordering and explanation (§6).`),
  H2("4.3 Ablations"),
  IMG("ablation.png", 6.2), CAP("Figure 6. Change in nDCG@10 when one component is removed (negative = the component helps)."),
  P(`**Role alignment** is by far the most important component on these labels (${f3(ab("  - role alignment"))} when removed), which is consistent with the labels being about job family. **Smoothing** (${f3(ab("  - smoothing"))}) and **soft-skill down-weighting** (${f3(ab("  - soft-skill down-weighting"))}) each help by about one point: without smoothing, postings with very few extracted requirements are over-ranked. **Semantic matching** adds a small amount (${f3(ab("  - semantic matching (exact only)"))}); its main value is in paraphrase recall (§4.4) rather than category ranking. **Experience and education** (${f3(ab("  - experience & education"))}) and **required/preferred weighting** (${ab("  - required/preferred weighting") >= 0 ? "+" : ""}${f3(ab("  - required/preferred weighting"))}) have no measurable effect here — expected, since these resumes are mostly experienced (experience is saturated) and weak labels say nothing about whether a specific requirement is mandatory. We kept them because they matter for the real use case (students with 0–2 years of experience) and for explanations, but we flag them as unvalidated by this evaluation.`),
  H2("4.4 Paraphrase benchmark for requirement matching"),
  P(`We wrote ${para.n_cases} test cases, each a requirement, a resume bullet that evidences it **without necessarily using the same words** (e.g. *Account reconciliation* ↔ “Matched bank statements to internal records every month and resolved discrepancies”), and a hard negative with similar wording (“Greeted visitors and managed the reception area”). A requirement counts as matched if its strength reaches the *partial* threshold.`),
  TABLE(["Matcher", "Recall (positives)", "False-positive rate (negatives)", "Pairwise accuracy"], [
    ["Keyword / taxonomy only", pct(para.keyword.recall), pct(para.keyword.false_positive_rate), "—"],
    ["MiniLM, bare skill name", pct(mini["bare skill name"].combined_recall), pct(mini["bare skill name"].combined_fpr), pct(mini["bare skill name"].pairwise_accuracy)],
    ["MiniLM + descriptor (JobFit)", pct(mini["with descriptor"].combined_recall), pct(mini["with descriptor"].combined_fpr), pct(mini["with descriptor"].pairwise_accuracy)],
    ["bge-small + descriptor", pct(bge["with descriptor"].combined_recall), pct(bge["with descriptor"].combined_fpr), pct(bge["with descriptor"].pairwise_accuracy)],
  ], [3360, 1900, 2400, 1700], { numeric: true, highlight: (r) => r[0].includes("JobFit") }),
  CAP("Table 6. Requirement matching on paraphrased evidence (keyword ∪ semantic). Pairwise accuracy: positive scores higher than its negative."),
  IMG("paraphrase.png", 6.0), CAP("Figure 7. Keyword matching vs semantic matching vs JobFit’s combination (MiniLM + descriptor)."),
  P(`Keywords find ${pct(para.keyword.recall)} of the evidence; JobFit finds ${pct(mini["with descriptor"].combined_recall)} with no false positives, and always ranks the true evidence above the hard negative. Descriptors are responsible for a large part of the gain. bge-small finds more paraphrases (${pct(bge["with descriptor"].combined_recall)}) on this small benchmark but separates the larger calibration set less well (AUC ${f3(calB.auc)} vs ${f3(cal.auc)}); with 42 cases the difference is suggestive, and switching models is a one-line configuration change (\`JOBFIT_EMBED_MODEL\` plus re-calibration).`),
  H2("4.5 Counterfactual behaviour tests"),
  P(`A transparent score should move in the right direction when the resume changes. For 150 random resumes we took each one’s top posting and (a) deleted every resume line that evidences one exactly-matched required skill, and (b) appended one line naming a required skill that was missing.`),
  TABLE(["Edit", "Cases", "Mean score change", "Score moved as expected"], [
    ["Remove evidence for a matched required skill", String(cf.remove_matched_skill.n), cf.remove_matched_skill.mean_delta.toFixed(1), pct(cf.remove_matched_skill.pct_decreased)],
    ["Add evidence for a missing required skill", String(cf.add_missing_skill.n), `+${cf.add_missing_skill.mean_delta.toFixed(1)}`, pct(cf.add_missing_skill.pct_increased)],
  ], [4360, 1000, 2000, 2000], { numeric: true }),
  CAP("Table 7. Counterfactual edits (fewer ‘add’ cases because top postings rarely had a missing required skill)."),
  H2("4.6 Repeatability and latency"),
  P(`Ranking the same resume three times produced **identical rankings and scores for ${pct(st.identical_rankings_pct)} of ${st.n_resumes} resumes** — by construction, since extraction is deterministic (rule-based, or LLM at temperature 0 with caching) and the formula has no randomness. A request that scores all ${st.postings_per_request.toLocaleString()} postings takes ${Math.round(st.latency_ms_mean)} ms on average (p50 ${Math.round(st.latency_ms_p50)} ms, p95 ${Math.round(st.latency_ms_p95)} ms) on a 4-core CPU, including parsing and embedding the resume.`),
  H2("4.7 Comparison with the plain-LLM approach"),
  P("`eval/llm_baseline.py` measures the “paste resume + JD into a chatbot” approach on the same pairs: for each of 30 resume–posting pairs (a mix of top, mid and random postings) it asks the LLM for a 0–100 fit score five times at default sampling temperature, and reports the run-to-run standard deviation and range, the share of pairs whose score changed, latency per pair, the extrapolated time to rank all 8,000 postings, and the Spearman correlation with JobFit’s score."),
  TABLE(["Measure (30 pairs × 5 runs)", "Plain LLM (" + lb.model + ", T = 1)", "JobFit"], [
    ["Pairs whose score changed between runs", pct(lb.pct_pairs_score_changed), "0%"],
    ["Mean run-to-run std. dev. / range (points)", `${lb.llm_score_std_mean.toFixed(1)} / ${lb.llm_score_range_mean.toFixed(1)}`, "0 / 0"],
    ["Time to score one resume against 8,000 postings", `~${lb.llm_hours_to_rank_8000.toFixed(0)} h (${lb.llm_latency_s_per_pair.toFixed(1)} s per call*)`, `${Math.round(lb.jobfit_ms_to_rank_8000)} ms`],
    ["Rank agreement with JobFit (Spearman)", lb.spearman_llm_vs_jobfit.toFixed(2), "—"],
  ], [3960, 2900, 2500]),
  CAP("Table 8. Plain-LLM baseline vs JobFit on the same pairs. *Measured under the Gemini free tier (15 requests/min), so per-call time includes rate-limit waiting; even at 1 s per call, 8,000 calls take over 2 hours."),
  P(`The plain LLM changed its score in ${pct(lb.pct_pairs_score_changed)} of pairs across five identical requests (mean range ${lb.llm_score_range_mean.toFixed(1)} points, e.g. 35 → 45 for one Financial Analyst posting), whereas JobFit is exactly repeatable. The two rankings agree strongly (Spearman ${lb.spearman_llm_vs_jobfit.toFixed(2)}), which suggests that JobFit captures much of what the LLM judges — at a tiny fraction of the cost and with evidence. The comparison also exposed a weakness: for clearly off-target postings (e.g. a service-technician or meeting-planner role for a finance resume) the LLM answers 0 while JobFit still gives 50–70, because role alignment and generic soft-skill matches keep a floor under the score. **JobFit’s scores are reliable for ordering but their absolute scale is compressed**; calibrating them (e.g. against LLM or human judgements) is future work, and the demo labels results by rank rather than promising an absolute meaning.`),
  H2("4.8 LLM extraction and explanations"),
  P(`We ran the Gemini extractor on a stratified sample of ${lx.n_sample} postings (40 per primary function; ${lx.n_llm_ok}/${lx.n_sample} succeeded) and compared it with the rule-based extractor.`),
  TABLE(["", "Rule-based", "LLM (" + lx.model + ")"], [
    ["Requirements per posting", lx.rule.reqs_per_jd.toFixed(1), lx.llm.reqs_per_jd.toFixed(1)],
    ["Share marked required", pct(lx.rule.required_share), pct(lx.llm.required_share)],
    ["Minimum years found", pct(lx.rule.years_found_pct), pct(lx.llm.years_found_pct)],
    ["Minimum degree found", pct(lx.rule.degree_found_pct), pct(lx.llm.degree_found_pct)],
    ["Requirements mapped to a taxonomy skill", pct(lx.rule.with_canonical_skill_share), pct(lx.llm.with_canonical_skill_share)],
    ["nDCG@10 within the sample (586 resumes)", `${f3(lx.ranking_rule["nDCG@10"])} ± ${f3(lx.ranking_rule["nDCG@10_ci"])}`, `${f3(lx.ranking_llm["nDCG@10"])} ± ${f3(lx.ranking_llm["nDCG@10_ci"])}`],
    ["MRR within the sample", f3(lx.ranking_rule.MRR), f3(lx.ranking_llm.MRR)],
  ], [4160, 2600, 2600], { numeric: true }),
  CAP("Table 9. Rule-based vs LLM extraction on 200 postings."),
  P(`The two extractors capture quite different things: only ${pct(lx.rule_reqs_covered_by_llm)} of rule-extracted requirements have a close counterpart in the LLM output and ${pct(lx.llm_reqs_covered_by_rule)} vice versa. The rule extractor flags every taxonomy skill mentioned anywhere (including duties such as “insurance” or “lending” in an accountant posting); the LLM lists the stated qualifications as short phrases (“Understanding of journal entries, debits, and credits”, “Proficiency in QuickBooks”) and finds years and degrees far more often (${pct(lx.llm.years_found_pct)} vs ${pct(lx.rule.years_found_pct)}, ${pct(lx.llm.degree_found_pct)} vs ${pct(lx.rule.degree_found_pct)}). On the weak labels the two give statistically indistinguishable ranking quality (nDCG@10 ${f3(lx.ranking_rule["nDCG@10"])} vs ${f3(lx.ranking_llm["nDCG@10"])}, overlapping intervals; the LLM has higher MRR). We read this as: LLM extraction produces requirements that are more faithful to the posting and more useful in explanations, but category-level labels cannot reward that. Extracting all 8,000 postings was not possible within the free-tier quota (~9 h at 15 requests/min), so the shipped index uses the rule-based extractor and \`scripts/build_index.py --extractor llm\` builds the LLM index when a paid key is available.`),
  P(`**Explanation faithfulness.** For ${lx.explanations.n} LLM explanations we checked automatically whether every taxonomy skill mentioned in the explanation appears in the structured input it was given. ${pct(lx.explanations.faithful_pct)} pass this strict lexical check. In the two flagged cases we inspected, the failure came from the check rather than from invention: one paraphrased evidence (calling Oracle Financials “accounting software”) and one repeated a requirement whose original wording was misspelled in the posting (“project managements”). The other three flagged cases were not saved, so we cannot rule out unsupported content there; a manual audit of a larger sample is needed before relying on LLM explanations, which is why the deterministic template remains the default.`),
);

// 5 Discussion
children.push(H2("4.9 Career-path recommendations"),
  P(`We label each career path with the majority LinkedIn function of its postings and call it relevant to a resume when that function matches the resume category (same graded map as §4.1). For each of the ${cpo.n} resumes we take the top three paths and compare with a non-personalised baseline that always recommends the three largest paths (${cp.popular_baseline_paths.join(", ")}).`),
  TABLE(["Resume category", "JobFit P@3", "JobFit strict P@3", "Top-1 relevant", "Popular-paths P@3"],
    [["All resumes", pct(cpo["P@3"]), pct(cpo["P@3_strict"]), pct(cpo.top1_relevant), pct(cpo["popular_baseline_P@3"])],
     ...Object.entries(cp.per_category).map(([c, v]) => [c.charAt(0) + c.slice(1).toLowerCase(), pct(v["P@3"]), pct(v["P@3_strict"]), pct(v.top1_relevant), pct(v["popular_baseline_P@3"])])],
    [2760, 1600, 1700, 1600, 1700], { numeric: true, highlight: (r) => r[0] === "All resumes" }),
  CAP("Table 10. Career-path recommendations (top 3) on weak labels. Strict = the path’s function is the resume’s primary function."),
  P(`Personalised paths are relevant ${pct(cpo["P@3"])} of the time against ${pct(cpo["popular_baseline_P@3"])} for the popular-paths baseline, and the first path is relevant for ${pct(cpo.top1_relevant)} of resumes. The baseline looks strong for accountant and finance resumes only because the three largest paths are accounting and finance roles; it scores 0% for IT and consulting resumes, where JobFit reaches ${pct(cp.per_category["INFORMATION-TECHNOLOGY"]["P@3"])} and ${pct(cp.per_category.CONSULTANT["P@3"])}. Across all resumes ${cp.distinct_paths_recommended} distinct paths were recommended, so the output is personalised rather than a fixed list, although common paths dominate (Accountant, Staff Accountant and Financial Analyst account for ${Math.round(100 * (cp.most_recommended[0][1] + cp.most_recommended[1][1] + cp.most_recommended[2][1]) / (cpo.n * cp.k))}% of recommendations). After filtering, a path shows ${cp.mean_gaps_per_path.toFixed(1)} recurring skill gaps on average. A request takes ${Math.round(cp.latency_ms_p50)} ms (median), dominated by re-scoring the examples in detail.`));
children.push(H1("5. Value added over off-the-shelf LLMs"),
  TABLE(["", "Plain LLM chat", "JobFit"], [
    ["Scale", `One posting per call (~${lb.llm_hours_to_rank_8000.toFixed(0)} h for 8,000 on the free tier)`, `All ${rank.n_jobs.toLocaleString()} postings per request (~0.15 s), with filters`],
    ["Repeatability", `Score changed in ${pct(lb.pct_pairs_score_changed)} of pairs across 5 runs`, "Identical output for identical input (tested)"],
    ["Transparency", "Opaque number + prose", "Per-requirement status, method and quoted resume evidence; explicit formula"],
    ["Faithfulness of explanation", "Can mention anything", "Generated only from the structured match output"],
    ["Cost / availability", "One LLM call per pair", "JD extraction cached once; ranking needs no LLM; fully offline mode"],
    ["Evaluation", "None", "Baselines, ablations, paraphrase, counterfactual and stability tests"],
  ], [1800, 3200, 4360]),
  CAP("Table 11. What JobFit adds."),
);
children.push(H1("6. Limitations and ethical considerations"),
  B(`**Career-path coverage.** Only titles that occur at least three times form a path, so ${pct(1 - cpc.postings_in_eligible_paths / cpc.postings)} of postings (rare or idiosyncratic titles) never appear in career recommendations, and title normalisation is lexical: “Analyst, Investment Banking” and “Investment Banking Analyst” are separate paths. Clustering titles by embedding would merge such variants.`),
  B("**Historical data.** The postings are a 2023–2024 snapshot; examples may be closed, which the interface states explicitly. A production version would connect the same pipeline to a licensed feed of current postings."),
  B("**Weak labels.** Category labels measure topic, not fit; resumes in the Kaggle dataset are mostly experienced, not students. A small human-annotated set of resume–posting pairs (e.g. 3 annotators × 200 pairs, graded 0–3) would be the most valuable next evaluation and would let us fit the weights instead of setting them by hand."),
  B("**Extraction coverage.** The rule-based extractor only knows its 115-skill taxonomy and section heuristics; requirements outside it (e.g. “experience with German credit regulations”) are invisible. The LLM extractor addresses this, at the cost of an API key, and its quality should be audited on a labelled sample of JDs."),
  B("**Ranking vs document similarity.** On topic labels, document embeddings rank slightly better. A two-stage design — document-similarity retrieval of a few hundred candidates, then JobFit scoring — is a straightforward improvement."),
  B("**Compressed score scale.** Off-target postings still score 50–70 (role alignment and generic soft skills set a floor), while an LLM scores them near 0; scores should be read as a ranking, and calibrating the absolute scale is future work."),
  B("**Experience parsing** relies on date ranges and may miscount gaps, part-time roles or non-standard formats; over-qualification is not penalised."),
  B("**Fairness.** The score uses only skills, experience and education; names, addresses and demographic proxies are ignored by the formula, but evidence text and embeddings can still carry bias (e.g. wording style). The score should help candidates prioritise, not be used by employers to screen people."),
  B("**Privacy.** Uploaded resumes are processed in memory and not stored; with the LLM enabled, resume text is sent to the LLM provider, which users should be told about."),
);
children.push(H1("7. Lessons learned"),
  B(`**Measure what you claim.** Our first evaluation used weak category labels, and whole-document embedding similarity (${f3(M["Embedding doc-cosine"]["nDCG@10"])}) beat our structured score (${f3(M["JobFit (full)"]["nDCG@10"])}). The labels reward topic, not requirement coverage, so we added targeted tests — paraphrased evidence, counterfactual edits, repeatability — that actually probe what JobFit is designed to do. A small human-labelled set would have been worth building earlier.`),
  B("**Small representation choices matter more than model size.** Embedding a bare skill name (“Power BI”) gave almost no signal; adding a short descriptor raised the similarity to related evidence from 0.15 to 0.55 and the positive/negative AUC from 0.920 to 0.947. Calibrating thresholds from data was more reliable than picking them by hand."),
  B(`**Use the LLM where it adds value, not everywhere.** Asked the same question five times, the plain LLM changed its score in ${pct(lb.pct_pairs_score_changed)} of pairs. Using the LLM once per posting for extraction (cached, temperature 0) and keeping scoring deterministic gave repeatability and scale; we also learned that the LLM output still needs validation (e.g. mapping long phrases onto broad skills over-credited candidates).`),
  B("**A ranking score is not a calibrated probability.** Off-target postings still scored 50–70 while the LLM gave them 0. We now present results as an ordering with evidence rather than as an absolute verdict."),
  B("**Data freshness shapes the product.** Because the postings are a 2023–2024 snapshot and most are closed, recommending individual openings was misleading; grouping postings into career paths turned the same data into advice that stays useful."),
  B("**Practical constraints are design constraints.** The Gemini free tier (15 requests/minute) made LLM extraction of all 8,000 postings infeasible, which is why the system has an offline rule-based extractor, a cache, a rate limiter, and a Docker image that runs without any API key."),
  B("**Test the evaluation code too.** One ablation initially produced numbers identical to the full model because weights were fixed when the scorer was built; a certification (CPA) was getting semantic credit from an unrelated line. Both were caught only by sanity-checking outputs and looking at the demo, not by the headline metrics."),
);
children.push(H1("8. Team member contributions"),
  P("Both members worked on modelling, engineering, evaluation and writing; the table lists each member’s primary responsibilities."),
  TABLE(["Member", "Modelling", "Engineering & evaluation", "Writing & presentation"], [
    ["Mengjie Liu", "Requirement extraction (rule-based skill taxonomy and Gemini JSON-schema extractor); semantic matching with sentence embeddings, descriptor augmentation and threshold calibration; requirement-coverage scoring formula and vectorised ranking",
     "Data pipeline (filtering and sampling the LinkedIn and resume datasets); FastAPI service (/rank, /match, /extract, uploads) and Docker deployment; ranking baselines and ablations, paraphrase benchmark, counterfactual tests, plain-LLM baseline and LLM-extraction study",
     "Report sections on data, system design and evaluation (§2–§4.8); project proposal"],
    ["Zhixin Zhang", "Career-path recommendation model: job-title normalisation and grouping, path-level scoring from the best-fitting historical examples, aggregation of common strengths and recurring skill gaps",
     "/career-paths endpoints; web-demo redesign (career paths, past examples, single-job scoring, saved descriptions, responsive layout); career-path tests and evaluation against the popular-paths baseline",
     "Report sections on career paths, limitations and lessons learned (§3.7, §4.9, §6–§7); presentation slides and video"],
  ], [1500, 2900, 3060, 1900]),
  CAP("Table 13. Division of work."),
);
children.push(H1("9. Conclusion and future work"),
  P("JobFit turns a one-off chatbot interaction into a repeatable, explainable ranking service: structured extraction once per posting, calibrated semantic evidence matching, and an explicit scoring formula that ranks thousands of postings in a fraction of a second and shows exactly why each posting scored as it did. On top of it, career-path recommendations turn a historical snapshot into durable advice: which kinds of roles fit and which skills those roles keep asking for. Our evaluation shows it clearly beats exact keyword-overlap scoring and recovers most paraphrased evidence without false positives, while being honest that topic-level document similarity remains a strong ranking signal on weak labels."),
  P("Next steps: (1) a human-labelled fit set to validate and fit the weights; (2) two-stage retrieval with document similarity; (3) LLM-extracted index and the measured plain-LLM comparison; (4) embedding-based clustering of job titles so that variants of the same role form one career path; (5) refreshing the job database from live postings."),
);
children.push(H1("Appendix A. Reproducing the results"),
  TABLE(["Step", "Command"], [
    ["Run the API", "docker compose up --build   (then open http://localhost:8000)"],
    ["Download data", "bash scripts/download_data.sh"],
    ["Prepare data", "python scripts/prepare_data.py"],
    ["Build index", "python scripts/build_index.py [--extractor llm]"],
    ["Calibrate", "python scripts/calibrate.py"],
    ["Evaluate", "python eval/evaluate.py && python eval/make_figures.py"],
    ["Career-path evaluation", "python eval/career_paths.py"],
    ["Plain-LLM baseline", "GEMINI_API_KEY=… LLM_RPM=14 python eval/llm_baseline.py"],
    ["LLM extraction study", "GEMINI_API_KEY=… LLM_RPM=14 python eval/llm_extraction.py"],
    ["Tests", "pytest -q"],
  ], [2200, 7160]),
  CAP("Table 12. Commands (see README.md)."),
  P("**Data sources.** Kaggle Resume Dataset (snehaanbhawal/resume-dataset); Kaggle LinkedIn Job Postings 2023–2024 (arshkon/linkedin-job-postings). **Models.** sentence-transformers/all-MiniLM-L6-v2 (ONNX, via fastembed); optional Gemini 3.5 Flash-Lite through the OpenAI-compatible endpoint."),
);

// ------------------------------------------------------------------ document
const doc = new Document({
  creator: "JobFit team", title: "JobFit — Final Report",
  styles: {
    default: { document: { run: { font: FONT, size: 21, color: INK } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 30, bold: true, color: ACC }, paragraph: { spacing: { before: 360, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, color: INK }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
      children: [new TextRun({ text: "JobFit — Final Report   ", size: 16, color: MUTED }), new TextRun({ children: [PageNumber.CURRENT], size: 16, color: MUTED })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then((buf) => {
  const out = path.join(ROOT, "docs/JobFit_Final_Report.docx");
  fs.writeFileSync(out, buf);
  console.log("wrote", out);
});
