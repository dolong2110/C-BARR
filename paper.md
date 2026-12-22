# C-BARR Paper Hub & Review Comments

- **Paper Review Comments & Audit Log (Google Doc — send to external reviewing agent):** [C-BARR Paper Review Comments & Audit Log (v0.9.20)](https://docs.google.com/document/d/1Mb3zMS5CKy3MZQKy5bOX3euoa0o4-22REcuww-ULgQE/edit)
- **Working Research Doc (Google Doc):** [C-BARR](https://docs.google.com/document/d/1AGvSbhy1wJ5dkb957VBXWJH0DKigL5tvZquLPeps7KI)
- **Follow-Up Paper Directions (Paper #2+):** [docs/FOLLOWUP_PAPERS.md](docs/FOLLOWUP_PAPERS.md)

---

## Current Manuscript Deliverables (`v0.9.20`, commit `7662b2b`)

| Deliverable | Path | Notes |
| :--- | :--- | :--- |
| **NeurIPS 2026 Double-Blind Submission PDF** | [`paper/main.pdf`](paper/main.pdf) | 29 pp., exact 9-page main body, `Anonymous Authors`, 16-item checklist, 0 Overfull `\hbox`, 0 leaks |
| **arXiv Preprint PDF** | [`paper/main_preprint.pdf`](paper/main_preprint.pdf) | 21 pp., sole author **Long Chau Do** (Google, `longchaudo@google.com`), exact 9-page main body, no line numbers |
| **Canonical LaTeX Source** | [`paper/main.tex`](paper/main.tex) / [`paper/main_preprint.tex`](paper/main_preprint.tex) | 57/57 BibTeX parity ([`paper/references.bib`](paper/references.bib)), zero `.sty` overrides |
| **NeurIPS Checklist** | [`paper/checklist.tex`](paper/checklist.tex) | Completed and synced to `v0.9.20` |
| **Tables & Vector Figures** | [`paper/tables/`](paper/tables/) & [`paper/figures/`](paper/figures/) | Auto-generated from [`outputs/stats_summary.json`](outputs/stats_summary.json), visually inspected via PNG QA |
| **Anonymous Supplementary Archive** | [`dist/cbarr_supp_anonymous.zip`](dist/cbarr_supp_anonymous.zip) | 71 MB, verified 0 identity leaks (`scripts/check_anonymity.sh`) |
| **arXiv Source Tarball** | [`dist/cbarr_arxiv_preprint.tar.gz`](dist/cbarr_arxiv_preprint.tar.gz) | 176 KB, includes standalone-compiled `main.bbl` |

---

## Summary of Review Comments Tracked in the Google Doc

The linked [Review Comments Google Doc](https://docs.google.com/document/d/1Mb3zMS5CKy3MZQKy5bOX3euoa0o4-22REcuww-ULgQE/edit) contains the full audit trail across all review rounds so an external reviewing agent can audit `v0.9.20` immediately without re-flagging resolved issues:

1. **Section 1 — Priority Open Review Risks (6 Unresolved Vulnerabilities):**
   - **Open Risk 1 (High):** `B0` / 1-line `PromptRep_B0` dominance on `eval_450` (0/8 significant core `M2` wins over `B0`, `PromptRep_B0` beats/ties core `M2` on 5/5 anchors) & `Qwen4` `B2a` (`85.6%`) competitiveness.
   - **Open Risk 2 (High):** Three missing GPU controls — standalone `Gate-1-only + M2`, fixed-cap `s1 (B=1024)` on `MATH-500`, and dense `C-Close` on `Qwen3-4B` / `SmolLM3-3B`.
   - **Open Risk 3 (Medium-High):** Proposition 1 practical tightness at `n = 60` (`10.06%–28.37%` CP UCBs) & unevaluated optional Part (i) Split CRC curve.
   - **Open Risk 4 (Medium):** Complexity jump from core `M2` (8 calibrated scalars) to `M2-Adapt` / `Ad+St` / `M2-Adapt-Math`.
   - **Open Risk 5 (Medium):** 36L dense KV eviction erases 100% of `<think>` (reframed as cache-space analogue of `C-Strip`), residual `4.2%–13.8%` hybrid interference, and `5%–10%` Python-loop decode overhead on `Qwen4`/`Nemotron`.
   - **Open Risk 6 (Medium-Low):** Interactive cap scope (`B ≤ 250–1024`), Gate-1 regex paraphrase fragility, cross-generation recipe confound (`Qwen3-4B` vs. `Qwen3.5-4B`), and deliberative-alignment safety caveat.
2. **Section 2 — Human Midterm Feedback:** Verbatim midterm feedback on separating main matched-budget comparisons (Sections 5–6) from follow-up variants (Section 7 / Table 4), resolved in `v0.9.14–v0.9.20`.
3. **Section 3 — Latest Dual Independent Audit (`v0.9.19 → v0.9.20`):** Complete table of all 12 Senior Area Chair P0–P2 fixes + Q1–Q4 rebuttal items, and all 5 First-Time-Reader Clarity Blocker/Major fixes (all P0–P2 & clarity items resolved in `v0.9.20`).
4. **Section 4 — Earlier Pre-Submission Audit History (Rounds 1 & 2):** Traceability ledger covering `Nemotron` double-BOS repair, sampled `R6` `NaN → 0.0` entropy fix, Proposition 1 boundary/stratification repairs, removal of `neurips_2026.sty` spacing overrides, and 57/57 BibTeX parity.
5. **Section 5 — External Reviewing Agent Checklist:** 4 concrete review tasks and NeurIPS 2026 rebuttal drafting prompts.
