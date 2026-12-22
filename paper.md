# C-BARR Paper Hub & Review Comments

- **Paper Review Comments & Audit Log (Google Doc — send to external reviewing agent):** [C-BARR Paper Review Comments & Audit Log (v0.9.20)](https://docs.google.com/document/d/1Mb3zMS5CKy3MZQKy5bOX3euoa0o4-22REcuww-ULgQE/edit)
- **Working Research Doc (Google Doc):** [C-BARR](https://docs.google.com/document/d/1AGvSbhy1wJ5dkb957VBXWJH0DKigL5tvZquLPeps7KI)
- **Follow-Up Paper Directions (Paper #2+):** [docs/FOLLOWUP_PAPERS.md](docs/FOLLOWUP_PAPERS.md)

---

## Current Manuscript Deliverables (`v0.9.22`)

| Deliverable | Path | Notes |
| :--- | :--- | :--- |
| **Double-Blind Submission PDF** | [`paper/main.pdf`](paper/main.pdf) | 31 pp., exact 9-page main body (`References` p. 10), `Anonymous Authors`, 16-item checklist, 0 Overfull `\hbox`, 0 leaks |
| **arXiv Preprint PDF** | [`paper/main_preprint.pdf`](paper/main_preprint.pdf) | 23 pp., sole author **Long Chau Do** (Google, `longchaudo@google.com`), exact 9-page main body, no line numbers |
| **Canonical LaTeX Source** | [`paper/main.tex`](paper/main.tex) / [`paper/main_preprint.tex`](paper/main_preprint.tex) | 57/57 BibTeX parity ([`paper/references.bib`](paper/references.bib)), 0 prose/acronym lint warnings, zero `.sty` overrides |
| **Submission Checklist** | [`paper/checklist.tex`](paper/checklist.tex) | Completed and synced to `v0.9.22` |
| **Tables & Vector Figures** | [`paper/tables/`](paper/tables/) & [`paper/figures/`](paper/figures/) | Auto-generated from [`outputs/stats_summary.json`](outputs/stats_summary.json) + [`outputs/cpu_review_audit.json`](outputs/cpu_review_audit.json), visually verified via PNG QA |
| **CPU Forensic Audit Ledger** | [`outputs/cpu_review_audit.json`](outputs/cpu_review_audit.json) | Reproducible via `python3 scripts/cpu_review_audit.py` (Gate-1+M2 isolation, pooled McNemar tests, stratified `E_hurt`, Part (i) Split CRC `24/24`, normalized `MATH-500`, 3-seed SDs) |
| **Anonymous Supplementary Archive** | [`dist/cbarr_supp_anonymous.zip`](dist/cbarr_supp_anonymous.zip) | Verified 0 identity leaks (`scripts/check_anonymity.sh` & `scripts/package_anonymous_supp.sh`) |
| **arXiv Source Tarball** | [`dist/cbarr_arxiv_preprint.tar.gz`](dist/cbarr_arxiv_preprint.tar.gz) | Includes standalone-compiled `main.bbl` and comment-stripped `.tex` |

---

## `v0.9.22` External-Review Upgrades (All CPU-Only Fixes Completed)

Addressing **Review 1** (`A1–F1`, `V1–V8`), **Data Cross-Check (`stats_summary.json`)**, and **Review 2** (`N1–N13`) from the linked Google Doc:

1. **Thesis & Baseline Parity Reframing (Abstract, Intro, Sections 5–8):**
   - Reframed the paper around its strongest falsifiable contribution: a **causal diagnosis of thinking-induced constraint drift** across hybrid linear-attention/SSM and dense backbones plus **training-free budgeted routing & state/turn-bridged recovery**.
   - Elevated upfront parity with **B0** and **PromptRep\_B0** on single-pass `eval_450` (pooled core **M2** vs. **B0** across 8 models / 3,600 items: `121:107`, `p = 0.39`), exact variant attribution (**M2-Adapt** vs. **B0**: `269:147`, `p = 2.3e-9`, `2/8` Holm-8; **M2-Adapt** vs. **s1(250)**: `129:93`, `p = 0.019`; **IFBench** core **M2** vs. **B0**: `84:45`, `p = 7.6e-4`, vs. **B1b**: `215:89`, `p = 3.5e-13`).
2. **Gate-1-Only + M2 Isolation (New Table 6):**
   - Recombined cached outcomes with Gate 2 switched off (`tau = inf`): pooled **Gate-1+M2** vs. **B0** is `68:62` (`p = 0.66`), incremental Gate 2 (**M2** vs. **Gate-1+M2**) is `53:45` (`p = 0.48`; positive on `SmolLM3-3B` `19:8 p = 0.052` and `Qwen4` `13:7 p = 0.26`, off on `Q3.5-2B`/`Nemotron`, neutral elsewhere).
3. **Normalized `MATH-500` Grader & `s1(1024)` Attribution (`scripts/ext_math500_eval.py` + Table 4):**
   - Fixed regex `\b` bugs on LaTeX spacing (`\,`, `\!`, `\;`, `\ `), `\$`, `{,}`, and `\boxed{x = 4}` assignments; removed unreachable dead branches in `M2_Adapt-Math`.
   - Re-graded all 6 frozen caches deterministically (`--resummarize-only`): `Qwen4` `s1(1024)` / `M2-Adapt-Math` rises `86.0% -> 94.0%` (`33:6` vs. `B0`, `p_Holm,6 = 8.6e-5`); pooled 6-model `s1(1024)` vs. `B0` is `96:39` (`p = 1.0e-6`); `M2-Adapt-Math` routes `98%–100%` (`0/1,200` fast-exits) to `B = 1024` and ties unconditional `s1(1024)` `1:1` (`p = 1.0`).
4. **Mechanistic Stratification & Table 3 / Figure 2 Fixes:**
   - Stratified `Qwen4` naturally-closed `E_hurt` (`n = 35`): `C-Close 31.4%` vs. `C-Post 51.4%` (`16:6`, `p = 0.052` all / `Q3.5-4B 14:4 p = 0.031`) vs. `Conv+KV alpha=0.75 82.9%` (`18:0`, `p = 7.6e-6` vs. `C-Close`; `13:2`, `p = 0.0074` vs. `C-Post`).
   - Replaced `"cache-space C-Strip"` with `"cache-space analogue"`, fixed Table 2 bolding (true row max across `B0/B1b/M2`), fixed Table 3 caption `+3.0 pp` & paired `C-Post vs C-Close` p-values, added symmetric `B0` & `B1b` exact p-values across all 5 `IFBench` anchors in Table 10, added `B0–B1b` mix line & `U_0.05 = B0` iso-utility contour to Figure 2(a), and unified Table 4 top columns (`B0 / ZT-Strict / M2-Adapt`).
5. **Proposition 1 Proof Repair & Empirical Part (i) Split CRC (`24/24` Pass in Table 5):**
   - Repaired `tilde_U_CP(n-1) = 1`, explicit worst-case `k_0(p_bar)` bound, and `15/14` + `1/15` MacroAcc reweighting; verified Part (i) Split CRC (`dev_60 -> eval_420`) passes `24/24` across all 8 models × `alpha_risk in {0.02, 0.05, 0.10}`.
6. **Complete 3-Seed `T = 0.6` Table 12, Hygiene, and Citations:**
   - Filled exact `OAA_250`, `U_0.05` (highlighting `SmolLM3 Adapt 65.2 ± 1.6%`), and full SDs for every `SmolLM3` row; fixed `hyperref` load order, Case B verbatim URL comma leak in Table 14, `IFBench` license (`Apache-2.0` code / `ODC-BY-1.0` data), dead `conf_dev` code in `scripts/ext_m2_state_and_adaptive.py`, and 8 citation placements (57/57 BibTeX parity).

---

## Turnkey GPU Review Controls Runbook (`scripts/run_gpu_review_controls.sh`)

To resolve the remaining GPU-only review controls on an 8× NVIDIA L40 cluster with automatic incremental JSONL caching, `EXPERIMENT_LOG.md` + `outputs/experiment_history.jsonl` recording, and automatic GitHub sync/push:

```bash
cd ~/C-BARR && git pull --rebase origin master
CBARR_COLOR=1 bash scripts/run_gpu_review_controls.sh --push
```

### Included GPU Control Stages (run individually with `--stage <k>` or all at once)

| Stage | Control Flag | What It Runs & Which Review Item It Closes |
| :--- | :--- | :--- |
| **Stage 1** | `forced_close_b1b` | Forced-close `B1b` (`B=2048 + P_TERM + </think>`, no constraint anchor) on `eval_450` (5 anchors) and `MATH-500` (6 models), reusing cached `t_think` on exhausted items (`Review 1 A1`, `Review 2 N3`) |
| **Stage 2** | `counterfactual_controls` | (a) Dense `C-Close` on `Qwen3-4B`/`SmolLM3-3B`; (b) Placebo Turn-2 bridge (no `c_anc`) on `E_hurt` (5 anchors); (c) Collateral-harm audit on `n = 100` `B1b`-passing items; (d) Unconfounded `Qwen4` 30L-DeltaNet + 10L-QSA KV eviction without short-conv blending (`Review 1 B1/B2/Q3`, `Review 2 N4/N6`) |
| **Stage 3** | `surgery_retention` | Hybrid state surgery (`Blend` & `Conv+KV` across `alpha in {0, 0.25, 0.5, 0.75, 1.0}`) on `n = 100` hard math problems (`GSM8K-Hard` + `MATH-500 L4–L5`, reporting all & thinking-helped subsets) (`Review 1 B3`) |
| **Stage 4** | `strict341_alpha` | Zero-leakage `alpha` selection strictly on disjoint `diag_341_strict` and `dev_60` evaluated out-of-sample on `eval_450` (`Review 1 B3`, `Review 2 N11`) |
| **Stage 5** | `official_sampling` | 3-seed (`42, 43, 44`) official model-card sampling (`T=1.0, top_p=0.95, top_k=20, pp=1.5` on `Q3.5-4B`/`Qwen4`; `T=0.6, top_p=0.95, top_k=20` on `Qwen3-4B`/`Nemotron`; `T=0.6, top_p=0.95` on `SmolLM3`) across `B0`, `B1b`, `B1b_ForcedClose`, `s1(250)`, `M2`, `M2-Adapt` (`Review 1 A1`, `Review 2 N7`) |

---

## Venue & Preprint Submission Notes

- **Target Venue:** NeurIPS 2026 submissions closed in May 2026. Once Stage 1–5 GPU controls complete, this diagnostic + empirical study is strongly positioned for **COLM 2027**, **NeurIPS 2027**, or **TMLR** (retargeting the `.sty` file takes `< 5` minutes).
- **Preprint Release Note:** Before posting `paper/main_preprint.pdf` / `dist/cbarr_arxiv_preprint.tar.gz` publicly with the **Google** affiliation and `longchaudo@google.com`, ensure standard internal publication/open-source clearance is complete.
