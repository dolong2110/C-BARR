# C-BARR Paper Hub & Review Comments

- **Paper Review Comments & Audit Log (Google Doc — send to external reviewing agent):** [C-BARR Paper Review Comments & Audit Log (v0.9.20)](https://docs.google.com/document/d/1Mb3zMS5CKy3MZQKy5bOX3euoa0o4-22REcuww-ULgQE/edit)
- **Working Research Doc (Google Doc):** [C-BARR](https://docs.google.com/document/d/1AGvSbhy1wJ5dkb957VBXWJH0DKigL5tvZquLPeps7KI)
- **Follow-Up Paper Directions (Paper #2+):** [docs/FOLLOWUP_PAPERS.md](docs/FOLLOWUP_PAPERS.md)

---

## Current Manuscript Deliverables (`v0.9.30`)

| Deliverable | Path | Notes |
| :--- | :--- | :--- |
| **Double-Blind Submission PDF** | [`paper/main.pdf`](paper/main.pdf) | 33 pp., exact 9-page main body (`References` p. 10), `Anonymous Authors`, 16-item checklist, 0 Overfull `\hbox`, 0 leaks |
| **arXiv Preprint PDF** | [`paper/main_preprint.pdf`](paper/main_preprint.pdf) | 25 pp., sole author **Long Chau Do** (Google, `longchaudo@google.com`), exact 9-page main body, no line numbers |
| **Canonical LaTeX Source** | [`paper/main.tex`](paper/main.tex) / [`paper/main_preprint.tex`](paper/main_preprint.tex) | 57/57 BibTeX parity ([`paper/references.bib`](paper/references.bib)), 0 Overfull `\hbox`, zero `.sty` overrides, dual-audited |
| **Submission Checklist** | [`paper/checklist.tex`](paper/checklist.tex) | Completed and synced to `v0.9.30` |
| **Tables & Vector Figures** | [`paper/tables/`](paper/tables/) & [`paper/figures/`](paper/figures/) | Includes `tab1`–`tab5` + [`tab6_gpu_review_controls.tex`](paper/tables/tab6_gpu_review_controls.tex) (Tables 13–15), visually verified via PDF page QA |
| **CPU Forensic Audit Ledger** | [`outputs/cpu_review_audit.json`](outputs/cpu_review_audit.json) | Reproducible via `python3 scripts/cpu_review_audit.py` (Gate-1+M2 isolation, pooled McNemar tests, stratified `E_hurt`, Part (i) Split CRC `24/24`, normalized `MATH-500`, 3-seed SDs) |
| **GPU Review-Control JSONs (17 Completed)** | [`outputs/`](outputs/) (`ext_review_*.json`) | All 5 control families across 5 backbones (`Qwen3.5-4B/9B`, `Nemotron-Nano-9B-v2`, `Qwen3-4B`, `SmolLM3-3B`), incl. 4,500 official-sampling evals |
| **Anonymous Supplementary Archive** | [`dist/cbarr_supp_anonymous.zip`](dist/cbarr_supp_anonymous.zip) | Verified 0 identity leaks (`scripts/check_anonymity.sh` & `scripts/package_anonymous_supp.sh`), bundles all 17 GPU controls |
| **arXiv Source Tarball** | [`dist/cbarr_arxiv_preprint.tar.gz`](dist/cbarr_arxiv_preprint.tar.gz) | Includes standalone-compiled `main_preprint.bbl`, `tab6_gpu_review_controls.tex`, and comment-stripped `.tex` |

---

## `v0.9.30` Integrated GPU Review Controls (17 Completed Controls Across All 5 Families)

All 5 external-review control families from **Review 1** (`A1–F1`, `V1–V8`) and **Review 2** (`N1–N13`) have been executed on GPU (`scripts/ext_review_controls.py`), verified against frozen JSONs, integrated into **Abstract, Intro, Secs. 4–8, Table 3, and Appendix C (Tables 13–15)**, and passed dual independent clarity + forensic audits:

1. **Forced-Close Always-Thinking Control (`B1b+FC`, $B=2048$ — 5 Models, Table 13):**
   - `eval_450` pooled ($n = 2{,}250$): `B1b+FC` rescues unclosed truncation (`593:0`, $p = 6.2 \times 10^{-179}$, `+6.8` to `+58.3 pp`) and edges `B0` pooled (`180:109`, $p = 3.5 \times 10^{-5}$; tying `B0` on `3/5`), **yet burns `2.74×–5.30×` more tokens (`876–1,908` tok), keeps `OAA_250 <= 11.3%`, and loses to core `M2` on joint utility `U_0.05` by `8.6–28.0 pp` on all `5/5` models**.
   - Normalized `MATH-500` pooled ($n = 1{,}000$): `B1b+FC` (`+17.0` to `+53.5 pp` vs. `B1b`) beats `B0` (`88:24`, $p = 9.0 \times 10^{-10}$) and adds `+1.5` to `+5.0 pp` over `s1(1024)` (`47:13`, $p = 1.2 \times 10^{-5}$, at `1,723–2,457` tok).
2. **Counterfactual Placebo Bridge, Dense `C-Close`, & Collateral-Harm Audit (4 Models, Table 3 & Table 14 Panel A):**
   - Dense `C-Close` recovers `70.2%` (`40/57`; `25.0%` naturally closed, $n=20$) on `Qwen3-4B` and `56.2%` (`45/80`; `37.1%` naturally closed, $n=35$) on `SmolLM3-3B` (dense pooled `C-Post vs. C-Close`: `23:12`, $p = 0.090$).
   - Anchor-free `Placebo` Turn-2 bridging recovers `84.6%` (`516/610`), while explicit $c_{\text{anc}}$ in `C-Post` adds a statistically significant pooled lift (`37:17`, $p_{\text{exact}} = 0.0091$).
   - Collateral harm on `B1b`-passing items ($n=69$ all passing on `Q3.5-4B`; $n=100$ others) remains low: `0.0%–8.0%` (`C-Close`), `1.4%–11.0%` (`C-Post`), `1.4%–15.0%` (`Placebo`), and `1.0%` / `7.2%` (`Conv+KV` $\alpha=0.75$ on `Nemotron` / `Q3.5-4B`).
3. **Hard-Math Reasoning-Retention Audit (Both Non-`Qwen4` Hybrids, Table 14 Panel B):**
   - On $n = 100$ *thinking-solved* hard math problems (`50 GSM8K-Hard + 50 MATH-500 L4–L5`), keeping GQA `<think>` KV intact (`Blend`) preserves **`93.0%`** (`Q3.5-4B`, $p = 0.125$; thinking-helped `91.7% -> 83.3%`) and **`94.0%`** (`Nemotron-9B`, $p = 0.0625$; helped `88.9% -> 77.8%`) even at full recurrent reset ($\alpha = 1.0$).
   - By contrast, full KV eviction (`Conv+KV`) cuts thinking-helped retention to `25.0%` / `11.1%` at $\alpha = 1.0$; `Nemotron-9B` exhibits an interior optimum at $\alpha = 0.75$ (`95.0%`, beating both $\alpha = 0$ [`8:0`, $p = 0.0078$] and $\alpha = 1$ [`8:1`, $p = 0.039$]).
4. **Zero-Leakage Eval-Disjoint `diag_341_strict` `Conv+KV` $\alpha^*$ Selection (Both Non-`Qwen4` Hybrids, Table 14 Panel C):**
   - Strictly disjoint `diag_341_strict` confirms the exact same `Conv+KV` $\alpha^* = 1.00$ diagnostic peak as `diag_491` on `Q3.5-4B` ($n=237$: `85.7% -> 95.4%`) and `Nemotron-9B` ($n=98$: `89.8% -> 93.9%`), ruling out `eval_450` leakage (`dev_60`-gated `Ad+St` keeps surgery off on both models on `eval_450`).
5. **Official Model-Card Sampling Control (4 Backbones, 4,500 Prompt-Seed Evals, Table 15):**
   - `Qwen3-4B` ($T=0.6, \text{top-}p=0.95, \text{top-}k=20$, 3 seeds `[42, 43, 44]`): `M2` achieves top joint utility **`U_0.05 = 77.0 ± 0.4%`** (`84.1%`, `356` tok vs. `B1b+FC` `82.5%`, `1,317` tok, `U_0.05 = 56.1%`, `51.3%` loops).
   - `Qwen3.5-4B` ($T=1.0, \text{top-}p=0.95, \text{top-}k=20$, presence penalty `1.5`, 3 seeds `[42, 43, 44]`): unclosed `B1b` collapses (`35.1 ± 2.5%`, `58.0%` exh., `30.1%` loops, `U_0.05 = 0.3%`) vs. `B1b+FC` (`87.9 ± 1.3%`, `1,912` tok, `U_0.05 = 49.7%`) and `M2` (`82.8 ± 1.3%`, `395` tok, **`U_0.05 = 74.9 ± 1.4%`** tying `B0` at half the SD while edging `B0` on MacroAcc `82.8%` vs. `81.6%`, `1.6%` loops).
   - `Nemotron-Nano-9B-v2` ($T=0.6, \text{top-}p=0.95, \text{top-}k=20$, seed `42`; seeds `43–44` queued on Kaggle with `288/450` of seed `43` cached): unclosed `B1b` drops to `64.2%` (`16.2%` exh., `20.9%` loops), while `M2` (`83.1%`, `238` tok, `U_0.05 = 78.3%`) beats `B1b+FC` (`67.1%`, `+11.2 pp`) and `s1(250)` (`75.2%`, `+3.1 pp`) on utility.
   - `SmolLM3-3B` ($T=0.6, \text{top-}p=0.95$, 3 seeds `[42, 43, 44]`): `B1b+FC` (`75.7 ± 1.1%`, `U_0.05 = 55.6%`) and `s1(250)` (`73.0 ± 0.8%`, **`U_0.05 = 63.2 ± 0.8%`**) outperform `M2` (`67.8 ± 0.9%`, `U_0.05 = 60.2%`), transparently documenting the small-dense boundary regime.

---

## Prior `v0.9.22` CPU Forensic & Structural Upgrades (Preserved)

1. **Thesis & Baseline Parity Reframing:** Pooled core `M2` vs. `B0` (`121:107`, $p = 0.39$); `M2-Adapt` vs. `B0` (`269:147`, $p = 2.3 \times 10^{-9}$) and vs. `s1(250)` (`129:93`, $p = 0.019$); zero-shot `IFBench` `M2` vs. `B0` (`84:45`, $p = 7.6 \times 10^{-4}$).
2. **Gate-1-Only + M2 Isolation (Table 6):** Pooled `Gate-1+M2` vs. `B0` `68:62` ($p = 0.66$); incremental Gate 2 `53:45` ($p = 0.48$).
3. **Normalized `MATH-500` Grader & `s1(1024)` Attribution (Table 4):** Fixed LaTeX spacing/assignment regexes; `Qwen4` `s1(1024)` rises `86.0% -> 94.0%` ($p_{\text{Holm},6} = 8.6 \times 10^{-5}$); pooled `s1(1024)` vs. `B0` `96:39` ($p = 1.0 \times 10^{-6}$).
4. **Proposition 1 Proof Repair & Split CRC (`24/24` Pass in Table 5):** Repaired $\tilde{U}_{\text{CP}}(n-1)=1$, worst-case $k_0(\bar{p})$ bound, and `15/14` + `1/15` MacroAcc bounds.

---

## Optional Remaining Cluster Controls (`Qwen4` + `Nemotron-9B` Seeds `43–44`)

All 17 priority non-`Qwen4` controls are complete and integrated in `v0.9.30` (including full 3-seed official sampling for `Qwen3-4B`, `Qwen3.5-4B`, and `SmolLM3-3B`, plus `Nemotron-9B` seed `42` and `288/450` cached items of seed `43`). Two Kaggle `GPU T4 x2` commits are queued to finish `Nemotron-9B` seeds `43` & `44`; on `maplecg-laozi` (8× L40, SM 8.9), these commands finish `Nemotron-9B` seeds `43–44` and `Qwen4-35B-A3B-FP8`:

```bash
cd ~/C-BARR && git pull --rebase origin master

# 1. Finish Nemotron-9B seeds 43-44 (auto-resumes cached 450 s42 + 288 s43 rows)
python3 scripts/ext_review_controls.py --model nvidia/NVIDIA-Nemotron-Nano-9B-v2 --controls official_sampling --seeds 42,43,44 --out-dir outputs --batch-size 16

# 2. Qwen4-35B-A3B-FP8 controls (requires >=2x L40 SM 8.9 or Hopper H100/H200 native FP8)
python3 scripts/ext_review_controls.py --model Qwen/Qwen4-35B-A3B-FP8 --controls forced_close_b1b,counterfactual_controls,surgery_retention,strict341_alpha,official_sampling --seeds 42,43,44 --out-dir outputs --batch-size 8

# Or run everything automatically via the cluster orchestrator:
CBARR_COLOR=1 bash scripts/run_gpu_review_controls.sh --push
```

---

## Venue & Preprint Submission Notes

- **Target Venue:** Strongly positioned for **COLM 2027**, **NeurIPS 2027**, or **TMLR** (retargeting the `.sty` file takes `< 5` minutes).
- **Preprint Release Note:** Before posting `paper/main_preprint.pdf` / `dist/cbarr_arxiv_preprint.tar.gz` publicly with the **Google** affiliation and `longchaudo@google.com`, ensure standard internal publication/open-source clearance is complete.
