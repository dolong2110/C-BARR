# CS388 Fall 2026 Video Presentation Plan & Script — C-BARR

> **Target duration:** **5:25–5:40** (strict CS388 requirement: **5–6 minutes**, worth **20/100 points**)  
> **Delivery format:** Unlisted YouTube video; paste link near the top of `cs388/cs388_final_report.tex` (Line 44) and recompile PDF before Canvas upload. Do **not** upload video files or datasets to Canvas.  
> **Main Track:** **Reasoning Methods** (Area: Inference and Grounding)  
> **Pacing target:** ~135–140 words/minute (~750–775 spoken words across 7 slides, ~40–65 s per slide).

---

## CS388 Rubric Compliance Checklist

| Requirement (`CS388_Final_Project_Fall2026.pdf`) | Covered On |
|---|---|
| **Strict 5–6 minute limit** | Timed for **5:30** (~760 spoken words + 10–15 s natural slide transitions) |
| **State the problem clearly** | Slide 1 (`0:00–0:45`): interactive budget exhaustion (`11%–96%`) & constraint drift |
| **State the main track** | Slide 1 (`0:00–0:45`): **Reasoning Methods** (Inference and Grounding) |
| **Describe the methodology** | Slide 2 (`0:45–1:45`): Gate 1 (`<1 ms`), Gate 2 (`K <= 32` probe), primary `M2` (`B <= 250` + user-turn reminder), exploratory `M2-ZeroTok` / `M2-Adapt+State` |
| **Track 5.2.2 baselines & cost + quality** | Slides 3–5 (`1:45–4:15`): `B0`, `B1a` (CoT), `B1b`, `B2a`, `B2b`, `s1_250`, `PRep_0/250`; MacroAcc, `U_0.05`, tokens, calls, L40 latency |
| **Track 5.2.2 component contributions** | Slide 5 (`3:30–4:15`): leave-one-out ablations on `Qwen3.5-4B` & `SmolLM3-3B` |
| **Main results, honest negative analysis & examples** | Slides 4–6 (`2:25–5:05`): honest `M2 ≈ B0` finding, greedy vs. sampling reversal, causal `E_hurt` controls, `E_helped` retention, `csqa_val_54` error case, `<SPECIAL_12>` EOS audit |
| **Limitations & takeaway** | Slide 7 (`5:05–5:35`): 3 practical takeaways + honest scope limits + code pointer |

---

## Slide-by-Slide Plan & Verbatim Script

---

### Slide 1 (`0:00 – 0:45` | ~45 s)
**Slide Title (Assertion):** Always-Thinking Exhausts and Drifts Under Interactive Token Caps  
**On-Slide Visuals (<= 30 words):**
- **Title:** Cascaded Budgeted Adaptive Reasoning Routing (C-BARR)
- **Subtitle:** Your Name | CS388 Final Project (Fall 2026) | **Main Track: Reasoning Methods**
- **Two-box contrast (`Qwen3.5-4B`, 450 prompts, 2,048-token cap):**
  - Direct Non-Thinking (**B0**): **84.1%** MacroAcc | **0%** exhaustion | **11.5 s**/prompt
  - Always-Thinking (**B1b**): **30.2%** MacroAcc | **63.8%** exhaustion | **63.6 s**/prompt
- **Two Failure Modes:** (1) *Budget Exhaustion* (`11%–96%` empty answers across 7 models) · (2) *Constraint Drift* (e.g., breaking "no commas")

**Spoken Script:**
> Hi, I'm [Your Name], and for my CS388 final project under the **Reasoning Methods** track, I studied how to control thinking budgets in small open-weight reasoning models.
>
> Dual-mode models like Qwen3.5 and SmolLM3 can answer directly or deliberate inside `<think>` tags. Under an interactive 2,048-token cap, always-thinking fails in two ways: first, *budget exhaustion*—failing to close `</think>` and returning an empty answer on 11 to 96 percent of prompts; second, *constraint drift*, breaking formatting rules like "no commas" that direct answering already passes. On Qwen3.5-4B, always-thinking drops macro-accuracy from 84.1 percent down to 30.2 percent while running five and a half times slower.

---

### Slide 2 (`0:45 – 1:45` | ~60 s)
**Slide Title (Assertion):** C-BARR Cascades Fast Rule Screening, a 32-Token Probe, and Capped Restoration  
**On-Slide Visuals (<= 30 words):**
- **Main Figure:** Embed `cs388/figures/cs388_fig1_overview.pdf` (large, ~65% of slide area)
- **Bottom 3-chip legend:**
  - **Gate 1 (`<1 ms`):** 25 constraint regexes → skip pure format (`B=0`), extract reminder `c(x)`
  - **Gate 2 (`K <= 32`):** Non-thinking probe + 5-feature logistic router (calibrated on 120 prompts)
  - **Primary M2 (`B <= 250`):** Forced `</think>` close + user-turn `c(x)` · *Exploratory:* `<4 ms` cache reset (`M2-ZeroTok`) & `B <= 512` (`M2-Adapt+State`)

**Spoken Script:**
> To fix both failures without training, we built **C-BARR**, calibrated per model on 120 labeled prompts.
>
> First, **Gate 1** runs deterministic constraint rules in under one millisecond: pure formatting prompts skip thinking, planning prompts escalate, and any matched rule extracts a short reminder `c(x)`.
>
> Remaining prompts enter **Gate 2**, decoding up to 32 non-thinking tokens while keeping the cache. A 5-feature logistic router using token entropies and thinking-inertia cues decides whether to continue directly from cache or escalate.
>
> Escalated prompts enter primary **M2**: thinking is capped at 64, 128, or 250 tokens with a forced `</think>` close, and `c(x)` is placed in a separate user turn so strict verifiers never grade it. We also test exploratory zero-token **cache resets** under four milliseconds, and **M2-Adapt+State**, relaxing caps to 512 tokens.

---

### Slide 3 (`1:45 – 2:25` | ~40 s)
**Slide Title (Assertion):** Fair Evaluation Across 7 Models, 3 Vendors, CoT Baselines, and Real GPU Cost  
**On-Slide Visuals (<= 35 words):**
- **3 clean columns:**
  1. **7 Frozen Models (`<= 9B`, L40 GPU):** Hybrid DeltaNet (`Qwen3.5-0.8B/2B/4B/9B`), Hybrid Mamba-2 (`Nemotron-Nano-9B-v2`), Dense GQA (`Qwen3-4B`, `SmolLM3-3B`)
  2. **Benchmarks:** Primary `eval_450` (GSM8K Easy/Hard, CSQA, IFEval Plan/Format/Conflict); OOD `IFBench` (300); `MATH-500` (200); causal `diag_491`
  3. **Baselines & Metrics:** `B0`, zero-shot CoT (`B1a`), `B1b`, self-selective `B2a`, random `B2b`, `s1_250`, prompt repetition (`PRep_0/250`) · **Cost + Quality:** MacroAcc, `U_0.05`, tokens, calls, L40 seconds

**Spoken Script:**
> Following the Reasoning Methods track specification, we evaluate across seven frozen models up to 9 billion parameters from three vendors—spanning hybrid DeltaNet, hybrid Mamba-2, and dense Transformers—on NVIDIA L40 GPUs.
>
> Our primary 450-prompt benchmark balances math, commonsense QA, and three verifiable instruction-following slices, complemented by out-of-distribution IFBench and MATH-500. We compare C-BARR against direct decoding, zero-shot CoT, always-thinking, self-selective and random routing, s1-style budget forcing, and prompt repetition—reporting accuracy alongside generated tokens, model calls, token-penalized utility, and wall-clock latency, with Holm-corrected exact McNemar tests.

---

### Slide 4 (`2:25 – 3:30` | ~65 s)
**Slide Title (Assertion):** Primary M2 Eliminates Exhaustion and Beats B2a, but Matches B0 at Higher Cost  
**On-Slide Visuals (<= 30 words):**
- **Left:** Embed `cs388/figures/cs388_fig2_pareto.pdf` (crop to Panel (a) zoomed Pareto scatter)
- **Right:** Clean 4-row anchor mini-table (MacroAcc %, mean tokens; bold exploratory gains):

| Model | B0 | B1b (exh.) | **M2** | Adapt+S |
|---|---:|---:|---:|---:|
| `Qwen3.5-4B` | 84.1 (312t) | 30.2 (64%) | 84.6 (360t) | 86.9 (621t) |
| `Nemotron-9B` | 85.9 (191t) | 64.4 (17%) | 83.7 (231t) | 84.3 (389t) |
| `Qwen3-4B` | 82.3 (279t) | 69.6 (16%) | 82.3 (344t) | 84.4 (487t) |
| `SmolLM3-3B` | 67.2 (249t) | 69.4 (11%) | 68.5 (371t) | **77.2** (514t) |

- **Bottom callout bar (highlighted):** *3-seed sampling reversal on `SmolLM3-3B`:* **B1b 74.6%** > M2-Adapt **70.4%** / Adapt+S **70.1%** > B0 **65.9%**

**Spoken Script:**
> Here are our headline results, and we want to be completely honest about both wins and negative findings.
>
> Across all seven models, primary **M2** eliminates exhaustion completely, runs 2.7 to 5.1 times faster than always-thinking, and beats self-selective routing on five of seven models. However, **M2 does not improve over direct non-thinking B0**: macro-accuracy differs by minus 2.2 to plus 1.9 percentage points—none statistically significant—while using 15 to 49 percent more tokens. Even simpler, no-thinking prompt repetition matches or edges M2 on all four anchor models with fewer generated tokens.
>
> Relaxing caps to 512 tokens in exploratory **M2-Adapt+State** produces large greedy gains—plus 10.1 points on SmolLM3-3B and plus 7.5 on Qwen3.5-2B. Crucially, though, when we switch SmolLM3-3B to its recommended 3-seed sampling settings, always-thinking recovers and leads at 74.6 percent versus 70.1 percent for M2-Adapt+State.

---

### Slide 5 (`3:30 – 4:15` | ~45 s)
**Slide Title (Assertion):** Ablations Show the Forced-Close Cap—Not Routing—Drives M2's Gains  
**On-Slide Visuals (<= 30 words):**
- **Left — Highlighted Leave-One-Out Table (`Qwen3.5-4B`, N=450):**

| Ablation | MacroAcc | Tokens | Shift vs. M2 |
|---|---:|---:|---|
| `M1c` (G1+G2, **no cap**) | 62.1% | 680 | **−22.4 pp** (`p = 8e-20`) |
| **M2 (Primary)** | **84.6%** | **360** | baseline |
| w/o Gate-1 planning | 83.7% | 328 | −0.8 pp (`p = 0.51`) |
| w/o Gate-2 escalation | 84.7% | 356 | +0.1 pp (`p = 1.0`) |
| Fixed `B=128` (no tiers) | 84.6% | 355 | 0.0 pp (`p = 1.0`) |

- **Right — 3 Compact Bullets:**
  - `SmolLM3-3B` (31% Gate-2 esc.): removing Gate 2 drops **−1.7 pp** (`p = 0.052`)
  - vs. `s1_250`: `M2` saves **26%–52%** tokens (`1.6×–2.2×` faster), ties 3/4 anchors
  - OOD: avoids `IFBench` collapse (`31.3%` vs `2.0%`); on `MATH-500`, `M2-Adapt` gains accuracy (`+3` to `+11` items) but **loses on `U_0.05` on 5/5 models**

**Spoken Script:**
> Our leave-one-out ablations pinpoint which components actually matter.
>
> On Qwen3.5-4B, removing the token cap drops accuracy by 22.4 points and nearly doubles tokens. By contrast, removing Gate-1 planning, removing Gate 2, or fixing a 128-token cap shifts at most four of 450 prompts. On SmolLM3-3B, where B0 is weaker, removing Gate 2 drops 1.7 points.
>
> Against external baselines, M2 saves 26 to 52 percent of tokens versus unconditional s1 forcing while tying on three of four anchors. Out of distribution, M2 prevents always-thinking's collapse on IFBench; on MATH-500, relaxing to 1,024 tokens lifts accuracy on all five models but loses on token-penalized utility on all five.

---

### Slide 6 (`4:15 – 5:05` | ~50 s)
**Slide Title (Assertion):** Causal Controls, Reverse-Set Retention, and an EOS Audit Explain Every Gap  
**On-Slide Visuals (<= 30 words):**
- **Left:** Embed `cs388/figures/cs388_fig3_causal.pdf` (all 4 anchor panels)
- **Right — 3 Diagnostic Findings:**
  1. **Closing `</think>` dominates hybrid `E_hurt`:** `Close (η=0)` recovers **93.2%** (`Qwen3.5-4B`) & **85.4%** (`Nemotron`); `<4 ms` cache resets reach **86%–96%**; visible `Raw` reminders lose **29–47 pp**
  2. **Why M2 ties B0 (`E_helped`):** `B <= 250` forfeits **62%–95%** of `B1b`'s wins; `B <= 512` retains **88.5%–100%**
  3. **Error & EOS audit:** `csqa_val_54` wrong escalation flips `(B)→(C)`; stripping missed `<SPECIAL_12>` raised Nemotron `B0` **67.0%→85.9%**, removing a spurious **+9.3 pp** artifact

**Spoken Script:**
> Three diagnostics explain why these gaps occur.
>
> First, on prompts where thinking hurts formatting—`E_hurt`—simply closing `</think>` with no reminder recovers 85 to 93 percent on hybrid models, and sub-four-millisecond cache resets reach 86 to 96 percent across all four anchors, whereas visible reminders lose 29 to 47 points to verifier parsing.
>
> Second, on `E_helped` where thinking beats B0, a 250-token cap forfeits 62 to 95 percent of those wins—explaining why M2 ties B0—while 512 tokens retain 88.5 to 100 percent.
>
> Third, inspecting individual errors—like wrong escalation on CommonsenseQA item 54—also exposed an unstripped `<SPECIAL_12>` stop token in 436 of 450 Nemotron B0 outputs. Fixing that in our grader raised Nemotron B0 from 67.0 to 85.9 percent and removed a fake 9.3-point cache-reset gain.

---

### Slide 7 (`5:05 – 5:35` | ~30 s)
**Slide Title (Assertion):** Takeaways, Honest Scope Limits, and Reproducibility  
**On-Slide Visuals (<= 35 words):**
- **3 Practical Takeaways:**
  1. Under interactive caps, **forced-close budgeting** is the primary lever preventing `11%–96%` exhaustion.
  2. When direct decoding (`B0` / `PRep_0`) is already strong, tight `<= 250`-token routing adds overhead without beating `B0`.
  3. Always verify routing gains under **vendor sampling**, **token-penalized utility**, and **raw output EOS audits**.
- **Key Limitations:** 2,048-token cap & greedy primary decoding (vs. 16K–32K sampling); small `60+60` calibration split; `<= 9B` English models; white-box cache resets.
- **Artifact:** `cs388_cbarr_code.zip` (training-free, deterministic seeds, 59 unit tests passing).

**Spoken Script:**
> To wrap up: under interactive caps, forced-close budgeting is the main lever eliminating exhaustion and cutting latency three to five times—not complex routing. When direct decoding or prompt repetition is already strong, tight 250-token routing ties rather than beats it, and larger greedy gains can reverse under sampling.
>
> Key limits are our 2,048-token cap, 120-prompt calibration splits, English models up to 9B, and white-box cache access. Full code and 59 unit tests are in `cs388_cbarr_code.zip`. Thanks for watching!

---

## Pre-Recording & Submission Checklist

1. **Slide build tip:** Reuse the three existing crisp vector PDFs directly (no redrawn screenshots needed):
   - Slide 2: `cs388/figures/cs388_fig1_overview.pdf`
   - Slide 4: `cs388/figures/cs388_fig2_pareto.pdf`
   - Slide 6: `cs388/figures/cs388_fig3_causal.pdf`
2. **Rehearse once with a stopwatch** before recording:
   - Hit **Slide 4** around **`2:25`** and **Slide 7** around **`5:05`**.
   - If you finish under `5:00`, slow down slightly on Slide 2 (walk the arrows on Figure 1 with your cursor) and Slide 6 (point to `Close (η=0)` vs. `Raw` vs. `Conv+KV` on Figure 3).
   - If you approach `5:50`, trim the last clause on Slide 5 ("while on MATH-500...") and keep Slide 7 crisp.
   - Final video duration **must be strictly between `5:00` and `6:00`**.
3. **Upload & link before Dec 4, 11:59pm CT:**
   - Upload to YouTube with visibility set to **Unlisted** (not Private!).
   - Paste the unlisted URL into `cs388/cs388_final_report.tex` Line 44 (and fill in your Name, UT EID, and `pdfauthor` on Lines 11 and 41).
   - Recompile `cs388/cs388_final_report.pdf` (confirm still `<= 8` body pages excluding references).
   - Upload **only** `cs388/cs388_final_report.pdf` + `cs388/cs388_cbarr_code.zip` to Canvas.
