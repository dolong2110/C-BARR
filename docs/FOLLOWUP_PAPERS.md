# C-BARR Follow-Up Paper Directions & Research Tracker

> **Parent Paper (Paper #1):** *Cascaded Budgeted Adaptive Reasoning Routing: Mitigating Overthinking and Constraint Drift Across Hybrid Linear-Attention and Dense Language Models* (`v0.9.19`, NeurIPS 2026 submission).
>
> This tracker captures concrete, standalone **Paper #2+** follow-up directions directly motivated by Paper #1's empirical findings and Section 8 limitations. All numerical anchors below come directly from verified Paper #1 results.

---

## Priority Overview & Tracker

| ID | Working Title | Core Theme | Target Venue | Priority | Status |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **F1** | **Selective State & KV Surgery for Long-Horizon Hybrid Reasoning Models** | Mechanistic + Inference Systems | ICLR / ICML / MLSys | **P0 (Top)** | `Idea` |
| **F2** | **Safety- and Paraphrase-Aware Latent Compute Routing under Online Conformal Control** | Latent Routing + Safety + Theory | ICLR / ACL / NeurIPS | **P1** | `Idea` |
| **F3** | **Matched-Data Dissection & Constraint-Preserving Post-Training for Hybrid SSMs vs. Dense LLMs** | Architecture + RLVR Training | ICML / NeurIPS | **P1** | `Idea` |
| **F4** | **Multi-Turn & Agentic Budgeted Reasoning with Persistent Constraint State** | Agents / Long-Horizon Evaluation | ACL / COLM / NeurIPS | **P2** | `Idea` |

---

## F1 — Selective State & KV Surgery for Long-Horizon Hybrid Reasoning Models *(P0 — Strongest Standalone Follow-Up)*

### 1. Grounding from Paper #1
- On low-exhaustion `Qwen4-35B-A3B-FP8` (30 Gated DeltaNet + 10 QSA + 20.5B PLE), zero-token joint state restoration at $\alpha = 0.75$ lifted $E_{\text{hurt}}$ recovery from **57.7% (`C-Close`) → 88.5%** (**+30.8 pp** vs. closure-only, **+18.0 pp** vs. text bridging `C-Post`) at **$T_{\text{inj}} = 0$** tokens.
- On `Nemotron-Nano-9B-v2` (Mamba-2 + attention), Mamba-2 state blending (`ZT-Strict`, $\alpha = 0.50$) lifted end-to-end `eval_450` from **83.7% (`M2`) → 85.1%** while cutting tokens to **225**.
- **Open gaps left by Paper #1 (Section 8, Limitation 3)**:
  1. **Uniform 36-layer dense KV eviction erases 100% of `<think>`** (matching `C-Strip`), so dense models lose reasoning content instead of selectively restoring constraint adherence.
  2. **4.2%–13.8% residual interference** still persists after uniform hybrid state surgery (`11.5%` on `Qwen4`, `10.9%` on `Nemotron` at $\alpha = 0.50$).
  3. **Serving overhead**: Custom Python-loop decode added **5%–10% full latency** on `Qwen4`/`Nemotron` vs. standard `generate()`, blocking drop-in production serving (vLLM / SGLang).
  4. **Ultra-long reasoning horizons ($B \in [4\text{k}, 32\text{k}]$)** were not tested — recurrent state decay $\prod \alpha_j$ compounds exponentially with thinking length.

### 2. Core Hypothesis
> **H1 (Selective Layer/Head Surgery):** Inside both dense GQA and hybrid SSM/QSA models, constraint forgetting and math/reasoning computation localize to **partially disjoint layers and attention heads**. Selectively blending/evicting only the high-interference subset (found via a lightweight held-out attribution pass) preserves multi-step `<think>` gains on hard reasoning (`MATH-500` L4–L5 / `AIME` / `GPQA`) while restoring near-100% strict instruction compliance — beating both uniform eviction and text re-anchoring at $T_{\text{inj}} = 0$.
>
> **H2 (Fused Serving Kernel):** Implementing in-place recurrent-state snapshotting and selective KV-masking directly inside a vLLM / SGLang / Triton serving engine eliminates the 5%–10% Python-loop penalty and delivers strict wall-clock speedups even at high batch concurrency.

### 3. Technical Components
1. **Layer/Head Causal Attribution**: Measure per-layer DeltaNet/Mamba-2 decay norms $\|\prod \alpha_{t,l}\|$ and per-head `<think>`-to-answer attention mass on conflict prompts (`E_hurt` vs. `E_helped` math items).
2. **Selective Surgery Operator**: Per-layer $\alpha_l \in [0, 1]$ for recurrent/conv states + head/layer-selective `<think>` KV masking for dense/QSA layers (avoiding full erasure of reasoning heads!).
3. **Engine Integration**: Native C++/Triton paged-attention + SSM-state snapshot hook in vLLM/SGLang (zero extra prefill, supports continuous batching + prefix caching).
4. **Long-Horizon Reasoning Evaluation**: Scale beyond $B \le 1024$ to $B \in \{2048, 4096, 8192, 16384\}$ on **MATH-500, AIME 2024/2025, GPQA-Diamond, LiveCodeBench, and constrained long-form writing (IFBench / ComplexBench / Multi-IF)**.

### 4. Minimum Viable Experiment (MVE) Gate
- **Quick test (1–2 days on 2–4 GPUs)**: On `Qwen3-4B` and `SmolLM3-3B` (dense) + `Qwen4-35B-A3B-FP8` (hybrid), run layer-band KV eviction (`layers 0–11`, `12–23`, `24–35`, and attention-mass top-$k$ heads) on `ifeval_diag_491` **AND** `MATH-500` (L4–L5).
- **Go / No-Go criterion**: Find a layer/head subset that recovers **$\ge 85\%$ of `C-Strip` on `E_hurt`** while retaining **$\ge 95\%$ of `<think>` accuracy gain on `MATH-500` L4–L5** (where uniform 36L eviction drops back to `B0`).

---

## F2 — Safety- and Paraphrase-Aware Latent Compute Routing under Online Conformal Control *(P1)*

### 1. Grounding from Paper #1
- **Paraphrase fragility (Section 8, Limitation 2)**: Gate-1 regex F1 drops from `100%` canonical → `78.9%` (`IFEval++`) → **`60.9%` (Prec.) / `64.0%` (Plan.)** under `Qwen3.5-9B` semantic rewrites, whereas a frozen 2-layer **Prefill MLP ($K = 0$)** holds **78.3%–86.2%** F1 (+17.4–25.3 pp).
- **Safety caveat (Appendix D, Broader Impacts)**: Aggressive fast-exit routing could inadvertently bypass **deliberative alignment** safety reflection on dual-use / jailbreak prompts unless routing is explicitly safety-aware.
- **Static calibration & interactive budgets (Section 8, Limitation 1)**: Paper #1 uses static 120-prompt offline calibration ($\tau^*$ fixed) and discrete caps ($B \le 250$–$1024$). Real deployments face non-stationary query streams and open-ended / continuous budgets.

### 2. Core Hypothesis
> A unified **latent prefill + early-glimpse router** trained/calibrated on frozen mid-layer representations can jointly predict (a) *task difficulty / expected thinking gain*, (b) *paraphrased/implicit constraint density*, and (c) *safety-reflection risk* — governed by **online adaptive conformal risk control (ACI / Rolling CRC)** that maintains guaranteed safety-bypass risk $\le \alpha_{\text{safe}}$ and degradation risk $\le \alpha_{\text{acc}}$ under distribution shift.

### 3. Technical Components
1. **Multi-Head Frozen Prefill Probe ($K = 0$)**: Shared mid-layer representation feeding 3 lightweight linear/MLP heads: reasoning gain, implicit constraint presence (zero regex), and safety-deliberation trigger.
2. **Online Adaptive Conformal Budget Controller**: Streaming threshold updates $\tau_t$ handling non-exchangeable domain shifts (math → coding → creative writing → adversarial safety prompts) with provable long-run risk guarantees.
3. **Deliberative-Alignment Safety Evaluation**: Benchmark on **WildJailbreak, StrongREJECT, XSTest (over-refusal), and HarmBench** alongside **IFBench, Paraphrased IFEval, MATH-500, and open-ended Arena-Hard / WildBench** — showing standard efficiency routers degrade safety reflection while safety-aware C-BARR preserves refusal/safety parity at high speedups.

### 4. Minimum Viable Experiment (MVE) Gate
- **Quick test (2 days)**: Evaluate existing Paper #1 `M2` / `B0` / `B1b` on **XSTest + StrongREJECT / WildJailbreak** on `Qwen3.5-4B` & `Qwen4-35B-A3B-FP8` to measure whether naive fast-exits actually increase attack success rate (ASR) by bypassing `<think>` safety checks.
- **Go / No-Go criterion**: Confirm a statistically significant safety degradation gap between naive fast-exit (`B0` / safety-unaware router) and always-thinking (`B1b`) on adversarial prompts, and verify a frozen prefill safety head closes $\ge 90\%$ of that gap with $< 5\%$ false escalation on benign queries.

---

## F3 — Matched-Data Architectural Study & Constraint-Preserving Post-Training for Hybrid SSMs vs. Dense LLMs *(P1)*

### 1. Grounding from Paper #1
- **Confounded recipes (Section 8, Limitation 4)**: Across our 8 open-weight models, `Qwen3.5-4B` (hybrid DeltaNet) had **63.8%** exhaustion vs. same-family `Qwen3-4B` (dense GQA) at **16.2%** — strongly suggesting architectural amplification, yet pretraining corpora, layer counts (32 vs. 36), and RLVR post-training recipes differ across releases.
- **Root cause vs. inference fix**: C-BARR fixes constraint drift at inference time on frozen weights, leaving open *why* RLVR amplifies decay gates $\alpha_t$ and whether a tiny post-training regularizer prevents drift at the source.

### 2. Core Hypothesis
> **H1 (Controlled Causal Architecture Study):** Under **identical pretraining data, parameter count (1B–3B), tokenizer, and identical SFT/RLVR post-training**, hybrid linear-attention/SSM architectures (Gated DeltaNet, Mamba-2) exhibit measurably faster constraint-memory decay during long `<think>` traces than dense GQA, directly correlated with learned forget-gate distributions $\alpha_t$ during RLVR.
>
> **H2 (Constraint-Preserving RLVR Regularizer):** Adding a lightweight **prompt-state retention regularizer** (or synthetic conflict-IFEval + budget-aware reward mix during GRPO/RLVR) prevents recurrent forget-gate collapse and overthinking loops *during training* — eliminating most drift without hurting math accuracy.

### 3. Technical Components
1. **Controlled Iso-FLOP / Iso-Data Comparison**: Train or post-train matched-scale (e.g., 1.5B–3B) Gated DeltaNet, Mamba-2, Hybrid QSA, and Dense GQA checkpoints on the exact same reasoning RLVR recipe (GRPO on GSM8K/MATH + verifiable constraints).
2. **Mechanistic Diagnostics Across Training Steps**: Track $\prod \alpha_t$, prompt-token state cosine similarity, 4-gram loop onset, and `IFE-Conf` accuracy across RLVR steps $0 \to T$.
3. **Training-Time Fix**: Test (a) forget-gate floor / prompt-subspace orthogonalization penalty during RLVR, and (b) multi-objective constraint+reasoning GRPO vs. inference-time C-BARR (and their composition).

### 4. Compute & Feasibility Note
- Higher compute than F1/F2 (requires multi-GPU RLVR fine-tuning and ideally matched base checkpoints or continual pretraining + RLVR). Best pursued once cluster access (8× L40 / H100) is available for ~1–2 weeks.

---

## F4 — Multi-Turn & Agentic Budgeted Reasoning with Persistent Constraint State *(P2)*

### 1. Grounding from Paper #1
- Paper #1 evaluates single-turn prompts (`eval_450`, `IFBench`, `MATH-500`).
- In multi-turn conversations and coding/tool-use agents, system instructions and earlier user constraints decay across **both** multiple `<think>` blocks **and** long tool outputs (file reads, terminal logs, search snippets).

### 2. Core Idea
- Extend C-BARR's Gate-1/Gate-2 cascade and state-bridging mechanism to **multi-turn / tool-calling agents** (e.g., **Multi-IF, Tau-Bench, SWE-bench / tool-use compliance**):
  - Maintain a **rolling constraint ledger** (or latent constraint state vector) updated across user turns.
  - Dynamically re-anchor or state-blend after long tool-output bursts or deep `<think>` cycles, preventing "system-prompt amnesia" in multi-step agent loops while cutting per-turn token cost $2\times$–$4\times$.

---

## Suggested Execution Sequence

1. **Immediate (post-NeurIPS 2026 submission)**: Kick off **F1 MVE** (selective layer/head KV & SSM-state surgery on `Qwen3-4B`, `SmolLM3-3B`, and `Qwen4-35B-A3B-FP8` across `diag_491` + `MATH-500`) — reuses existing C-BARR codebase, caches, and state-hook infrastructure with minimal new code.
2. **Parallel quick probe**: Run **F2 MVE** (2-day safety bypass audit of `B0` / `B1b` / `M2` on XSTest + StrongREJECT) to validate the deliberative-alignment angle early.
3. **Decide Paper #2**: Pick whichever MVE produces the sharpest empirical surprise (likely **F1** for ICLR/ICML Systems+Mechanistic, or **F2** if safety-routing shows a striking vulnerability in current reasoning routers).
