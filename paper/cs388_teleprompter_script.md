# CS388 Teleprompter Script — Ready to Read Aloud (`5:20 – 5:40`)

> **How to use:** Read ONLY the text inside the quote blocks (`>`). **Skip `[bracketed cues]`** — they show pauses, cursor pointers, and when to press **Right Arrow (`→`)** on [cs388_video_slides.pdf](file:///Users/longchaudo/Desktop/Research/C-BARR/paper/cs388_video_slides.pdf).  
> **Timing guarantee:** Calibrated on **actual spoken syllables** (~1,150 syllables, ~720 spoken words), so a natural calm pace (**3.4–3.8 syl/sec**, ~130–145 WPM) lands right at **5:15 – 5:48** — dead-center inside CS388's strict **5:00 – 6:00** limit.

### 10-Second Pronunciation Guide
- **C-BARR** → *"see-bar"* · **Qwen 3.5 4B** → *"Kwen three-point-five, four-B"* · **SmolLM3** → *"Small-L-M-three"* · **Nemotron** → *"Nem-o-tron"*
- **B-zero / M-two / s-one** → say as written · **`E-hurt` / `E-helped`** → *"E-hurt / E-helped"*

---

## SLIDE 1 — Title & Problem Hook (`0:00 – 0:42` | 42 sec)
*Screen: Title banner + green `84.1%` vs. red `30.2%` boxes*

> `[0:00 — smile, calm pace]`  
> Hi, I'm Long Chau Do. For my CS388 project under the Reasoning Methods track, I studied thinking-budget control in small open-weight LLMs. `[beat]`
>
> Dual-mode models like Qwen 3.5 and SmolLM3 can answer directly or think inside reasoning tags. `[0:15]` Under an interactive 2,048-token cap, always-thinking fails two ways: budget exhaustion—returning empty answers on 11 to 96 percent of prompts—and constraint drift, breaking simple rules like "no commas." `[0:29 — point to 84.1%, then 30.2%]` On Qwen 3.5 4B, macro-accuracy drops from 84.1 to 30.2 percent while running five and a half times slower.
>
> `[0:42 — PRESS → TO SLIDE 2]`

---

## SLIDE 2 — Methodology: C-BARR (`0:43 – 1:35` | 52 sec)
*Screen: Architecture diagram (`cs388_fig1_overview.pdf`) + 3 colored cards*

> `[0:44]` To fix both failures without training, we built C-BARR, calibrated per model on 120 prompts. `[beat]`
>
> `[0:51 — trace Gate 1]` Gate 1 runs 25 rules in under a millisecond: pure formatting skips thinking, planning escalates, and matched rules extract a short reminder. `[beat]`
>
> `[1:02 — trace Gate 2]` Remaining prompts enter Gate 2, decoding up to 32 non-thinking tokens while keeping the cache. A five-feature logistic router using entropies and inertia cues decides whether to continue or escalate. `[beat]`
>
> `[1:16 — trace Capped Deliberation]` Escalated queries enter primary M-two: thinking is capped at 64, 128, or 250 tokens with a forced close, and the reminder goes in a separate user turn so verifiers never grade it. We also test sub-four-millisecond cache resets and a 512-token cap, Adapt-plus-State.
>
> `[1:35 — PRESS → TO SLIDE 3]`

---

## SLIDE 3 — Experimental Setup (`1:35 – 2:13` | 38 sec)
*Screen: 3 columns (7 Models | Benchmarks | Baselines & Cost)*

> `[1:36 — left column]` Following the Reasoning Methods track, we test seven frozen models up to 9B parameters across three vendors—DeltaNet, Mamba-2, and dense Transformers—on NVIDIA L-40 GPUs. `[beat]`
>
> `[1:48 — middle column]` Our 450-prompt suite spans math, commonsense QA, and verifiable instruction-following, plus out-of-distribution IF-Bench and MATH-500. `[beat]`
>
> `[1:58 — right column]` We compare against direct decoding, zero-shot chain-of-thought, always-thinking, self-selective and random routing, s-one forcing, and prompt repetition—reporting accuracy, tokens, calls, utility, and GPU latency with Holm-corrected McNemar tests.
>
> `[2:13 — PRESS → TO SLIDE 4]`

---

## SLIDE 4 — Main Results & Sampling Reversal (`2:13 – 3:09` | 56 sec)
*Screen: Left Pareto scatter + Right 4-row table + Bottom amber bar*

> `[2:14]` Here are our main results—both wins and honest negative findings. `[beat]`
>
> `[2:19 — M2 column & scatter]` Across all seven models, primary M-two removes exhaustion, runs 2.7 to 5.1 times faster than always-thinking, and beats self-selective routing on five of seven models. `[2:31]` Yet M-two does not beat direct decoding B-zero: accuracy stays within minus 2.2 to plus 1.9 points at 15 to 49 percent more tokens, and no-thinking prompt repetition matches or edges M-two on all four anchors. `[beat]`
>
> `[2:48 — Adapt+S column]` Relaxing caps to 512 tokens in Adapt-plus-State gives strong greedy gains: plus 10.1 points on SmolLM3 and plus 7.5 on Qwen 3.5 2B. `[2:59 — bottom amber bar]` Under three-seed sampling on SmolLM3, however, always-thinking leads at 74.6 percent versus 70.1 for Adapt-plus-State.
>
> `[3:09 — PRESS → TO SLIDE 5]`

---

## SLIDE 5 — Leave-One-Out Ablations & OOD (`3:09 – 3:51` | 42 sec)
*Screen: Left Qwen3.5-4B LOO table (red M1c row) + Right 3 cards*

> `[3:10]` Leave-one-out ablations show what actually drives M-two. `[beat]`
>
> `[3:15 — red M1c row]` On Qwen 3.5 4B, removing the cap drops accuracy 22.4 points and nearly doubles tokens. `[3:23 — gray rows]` Removing Gate-1 planning, Gate 2, or tiered caps shifts at most four of 450 prompts. `[3:31 — top-right card]` On SmolLM3, removing Gate 2 drops 1.7 points. `[beat]`
>
> `[3:37 — middle & bottom-right cards]` Versus s-one forcing, M-two saves 26 to 52 percent of tokens while tying on three of four anchors. Out of distribution, M-two avoids collapse on IF-Bench; on MATH-500, a 1,024-token cap lifts accuracy on all five models but loses on utility on all five.
>
> `[3:51 — PRESS → TO SLIDE 6]`

---

## SLIDE 6 — Causal Controls, Reverse-Set & EOS Audit (`3:51 – 4:49` | 58 sec)
*Screen: 4-panel recovery plot (`cs388_fig3_causal.pdf`) + 3 colored cards*

> `[3:52]` Three diagnostics explain these gaps. `[beat]`
>
> `[3:56 — Close, Conv+KV, and orange Raw bars]` First, on E-hurt formatting failures, closing the thinking tag recovers 85 to 93 percent on hybrids, and sub-four-millisecond cache resets reach 86 to 96 percent across all four anchors—while visible reminders lose 29 to 47 points to verifiers. `[beat]`
>
> `[4:15 — middle amber card]` Second, on E-helped prompts where thinking beats B-zero, a 250-token cap forfeits 62 to 95 percent of those wins—explaining why M-two ties B-zero—while 512 tokens retain 88.5 to 100 percent. `[beat]`
>
> `[4:31 — right red card]` Third, error audits traced wrong escalations like CommonsenseQA 54 and caught an unstripped special-12 token in 436 of 450 Nemotron B-zero outputs. Fixing our grader raised Nemotron B-zero from 67 to 85.9 percent, erasing a fake 9.3-point gain.
>
> `[4:49 — PRESS → TO SLIDE 7]`

---

## SLIDE 7 — Takeaways, Limitations & Closing (`4:49 – 5:26` | 37 sec)
*Screen: 3 Takeaway cards + Limitations + Dark Navy Closing card*

> `[4:50 — top 3 cards]` To wrap up: first, under interactive caps, forced-close budgeting—not routing—removes exhaustion and speeds up inference three to five times. Second, when direct decoding is already strong, tight 250-token routing adds cost without beating it. Third, always audit vendor sampling, utility, and stop tokens. `[beat]`
>
> `[5:10 — bottom boxes]` Limits include our 2,048-token cap, 120-prompt calibration, English models up to 9B, and white-box cache access. Code and 59 passing tests are in our archive. Thanks for watching!
>
> `[5:26 — HOLD 2 SECONDS, STOP RECORDING]`

---

## Live Stopwatch Checkpoints (Goal: `5:15 – 5:45`, strictly inside `5:00 – 6:00`)

| Checkpoint | Target Time | Adjustment |
|---|---|---|
| Advance to **Slide 2** | `0:43` | Ahead of pace (`<0:37`)? Pause a full second at each `[beat]`. |
| Advance to **Slide 4** | `2:13` | Behind pace (`>2:25`)? Speak slightly brisker, shorten pauses. |
| Advance to **Slide 6** | `3:51` | You should have `~1:35` left for Slides 6–7. |
| **Stop Recording** | **`5:26 – 5:35`** | Safely inside CS388's strict **5:00 – 6:00** limit! |
