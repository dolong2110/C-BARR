# C-BARR: Cascaded Budgeted Adaptive Reasoning Routing

- Doc: [C-BARR](https://docs.google.com/document/d/1AGvSbhy1wJ5dkb957VBXWJH0DKigL5tvZquLPeps7KI).
- Paper Hub & Review Comments: [paper.md](paper.md) | [Review Comments Google Doc (v0.9.20)](https://docs.google.com/document/d/1Mb3zMS5CKy3MZQKy5bOX3euoa0o4-22REcuww-ULgQE/edit).

## Overview

**Cascaded Budgeted Adaptive Reasoning Routing (C-BARR)** is a training-free test-time compute routing and constraint-retention framework operating on frozen language model weights across Hybrid Gated DeltaNet (`Qwen/Qwen3.5-0.8B/2B/4B/9B`), Hybrid Gated DeltaNet + Qwen Sparse Attention MoE (`Qwen/Qwen4-35B-A3B`, `Qwen/Qwen4-35B-A3B-FP8`), Hybrid Mamba-2 (`nvidia/NVIDIA-Nemotron-Nano-9B-v2`), and Dense Softmax GQA (`Qwen/Qwen3-4B`, `HuggingFaceTB/SmolLM3-3B`) backbones.

It combines:
1. **Gate 1 (`src/engine.py:run_gate1_lexical`)**: Sub-millisecond numeral-masked lexical screening across all 25 canonical IFEval constraint templates (10 Planning + 15 Precision: 5 Inhibition and 10 Structural, disambiguating capital-word frequency rules from planning rules and question-clause math counts from constraint counts) plus CRGC-style conflict-balanced `Structure: ... | Format: ...` clause extraction.
2. **Gate 2 (`src/engine.py:CBARRDualModeEngine.run_gate2_fast_probe`)**: A $\le 32$-token non-thinking Shannon entropy $(H_{\text{first}}, H_{\text{mean}}, H_{\text{max}})$ and Thinking Inertia $I_{\text{inertia}}(x)$ probe (also logging sub-trajectory horizons $K \in \{1, 4, 8, 16, 32\}$ for early-glimpse vs.\ 32-token horizon ablations) fitted via zero-leakage two-stage calibration (`seed_60` $\rightarrow$ `dev_60`).
3. **Method M2 (`src/engine.py:CBARRDualModeEngine.run_capped_think_and_anchor`)**: Tight tiered thinking termination ($B \in \{64, 128, 250\}$, guaranteeing $T_{\text{delib}} = T_{\text{probe}} + T_{\text{think}} \le 250$ for 100% $\text{OAA}_{250}$ compliance) with Stage-1 $\rightarrow$ Stage-2 KV/DeltaNet state continuation paired with channel-stripped post-`</think>` constraint re-anchoring (`post_stripped`) inside a turn-delimited `user` bridge to prevent echo loops.

---

## Repository Architecture

| Path | Role | Key Outputs & Responsibilities |
| :--- | :--- | :--- |
| `notebooks/C_BARR_All_In_One.ipynb` | Combined All-In-One 10-cell notebook (Parts 1 + 2 + 3 + 4 + Phase 7) | Executes the full C-BARR pipeline end-to-end (Gate 0 -> Smoke -> Calibrate -> `4B` + `SmolLM3-3B` -> Scale `2B`/`0.8B`/`+9B` -> Phase 7) in one Colab/Kaggle session with automatic `N`-GPU sharding (`MAX_SHARDS_PER_MODEL = 4`). |
| `notebooks/C_BARR_1_Worker_Qwen4B.ipynb` | Parallel GPU Worker 1/4 (`Qwen/Qwen3.5-4B`) | Independent 1-model worker: runs Gate 0 (`unittest`), Step 0a smoke, Step 0b calibration, and `Qwen/Qwen3.5-4B` (`strict341 -> diag491`, auto-sharded across up to `MAX_SHARDS_PER_MODEL = 4` local GPUs), pushing **only** `outputs/Qwen__Qwen3.5-4B/*` + `run_manifest.json` via `--no-ledger` with zero waiting or conflicts alongside Workers 2–4. |
| `notebooks/C_BARR_2_Worker_SmolLM3.ipynb` | Parallel GPU Worker 2/4 (`HuggingFaceTB/SmolLM3-3B`) | Independent 1-model worker for `HuggingFaceTB/SmolLM3-3B` (`strict341 -> diag491`, `N`-GPU sharded), pushing **only** `outputs/HuggingFaceTB__SmolLM3-3B/*` + `run_manifest.json` via `--no-ledger` in parallel with Workers 1, 3, and 4. |
| `notebooks/C_BARR_3_Worker_Qwen2B.ipynb` | Parallel GPU Worker 3/4 (`Qwen/Qwen3.5-2B`) | Independent 1-model worker for `Qwen/Qwen3.5-2B` (`strict341`, `N`-GPU sharded), pushing **only** `outputs/Qwen__Qwen3.5-2B/*` + `run_manifest.json` via `--no-ledger` in parallel with Workers 1, 2, and 4. |
| `notebooks/C_BARR_4_Worker_Qwen08B.ipynb` | Parallel GPU Worker 4/4 (`Qwen/Qwen3.5-0.8B` [+9B]) | Independent 1-model worker for `Qwen/Qwen3.5-0.8B` (`strict341`, `+9B` if VRAM $\ge 22$ GB, `N`-GPU sharded), pushing **only** `outputs/Qwen__Qwen3.5-0.8B/*` (+ `9B`) + `run_manifest.json` via `--no-ledger` in parallel with Workers 1–3. |
| `notebooks/C_BARR_5_Combine_Analyze.ipynb` | Step 5 Combiner (Unpack + Optional W7 + Combined Phase 7) | Pulls & unpacks finished worker models via `scripts/sync_results.py --mode unpack` (fails fast before analysis if 0 summaries exist), skips heavy Gate 0 tests by default (`RUN_PREFLIGHT_TESTS = False`, CPU-capable in ~2 min when `RUN_W7_EXTENSIONS = False`), verifies code versions match across workers, runs combined Phase 7, and pushes `stats_summary.json`, `paper_tables.tex`, anonymized PDFs, `RESULTS_VERSION`, and `EXPERIMENT_LOG.md`. |
| `VERSION` & `scripts/versioning.py` & `.githooks/pre-push` | Semantic code version & GitHub update guard | Tracks canonical SemVer code version (`VERSION`), exposes `show`/`bump`/`check`/`install-hooks`, blocks non-result pushes that forget to bump `VERSION` when `.githooks/pre-push` is enabled, and manages `outputs/RESULTS_VERSION` monotonic counters. |
| `scripts/build_notebooks.py` | Single-source notebook generator | Emits the 6 `.ipynb` notebooks (`All-In-One` + 4 independent 1-model GPU workers + 1 combiner) and prunes stale notebooks with compile-time AST and magic-free validation, embedding `NOTEBOOK_CODE_VERSION` and reading live `VERSION` + `git_rev`. |
| `scripts/sync_results.py` | Compact cross-session result sync utility | Packs per-model summaries + deterministic `mtime=0` gzipped caches (`*.jsonl.gz`, ~11x smaller than raw `*.jsonl`), stamps monotonic per-model `run_manifest.json` (`sync_seq`, `result_version = vX.Y.Z+mN`), supports `--no-ledger` so parallel workers push strictly disjoint `outputs/<model>/*` folders without conflicts, increments `outputs/RESULTS_VERSION` + `outputs/results_manifest.json` on shared pushes, prints per-model version audits on `--mode unpack`, verifies `check_anonymity.sh`, and pushes cleanly via `GIT_ASKPASS`. |
| `data/freeze_datasets.py` | Deterministic zero-overlap dataset builder (`seed = 42`) | Materializes `seed_60.jsonl`, `dev_60.jsonl`, `eval_450.jsonl`, `ifeval_diag_491.jsonl`, `ifeval_diag_341_strict.jsonl`, and `manifest_sha256.json`. |
| `src/graders.py` | Seeded channel parser, 4-gram loop & CoT spillover audit, and verifiers | Pins `DetectorFactory.seed = 0`; strips `<think>` and EOS markers; grades GSM8K, CSQA, and IFEval (Inhibition + Structural); logs `has_cot_spillover` (Patch D16). |
| `src/engine.py` | 25-template Gate 1, `CBARRDualModeEngine`, $B \in \{64, 128, 250\}$ termination, Controls A1–B3 | Runs under `@torch.inference_mode()`; normalizes `Qwen3.5` and `SmolLM3-3B` chat templates (`Today Date: 01 November 2026`); caps answer budget at 1024 tokens (Patch D14); enforces `use_cache=True`, offline local-cache fallback, and device-safe Qwen3.5 PyTorch fallback on non-CUDA tensors when `fla`/`causal_conv1d` are installed; reuses deterministic greedy Stage-1 prefixes, native probe/`B0` continuations, and Stage-2 completions without changing outputs; executes turn-delimited `post_stripped` and `pre_close` re-anchoring. |
| `src/routers.py` | Two-stage `seed_60`/`dev_60` calibrator and B0–M2 policy resolver | Fits standardized L2-regularized Gate-2 LogReg weights on `seed_60` strict slow-gain labels ($\mathbb{I}[z_{\text{slow}} > z_{\text{fast}}]$), selects cost-aware $\tau^*$ on `dev_60` using $U_{\lambda}$ near-tie minimization, computes train/val Precision/Recall/F1/ROC-AUC diagnostics, enforces Patch D13 ($T_{\text{delib}} \le 250$), and resolves `B0`–`B2b`, `M1a`–`M1c`, `M2_B64/128/256`, `M2_Pre`, `M2`, plus auxiliary precision-bridged `M2_Prec`. |
| `src/metrics.py` | Statistical inference, efficiency metrics, and causal attribution | Computes exact & Lancaster mid-$p$ McNemar, Holm-Bonferroni, Wilson 95% CIs (`wilson_ci`), Clean-446 defect filtering (`filter_clean_446`), paired bootstrap CIs, finite-sample split Conformal Risk Control & Hoeffding bounds (`compute_conformal_risk_bounds`), discrete hindsight `Oracle_UB` efficiency ratios (`compute_oracle_efficiency_audit`), `MacroAcc`, `OAA_250`, `AUC_OAA`, `U_0.05`, `BSR(B)`, `spillover_rate`, and $\rho_{\text{recency}}$ vs. $\rho_{\text{interference}}$. |
| `src/logfmt.py` | High-contrast terminal & notebook formatter | Emits bright high-contrast ANSI SGR banners, pill badges (`RUN`/`DONE`/`FAIL`), Unicode progress bars, and per-GPU palette tags automatically on interactive TTYs or `--color`/`CBARR_COLOR=1`, falling back cleanly to plain text under `--no-color`/`NO_COLOR` or log files. |
| `scripts/setup_env.sh` | Baseline environment & IFEval setup | Preserves preinstalled CUDA PyTorch ($\ge 2.6$), installs missing runtime packages (`ifbench` optional/non-fatal offline), provisions fast DeltaNet/CUDA kernels, clones `instruction_following_eval` if missing, downloads NLTK resources, and freezes/verifies `data/`. |
| `scripts/setup_fast_kernels.py` | Safe GPU kernel installer & self-test | Provisions `flash-linear-attention` (`fla`) and wheel-first `causal-conv1d` on Volta/Turing+ (`sm >= 7.5`) pinned to active `torch`/`transformers`, runs a live CUDA check on Qwen3.5 hooks, and auto-rolls back to PyTorch fallback if incompatible. |
| `scripts/run_matrix.py` | Incremental GPU/MPS cache runner and LaTeX row generator | Verifies `manifest_sha256.json`; auto-selects `bfloat16` on supported Apple Silicon MPS and Ampere+ CUDA GPUs; skips unused `seed_60` tiers (`calib_seed_only`), fuses native probe $\to$ `B0`, and deduplicates `B2b_post_raw` from `B2a_post_anchor`; supports intra-model `N`-GPU data sharding (`--shard-idx`, `--num-shards`, `--merge-shards`, `--keep-shards`) using tokenizer-only merge when 100% cached and sorting into canonical order before fitting/scoring; accepts `--offline`, hyperparameter overrides (`--seed`, `--lam-utility`, `--norm-tokens`, `--reg-c`, `--tau-min/max/steps`), and per-step ledger flags (`--run-id`, `--exp-log`, `--step-checkpoint-every`, `--git-push`); streams running Acc/`IFEval-Prec`/MeanTok/ETA; and stamps `code_version` (`VERSION`), `git_rev`, and `run_id` into checkpoints and `matrix_summary_{strict341,diag491}.json`. |
| `scripts/run_all_a_to_z.sh`, `scripts/run_gpu_phases_4_to_6.sh`, `scripts/run_sharded.py` & `scripts/run_part{1..5}_*.sh` | Single-command A–Z remote GPU runner, live shard monitor, multi-machine split & local MPS orchestration | Flagship `run_all_a_to_z.sh` (one-command env/kernel setup + git auth precheck + cache unpack + fast Gate 0 + Step 0a/0b + Phases 4–6 + auto-9B on $\ge 22$ GB GPUs + auto Contingency R3 `M2_B512` + full W7 on `4B` & `SmolLM3-3B` + `allenai/IFBench_test` OOD check on `4B` + 3-seed Contingency R6 sampled `T=0.6` validation + Phase 7 5-table / 4-figure generation + LaTeX PDF build + anonymity audit + atomic git commit & push), `run_sharded.py`, `run_gpu_phases_4_to_6.sh`, and 5 part wrappers (`run_part1_worker_qwen4b.sh`–`run_part5_combine_analyze.sh`). Supports `--setup`, `--shards <N|auto>`, `--max-shards <N>`, `--workers-per-gpu <N|auto>`, `--shard-progress-sec <N>`, `--shard-log <mode>`, `--gpu <id[,id...]>`, `--auto-b512`/`--include-b512`, `--with-ifbench`/`--auto-ifbench`/`--no-ifbench`, `--ifbench-models`, `--with-r6`/`--auto-r6`/`--no-r6`, `--r6-seeds`, `--commit`, `--push`, `--no-push`, `--branch`, `--github-token`, `--strict-version-match`, and `--no-ledger` concurrent worker sync. |
| `scripts/run_gpu_qwen4.sh` | Turnkey Qwen 4 MoE (`Qwen/Qwen4-35B-A3B` / `FP8`) GPU runner | Runs full C-BARR evaluation, hybrid Gated DeltaNet + QSA indexer + PLE state surgery (`ext_deltanet_blend.py`), `M2-ZeroTok` / `M2-Adapt+State`, external baselines, OOD `IFBench` & `MATH-500`, hyper-connection-pooled Prefill MLP, and optional official Qwen4 sampling (`T=1.0, top_p=0.95`) with native FP8 loading, `--offload-ple-cpu` (20.5B PLE host-RAM offload), `--reasoning-effort {low,high,xhigh}`, and multi-GPU `device_map="auto"` composite slot sharding. |
| `scripts/log_experiment.py` & `EXPERIMENT_LOG.md` | Per-step & per-loop experiment ledger | Upserts anonymized `<!-- CBARR_RUN_START/END -->` blocks into `EXPERIMENT_LOG.md`, appends `code_version`/`results_seq` records to `outputs/experiment_history.jsonl`, renders `Code Version`/`Results Release` headers plus `Ver` columns & mismatch alerts in Calibration/Matrix/Phase-7 sections, detects CUDA GPUs and Apple Silicon MPS (`sysctl` chip, `recommended_max_memory`, live `bf16_native`), tracks live progress/timings/Gate-2/variants/W7 (`DeltaNetBlend`, `DeltaNetConvKV`, `DenseKVEvict`, `PrefillMLP`, `Stage2SolveFirst`, `IFBenchOOD`) & Section 8 Confirmatory/Appendix B summary, and pushes cleanly via transient `GIT_ASKPASS`. |
| `scripts/analyze_and_plot.py` | Phase 7 (W8) analysis, tables, vector PDF figures & paper digests | Runs Clean-446 sensitivity, 10k paired bootstrap CIs, pre-registered 4-pair confirmatory Holm-Bonferroni alongside 12-way exploratory Holm, exact $k/n$ + cross-backbone pooled `diag_341_strict`/`diag_491` mid-$p$ McNemar tests, CPU L2 regularization sensitivity ($C \in \{0.1, 0.25, 0.5, 1.0\}$), Conformal Risk & Oracle Efficiency audits, $K \in \{1, 4, 8, 16, 32\}$ probe-horizon ablations, Gates 4–6 & Contingency R1–R6 audit (with 3-seed R6 mean $\pm$ SD & `IFBench_test` OOD aggregation), end-to-end wall-clock latency/speedup checklists, and verbatim qualitative case-study mining (`outputs/PAPER_WRITING_DIGEST.md`, `outputs/PAPER_QUALITATIVE_EXAMPLES.md`), writes `version_audit` into `outputs/stats_summary.json`, and generates `outputs/paper_tables.tex`, `paper/tables/tab{1..5}_*.tex`, and `paper/figures/fig{1..4}_*.pdf`. |
| `scripts/ext_deltanet_blend.py` / `scripts/ext_prefill_mlp.py` / `scripts/compare_m2_v2.py` / `scripts/ext_ifbench_ood.py` | Workstream W7 extensions, Stage-2 replay & Appendix B OOD | Auto-sharded multi-GPU Gated DeltaNet `recurrent_states` + joint 1D `conv_states` (`--blend-conv-state`) blending and full-attention `<think>` KV eviction (`--evict-think-kv`) with early prompt-cache VRAM release on $E_{\text{hurt}}$; `.npz`-cached multi-head prefill MLP probe (`MultiHeadPrefillProbe`) ablation against Gate-1 regexes with `IFEval++`-style paraphrase stress evaluation; non-destructive Stage-2 `classic` vs.\ `solve_first` replay comparator (`compare_m2_v2.py`); and auto-sharded frozen `B0`/`B1b`/`M2` OOD generalization check on `allenai/IFBench_test` (`ext_ifbench_ood.py`, 300 prompts, 58 unseen constraints). |
| `scripts/check_anonymity.sh` | Double-blind submission linter | Verifies `\author{Anonymous Authors}` and checks `.tex`, `.bib`, and PDF metadata under `paper/` for PII/path leaks. |
| `scripts/run_smoke_test.py` | Phase 3 (W3) 12-item smoke test & Gate 3 verifier | Slices 2 items/slice into `outputs/smoke_12_<model>.jsonl` (plus `/tmp/smoke_12.jsonl` on mock CPU) and writes version-stamped `outputs/smoke_test_gate3_report.json`. |
| `tests/test_cbarr_preflight.py` & `tests/test_phases_4_to_7.py` | Offline CPU verification suite (54 tests total) | Covers 25/25 Gate-1 regex templates, capital-word/numeral disambiguation, CRGC conflict bridges, seeded `langdetect`, GSM8K multiline/check-block grading, D13–D16 invariants, Clean-446, 10k bootstrap, pre-registered 4-pair confirmatory Holm vs.\ 12-way exploratory Holm, pooled `diag_341_strict`+`diag_491` $k/n$ mid-$p$ tests, CPU L2 regularization sensitivity ($C \in \{0.1, 0.25, 0.5, 1.0\}$), Conformal Risk & Oracle efficiency bounds, Stage-1/Stage-2 KV/DeltaNet continuation parity, native probe $\to$ `B0` fusion and `calib_seed_only`, $K \in \{1, 4, 8, 16, 32\}$ horizon probes, standardized Gate-2 calibration + cost-aware $\tau^*$ + `M2_Prec`, `compare_m2_v2.py` Stage-2 replay, hardware dtype safety (CUDA + MPS BF16), device-safe Qwen3.5 fallback under mocked Triton/`fla`, MPS telemetry, fast kernel gating, high-contrast `logfmt` color dashboard/pill badges, dynamic micro-shard work-stealing (`--queue-mult`) & `--gpu-boost` L40 slot packing, self-healing `HF_HUB_DISABLE_XET` disk guard, `PAPER_WRITING_DIGEST.md` synthesis, all 6 notebooks AST validation, single-command `run_all_a_to_z.sh` with live shard monitor & error tailing (`run_sharded.py`), `_TokenizerOnlyEngine` & `--check-fully-cached` sharded fast-skip, tokenizer-only partial HF snapshot guard (`prewarm_hf_model_weights`), parallel 4-part & independent per-step (`--part w7/ifbench/r6/analyze`) bash workflows, `N=3` intra-model sharding parity vs 1 GPU, 2-part & 3-worker `--no-ledger` concurrent rebase-merge -> combiner `sync_results.py` integration, SemVer bump/`pre-push` hook + per-model `sync_seq` + Phase 7 `version_audit` mismatch detection, bare-remote `EXPERIMENT_LOG.md` push + table deduplication + code-only dirty detection, per-step `run_matrix.py` checkpoints, stage-aware `gpu_pool.py` worker sizing (VRAM/headroom, per-worker CUDA context cushion, bandwidth, utilization, CPUs & host RAM), `ext_deltanet_blend` caching/sharding/`--gpu-ids`/early-`cache_p`-free + `conv_states`/KV-eviction, `ext_prefill_mlp` `.npz` caching + `IFEval++` paraphrase stress, `ext_ifbench_ood.py` multi-shard/mock OOD evaluation, Contingency R3/R6 (multi-seed `--r6-seeds`) & Appendix B Table 5 / Figure 4 generation, LaTeX underscore escaping, and `paper/` anonymity. |
| `paper/main.tex`, `paper/neurips_2026.sty` & `paper/checklist.tex` | Complete NeurIPS 2026 double-blind manuscript, Appendices A–D & 16-item Paper Checklist | Official `neurips_2026` Main Track formatting ($\le 9$ pages main body + References + Appendices A–D + completed 16-item `checklist.tex`): integrates Proposition 1 + full proof, Algorithm 1, system schematic `fig0_cbarr_overview.pdf`, operational SLA framing (`OAA_250`), pre-registered 4-pair confirmatory Holm vs.\ 12-row exploratory comparisons, pooled `diag_341_strict`+`diag_491` $k/n$ tests, Figures 0–4, Tables 1–10 (including Appendix B OOD `IFBench` 7-domain breakdown, 3-seed R6, L2 sensitivity, wall-clock latency/compute footprint, asset licenses, and verbatim qualitative case studies), and verified BibTeX citations (`paper/references.bib`). |

---

## Running on Google Colab or Kaggle GPUs

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dolong2110/C-BARR/blob/master/notebooks/C_BARR_All_In_One.ipynb)

Choose either **4 Independent 1-Model Workers** (`1`–`4` in parallel -> `5`) or **All-In-One** (`All_In_One` by itself). Every GPU notebook also automatically shards each model across `N_ACTIVE_SHARDS = min(GPU_COUNT, MAX_SHARDS_PER_MODEL)` local GPUs (`MAX_SHARDS_PER_MODEL = 4`) and merges bit-for-bit before scoring:

- **Option A — 4 Independent Parallel GPU Workers + Step 5 Combiner**:
  1. **Launch `1`, `2`, `3`, `4` in parallel at the same time — none wait on each other** (each pushes strictly its own `outputs/<model>/*` folder + `run_manifest.json` with `--no-ledger`, so concurrent pushes auto-rebase with zero `EXPERIMENT_LOG.md` conflicts):
     - **Worker 1/4** — [notebooks/C_BARR_1_Worker_Qwen4B.ipynb](notebooks/C_BARR_1_Worker_Qwen4B.ipynb): Gate 0, Step 0a smoke, Step 0b calibration, `Qwen/Qwen3.5-4B` (`strict341 -> diag491`).
     - **Worker 2/4** — [notebooks/C_BARR_2_Worker_SmolLM3.ipynb](notebooks/C_BARR_2_Worker_SmolLM3.ipynb): `HuggingFaceTB/SmolLM3-3B` (`strict341 -> diag491`).
     - **Worker 3/4** — [notebooks/C_BARR_3_Worker_Qwen2B.ipynb](notebooks/C_BARR_3_Worker_Qwen2B.ipynb): `Qwen/Qwen3.5-2B` (`strict341`).
     - **Worker 4/4** — [notebooks/C_BARR_4_Worker_Qwen08B.ipynb](notebooks/C_BARR_4_Worker_Qwen08B.ipynb): `Qwen/Qwen3.5-0.8B` (`strict341`, plus `Qwen/Qwen3.5-9B` automatically if `VRAM >= 22 GB`).
  2. **Once Workers 1–4 finish, run Combiner Step 5** — [notebooks/C_BARR_5_Combine_Analyze.ipynb](notebooks/C_BARR_5_Combine_Analyze.ipynb) (runs on **CPU in ~2 min** unless `RUN_W7_EXTENSIONS = True`): Unpacks all worker caches (fails fast before Gate 0 if none exist yet), verifies code versions match across workers, runs combined **Phase 7** (`analyze_and_plot.py` + `check_anonymity.sh`), and pushes `stats_summary.json`, `paper_tables.tex`, anonymized PDFs, `outputs/RESULTS_VERSION`, and unified `EXPERIMENT_LOG.md`.
- **Option B — Single-Session All-In-One**:
  - [notebooks/C_BARR_All_In_One.ipynb](notebooks/C_BARR_All_In_One.ipynb): Combines everything end-to-end in one Colab Pro (`L4`/`A100`) or multi-GPU machine session.

Upload or import any notebook into **Google Colab** (Runtime -> GPU: `T4`, `L4`, or `A100`) or **Kaggle** (Accelerator: `GPU P100` or `GPU T4 x2`, Internet: **On**). Add `GITHUB_TOKEN` (fine-grained PAT with **Contents: Read and write**) as a Kaggle/Colab Secret so automated cross-session pushes to GitHub work cleanly.

Each 10-cell notebook automatically:
1. **Detects runtime, GPU count & precision (`cbarr-env-detect`)**: Selects `--dtype auto` (`float16` on `T4`/`P100`, `bfloat16` on `L4`/`A100`), computes `N_ACTIVE_SHARDS = min(GPU_COUNT, MAX_SHARDS_PER_MODEL)`, optionally mounts Google Drive on Colab so `OUT_DIR` caches survive disconnects, and routes `HF_HOME` to `/kaggle/temp/hf_cache` (or `/tmp/hf_cache`) so `/kaggle/working` stays under quota.
2. **Loads config & secrets (`cbarr-config`)**: Exposes model lists, `AUTO_PARALLEL_MULTI_GPU = True`, `MAX_SHARDS_PER_MODEL = 4`, `SYNC_RESULTS_TO_GITHUB = True`, `SYNC_INCLUDE_LEDGER`, `DTYPE`, training hyperparameters (`SEED`, `LAM_UTILITY`, `NORM_TOKENS`, `LOGREG_C`, `TAU_MIN`, `TAU_MAX`, `TAU_STEPS`), `CHECKPOINT_EVERY_ITEMS = 150`, `RECORD_EXPERIMENT_LOG = True`, `AUTO_PUSH_RESULTS_TO_GITHUB = True`, plus optional secrets `HF_TOKEN` and `GITHUB_TOKEN`.
3. **Safely syncs repo, checks notebook version & installs fast kernels (`cbarr-clone-install`)**: Clones or rebases (`git checkout -- outputs/smoke_test_gate3_report.json` + `git pull --rebase --autostash`), fails fast if the open `.ipynb` was retired/outdated (`STRICT_NOTEBOOK_VERSION_MATCH = True`), installs missing runtime deps without overwriting container PyTorch, and runs `scripts/setup_fast_kernels.py --mode auto --report-json ...` for Triton/CUDA `fla` + `causal-conv1d` (falling back safely to PyTorch if unavailable or P100 `sm_60`).
4. **Downloads/verifies data & unpacks prior results (`cbarr-download-data`)**: Verifies frozen JSONL splits against `data/manifest_sha256.json`, unpacks any pushed `outputs/*/*.jsonl.gz` into `OUT_DIR` when `UNPACK_SYNCED_RESULTS_ON_START = True`, and warms HF tokenizers.
5. **Executes `N`-GPU sharded stages with live highlighted logs (`cbarr-gate0-smoke` through `cbarr-scale-w7`)**: Shards each model cleanly across `CUDA_VISIBLE_DEVICES=0..N-1` using `run_and_tee()`, merges deterministically with `--merge-shards`, updates `EXPERIMENT_LOG.md` locally or remotely (`SYNC_INCLUDE_LEDGER`), and pushes compact caches via `scripts/sync_results.py` (`--no-ledger` for concurrent workers).
6. **Analyzes, combines & exports bundle (`cbarr-analyze-export`)**: Verifies all expected worker models are present, runs `analyze_and_plot.py` and `check_anonymity.sh`, prints Gate-4 metrics, pushes unified artifacts + `EXPERIMENT_LOG.md` to GitHub, and packages the session's zip bundle.
7. **Tracks & matches versions end-to-end (`VERSION` + `run_manifest.json` + `RESULTS_VERSION`)**: Every code update increments `VERSION` (checked on push by `.githooks/pre-push` via `python scripts/versioning.py bump`); every model sync increments only its own disjoint `outputs/<model>/run_manifest.json` (`sync_seq`, `result_version = v{code_version}+m{sync_seq}`) while combiner pushes increment `outputs/RESULTS_VERSION`, and unpack/Phase-7 `version_audit` (`--strict-version-match`) flags any code-version mismatch across separately trained workers.

---

## Execution Playbook (Local & Lab GPUs)

### Phase 1 (W1): Workspace Provisioning & Pre-Flight Verification
```bash
bash scripts/setup_env.sh
python -m unittest discover -s tests -v
```
*(Optional on modern GPUs if running outside `setup_env.sh`: `python scripts/setup_fast_kernels.py --mode auto`)*

### Phase 2 (W2): Deterministic Split Freezing & Integrity Check
```bash
python data/freeze_datasets.py && chmod 444 data/*.jsonl data/manifest_sha256.json
```

### Phase 3 (W3): End-to-End 12-Example Pipeline Smoke Test
```bash
# Deterministic offline CPU smoke test + Gate 3 verification
python scripts/run_smoke_test.py

# On GPU/MPS host with cached Qwen/Qwen3.5-4B, SmolLM3-3B, or single-model Qwen/Qwen3.5-0.8B:
python scripts/run_smoke_test.py --live-gpu
python scripts/run_smoke_test.py --live-gpu --models Qwen/Qwen3.5-0.8B --device auto
```

### Phases 4–7 (W4–W8): Lab GPU & Local MPS Orchestration

#### Recommended Single-Command A–Z Remote GPU Run (`run_all_a_to_z.sh` — ALL 8 Models + Qwen 4)
```bash
# Does EVERYTHING from A-Z on a multi-GPU server (e.g., laozhi 8x L40) in ONE command:
#   Stage 1/5: Base A-Z (Qwen3.5 0.8B/2B/4B/9B + SmolLM3-3B + W7 + B512 + IFBench-4B + R6-4B)
#   Stage 2/5: Spotlight Upgrades (M2-ZeroTok/M2-Adapt, SmolLM3 IFBench + R6, MATH-500)
#   Stage 3/5: Reviewer Ablations (Qwen3-4B same-family dense + s1_250 & PromptRep)
#   Stage 4/5: Spotlight v0.7 (v0.7 ZeroTok/Adapt+State, 3-anchor symmetry, LLM-para MLP, Nemotron-Nano-9B-v2)
#   Stage 5/5: Qwen 4 Suite (Qwen/Qwen4-35B-A3B-FP8 + DeltaNet/QSA/PLE surgery + official sampling + unified Phase 7)
# Auto-detects ~/maplecg_nfs/.cbarr_hf_cache on laozhi when HF_HOME is unset.
GITHUB_TOKEN="<your_github_pat>" CBARR_COLOR=1 bash scripts/run_all_a_to_z.sh --gpu-boost --push

# Common options:
bash scripts/run_all_a_to_z.sh --gpu-boost --no-push                    # commit locally without pushing
bash scripts/run_all_a_to_z.sh --gpu-boost --offload-ple-cpu --push     # 1-GPU/worker Qwen4 FP8 on 48GB L40s
bash scripts/run_all_a_to_z.sh --gpu-boost --qwen4-bf16 --push          # use full BF16 Qwen/Qwen4-35B-A3B
bash scripts/run_all_a_to_z.sh --gpu 0,1,2,3 --no-push                  # pin specific GPU IDs
bash scripts/run_all_a_to_z.sh --base-only --no-push                    # Stage 1 only (original 5 models)
```

#### Parallel 4-Worker Split + Step 5 Combiner (Multi-Machine or Per-GPU Shell Orchestration)
```bash
# Run Parts 1, 2, 3, 4 in parallel on 4 machines/VMs (with --push) OR pinned to GPUs 0/1/2/3:
bash scripts/run_part1_worker_qwen4b.sh --shards auto --push     # Worker 1: Gate 0 + Calib + 4B
bash scripts/run_part2_worker_smollm3.sh --shards auto --push    # Worker 2: SmolLM3-3B
bash scripts/run_part3_worker_qwen2b.sh --shards auto --push     # Worker 3: Qwen3.5-2B
bash scripts/run_part4_worker_qwen08b.sh --shards auto --push    # Worker 4: Qwen3.5-0.8B (+ --with-9b)

# After Parts 1–4 finish, run Part 5 on CPU (unpack + version audit + Phase 7 + unified ledger):
bash scripts/run_part5_combine_analyze.sh --strict-version-match --push
```
*(When running all 4 workers in parallel inside the **same local clone**, omit `--push` on Parts 1–4 to avoid local `.git/index.lock` races and pass `--push` on Part 5 only; across separate VMs/clones, `--push` on Parts 1–4 pushes disjoint `outputs/<model>/*` folders safely with `--no-ledger`.)*

#### Qwen 4 (`Qwen/Qwen4-35B-A3B` & `Qwen/Qwen4-35B-A3B-FP8`, requires `transformers>=5.20.0`)
```bash
# Default FP8 checkpoint (~62 GiB VRAM: 1x80GB H100 or auto-sharded 2x48GB L40 via device_map="auto")
bash scripts/run_gpu_qwen4.sh

# Offload Qwen4's 20.5B Per-Layer N-gram Embedding (PLE) table to host RAM (~41 GiB VRAM -> 1 worker per 48GB L40)
bash scripts/run_gpu_qwen4.sh --offload-ple-cpu --gpu 0,1,2,3

# Full BF16 checkpoint (~116 GiB VRAM: 1x141GB H200 / 2x80GB H100) + low/high/xhigh reasoning effort or official sampling
bash scripts/run_gpu_qwen4.sh --bf16 --gpu 0,1 --reasoning-effort high --with-sampling

# Offline CPU mock check of the full Qwen 4 pipeline
bash scripts/run_gpu_qwen4.sh --mock --out-dir /tmp/cbarr_qwen4_mock
```

#### Local Apple Silicon (MPS) Single-Model Run
```bash
# Run a single cached model locally on Apple Silicon (auto-selects mps + native bfloat16 when supported):
bash scripts/run_gpu_phases_4_to_6.sh --device auto --models Qwen/Qwen3.5-0.8B --strict-only --offline
```
> **Hardware guidance**: On 16 GB Apple Silicon Macs (e.g., M5 with ~11.8 GB recommended MPS working set and PyTorch fallback without CUDA `fla`/`causal-conv1d`), `Qwen/Qwen3.5-0.8B` (~1.5 GB) and `2B` (~4 GB) fit comfortably for smoke tests and single-model runs, whereas full multi-model (`4B` + `3B` + `0.8B` + `2B` + `9B`) sweeps are substantially faster on Colab/Kaggle/cloud CUDA GPUs.

Key flags for `scripts/run_all_a_to_z.sh` & `scripts/run_gpu_phases_4_to_6.sh`:
- `--part <all|1|2|3|4|5|combine>` / `--shards <N|auto>` / `--max-shards <N>` / `--workers-per-gpu <N|auto>` / `--wait-gpu-min <N>` / `--stage-retries <N>` / `--shard-progress-sec <N>` / `--shard-log <auto|all|milestones|off>`: Select full A–Z run, one of the 4 independent parallel workers, or the Step 5 combiner; configure intra-model GPU sharding via live `nvidia-smi` free-VRAM + utilization inspection (`scripts/gpu_pool.py` skips occupied GPUs on shared servers, sizes `1–4` workers/GPU across stage-aware free VRAM, model HBM-bandwidth saturation, live SM utilization, and host CPU budget, waits up to `--wait-gpu-min`, default `60`m, if all GPUs are temporarily busy, and automatically harvests partial shards & retries mid-stage OOMs up to `--stage-retries`, default `2`); and stream live GPU 0 + milestone logs plus periodic per-GPU progress tables every `<N>` seconds (default `20`s; `0` disables).
- `--setup` / `--setup-mode <auto|on|off>` / `--no-setup` / `--allow-kernel-source-build`: Provision missing packages (including `jinja2>=3.1.6`), prebuilt fast DeltaNet kernels (wheel-first by default), IFEval, NLTK, and frozen dataset splits cleanly while preserving container PyTorch ($\ge 2.6$).
- `--hf-home <dir>` / `--prune-hf-cache-below-gb <N>`: Override Hugging Face cache directory or auto-prune finished model weights between stages when free disk drops below `<N>` GB (default `25`; `0` disables).
- `--gpu <id[,id...]>` / `--device <auto|cuda|mps|cpu>` / `--dtype <auto|bf16|fp16|fp32>`: Optionally restrict the candidate CUDA GPU pool (live free-VRAM checks still apply; omit `--gpu` on shared servers to let `gpu_pool.py` dynamically scan all physical GPUs before each stage), select backend (`auto` picks CUDA -> MPS -> CPU), and select precision (`auto` picks `bfloat16` on Ampere/Ada/Hopper `sm >= 80` and BF16-capable Apple Silicon MPS, or `float16` on `T4`/`P100`).
- `--models "<space-separated list>"` / `--model <id>` / `--data-dir <dir>`: Override the default model list or frozen data directory (e.g., `--models Qwen/Qwen3.5-0.8B`).
- `--calibrate-only` / `--strict-only` / `--offline` / `--strict-version-match`: Run only Phase 4 calibration, run only strict341, force offline HF cache loading, or fail Part 5/Phase 7 if worker code versions mismatch.
- `--commit` / `--commit-only` / `--push` / `--no-push` / `--branch <name>` / `--github-token <PAT>` / `--git-name` / `--git-email`: Commit compact caches (`*.jsonl.gz`), summaries, tables, figures, `RESULTS_VERSION`, and `EXPERIMENT_LOG.md` locally (`--commit`), and/or push atomically to GitHub (`--push`).
- `--checkpoint-every <N>`: Mid-`eval_450` checkpoint interval in newly evaluated items (default `150` on GPU, `0` on `--mock` and parallel workers).
- `--with-9b` / `--auto-9b` / `--no-9b`, `--with-w7` / `--no-w7`, `--with-ifbench` / `--auto-ifbench` / `--no-ifbench`, `--ifbench-models "<list>"`, `--with-r6` / `--auto-r6` / `--no-r6`, `--r6-models "<list>"`, `--r6-seeds "<list>"`, `--part <all|1..5|combine|w7|ifbench|r6|analyze>`, `--include-b512` / `--auto-b512` / `--no-b512`, `--skip-smoke`, `--skip-preflight`, `--full-preflight`, `--unpack`/`--no-unpack`: Run full A–Z or independent modular stages (each updating Phase 7 tables, figures, and ledger), control `9B` scale sweep, W7 extensions, `IFBench_test` OOD check, 3-seed R6 sampled validation (`T=0.6`, default seeds `42 43 44`), Contingency R3 `B=512`, smoke/preflight, and cache unpacking.
- `--seed 42 --lam-utility 0.05 --norm-tokens 250.0 --reg-c 1.0 --tau-min 0.15 --tau-max 0.85 --tau-steps 29`: Override calibration hyperparameters (logged into `EXPERIMENT_LOG.md`).
- `--mock`: Run full offline CPU orchestration without touching the repository-tracked `EXPERIMENT_LOG.md` when `--out-dir` is redirected:
  ```bash
  bash scripts/run_gpu_phases_4_to_6.sh --mock --out-dir /tmp/cbarr_mock --fig-dir /tmp/cbarr_figs --exp-log /tmp/cbarr_exp.md
  ```

#### Manual Per-Stage Execution
```bash
python scripts/run_matrix.py --model Qwen/Qwen3.5-4B --calibrate-only
python scripts/run_matrix.py --model Qwen/Qwen3.5-4B --strict-diag --step-checkpoint-every 150 --exp-log EXPERIMENT_LOG.md --git-push
python scripts/run_matrix.py --model Qwen/Qwen3.5-4B --step-checkpoint-every 150 --exp-log EXPERIMENT_LOG.md --git-push
python scripts/run_matrix.py --model HuggingFaceTB/SmolLM3-3B --strict-diag
python scripts/run_matrix.py --model HuggingFaceTB/SmolLM3-3B

for MODEL in Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B Qwen/Qwen3.5-9B; do
  python scripts/run_matrix.py --model "${MODEL}" --strict-diag
done

python scripts/analyze_and_plot.py
bash scripts/check_anonymity.sh
```

### Logging & GitHub Sync Summary
- **Tracked in Git**: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) receives sanitized per-step/per-loop tables, hyperparameters, hardware/kernel metadata, timings, and Gate-4 audit summaries.
- **Kept Local / Gitignored (`.gitignore`)**: Per-item caches (`outputs/*/*_cache.jsonl`), full raw console logs (`outputs/logs/cbarr_<RUN_ID>.log`), per-stage timing streams (`outputs/logs/timings_<RUN_ID>.jsonl`), and append-only JSONL run history (`outputs/experiment_history.jsonl`).
