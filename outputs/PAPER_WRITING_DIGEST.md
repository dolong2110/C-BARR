# C-BARR Final Paper-Writing Statistical & Mechanistic Digest

- **Analyzer Code Version**: `v0.8.9` (`635cadd-dirty`)
- **Evaluated Backbones (8)**: `HuggingFaceTB/SmolLM3-3B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B`, `Qwen/Qwen4-35B-A3B-FP8`, `nvidia/NVIDIA-Nemotron-Nano-9B-v2`
- **Bootstrap Resamples**: `n_boot=10000` (`seed=42`)

## 1. Cross-Backbone Headline Accuracy, Efficiency & Pathology (`N=450`)

| Model | B0 Macro (Tok) | B1b Macro (Tok, Loop%, Exh%) | M2 Macro (Tok, Loop%, Spill%) | M2_Prec Macro (IF-Prec) | M2_B512 Macro | Oracle_UB Macro | Tok Sav.% | Delta Macro vs B1b [95% CI] | Clean-446 Max Delta | Gate 4 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Qwen/Qwen3.5-0.8B` | 52.8% (346t) | 2.7% (1997t, 96.4%, 96.0%) | **53.6%** (436t, 16.7%, 0.00%) | 56.1% (71.7%) | -- | 73.4% | 78.2% | +50.9 [+45.8, +56.1] pp | 0.24 pp | PASS |
| `Qwen/Qwen3.5-2B` | 67.7% (333t) | 13.7% (1879t, 82.4%, 80.2%) | **69.6%** (382t, 7.6%, 0.22%) | 69.6% (75.0%) | -- | 87.2% | 79.7% | +55.9 [+50.6, +61.2] pp | 0.08 pp | PASS |
| `Qwen/Qwen3.5-4B` | 84.1% (312t) | 30.2% (1735t, 58.4%, 63.8%) | **84.6%** (360t, 2.7%, 0.22%) | 85.4% (91.7%) | 86.1% | 94.2% | 79.2% | +54.3 [+49.2, +59.3] pp | 0.36 pp | PASS |
| `Qwen/Qwen3.5-9B` | 87.5% (310t) | 38.3% (1668t, 51.3%, 53.1%) | **86.0%** (380t, 2.4%, 0.22%) | 86.3% (88.3%) | -- | 93.9% | 77.2% | +47.7 [+42.4, +52.9] pp | 0.40 pp | PASS |
| `Qwen/Qwen4-35B-A3B-FP8` | 82.0% (234t) | 75.7% (584t, 6.9%, 5.3%) | **82.2%** (334t, 1.1%, 0.00%) | 82.4% (85.0%) | 83.9% | 95.1% | 42.9% | +6.5 [+2.1, +11.0] pp | 0.24 pp | PASS |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | 74.8% (191t) | 60.8% (828t, 21.1%, 16.7%) | **72.6%** (231t, 3.3%, 0.22%) | 72.9% (63.3%) | 73.7% | 80.3% | 72.1% | +11.8 [+7.6, +16.2] pp | 0.16 pp | PASS |
| `Qwen/Qwen3-4B` | 82.3% (279t) | 69.6% (1271t, 51.1%, 16.2%) | **82.3%** (344t, 4.7%, 0.22%) | 82.8% (93.3%) | 84.4% | 91.4% | 73.0% | +12.7 [+8.4, +17.0] pp | 0.36 pp | PASS |
| `HuggingFaceTB/SmolLM3-3B` | 67.2% (249t) | 69.4% (977t, 32.0%, 11.3%) | **68.5%** (371t, 9.6%, 0.22%) | 69.9% (83.3%) | 67.9% | 88.2% | 62.0% | -0.9 [-5.7, +3.7] pp | 0.48 pp | PARITY/CHECK |

## 2. Pre-Registered 4-Pair Confirmatory Holm-Bonferroni (`M2` vs. `B1b, B0, B2a, M1c`)

| Model | Comparison | Wins (`M2` / Base) | Delta Macro [95% CI] | Delta U_0.05 [95% CI] | Tok Sav.% | `p_exact` | `p_holm_4` (exact / mid-p) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Qwen/Qwen3.5-0.8B` | `M2_vs_B1b` | 237 / 2 | +50.9 [+45.8, +56.1] pp | +83.4 [+78.5, +88.4] pp | +78.2% | 6.49e-68 | 2.6e-67 / 1.31e-67 |
| `Qwen/Qwen3.5-0.8B` | `M2_vs_B0` | 23 / 23 | +0.8 [-3.8, +5.4] pp | -1.8 [-4.9, +1.3] pp | -26.1% | 1 | 1 / 1 |
| `Qwen/Qwen3.5-0.8B` | `M2_vs_B2a` | 112 / 51 | +15.2 [+9.4, +21.0] pp | +10.8 [+5.4, +16.2] pp | -46.9% | 2.01e-06 | 4.01e-06 / 2.89e-06 |
| `Qwen/Qwen3.5-0.8B` | `M2_vs_M1c` | 73 / 0 | +21.7 [+17.6, +26.0] pp | +24.8 [+20.6, +29.3] pp | +49.7% | 2.12e-22 | 6.35e-22 / 3.18e-22 |
| `Qwen/Qwen3.5-2B` | `M2_vs_B1b` | 242 / 5 | +55.9 [+50.6, +61.2] pp | +82.6 [+77.4, +87.9] pp | +79.7% | 6.64e-65 | 2.66e-64 / 1.36e-64 |
| `Qwen/Qwen3.5-2B` | `M2_vs_B0` | 12 / 7 | +1.9 [-1.1, +5.0] pp | +0.1 [-1.8, +2.0] pp | -14.8% | 0.359 | 0.359 / 0.263 |
| `Qwen/Qwen3.5-2B` | `M2_vs_B2a` | 65 / 41 | +8.6 [+3.6, +13.6] pp | +5.3 [+0.8, +9.9] pp | +0.1% | 0.025 | 0.05 / 0.0398 |
| `Qwen/Qwen3.5-2B` | `M2_vs_M1c` | 58 / 0 | +19.8 [+16.1, +23.6] pp | +18.3 [+14.5, +22.4] pp | +41.7% | 6.94e-18 | 2.08e-17 / 1.04e-17 |
| `Qwen/Qwen3.5-4B` | `M2_vs_B1b` | 226 / 3 | +54.3 [+49.2, +59.3] pp | +77.0 [+71.6, +82.4] pp | +79.2% | 4.64e-63 | 1.86e-62 / 9.4e-63 |
| `Qwen/Qwen3.5-4B` | `M2_vs_B0` | 6 / 5 | +0.4 [-2.2, +3.1] pp | -0.7 [-2.2, +0.7] pp | -15.5% | 1 | 1 / 1 |
| `Qwen/Qwen3.5-4B` | `M2_vs_B2a` | 32 / 28 | +2.2 [-2.3, +6.6] pp | -0.1 [-3.6, +3.3] pp | -16.2% | 0.699 | 1 / 1 |
| `Qwen/Qwen3.5-4B` | `M2_vs_M1c` | 66 / 0 | +22.4 [+18.6, +26.1] pp | +21.1 [+17.0, +25.3] pp | +47.0% | 2.71e-20 | 8.13e-20 / 4.07e-20 |
| `Qwen/Qwen3.5-9B` | `M2_vs_B1b` | 194 / 5 | +47.7 [+42.4, +52.9] pp | +67.8 [+62.5, +73.2] pp | +77.2% | 6.32e-51 | 2.53e-50 / 1.3e-50 |
| `Qwen/Qwen3.5-9B` | `M2_vs_B0` | 16 / 20 | -1.5 [-4.5, +1.4] pp | -2.3 [-5.0, +0.4] pp | -22.5% | 0.618 | 0.618 / 0.511 |
| `Qwen/Qwen3.5-9B` | `M2_vs_B2a` | 52 / 24 | +7.6 [+3.1, +12.1] pp | +3.8 [-0.1, +7.5] pp | -48.1% | 0.00176 | 0.00352 / 0.00253 |
| `Qwen/Qwen3.5-9B` | `M2_vs_M1c` | 106 / 3 | +27.2 [+23.0, +31.4] pp | +36.5 [+31.7, +41.5] pp | +64.3% | 6.65e-28 | 2e-27 / 1.03e-27 |
| `Qwen/Qwen4-35B-A3B-FP8` | `M2_vs_B1b` | 43 / 26 | +6.5 [+2.1, +11.0] pp | +8.8 [+5.0, +12.7] pp | +42.9% | 0.0533 | 0.213 / 0.166 |
| `Qwen/Qwen4-35B-A3B-FP8` | `M2_vs_B0` | 23 / 21 | +0.2 [-3.5, +3.9] pp | -1.6 [-4.4, +1.4] pp | -42.8% | 0.88 | 0.946 / 0.766 |
| `Qwen/Qwen4-35B-A3B-FP8` | `M2_vs_B2a` | 26 / 41 | -3.4 [-8.1, +1.2] pp | -5.2 [-8.7, -1.6] pp | -37.9% | 0.0864 | 0.259 / 0.204 |
| `Qwen/Qwen4-35B-A3B-FP8` | `M2_vs_M1c` | 18 / 13 | +3.3 [-0.1, +6.8] pp | +3.7 [+1.1, +6.4] pp | +28.3% | 0.473 | 0.946 / 0.754 |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | `M2_vs_B1b` | 55 / 21 | +11.8 [+7.6, +16.2] pp | +19.5 [+15.7, +23.2] pp | +72.1% | 0.000121 | 0.000241 / 0.000164 |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | `M2_vs_B0` | 1 / 7 | -2.2 [-4.3, -0.4] pp | -2.1 [-3.5, -0.9] pp | -21.0% | 0.0703 | 0.0703 / 0.0391 |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | `M2_vs_B2a` | 111 / 11 | +24.7 [+19.9, +29.7] pp | +19.7 [+15.4, +23.9] pp | -119.7% | 5.85e-22 | 2.34e-21 / 1.28e-21 |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | `M2_vs_M1c` | 22 / 2 | +7.8 [+4.6, +11.3] pp | +5.4 [+3.4, +7.5] pp | +16.7% | 3.59e-05 | 0.000108 / 5.83e-05 |
| `Qwen/Qwen3-4B` | `M2_vs_B1b` | 79 / 15 | +12.7 [+8.4, +17.0] pp | +32.8 [+28.4, +37.2] pp | +73.0% | 1.15e-11 | 4.6e-11 / 2.73e-11 |
| `Qwen/Qwen3-4B` | `M2_vs_B0` | 10 / 11 | +0.0 [-3.2, +3.1] pp | -1.5 [-3.6, +0.4] pp | -23.2% | 1 | 1 / 0.832 |
| `Qwen/Qwen3-4B` | `M2_vs_B2a` | 59 / 28 | +8.1 [+3.2, +12.9] pp | +3.4 [-0.7, +7.3] pp | -104.3% | 0.00117 | 0.00351 / 0.00254 |
| `Qwen/Qwen3-4B` | `M2_vs_M1c` | 16 / 6 | +2.8 [-0.3, +6.0] pp | +5.9 [+3.5, +8.4] pp | +34.8% | 0.0525 | 0.105 / 0.0694 |
| `HuggingFaceTB/SmolLM3-3B` | `M2_vs_B1b` | 40 / 47 | -0.9 [-5.7, +3.7] pp | +10.6 [+6.1, +15.0] pp | +62.0% | 0.52 | 0.961 / 0.817 |
| `HuggingFaceTB/SmolLM3-3B` | `M2_vs_B0` | 30 / 19 | +1.3 [-2.7, +5.2] pp | -0.0 [-3.2, +3.0] pp | -49.2% | 0.152 | 0.61 / 0.476 |
| `HuggingFaceTB/SmolLM3-3B` | `M2_vs_B2a` | 46 / 36 | +2.9 [-2.0, +7.7] pp | +0.1 [-3.9, +4.0] pp | -39.5% | 0.32 | 0.961 / 0.817 |
| `HuggingFaceTB/SmolLM3-3B` | `M2_vs_M1c` | 24 / 17 | +1.9 [-1.6, +5.5] pp | +6.7 [+3.6, +9.8] pp | +40.7% | 0.349 | 0.961 / 0.817 |

## 3. Proposition 1 Conformal Degradation Risk & Hindsight `Oracle_UB` Retention

| Model | Dev Deg. vs B1b | CRC Bound | Hoeffding UCB (`M=29`) | Eval Deg. vs B1b (`k/450`) | Eval Deg. vs B0 (`k/450`) | Within Bounds | Oracle Macro Ret.% | Tok Ratio vs Oracle |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Qwen/Qwen3.5-0.8B` | 0.0% | 1.6% | 23.0% | 0.44% (2/450) | 5.11% (23/450) | CRC=True, Hoef=True | 73.1% | 1.29x |
| `Qwen/Qwen3.5-2B` | 0.0% | 1.6% | 23.0% | 1.11% (5/450) | 1.56% (7/450) | CRC=True, Hoef=True | 79.8% | 1.24x |
| `Qwen/Qwen3.5-4B` | 1.7% | 3.3% | 24.7% | 0.67% (3/450) | 1.11% (5/450) | CRC=True, Hoef=True | 89.7% | 1.20x |
| `Qwen/Qwen3.5-9B` | 1.7% | 3.3% | 24.7% | 1.11% (5/450) | 4.44% (20/450) | CRC=True, Hoef=True | 91.5% | 1.30x |
| `Qwen/Qwen4-35B-A3B-FP8` | 3.3% | 4.9% | 26.4% | 5.78% (26/450) | 4.67% (21/450) | CRC=False, Hoef=True | 86.4% | 1.42x |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | 3.3% | 4.9% | 26.4% | 4.67% (21/450) | 1.56% (7/450) | CRC=True, Hoef=True | 90.4% | 1.16x |
| `Qwen/Qwen3-4B` | 0.0% | 1.6% | 23.0% | 3.33% (15/450) | 2.44% (11/450) | CRC=False, Hoef=True | 90.0% | 1.21x |
| `HuggingFaceTB/SmolLM3-3B` | 11.7% | 13.1% | 34.7% | 10.44% (47/450) | 4.22% (19/450) | CRC=True, Hoef=True | 77.7% | 1.29x |

## 4. Section 6 Counterfactual Controls & Pooled Exact `k/n` Audit

### Strict Disjoint Pool (`diag_341_strict`)
| Stratum | Models | `A1_strip` (`k/n`) | `B2a_post` (`k/n`, 95% CI) | `B1_pre` (`k/n`) | `B2b_raw` (`k/n`) | `A2_swap` (`k/n`) | `B3_cut` (`k/n`) | `p_midp(B2a vs B1b)` | `p_midp(B2a vs A1)` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `deltanet_models` | 4 | 100.0% (854/854) | **90.3%** (771/854, [88.1, 92.1]) | 88.8% (758/854) | 47.9% (409/854) | 64.9% (554/854) | 83.0% (709/854) | 8.05e-233 | 1.03e-25 |
| `dense_models` | 2 | 100.0% (99/99) | **70.7%** (70/99, [61.1, 78.8]) | 65.7% (65/99) | 35.4% (35/99) | 63.6% (63/99) | 64.6% (64/99) | 8.47e-22 | 1.86e-09 |
| `all_models` | 8 | 100.0% (1103/1103) | **86.8%** (957/1103, [84.6, 88.6]) | 85.1% (939/1103) | 45.8% (505/1103) | 66.4% (732/1103) | 81.1% (894/1103) | 8.21e-289 | 1.12e-44 |

### Full Calibration-Disjoint Pool (`diag_491`)
| Stratum | Models | `A1_strip` (`k/n`) | `B2a_post` (`k/n`, 95% CI) | `B1_pre` (`k/n`) | `B2b_raw` (`k/n`) | `A2_swap` (`k/n`) | `B3_cut` (`k/n`) | `p_midp(B2a vs B1b)` | `p_midp(B2a vs A1)` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `deltanet_models` | 1 | 100.0% (336/336) | **96.1%** (323/336, [93.5, 97.7]) | 95.5% (321/336) | 49.4% (166/336) | 70.2% (236/336) | 86.3% (290/336) | 5.85e-98 | 0.000122 |
| `dense_models` | 2 | 100.0% (137/137) | **70.1%** (96/137, [61.9, 77.1]) | 65.0% (89/137) | 35.8% (49/137) | 67.9% (93/137) | 67.2% (92/137) | 1.26e-29 | 4.55e-13 |
| `all_models` | 5 | 100.0% (688/688) | **85.9%** (591/688, [83.1, 88.3]) | 83.9% (577/688) | 44.8% (308/688) | 72.2% (497/688) | 81.1% (558/688) | 1.23e-178 | 6.31e-30 |

## 5. Gate-2 Probe Horizon Ablation (`K in {1, 4, 8, 16, 32}`)

| Model | `K=1` Macro / U_0.05 (Tok) | `K=4` Macro / U_0.05 (Tok) | `K=8` Macro / U_0.05 (Tok) | `K=16` Macro / U_0.05 (Tok) | `K=32` Macro / U_0.05 (Tok) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Qwen/Qwen3.5-0.8B` | 55.4% / 49.4% (429t) | 54.1% / 47.4% (439t) | 54.9% / 48.4% (435t) | 55.4% / 49.4% (428t) | 53.6% / 47.5% (436t) |
| `Qwen/Qwen3.5-2B` | 69.8% / 63.4% (410t) | 69.6% / 63.7% (381t) | 69.6% / 63.7% (381t) | 70.3% / 63.9% (403t) | 69.6% / 63.7% (382t) |
| `Qwen/Qwen3.5-4B` | 84.7% / 78.0% (356t) | 84.4% / 77.5% (369t) | 84.7% / 78.0% (356t) | 84.5% / 78.0% (358t) | 84.6% / 77.7% (360t) |
| `Qwen/Qwen3.5-9B` | 85.2% / 77.5% (382t) | 85.8% / 78.1% (385t) | 85.3% / 78.0% (379t) | 85.7% / 77.9% (382t) | 86.0% / 78.4% (380t) |
| `Qwen/Qwen4-35B-A3B-FP8` | 82.2% / 76.8% (292t) | 81.2% / 75.7% (301t) | 82.7% / 77.1% (291t) | 82.7% / 77.4% (309t) | 82.2% / 76.2% (334t) |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | 72.6% / 72.3% (231t) | 72.6% / 72.3% (231t) | 72.6% / 72.3% (231t) | 72.6% / 72.3% (232t) | 72.6% / 72.3% (231t) |
| `Qwen/Qwen3-4B` | 82.6% / 75.3% (355t) | 82.6% / 75.4% (352t) | 82.7% / 75.4% (354t) | 82.8% / 76.4% (324t) | 82.3% / 75.1% (344t) |
| `HuggingFaceTB/SmolLM3-3B` | 68.4% / 64.9% (366t) | 68.3% / 64.4% (358t) | 67.2% / 63.5% (335t) | 67.2% / 63.4% (331t) | 68.5% / 64.6% (371t) |

## 6. Workstream W7 Mechanistic Extensions & Paraphrase Probe

### `HuggingFaceTB/SmolLM3-3B`
- **Dense Softmax `<think>` KV Cache Eviction (`alpha=0`)** (`n=80`): `alpha=0.00`: **86.2%** (Inhib=94.9%, Struct=86.0%)
- **Prefill MLP Probe (`layer_-1`, `tau=0.850`)**: Eval Macro=66.8%, OAA_250=69.6%, U_0.05=63.4%, Tok=308 | Canonical Prec F1: Regex=86.0% vs MLP=81.5% | `IFEval++` Paraphrase Prec F1 (Rec): Regex=78.9% (69.0%) vs **MLP=82.2% (87.4%)**
- **Stage-2 Completion Bridge Replay (`replayed=139`)**: Classic Macro=68.5% (OAA_250=72.0%) vs SolveFirst Macro=67.0% (OAA_250=69.6%)
- **End-to-End State & Regime-Adaptive C-BARR**: `M2_ZeroTok` Macro=69.1% (OAA_250=72.2%, 360t) | **`M2_Adapt` Macro=77.2%** (531t, vs B1b `+7.7pp` `p=0.00337`, vs B0 `+10.0pp` `p=3.8e-06`)
- **Published External Baselines (`eval_450`)**: `S1_B250`=72.6% (500t, 14.96s, M2 Δ=`-4.1pp` `p=0.0128`) | `PromptRep_B0`=68.5% (256t, 9.64s, M2 Δ=`+0.0pp` `p=0.169`) | `PromptRep_B250`=73.6% (500t, 18.58s, M2 Δ=`-5.1pp` `p=0.022`)
- **MATH-500 Hard Reasoning (`N=200`, Levels 1-5)**: B0=74.5% (459t) | B1b=61.5% (1657t, exh=35.5%) | M2_250=76.0% (729t) | **M2_Adapt=76.0%** (L1-2=90.0%, L4-5=58.8%, 1377t)

### `Qwen/Qwen3-4B`
- **Dense Softmax `<think>` KV Cache Eviction (`alpha=0`)** (`n=57`): `alpha=0.00`: **93.0%** (Inhib=92.9%, Struct=100.0%)
- **Prefill MLP Probe (`layer_-1`, `tau=0.850`)**: Eval Macro=82.8%, OAA_250=82.9%, U_0.05=76.4%, Tok=325 | Canonical Prec F1: Regex=86.0% vs MLP=82.3% | `IFEval++` Paraphrase Prec F1 (Rec): Regex=78.9% (69.0%) vs **MLP=84.1% (85.1%)**
- **End-to-End State & Regime-Adaptive C-BARR**: `M2_ZeroTok` Macro=81.2% (OAA_250=80.9%, 346t) | **`M2_Adapt` Macro=84.4%** (487t, vs B1b `+14.8pp` `p=1.04e-14`, vs B0 `+2.1pp` `p=0.152`)
- **Published External Baselines (`eval_450`)**: `S1_B250`=81.4% (567t, 28.09s, M2 Δ=`+0.9pp` `p=0.161`) | `PromptRep_B0`=82.8% (265t, 12.74s, M2 Δ=`-0.6pp` `p=1`) | `PromptRep_B250`=80.5% (564t, 26.84s, M2 Δ=`+1.8pp` `p=0.175`)
- **MATH-500 Hard Reasoning (`N=200`, Levels 1-5)**: B0=76.5% (526t) | B1b=35.5% (1964t, exh=64.0%) | M2_250=76.0% (765t) | **M2_Adapt=79.0%** (L1-2=95.0%, L4-5=60.0%, 1591t)

### `Qwen/Qwen3.5-0.8B`
- **End-to-End State & Regime-Adaptive C-BARR**: `M2_ZeroTok` Macro=55.0% (OAA_250=57.6%, 447t) | **`M2_Adapt` Macro=58.5%** (639t, vs B1b `+55.8pp` `p=8.84e-75`, vs B0 `+5.7pp` `p=0.0444`)

### `Qwen/Qwen3.5-2B`
- **End-to-End State & Regime-Adaptive C-BARR**: `M2_ZeroTok` Macro=67.7% (OAA_250=70.4%, 393t) | **`M2_Adapt` Macro=75.2%** (613t, vs B1b `+61.5pp` `p=5.61e-76`, vs B0 `+7.5pp` `p=0.00126`)

### `Qwen/Qwen3.5-4B`
- **DeltaNet Recurrent State Blend (`conv=False, evict_kv=False`)** (`n=336`): `alpha=0.00`: **93.2%** (Inhib=95.5%, Struct=94.8%); `alpha=0.25`: **95.2%** (Inhib=97.8%, Struct=97.4%); `alpha=0.50`: **95.2%** (Inhib=98.5%, Struct=96.1%); `alpha=0.75`: **94.0%** (Inhib=97.8%, Struct=94.8%); `alpha=1.00`: **91.7%** (Inhib=94.8%, Struct=93.5%)
- **DeltaNet Joint Recurrent + 1D Conv + `<think>` KV Eviction** (`n=336`): `alpha=0.00`: **85.7%** (Inhib=96.3%, Struct=90.3%); `alpha=0.25`: **88.1%** (Inhib=96.3%, Struct=92.3%); `alpha=0.50`: **89.9%** (Inhib=95.5%, Struct=93.5%); `alpha=0.75`: **91.7%** (Inhib=95.5%, Struct=93.5%); `alpha=1.00`: **95.8%** (Inhib=98.5%, Struct=98.7%)
- **Prefill MLP Probe (`layer_-1`, `tau=0.525`)**: Eval Macro=84.1%, OAA_250=84.9%, U_0.05=77.8%, Tok=357 | Canonical Prec F1: Regex=86.0% vs MLP=81.9% | `IFEval++` Paraphrase Prec F1 (Rec): Regex=78.9% (69.0%) vs **MLP=82.6% (81.6%)**
- **Stage-2 Completion Bridge Replay (`replayed=17`)**: Classic Macro=84.6% (OAA_250=84.9%) vs SolveFirst Macro=84.3% (OAA_250=84.4%)
- **End-to-End State & Regime-Adaptive C-BARR**: `M2_ZeroTok` Macro=83.7% (OAA_250=84.4%, 361t) | **`M2_Adapt` Macro=86.9%** (621t, vs B1b `+56.7pp` `p=1.29e-67`, vs B0 `+2.8pp` `p=0.111`)
- **Published External Baselines (`eval_450`)**: `S1_B250`=85.6% (534t, 20.94s, M2 Δ=`-1.0pp` `p=0.652`) | `PromptRep_B0`=85.7% (305t, 15.68s, M2 Δ=`-1.2pp` `p=0.743`) | `PromptRep_B250`=84.2% (535t, 26.55s, M2 Δ=`+0.3pp` `p=1`)
- **MATH-500 Hard Reasoning (`N=200`, Levels 1-5)**: B0=70.0% (689t) | B1b=24.5% (1930t, exh=75.5%) | M2_250=70.0% (864t) | **M2_Adapt=75.5%** (L1-2=93.8%, L4-5=58.8%, 1606t)

### `Qwen/Qwen3.5-9B`
- **End-to-End State & Regime-Adaptive C-BARR**: `M2_ZeroTok` Macro=86.8% (OAA_250=86.4%, 385t) | **`M2_Adapt` Macro=88.5%** (637t, vs B1b `+50.2pp` `p=2.5e-58`, vs B0 `+1.0pp` `p=0.56`)
- **MATH-500 Hard Reasoning (`N=200`, Levels 1-5)**: B0=70.5% (690t) | B1b=26.5% (1872t, exh=73.5%) | M2_250=68.5% (875t) | **M2_Adapt=74.5%** (L1-2=91.2%, L4-5=58.8%, 1579t)

### `Qwen/Qwen4-35B-A3B-FP8`
- **DeltaNet Recurrent State Blend (`conv=False, evict_kv=False`)** (`n=78`): `alpha=0.00`: **57.7%** (Inhib=63.6%, Struct=66.7%); `alpha=0.25`: **60.3%** (Inhib=75.8%, Struct=70.0%); `alpha=0.50`: **59.0%** (Inhib=72.7%, Struct=70.0%); `alpha=0.75`: **73.1%** (Inhib=81.8%, Struct=80.0%); `alpha=1.00`: **69.2%** (Inhib=66.7%, Struct=73.3%)
- **DeltaNet Joint Recurrent + 1D Conv + `<think>` KV Eviction** (`n=78`): `alpha=0.00`: **66.7%** (Inhib=69.7%, Struct=73.3%); `alpha=0.25`: **76.9%** (Inhib=87.9%, Struct=83.3%); `alpha=0.50`: **75.6%** (Inhib=78.8%, Struct=86.7%); `alpha=0.75`: **88.5%** (Inhib=90.9%, Struct=100.0%); `alpha=1.00`: **83.3%** (Inhib=87.9%, Struct=90.0%)
- **Prefill MLP Probe (`layer_-1`, `tau=0.850`)**: Eval Macro=82.9%, OAA_250=83.1%, U_0.05=77.3%, Tok=291 | Canonical Prec F1: Regex=86.0% vs MLP=78.4% | `IFEval++` Paraphrase Prec F1 (Rec): Regex=78.9% (69.0%) vs **MLP=79.3% (81.6%)**
- **End-to-End State & Regime-Adaptive C-BARR**: `M2_ZeroTok` Macro=70.4% (OAA_250=76.0%, 396t) | **`M2_Adapt` Macro=80.3%** (406t, vs B1b `+4.7pp` `p=0.0385`, vs B0 `-1.7pp` `p=1`)
- **Published External Baselines (`eval_450`)**: `S1_B250`=79.7% (407t, 54.82s, M2 Δ=`+2.4pp` `p=0.512`) | `PromptRep_B0`=84.6% (225t, 30.31s, M2 Δ=`-2.4pp` `p=0.105`) | `PromptRep_B250`=79.3% (406t, 54.26s, M2 Δ=`+2.8pp` `p=0.55`)
- **MATH-500 Hard Reasoning (`N=200`, Levels 1-5)**: B0=79.0% (458t) | B1b=84.0% (562t, exh=5.0%) | M2_250=79.0% (491t) | **M2_Adapt=86.0%** (L1-2=86.2%, L4-5=81.2%, 578t)

### `nvidia/NVIDIA-Nemotron-Nano-9B-v2`
- **DeltaNet Recurrent State Blend (`conv=False, evict_kv=False`)** (`n=137`): `alpha=0.00`: **85.4%** (Inhib=84.4%, Struct=94.1%); `alpha=0.25`: **86.1%** (Inhib=82.2%, Struct=94.1%); `alpha=0.50`: **89.1%** (Inhib=88.9%, Struct=94.1%); `alpha=0.75`: **86.9%** (Inhib=91.1%, Struct=91.2%); `alpha=1.00`: **89.8%** (Inhib=95.6%, Struct=94.1%)
- **DeltaNet Joint Recurrent + 1D Conv + `<think>` KV Eviction** (`n=137`): `alpha=0.00`: **89.1%** (Inhib=95.6%, Struct=97.1%); `alpha=0.25`: **90.5%** (Inhib=95.6%, Struct=98.5%); `alpha=0.50`: **89.8%** (Inhib=95.6%, Struct=98.5%); `alpha=0.75`: **92.0%** (Inhib=88.9%, Struct=98.5%); `alpha=1.00`: **95.6%** (Inhib=91.1%, Struct=98.5%)
- **Prefill MLP Probe (`layer_-1`, `tau=0.850`)**: Eval Macro=72.6%, OAA_250=76.9%, U_0.05=72.2%, Tok=233 | Canonical Prec F1: Regex=86.0% vs MLP=86.4% | `IFEval++` Paraphrase Prec F1 (Rec): Regex=78.9% (69.0%) vs **MLP=88.5% (88.5%)**
- **End-to-End State & Regime-Adaptive C-BARR**: `M2_ZeroTok` Macro=83.7% (OAA_250=83.3%, 245t) | **`M2_Adapt` Macro=74.0%** (389t, vs B1b `+13.2pp` `p=1.65e-06`, vs B0 `-0.8pp` `p=1`)
- **Published External Baselines (`eval_450`)**: `S1_B250`=58.9% (486t, 16.58s, M2 Δ=`+13.7pp` `p=4.17e-09`) | `PromptRep_B0`=66.9% (204t, 7.05s, M2 Δ=`+5.7pp` `p=0.00354`) | `PromptRep_B250`=57.2% (483t, 16.22s, M2 Δ=`+15.4pp` `p=8.48e-12`)
- **MATH-500 Hard Reasoning (`N=200`, Levels 1-5)**: B0=83.0% (472t) | B1b=68.5% (1567t, exh=29.0%) | M2_250=82.0% (596t) | **M2_Adapt=84.5%** (L1-2=96.2%, L4-5=70.0%, 1298t)


## 7. Appendix B: OOD `IFBench_test`, 3-Seed `R6`, and Cross-Model L2 Sensitivity

- **IFBench_test OOD (`HuggingFaceTB/SmolLM3-3B`, `N=300`)**: B0=17.7% (449t) | B1b=13.0% (1484t) | **M2=18.0%** (OAA_250=18.0%, 663t, `p_exact=0.0275`)
- **IFBench_test OOD (`Qwen/Qwen3-4B`, `N=300`)**: B0=23.7% (387t) | B1b=24.3% (1427t) | **M2=25.7%** (OAA_250=25.7%, 481t, `p_exact=0.689`)
- **IFBench_test OOD (`Qwen/Qwen3.5-4B`, `N=300`)**: B0=28.7% (386t) | B1b=2.0% (2034t) | **M2=31.3%** (OAA_250=31.3%, 443t, `p_exact=1.73e-24`)
- **IFBench_test OOD (`Qwen/Qwen4-35B-A3B-FP8`, `N=300`)**: B0=21.0% (484t) | B1b=26.0% (1694t) | **M2=28.7%** (OAA_250=28.7%, 708t, `p_exact=0.341`)
- **IFBench_test OOD (`nvidia/NVIDIA-Nemotron-Nano-9B-v2`, `N=300`)**: B0=21.7% (340t) | B1b=18.3% (1245t) | **M2=22.7%** (OAA_250=22.7%, 404t, `p_exact=0.0596`)
- **3-Seed Sampled R6 (`HuggingFaceTB/SmolLM3-3B`, seeds `[42, 43, 44]`, `T=0.6`)**: B0=65.9+/-3.0% | B1b=74.6+/-1.4% | **M2=66.4+/-0.8%** (OAA_250=69.6+/-1.2%, Tok=354+/-11, TokSav=59.5%) | **M2_Adapt=70.4+/-1.3%** (Tok=488+/-10)
- **3-Seed Sampled R6 (`Qwen/Qwen3.5-4B`, seeds `[42, 43, 44]`, `T=0.6`)**: B0=82.8+/-1.4% | B1b=40.8+/-2.2% | **M2=82.3+/-1.7%** (OAA_250=83.0+/-0.9%, Tok=404+/-49, TokSav=75.8%) | **M2_Adapt=84.3+/-2.4%** (Tok=610+/-6)

### Gate-2 L2 Regularization Sensitivity (`C in {0.1, 0.25 (prod), 0.5, 1.0}`)
| Model | `C=0.10` Macro (Esc, Tok) | `C=0.25 (prod)` Macro (Esc, Tok) | `C=0.50` Macro (Esc, Tok) | `C=1.00` Macro (Esc, Tok) |
| :--- | :--- | :--- | :--- | :--- |
| `Qwen/Qwen3.5-0.8B` | 54.3% (16.7%, 393t) | 53.6% (31.7%, 436t) | 53.6% (25.0%, 419t) | 53.6% (28.3%, 426t) |
| `Qwen/Qwen3.5-2B` | 70.5% (28.3%, 398t) | 69.6% (16.7%, 382t) | 70.9% (31.7%, 393t) | 71.3% (43.3%, 395t) |
| `Qwen/Qwen3.5-4B` | 84.8% (20.0%, 359t) | 84.6% (20.0%, 360t) | 84.6% (20.0%, 358t) | 84.6% (20.0%, 359t) |
| `Qwen/Qwen3.5-9B` | 85.9% (50.0%, 382t) | 86.0% (43.3%, 380t) | 85.9% (41.7%, 379t) | 86.0% (33.3%, 366t) |
| `Qwen/Qwen4-35B-A3B-FP8` | 82.1% (45.0%, 332t) | 82.2% (46.7%, 334t) | 82.9% (16.7%, 291t) | 82.9% (16.7%, 291t) |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | 72.6% (16.7%, 231t) | 72.6% (16.7%, 231t) | 72.6% (16.7%, 232t) | 72.6% (18.3%, 236t) |
| `Qwen/Qwen3-4B` | 82.6% (20.0%, 342t) | 82.3% (20.0%, 344t) | 82.3% (20.0%, 343t) | 82.4% (21.7%, 344t) |
| `HuggingFaceTB/SmolLM3-3B` | 68.5% (50.0%, 381t) | 68.5% (46.7%, 371t) | 68.7% (46.7%, 377t) | 68.5% (48.3%, 383t) |

## 8. End-to-End Wall-Clock Latency, Compute Footprint & Reproducibility Checklist

| Model | Dtype | Seed | `B0` Mean / P95 | `B1b` Mean / P95 (`Sum min`) | `M2` Mean / P95 (`Sum min`) | Speedup (`B1b / M2`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Qwen/Qwen3.5-0.8B` | `torch.bfloat16` | `42` | 9.41s / 27.59s | 54.17s / 57.52s (406.3m) | 11.46s / 33.80s (85.9m) | **4.73x** |
| `Qwen/Qwen3.5-2B` | `torch.bfloat16` | `42` | 9.90s / 30.26s | 55.82s / 62.94s (418.6m) | 10.99s / 30.94s (82.4m) | **5.08x** |
| `Qwen/Qwen3.5-4B` | `torch.bfloat16` | `42` | 11.47s / 29.68s | 63.62s / 77.06s (477.2m) | 12.75s / 35.97s (95.6m) | **4.99x** |
| `Qwen/Qwen3.5-9B` | `torch.bfloat16` | `42` | 12.16s / 31.09s | 65.31s / 86.08s (489.9m) | 14.22s / 35.46s (106.6m) | **4.59x** |
| `Qwen/Qwen4-35B-A3B-FP8` | `torch.bfloat16` | `42` | 31.82s / 112.77s | 79.51s / 276.34s (596.3m) | 43.59s / 141.20s (326.9m) | **1.82x** |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | `torch.bfloat16` | `42` | 6.73s / 18.98s | 29.07s / 70.93s (218.0m) | 7.67s / 24.12s (57.5m) | **3.79x** |
| `Qwen/Qwen3-4B` | `torch.bfloat16` | `42` | 14.84s / 40.45s | 68.62s / 117.39s (514.6m) | 17.53s / 45.98s (131.5m) | **3.91x** |
| `HuggingFaceTB/SmolLM3-3B` | `torch.bfloat16` | `42` | 6.65s / 20.30s | 26.04s / 55.16s (195.3m) | 9.50s / 28.05s (71.2m) | **2.74x** |
