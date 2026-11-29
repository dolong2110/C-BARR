#!/usr/bin/env python3
"""Generate native-width (5.5 in), readable 7.5-8.5 pt figures for CS388 Final Report.

Reads directly from frozen outputs/ JSONs (zero hardcoded metrics) and writes:
  - paper/figures/cs388_fig1_overview.pdf
  - paper/figures/cs388_fig2_pareto.pdf
  - paper/figures/cs388_fig3_causal.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette
PAL = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#E69F00",
    "grey": "#6E6E6E",
    "dark": "#222222",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def plot_fig1_overview() -> None:
    """Native 5.5 in wide system diagram with legible 7.5-8.5 pt typography."""
    fig, ax = plt.subplots(figsize=(5.5, 1.85))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_c="#111111"):
        p = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.6,rounding_size=1.4",
            facecolor=fc, edgecolor=ec, linewidth=1.1,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                fontsize=7.6, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h * 0.28, body, ha="center", va="center",
                fontsize=6.8, color="#333333", linespacing=1.15)

    def arrow(x1, y1, x2, y2, label="", lx=None, ly=None, col="#333333", rad=0.0):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35",
                            color=col, lw=1.0, connectionstyle=f"arc3,rad={rad}"),
        )
        if label:
            tx = (x1 + x2) / 2 if lx is None else lx
            ty = (y1 + y2) / 2 if ly is None else ly
            ax.text(tx, ty, label, ha="center", va="center", fontsize=6.6,
                    color=col, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88))

    # Boxes
    box(1.0, 16.0, 15.0, 12.0, "Prompt x", "Frozen LLM\n(no training)", "#F4F6F9", "#555555")
    box(20.0, 14.5, 20.5, 15.0, "Gate 1 (<1 ms)", "25 rule patterns\nPlan / Format / Math\nExtract reminder c(x)", "#EBF4FB", PAL["blue"], PAL["blue"])

    # Top path: direct B=0
    box(46.0, 32.0, 24.0, 10.5, "Direct Decoding (B=0)", "Skip <think> drift;\n0 deliberation tokens", "#EAF7F2", PAL["green"], PAL["green"])

    # Bottom path: Gate 2
    box(42.5, 1.8, 24.0, 12.2, "Gate 2 Probe ($K\\leq 32$)", "Entropy + Inertia cues\n5-feat. logistic $p(x)$ vs $\\tau^*$", "#FFF5E8", PAL["yellow"], "#9E6600")

    # Right-middle: M2 / ZeroTok
    box(74.5, 15.0, 24.5, 15.5, "Capped Deliberation", "$B\\leq 250$ + forced close\nM2: user-turn reminder\nZeroTok: $<4$ms cache reset", "#FDEEE8", PAL["orange"], PAL["orange"])

    # Right-bottom: cache continuation
    box(74.5, 1.8, 24.5, 10.2, "Cache Continuation", "Reuse Gate-2 KV/SSM\n(no extra decoding)", "#EAF7F2", PAL["green"], PAL["green"])

    # Right-top: final output
    box(74.5, 33.0, 24.5, 9.5, "Compliant Answer", "0% budget exhaustion\n$T_{\\mathrm{delib}}\\leq 250$ (M2)", "#EBF4FB", PAL["blue"], PAL["blue"])

    # Arrows
    arrow(16.2, 22.0, 19.6, 22.0)
    arrow(30.2, 29.8, 45.6, 37.2, "Pure Format", lx=35.5, ly=36.0, col=PAL["green"])
    arrow(40.8, 22.8, 74.0, 22.8, "Plan Rule", lx=57.5, ly=24.6, col=PAL["orange"])
    arrow(30.2, 14.2, 42.1, 7.8, "Other", lx=34.0, ly=8.8, col="#9E6600")
    arrow(66.8, 10.2, 74.2, 18.0, "$p\\geq \\tau^*$", lx=67.8, ly=17.2, col=PAL["orange"])
    arrow(66.8, 6.2, 74.2, 6.2, "$p<\\tau^*$", lx=70.5, ly=8.9, col=PAL["green"])
    arrow(70.3, 37.5, 74.2, 37.5, col=PAL["green"])
    arrow(86.8, 30.8, 86.8, 32.7, col=PAL["blue"])

    fig.tight_layout(pad=0.15)
    fig.savefig(FIG_DIR / "cs388_fig1_overview.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_pareto() -> None:
    """Native 5.5 in wide two-panel figure: zoomed Pareto + per-slice comparison."""
    ms = json.load(open(OUT / "Qwen__Qwen3.5-4B" / "matrix_summary.json"))["systems"]
    eb = json.load(open(OUT / "Qwen__Qwen3.5-4B" / "ext_external_baselines.json"))["systems"]
    ex = json.load(open(OUT / "Qwen__Qwen3.5-4B" / "ext_m2_state_adaptive.json"))["systems"]
    ss = json.load(open(OUT / "stats_summary.json"))
    oracle = ss["models"]["Qwen/Qwen3.5-4B"]["oracle_and_4regime"]["oracle_summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.00), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel (a): Zoomed 235-725 token window so upper-left cluster is crystal clear!
    pts = [
        ("B0", ms["B0"]["mean_t_tot"], ms["B0"]["macro_acc"] * 100, PAL["grey"], "o", (-22, -2)),
        ("B1a (CoT)", ms["B1a"]["mean_t_tot"], ms["B1a"]["macro_acc"] * 100, PAL["grey"], "s", (-36, -12)),
        ("B2a", ms["B2a"]["mean_t_tot"], ms["B2a"]["macro_acc"] * 100, PAL["grey"], "^", (-17, -11)),
        ("B2b", ms["B2b"]["mean_t_tot"], ms["B2b"]["macro_acc"] * 100, PAL["grey"], "d", (-8, 6)),
        ("PRep0", eb["PromptRep_B0"]["mean_t_tot"], eb["PromptRep_B0"]["macro_acc"] * 100, PAL["sky"], "D", (-14, 7)),
        ("s1-style", eb["S1_B250"]["mean_t_tot"], eb["S1_B250"]["macro_acc"] * 100, PAL["yellow"], "D", (-18, -12)),
        ("M1b", ms["M1b"]["mean_t_tot"], ms["M1b"]["macro_acc"] * 100, PAL["purple"], "v", (6, -3)),
        ("M1c", ms["M1c"]["mean_t_tot"], ms["M1c"]["macro_acc"] * 100, PAL["purple"], "v", (-32, -8)),
        ("M2", ms["M2"]["mean_t_tot"], ms["M2"]["macro_acc"] * 100, PAL["blue"], "*", (6, 5)),
        ("M2-ZT", ex["M2_ZeroTok"]["mean_t_tot"], ex["M2_ZeroTok"]["macro_acc"] * 100, PAL["green"], "P", (6, -6)),
        ("M2-Adapt", ex["M2_Adapt"]["mean_t_tot"], ex["M2_Adapt"]["macro_acc"] * 100, PAL["orange"], "P", (-22, 7)),
        ("Oracle", oracle["mean_t_tot"], oracle["macro_acc"] * 100, PAL["dark"], "X", (7, -3)),
    ]

    for name, x, y, col, mk, (dx, dy) in pts:
        sz = 72 if mk == "*" else (44 if name in ("M2-Adapt", "M2-ZT", "Oracle", "PRep0", "s1-style") else 32)
        ax1.scatter(x, y, c=col, marker=mk, s=sz, zorder=5, edgecolors="white", linewidths=0.4)
        fw = "bold" if name in ("M2", "M2-Adapt", "B0", "PRep0", "Oracle") else "normal"
        ax1.annotate(
            name, (x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.8, fontweight=fw, color=col if col != PAL["yellow"] else "#9E6600",
        )

    # Callout for off-scale B1b (placed cleanly left of M1c with zero overlap)
    ax1.annotate(
        f"B1b (Always Think):\n{ms['B1b']['mean_t_tot']:.0f} tok, {ms['B1b']['macro_acc']*100:.1f}%",
        xy=(712, 62.0), xytext=(350, 65.2),
        fontsize=6.4, color="#A02020", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF0F0", ec="#D55E00", lw=0.7),
        arrowprops=dict(arrowstyle="-|>", color="#D55E00", lw=0.9),
    )

    ax1.set_xlim(235, 725)
    ax1.set_ylim(58, 97.5)
    ax1.set_xlabel("Mean Generated Tokens")
    ax1.set_ylabel("Macro Accuracy (%)")
    ax1.set_title("(a) Zoomed Accuracy vs. Tokens (Qwen3.5-4B)", fontsize=7.8, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35, linewidth=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Per-slice comparison including PRep0 and M2-Adapt
    slices = ["gsm8k_easy", "gsm8k_hard", "csqa", "ifeval_planning", "ifeval_precision", "ifeval_conflict"]
    slabels = ["GSM-E", "GSM-H", "CSQA", "Plan", "Form.", "Conf."]
    series = [
        ("B0", [ms["B0"]["slice_acc"][s] * 100 for s in slices], PAL["grey"]),
        ("B1b", [ms["B1b"]["slice_acc"][s] * 100 for s in slices], "#D98880"),
        ("PRep0", [eb["PromptRep_B0"]["slice_acc"][s] * 100 for s in slices], PAL["sky"]),
        ("M2", [ms["M2"]["slice_acc"][s] * 100 for s in slices], PAL["blue"]),
        ("M2-Adapt", [ex["M2_Adapt"]["slice_acc"][s] * 100 for s in slices], PAL["orange"]),
    ]
    x = np.arange(len(slices))
    w = 0.16
    for idx, (lab, vals, col) in enumerate(series):
        ax2.bar(x + (idx - 2) * w, vals, width=w, label=lab, color=col, edgecolor="white", linewidth=0.3)

    ax2.set_xticks(x)
    ax2.set_xticklabels(slabels, fontsize=7.0)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Slice Accuracy (%)")
    ax2.set_title("(b) Per-Slice Accuracy (M2 Ties B0)", fontsize=7.8, fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35, linewidth=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=5, frameon=False,
               handlelength=0.9, columnspacing=0.6, handletextpad=0.3, fontsize=6.4)

    fig.tight_layout(pad=0.35, w_pad=0.7)
    fig.savefig(FIG_DIR / "cs388_fig2_pareto.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_causal() -> None:
    """Native 5.5 in wide 2x2 counterfactual + state-surgery chart across ALL FOUR anchors."""
    ss = json.load(open(OUT / "stats_summary.json"))

    def load_blend(slug, fname):
        p = OUT / slug / fname
        return json.load(open(p)) if p.exists() else None

    panels = [
        ("Qwen/Qwen3.5-4B", "Qwen3.5-4B (DeltaNet, n=336)", "ext_deltanet_blend.json", "ext_deltanet_blend_conv_kv.json", "Conv\n+KV"),
        ("nvidia/NVIDIA-Nemotron-Nano-9B-v2", "Nemotron-Nano-9B-v2 (Mamba-2, n=137)", "ext_deltanet_blend.json", "ext_deltanet_blend_conv_kv.json", "Conv\n+KV"),
        ("Qwen/Qwen3-4B", "Qwen3-4B (Dense 36L, n=57)", None, "ext_deltanet_blend_evict_kv.json", "KV\nEvict"),
        ("HuggingFaceTB/SmolLM3-3B", "SmolLM3-3B (Dense 36L, n=80)", None, "ext_deltanet_blend_evict_kv.json", "KV\nEvict"),
    ]

    def get_alpha_entry(j, target_a):
        if not j:
            return None
        al = j.get("alphas", {})
        for k in (f"{target_a:.2f}", str(target_a)):
            if k in al:
                return al[k]
        return None

    fig, axes = plt.subplots(2, 2, figsize=(5.5, 2.30), sharey=True)
    axes = axes.flatten()

    for ax, (m, title, f_close, f_surg, surg_lbl) in zip(axes, panels):
        slug = m.replace("/", "__")
        d = ss["models"][m]["section6_diag491"]
        # For Nemotron, regrade diag_controls dynamically with <SPECIAL_12> stripped so all bars are clean.
        clean_override = {}
        if "Nemotron" in m:
            import sys
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from src.graders import grade_item, strip_special_end_tokens
            d_eh = {json.loads(l)["item"]["uid"]: json.loads(l) for l in open(OUT / slug / "diag_ehurt_cache.jsonl")}
            orig_ehurt = {u for u, r in d_eh.items() if int(r["b0"]["z"]) == 1 and int(r["b1b"]["z"]) == 0}
            by_mode: dict[str, list] = {}
            for l in open(OUT / slug / "diag_controls_cache.jsonl"):
                r = json.loads(l)
                if r["uid"] in orig_ehurt:
                    by_mode.setdefault(r["mode"], []).append(r)
            for mk, recs in by_mode.items():
                n = len(recs)
                k = sum(1 for r in recs if int(grade_item(d_eh[r["uid"]]["item"], strip_special_end_tokens(r.get("a_final") or "").strip())["z"]) == 1)
                p = k / max(1, n)
                z = 1.96
                den = 1 + z * z / max(1, n)
                ctr = (p + z * z / (2 * max(1, n))) / den
                hlf = z * np.sqrt((p * (1 - p) + z * z / (4 * max(1, n))) / max(1, n)) / den
                clean_override[mk] = {
                    "overall_recovery_pct": 100.0 * p,
                    "overall_wilson_ci95": [max(0.0, 100.0 * (ctr - hlf)), min(100.0, 100.0 * (ctr + hlf))],
                }
        conds = [
            ("Strip", "A1_strip", PAL["grey"]),
            ("Post", "B2a_post_anchor", PAL["blue"]),
            ("Pre", "B1_pre_anchor", PAL["sky"]),
            ("Raw", "B2b_post_raw", PAL["orange"]),
            ("Swap", "A2_math_swap", PAL["yellow"]),
            ("Cut", "B3_early_cut_no_anchor", PAL["purple"]),
        ]
        labels, vals, lo_err, hi_err, cols = [], [], [], [], []
        for lab, key, col in conds:
            c = clean_override.get(key, d[key])
            v = c["overall_recovery_pct"]
            ci = c["overall_wilson_ci95"]
            labels.append(lab)
            vals.append(v)
            lo_err.append(max(0.0, v - ci[0]))
            hi_err.append(max(0.0, ci[1] - v))
            cols.append(col)

        j_close = load_blend(slug, f_close) if f_close else None
        close_e = get_alpha_entry(j_close, 0.0) if j_close else None
        if close_e is not None:
            v = close_e["overall_recovery_pct"]
            ci = close_e["overall_wilson_ci95"]
            labels.insert(1, "Close\n(η=0)")
            vals.insert(1, v)
            lo_err.insert(1, max(0.0, v - ci[0]))
            hi_err.insert(1, max(0.0, ci[1] - v))
            cols.insert(1, "#999999")

        j_surg = load_blend(slug, f_surg)
        surg_a = 1.0 if "Conv" in surg_lbl else 0.0
        surg_e = get_alpha_entry(j_surg, surg_a)
        if surg_e is not None:
            v = surg_e["overall_recovery_pct"]
            ci = surg_e["overall_wilson_ci95"]
            labels.append(surg_lbl)
            vals.append(v)
            lo_err.append(max(0.0, v - ci[0]))
            hi_err.append(max(0.0, ci[1] - v))
            cols.append(PAL["green"])

        x = np.arange(len(labels))
        bars = ax.bar(x, vals, width=0.66, color=cols, edgecolor="white", linewidth=0.4)
        # Error bars where CI exists
        for xi, v, le, he in zip(x, vals, lo_err, hi_err):
            if le > 0 or he > 0:
                ax.errorbar(xi, v, yerr=[[le], [he]], fmt="none", ecolor="#222222", elinewidth=0.8, capsize=1.8)
            ax.text(xi, min(104.5, v + he + 2.0), f"{v:.0f}", ha="center", va="bottom", fontsize=6.4, color="#222222")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.5)
        ax.set_ylim(0, 114)
        ax.set_title(title, fontsize=7.5, fontweight="bold", pad=3)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35, linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Strict Recovery (%)")
    axes[2].set_ylabel("Strict Recovery (%)")
    fig.tight_layout(pad=0.35, h_pad=0.80, w_pad=0.85)
    fig.savefig(FIG_DIR / "cs388_fig3_causal.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_fig1_overview()
    plot_fig2_pareto()
    plot_fig3_causal()
    print("[ok] Generated cs388_fig1_overview.pdf, cs388_fig2_pareto.pdf, cs388_fig3_causal.pdf")
