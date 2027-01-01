#!/usr/bin/env python3
"""Generates clean publication-grade PNG charts for Parakeet ANE vs Voxtral ANE."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = ROOT / "benchmarks" / "release" / "parakeet-vs-voxtral" / "summary.json"
DEFAULT_ASSETS_DIR = ROOT / "docs" / "assets"

COLORS = {
    "hf": "#94A3B8",        # slate grey (GPU baseline)
    "voxtral_off": "#F59E0B",  # amber (Voxtral ANE offline)
    "voxtral_str": "#EA580C",  # orange (Voxtral ANE streaming)
    "parakeet": "#0EA5E9",     # sky blue (Parakeet ANE)
}


def plot_speed_and_energy(summary: dict, out_path: Path) -> None:
    v5 = summary["v5_offline_comparison"]
    cases = ["fr_10", "fr_long_24", "en_long_58"]
    labels = ["fr_10\n(10.7 s)", "fr_long_24\n(24.8 s)", "en_long_58\n(58.1 s)"]

    hf_wall = [v5[c]["voxtral_hf_mps_fp16"]["wall_median_seconds"] for c in cases]
    vx_wall = [v5[c]["voxtral_ane_spec32"]["wall_median_seconds"] for c in cases]
    pk_wall = [v5[c]["parakeet_ane"]["median_wall_seconds"] for c in cases]

    has_pm = all(
        v5[c]["parakeet_ane"].get("powermetrics") and v5[c]["parakeet_ane"]["powermetrics"].get("parsed")
        for c in cases
    )

    ncols = 2 if has_pm else 1
    fig, axes = plt.subplots(1, ncols, figsize=(11.5 if has_pm else 6.5, 4.8), dpi=200)
    if ncols == 1:
        axes = [axes]

    x = np.arange(len(cases))
    w = 0.25

    # Panel 1: Offline wall time (log scale because Parakeet is 50-240x faster!)
    ax = axes[0]
    b1 = ax.bar(x - w, hf_wall, w, label="Voxtral HF MPS FP16 (GPU)", color=COLORS["hf"])
    b2 = ax.bar(x, vx_wall, w, label="Voxtral ANE spec32 (4B Core AI)", color=COLORS["voxtral_off"])
    b3 = ax.bar(x + w, pk_wall, w, label="Parakeet TDT v3 ANE (0.6B CoreML)", color=COLORS["parakeet"])
    ax.set_yscale("log")
    ax.set_ylim(0.05, max(hf_wall) * 3.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Hot median wall time — seconds (log scale, lower is better)", fontsize=9.5)
    ax.set_title("Offline Transcription Speed (M1 Pro)", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bars, fmt in ((b1, "{:.1f}s"), (b2, "{:.1f}s"), (b3, "{:.2f}s")):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                fmt.format(h),
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold" if bars is b3 else "normal",
            )
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Panel 2: Energy per clip (Joules/run, log scale)
    if has_pm:
        hf_j = [v5[c]["voxtral_hf_mps_fp16"]["energy_per_hot_run_j"] for c in cases]
        vx_j = [v5[c]["voxtral_ane_spec32"]["energy_per_hot_run_j"] for c in cases]
        pk_j = [v5[c]["parakeet_ane"]["powermetrics"]["energy"]["energy_per_hot_run_j"] for c in cases]

        ax2 = axes[1]
        e1 = ax2.bar(x - w, hf_j, w, label="Voxtral HF MPS FP16", color=COLORS["hf"])
        e2 = ax2.bar(x, vx_j, w, label="Voxtral ANE spec32", color=COLORS["voxtral_off"])
        e3 = ax2.bar(x + w, pk_j, w, label="Parakeet TDT v3 ANE", color=COLORS["parakeet"])
        ax2.set_yscale("log")
        ax2.set_ylim(0.05, max(hf_j) * 3.5)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=10)
        ax2.set_ylabel("Estimated system energy — Joules/clip (log scale, lower is better)", fontsize=9.5)
        ax2.set_title("System Energy per Clip (powermetrics)", fontsize=11.5, fontweight="bold", pad=10)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

        for bars, fmt in ((e1, "{:.0f}J"), (e2, "{:.1f}J"), (e3, "{:.2f}J")):
            for bar in bars:
                h = bar.get_height()
                ax2.annotate(
                    fmt.format(h),
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold" if bars is e3 else "normal",
                )
        ax2.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_fleurs_wer(summary: dict, out_path: Path) -> None:
    agg = summary["fleurs_40_comparison"]["aggregates"]
    h2h = summary["fleurs_40_comparison"]["head_to_head"]["parakeet_vs_voxtral_streaming_all"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200, gridspec_kw={"width_ratios": [1.45, 1.0]})

    splits = [("All 40\n(FR+EN)", "all_40"), ("French\n(20 clips)", "fr_20"), ("English\n(20 clips)", "en_20")]
    x = np.arange(len(splits))
    w = 0.25

    pk_cwer = [agg[k]["parakeet_tdt_v3_ane"]["corpus_wer"] * 100 for _, k in splits]
    vs_cwer = [agg[k]["voxtral_ane_streaming"]["corpus_wer"] * 100 for _, k in splits]
    hf_cwer = [agg[k]["voxtral_hf_mps_fp16"]["corpus_wer"] * 100 for _, k in splits]

    b1 = ax1.bar(x - w, pk_cwer, w, label="Parakeet TDT v3 ANE", color=COLORS["parakeet"])
    b2 = ax1.bar(x, vs_cwer, w, label="Voxtral ANE Stream v0.2", color=COLORS["voxtral_str"])
    b3 = ax1.bar(x + w, hf_cwer, w, label="Voxtral HF MPS FP16", color=COLORS["hf"])
    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in splits], fontsize=10)
    ax1.set_ylabel("Corpus WER % (lower is better)", fontsize=9.5)
    ax1.set_title("40 FLEURS Clips (FR + EN) — Corpus WER", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_ylim(0, max(max(vs_cwer), max(hf_cwer)) * 1.28)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold" if bars is b1 else "normal",
            )
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Panel 2: Head-to-head clip outcomes + median WER note
    categories = ["Parakeet\nbetter", "Tie\n(equal WER)", "Voxtral Stream\nbetter"]
    counts = [h2h["a_better"], h2h["ties"], h2h["b_better"]]
    bar_colors = [COLORS["parakeet"], "#CBD5E1", COLORS["voxtral_str"]]
    bars2 = ax2.bar(categories, counts, width=0.52, color=bar_colors)
    ax2.set_ylabel("Number of clips (out of 40)", fontsize=9.5)
    ax2.set_title("Head-to-Head Clip Outcomes\n(Parakeet ANE vs Voxtral Stream)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_ylim(0, max(counts) * 1.25)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar in bars2:
        h = bar.get_height()
        ax2.annotate(
            f"{int(h)}/40",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    args = parser.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    out1 = args.assets_dir / "parakeet-vs-voxtral-speed-energy.png"
    out2 = args.assets_dir / "parakeet-vs-voxtral-fleurs-wer.png"
    plot_speed_and_energy(summary, out1)
    plot_fleurs_wer(summary, out2)
    print(f"Wrote {out1} and {out2}")


if __name__ == "__main__":
    main()
