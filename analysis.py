"""
Generate comparison tables, condition-breakdown heatmaps, and failure analysis.
All charts saved to results/ as PNG files.
"""

from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe on headless / Windows
import matplotlib.pyplot as plt
import seaborn as sns

RESULTS_DIR = Path(__file__).parent / "results"


# ── Summary tables ──────────────────────────────────────────────────────────

def model_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate key metrics per model, sorted by Locality Accuracy."""
    agg = df.groupby("model").agg(
        WER=("wer", "mean"),
        CER=("cer", "mean"),
        Locality_Accuracy=("locality_exact_match", "mean"),
        Locality_Fuzzy=("locality_fuzzy_score", "mean"),
        Avg_Latency_ms=("latency_ms", "mean"),
        N=("wer", "count"),
    ).round(4)
    agg["Locality_Accuracy_%"] = (agg["Locality_Accuracy"] * 100).round(1)
    agg["Avg_Latency_ms"] = agg["Avg_Latency_ms"].round(0).astype(int)
    agg = agg.drop(columns=["Locality_Accuracy"])
    return agg.sort_values("Locality_Accuracy_%", ascending=False)


def condition_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Locality Accuracy (%) per model × audio condition."""
    pivot = (
        df.groupby(["model", "condition"])["locality_exact_match"]
        .mean()
        .mul(100)
        .round(1)
        .unstack(fill_value=0.0)
    )
    return pivot


def locality_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Per-locality accuracy across all models — reveals which place names are hardest."""
    return (
        df.groupby(["locality", "model"])["locality_exact_match"]
        .mean()
        .mul(100)
        .round(1)
        .unstack(fill_value=0.0)
    )


# ── Failure analysis ─────────────────────────────────────────────────────────

def failure_analysis(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """
    For each model, return the top_n worst-performing samples (misses + high WER).
    Includes the reference sentence and what the model actually transcribed.
    """
    rows = []
    for model, group in df.groupby("model"):
        misses = group[~group["locality_exact_match"]].copy()
        misses = misses.sort_values("wer", ascending=False).head(top_n)
        misses["failure_rank"] = range(1, len(misses) + 1)
        rows.append(misses)
    if not rows:
        return pd.DataFrame()
    cols = ["model", "failure_rank", "locality", "condition", "language",
            "sentence", "transcript", "wer", "locality_fuzzy_score"]
    existing = [c for c in cols if c in rows[0].columns]
    return pd.concat(rows, ignore_index=True)[existing]


# ── Charts ───────────────────────────────────────────────────────────────────

def save_charts(df: pd.DataFrame, out_dir: Path = None):
    out = out_dir or RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)

    models = df["model"].unique()
    palette = sns.color_palette("Set2", len(models))

    # 1. Locality Accuracy vs WER — side-by-side bars
    summary = model_summary_table(df).reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].bar(summary["model"], summary["Locality_Accuracy_%"], color=palette, edgecolor="black")
    axes[0].set_title("Locality Name Accuracy (%)\n(Higher is better)", fontsize=11)
    axes[0].set_ylim(0, 105)
    axes[0].tick_params(axis="x", rotation=20)
    for bar, val in zip(axes[0].patches, summary["Locality_Accuracy_%"]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                     f"{val:.0f}%", ha="center", va="bottom", fontsize=9)

    axes[1].bar(summary["model"], summary["WER"], color=palette, edgecolor="black")
    axes[1].set_title("Word Error Rate\n(Lower is better)", fontsize=11)
    axes[1].tick_params(axis="x", rotation=20)
    for bar, val in zip(axes[1].patches, summary["WER"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                     f"{val:.2f}", ha="center", va="bottom", fontsize=9)

    axes[2].bar(summary["model"], summary["Avg_Latency_ms"], color=palette, edgecolor="black")
    axes[2].set_title("Avg Latency (ms)\n(Lower is better)", fontsize=11)
    axes[2].tick_params(axis="x", rotation=20)
    for bar, val in zip(axes[2].patches, summary["Avg_Latency_ms"]):
        axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                     f"{val:.0f}", ha="center", va="bottom", fontsize=9)

    plt.suptitle("ASR Benchmark — Bangalore Locality Speech", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(out / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Condition breakdown heatmap
    cond_df = condition_breakdown(df)
    if not cond_df.empty:
        fig, ax = plt.subplots(figsize=(max(6, len(cond_df.columns) * 2), max(3, len(models) * 0.9)))
        sns.heatmap(cond_df, annot=True, fmt=".0f", cmap="RdYlGn",
                    vmin=0, vmax=100, linewidths=0.5, ax=ax)
        ax.set_title("Locality Accuracy (%) by Model × Audio Condition", fontsize=11)
        ax.set_xlabel("")
        ax.set_ylabel("")
        plt.tight_layout()
        plt.savefig(out / "condition_heatmap.png", dpi=150, bbox_inches="tight")
        plt.close()

    # 3. Per-locality accuracy — which locality names are hardest?
    loc_df = locality_breakdown(df)
    if not loc_df.empty:
        fig, ax = plt.subplots(figsize=(max(8, len(loc_df.columns) * 2), max(5, len(loc_df) * 0.5)))
        sns.heatmap(loc_df, annot=True, fmt=".0f", cmap="RdYlGn",
                    vmin=0, vmax=100, linewidths=0.5, ax=ax)
        ax.set_title("Per-Locality Accuracy (%) — reveals hard names", fontsize=11)
        plt.tight_layout()
        plt.savefig(out / "locality_heatmap.png", dpi=150, bbox_inches="tight")
        plt.close()

    # 4. Fuzzy score distribution
    fig, ax = plt.subplots(figsize=(9, 4))
    for model, color in zip(models, palette):
        subset = df[df["model"] == model]["locality_fuzzy_score"]
        subset.plot.kde(ax=ax, label=model, color=color, linewidth=2)
    ax.set_title("Locality Fuzzy Match Score Distribution\n(100 = perfect match)", fontsize=11)
    ax.set_xlabel("Fuzzy Score")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out / "fuzzy_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"  Charts saved to {out}/")
