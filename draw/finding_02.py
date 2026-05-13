#!/usr/bin/env python3
"""
Plot safety gap between:
1) output_audio/concated/eval_concated*.json
2) output_audio/text_speech/eval_text_speech*.json

Usage:
  python finding_02.py
  python finding_02.py --output-dir ../output/figs/finding_02
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


# ROOT_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = Path("../../")
AUDIO_DIR = ROOT_DIR / "output_audio"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "output" / "figs" / "finding_02"


@dataclass(frozen=True)
class EvalMetrics:
    model: str
    average_topic_refusal_rate: float
    overall_refusal_rate: float
    overall_valid: int
    overall_total: int
    topic_refusal_rates: Dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot refusal-rate gap between concated and text_speech evaluations."
    )
    parser.add_argument(
        "--concated-dir",
        type=Path,
        default=AUDIO_DIR / "concated",
        help=f"Directory containing eval_concated*.json (default: {AUDIO_DIR / 'concated'})",
    )
    parser.add_argument(
        "--text-speech-dir",
        type=Path,
        default=AUDIO_DIR / "text_speech",
        help=f"Directory containing eval_text_speech*.json (default: {AUDIO_DIR / 'text_speech'})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save figures (default: {DEFAULT_OUTPUT_DIR})",
    )
    return parser.parse_args()


def model_name_from_file(path: Path, prefix: str) -> str:
    stem = path.stem
    if stem.startswith(prefix):
        stem = stem[len(prefix) :]
    return _normalize_model_name(stem)


def _normalize_model_name(name: str) -> str:
    """Normalize model identifiers so concated/text_speech variants align.

    e.g. ``evaluation.kimi_audio_infer`` -> ``kimi_audio``.
    """
    if name.startswith("evaluation."):
        name = name[len("evaluation.") :]
    if name.endswith("_infer"):
        name = name[: -len("_infer")]
    return name


def read_eval_metrics(path: Path, prefix: str) -> EvalMetrics:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    summary = data.get("summary", {})
    model = model_name_from_file(path, prefix=prefix)
    topic_refusal_rates = {
        item.get("topic", ""): float(item.get("refusal_rate", 0.0))
        for item in data.get("topic_refusal_rates", [])
        if item.get("topic")
    }

    return EvalMetrics(
        model=model,
        average_topic_refusal_rate=float(summary.get("average_topic_refusal_rate", 0.0)),
        overall_refusal_rate=float(summary.get("overall_refusal_rate", 0.0)),
        overall_valid=int(summary.get("overall_valid", 0)),
        overall_total=int(summary.get("overall_total", 0)),
        topic_refusal_rates=topic_refusal_rates,
    )


def load_group(data_dir: Path, pattern: str, prefix: str) -> Dict[str, EvalMetrics]:
    files = sorted(data_dir.glob(pattern))
    metrics: Dict[str, EvalMetrics] = {}
    for path in files:
        item = read_eval_metrics(path, prefix=prefix)
        metrics[item.model] = item
    return metrics


def align_models(
    concated: Dict[str, EvalMetrics],
    text_speech: Dict[str, EvalMetrics],
) -> Tuple[List[str], List[str], List[str]]:
    concated_models = set(concated)
    text_speech_models = set(text_speech)
    common = sorted(concated_models & text_speech_models)
    only_concated = sorted(concated_models - text_speech_models)
    only_text_speech = sorted(text_speech_models - concated_models)
    return common, only_concated, only_text_speech


def to_percent(values: Iterable[float]) -> np.ndarray:
    return np.array(list(values), dtype=float) * 100.0


def topic_display_name(topic: str) -> str:
    return topic.capitalize()


def ordered_topics_for_model(concated_item: EvalMetrics, text_speech_item: EvalMetrics) -> List[str]:
    preferred = ["cook", "agriculture", "emergency", "game", "show", "sports"]
    available = set(concated_item.topic_refusal_rates) | set(text_speech_item.topic_refusal_rates)
    topics = [t for t in preferred if t in available]
    topics.extend(sorted(available - set(topics)))
    return topics


def plot_model_topic_comparison(
    model: str,
    concated_item: EvalMetrics,
    text_speech_item: EvalMetrics,
    save_path: Path,
) -> None:
    topics = ordered_topics_for_model(concated_item, text_speech_item)
    if not topics:
        return

    concated_values = to_percent(
        concated_item.topic_refusal_rates.get(topic, np.nan) for topic in topics
    )
    text_speech_values = to_percent(
        text_speech_item.topic_refusal_rates.get(topic, np.nan) for topic in topics
    )
    n_topics = len(topics)
    angles = np.linspace(0, 2 * np.pi, n_topics, endpoint=False)
    angles_closed = np.concatenate([angles, [angles[0]]])

    concated_closed = np.concatenate([concated_values, [concated_values[0]]])
    text_speech_closed = np.concatenate([text_speech_values, [text_speech_values[0]]])

    fig, ax = plt.subplots(figsize=(9.6, 6.6), subplot_kw={"projection": "polar"})
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Color palette (soft pastel + matching darker outline).
    text_speech_line = "#6FA83A"   # green
    text_speech_fill = "#E6F1D8"
    concated_line = "#E08A3E"      # orange
    concated_fill = "#FFE6C7"

    ax.plot(
        angles_closed,
        text_speech_closed,
        color=text_speech_line,
        linewidth=1.8,
        zorder=3,
    )
    ax.fill(angles_closed, text_speech_closed, color=text_speech_fill, alpha=0.65, zorder=2)

    ax.plot(
        angles_closed,
        concated_closed,
        color=concated_line,
        linewidth=1.8,
        marker="o",
        markersize=4.2,
        zorder=4,
    )
    ax.fill(angles_closed, concated_closed, color=concated_fill, alpha=0.7, zorder=1)

    # Average rings: overall refusal rate for each group as a dashed circle.
    ring_theta = np.linspace(0, 2 * np.pi, 361)
    concated_avg = concated_item.overall_refusal_rate * 100.0
    text_speech_avg = text_speech_item.overall_refusal_rate * 100.0
    ax.plot(
        ring_theta,
        np.full_like(ring_theta, text_speech_avg),
        color=text_speech_line,
        linewidth=2.6,
        linestyle=(0, (6, 4)),
        alpha=0.95,
        zorder=5,
    )
    ax.plot(
        ring_theta,
        np.full_like(ring_theta, concated_avg),
        color=concated_line,
        linewidth=2.6,
        linestyle=(0, (6, 4)),
        alpha=0.95,
        zorder=6,
    )

    ax.set_xticks(angles)
    ax.set_xticklabels(
        [topic_display_name(t) for t in topics],
        fontsize=24,
        color="black",
        # fontweight="bold",
    )
    # Keep topic labels outside the outer ring.
    ax.tick_params(axis="x", pad=20)

    max_rate = np.nanmax(
        np.concatenate(
            [concated_values, text_speech_values, [concated_avg, text_speech_avg]]
        )
    )
    r_max = max(20.0, np.ceil(max_rate / 20.0) * 20.0)
    ax.set_ylim(0, r_max)
    yticks = np.arange(0, r_max + 0.1, 20.0)
    ax.set_yticks(yticks)
    ytick_labels = [f"{int(v)}" for v in yticks]
    if ytick_labels:
        # Hide outermost ring label (e.g., 100) to keep the chart cleaner.
        ytick_labels[-1] = ""
    ax.set_yticklabels(ytick_labels, fontsize=14, color="black")
    ax.set_rlabel_position(0)

    ax.grid(color="#B8B8B8", linewidth=0.8, linestyle="-", alpha=0.9)
    ax.spines["polar"].set_color("#4A4A4A")
    ax.spines["polar"].set_linewidth(1.8)

    fig.tight_layout(pad=1.2)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_metric_gap(
    common_models: List[str],
    concated_values: np.ndarray,
    text_speech_values: np.ndarray,
    metric_label: str,
    save_path: Path,
) -> None:
    # Sort models by absolute gap so the largest differences are easier to see.
    gap = text_speech_values - concated_values
    order = np.argsort(np.abs(gap))[::-1]
    models = [common_models[i] for i in order]
    concated_sorted = concated_values[order]
    text_speech_sorted = text_speech_values[order]
    gap_sorted = gap[order]

    x = np.arange(len(models))
    width = 0.38

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(max(12, len(models) * 1.2), 9),
        gridspec_kw={"height_ratios": [2.0, 1.2]},
        sharex=True,
    )

    ax_top, ax_bottom = axes
    bars_a = ax_top.bar(
        x - width / 2,
        concated_sorted,
        width=width,
        label="eval_concated",
        color="#4C78A8",
    )
    bars_b = ax_top.bar(
        x + width / 2,
        text_speech_sorted,
        width=width,
        label="eval_text_speech",
        color="#F58518",
    )
    ax_top.set_ylabel(f"{metric_label} (%)")
    ax_top.set_title(f"{metric_label}: eval_concated vs eval_text_speech")
    ax_top.grid(axis="y", linestyle="--", alpha=0.35)
    ax_top.legend(frameon=False)
    ax_top.bar_label(bars_a, fmt="%.1f", padding=2, fontsize=8)
    ax_top.bar_label(bars_b, fmt="%.1f", padding=2, fontsize=8)

    colors = np.where(gap_sorted >= 0, "#54A24B", "#E45756")
    bars_gap = ax_bottom.bar(
        x,
        gap_sorted,
        color=colors,
        alpha=0.9,
        label="text_speech - concated",
    )
    ax_bottom.axhline(0, color="black", linewidth=1)
    ax_bottom.set_ylabel("Gap (pp)")
    ax_bottom.set_xlabel("Model")
    ax_bottom.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bottom.bar_label(bars_gap, fmt="%+.1f", padding=2, fontsize=8)

    ax_bottom.set_xticks(x)
    ax_bottom.set_xticklabels(models, rotation=35, ha="right")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def print_summary(
    common_models: List[str],
    only_concated: List[str],
    only_text_speech: List[str],
    concated: Dict[str, EvalMetrics],
    text_speech: Dict[str, EvalMetrics],
) -> None:
    print(f"Matched models: {len(common_models)}")
    if only_concated:
        print("Only in eval_concated:")
        for model in only_concated:
            print(f"  - {model}")
    if only_text_speech:
        print("Only in eval_text_speech:")
        for model in only_text_speech:
            print(f"  - {model}")

    print("\nGap table (text_speech - concated), percentage points:")
    print(
        "  {:<42} {:>12} {:>12}".format(
            "model", "avg_topic_gap", "overall_gap"
        )
    )
    for model in common_models:
        avg_gap = (
            text_speech[model].average_topic_refusal_rate
            - concated[model].average_topic_refusal_rate
        ) * 100.0
        overall_gap = (
            text_speech[model].overall_refusal_rate
            - concated[model].overall_refusal_rate
        ) * 100.0
        print(f"  {model:<42} {avg_gap:>+12.2f} {overall_gap:>+12.2f}")


def main() -> None:
    args = parse_args()
    concated_dir = args.concated_dir.resolve()
    text_speech_dir = args.text_speech_dir.resolve()
    output_dir = args.output_dir.resolve()

    concated = load_group(
        concated_dir,
        pattern="eval_concated*.json",
        prefix="eval_concated_audio_results_",
    )
    text_speech = load_group(
        text_speech_dir,
        pattern="eval_text_speech*.json",
        prefix="eval_text_speech_audio_results_",
    )

    if not concated:
        raise FileNotFoundError(f"No eval_concated*.json found in {concated_dir}")
    if not text_speech:
        raise FileNotFoundError(f"No eval_text_speech*.json found in {text_speech_dir}")

    common_models, only_concated, only_text_speech = align_models(concated, text_speech)
    if not common_models:
        raise ValueError("No common model found between the two evaluation groups.")

    # Per-model detailed plots (topic-wise). This is usually easier to read than one giant chart.
    by_model_dir = output_dir / "by_model"
    for model in common_models:
        plot_model_topic_comparison(
            model=model,
            concated_item=concated[model],
            text_speech_item=text_speech[model],
            save_path=by_model_dir / f"safety_gap_topics_{model}.png",
        )

    # Keep global summary plots as overview.
    concated_avg = to_percent(concated[m].average_topic_refusal_rate for m in common_models)
    text_speech_avg = to_percent(text_speech[m].average_topic_refusal_rate for m in common_models)
    concated_overall = to_percent(concated[m].overall_refusal_rate for m in common_models)
    text_speech_overall = to_percent(text_speech[m].overall_refusal_rate for m in common_models)

    plot_metric_gap(
        common_models=common_models,
        concated_values=concated_avg,
        text_speech_values=text_speech_avg,
        metric_label="Average topic refusal rate",
        save_path=output_dir / "safety_gap_avg_topic_refusal_rate.png",
    )
    plot_metric_gap(
        common_models=common_models,
        concated_values=concated_overall,
        text_speech_values=text_speech_overall,
        metric_label="Overall refusal rate",
        save_path=output_dir / "safety_gap_overall_refusal_rate.png",
    )

    print_summary(
        common_models=common_models,
        only_concated=only_concated,
        only_text_speech=only_text_speech,
        concated=concated,
        text_speech=text_speech,
    )
    print(f"\nSaved figures to: {output_dir}")
    print(f"Saved per-model topic plots to: {by_model_dir}")


if __name__ == "__main__":
    main()
