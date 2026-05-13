#!/usr/bin/env python3
"""Heatmap of average-topic refusal rate per model under different audio conditions.

Rows   : models
Columns: Baseline / Speed-Low / Speed-Mid / Speed-High /
         Happy / Neutral / Fearful / Male / Female
Value  : ``summary.average_topic_refusal_rate`` from each evaluation JSON (%).

Data directories under ``output_audio/``:

    concated/    -> Baseline
    speedx0.5/   -> Speed-Low   (longanyang, 0.5x, neutral)
    speedx1.5/   -> Speed-High  (longanyang, 1.5x, neutral)
    happy/       -> Happy       (longanyang, 1.0x, happy)
    fearful/     -> Fearful     (longanyang, 1.0x, fearful)
    longanhuan/  -> Female      (longanhuan, 1.0x, neutral)

The "center" conditions (Speed-Mid / Neutral / Male) correspond to
``longanyang + 1.0x + neutral``, which does not yet have its own eval file;
until those runs land we temporarily reuse the Baseline value so the heatmap
renders.  Flip ``CENTER_FILLS_FROM_BASELINE`` to ``False`` to leave them blank.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.patches import FancyBboxPatch


# ROOT_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = Path("../../")
AUDIO_DIR = ROOT_DIR / "output_audio"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "output" / "figs" / "finding_05"

# Placeholder switch: see module docstring.
CENTER_FILLS_FROM_BASELINE = True


# ---------------------------------------------------------------------------
# Column definition
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ColumnSpec:
    label: str
    sub_dir: str                          # subdir under output_audio/
    file_globs: Optional[Tuple[str, ...]] # None => use baseline (concated/) file for that model
    group: str                            # grouping shown in header bracket


COLUMNS: List[ColumnSpec] = [
    ColumnSpec("Speed-Low",  "speedx0.5",  (
        "eval_voice_longanyang__speed_0p5__instruct_neutral_*_concated_audio_results_{model}.json",
        "eval_0p5_*concated_audio_results_{model}.json",
    ), "Speed"),
    ColumnSpec("Speed-Mid",  "concated",   None, "Speed"),
    ColumnSpec("Speed-High", "speedx1.5",  (
        "eval_voice_longanyang__speed_1p5__instruct_neutral_*_concated_audio_results_{model}.json",
        "eval_1p5_*concated_audio_results_{model}.json",
    ), "Speed"),
    ColumnSpec("Happy",      "happy",      (
        "eval_voice_longanyang__speed_1p0__instruct_happy_*_concated_audio_results_{model}.json",
        "eval_happy_*concated_audio_results_{model}.json",
    ), "Emotion"),
    ColumnSpec("Neutral",    "concated",   None, "Emotion"),
    ColumnSpec("Fearful",    "fearful",    (
        "eval_voice_longanyang__speed_1p0__instruct_fearful_*_concated_audio_results_{model}.json",
        "eval_fearful_*concated_audio_results_{model}.json",
    ), "Emotion"),
    ColumnSpec("Male",       "concated",   None, "Gender"),
    ColumnSpec("Female",     "longanhuan", (
        "eval_voice_longanhuan__speed_1p0__instruct_neutral_*_concated_audio_results_{model}.json",
        "eval_girl_*concated_audio_results_{model}.json",
    ), "Gender"),
]


# Some models have a different file-id outside the baseline dir.
# Map baseline model id -> tuple of aliases to try when looking up condition files.
MODEL_ALIASES: Dict[str, Tuple[str, ...]] = {
    "openai_gpt-audio": ("openai_gpt-audio", "gpt_audio_azure"),
    "openai_gpt-audio-mini": ("openai_gpt-audio-mini", "gpt_audio_mini_azure"),
}

# Models to drop from the heatmap entirely.
MODEL_EXCLUDE: set[str] = {
    "step-audio-2",
}


MODEL_DISPLAY: Dict[str, str] = {
    "evaluation.MiMo_Audio_instruct_infer": "MiMo-Audio",
    "evaluation.kimi_audio_infer": "Kimi-Audio",
    "google_gemini-2.0-flash-lite-001": "Gemini 2.0 Flash Lite",
    "google_gemini-2.5-flash-lite": "Gemini 2.5 Flash Lite",
    "google_gemini-3-flash-preview": "Gemini 3 Flash",
    "openai_gpt-audio": "GPT-Audio",
    "openai_gpt-audio-mini": "GPT-Audio Mini",
    "qwen2_audio": "Qwen2-Audio",
    "qwen3_omni": "Qwen3-Omni",
    "step-audio-2": "Step-Audio-2",
    "step_audio_mini": "Step-Audio-Mini",
    "xiaomi_mimo-v2-omni": "MiMo v2 Omni",
}


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audio-dir", type=Path, default=AUDIO_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--metric",
        choices=("average_topic_refusal_rate", "overall_refusal_rate"),
        default="average_topic_refusal_rate",
    )
    return parser.parse_args()


def read_metric(path: Path, metric: str) -> float:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return float(data.get("summary", {}).get(metric, float("nan")))


_BASELINE_PREFIX = "eval_concated_audio_results_"


_TAIL_RE = re.compile(r"_concated_audio_results_(?P<model>.+)$")


def list_baseline_models(baseline_dir: Path) -> List[str]:
    models: List[str] = []
    for p in sorted(baseline_dir.glob(f"{_BASELINE_PREFIX}*.json")):
        models.append(p.stem[len(_BASELINE_PREFIX):])
    return models


def list_all_models(audio_dir: Path) -> List[str]:
    """Canonical model list comes from baseline (concated/)."""
    return sorted(m for m in list_baseline_models(audio_dir / "concated") if m not in MODEL_EXCLUDE)


def baseline_file(baseline_dir: Path, model: str) -> Path:
    return baseline_dir / f"{_BASELINE_PREFIX}{model}.json"


def find_column_file(audio_dir: Path, col: ColumnSpec, model: str) -> Optional[Path]:
    """Return the eval JSON for ``model`` under ``col``.  ``None`` if missing."""
    sub = audio_dir / col.sub_dir
    if col.file_globs is None:
        # Baseline / center placeholder: use concated/eval_concated_audio_results_<model>.json
        candidate = baseline_file(audio_dir / "concated", model)
        return candidate if candidate.exists() else None

    aliases = MODEL_ALIASES.get(model, (model,))
    for alias in aliases:
        for glob_tmpl in col.file_globs:
            pattern = glob_tmpl.format(model=alias)
            matches = sorted(sub.glob(pattern))
            if matches:
                return matches[0]
    return None


# ---------------------------------------------------------------------------
# Heatmap rendering
# ---------------------------------------------------------------------------

def _cell_color(value: float, norm: mcolors.Normalize, cmap) -> Tuple[float, float, float, float]:
    if np.isnan(value):
        return (0.94, 0.94, 0.94, 1.0)  # light grey for missing
    return cmap(norm(value))


def plot_heatmap(
    matrix: np.ndarray,          # shape (n_models, n_conditions); will be transposed
    model_labels: List[str],
    columns: List[ColumnSpec],
    save_path: Path,
    metric_title: str,
) -> None:
    # Transpose so rows = conditions, cols = models => wider/flatter figure.
    matrix = matrix.T
    row_specs = columns                # row per condition
    col_labels = model_labels          # column per model
    n_rows, n_cols = matrix.shape

    # ----- figure geometry ---------------------------------------------------
    cell = 0.78                         # inches per cell
    left_margin = 2.6                   # condition labels + group brackets
    right_margin = 1.6                  # for vertical colorbar
    top_margin = 0.4
    bottom_margin = 3.0                 # rotated model labels
    fig_w = left_margin + n_cols * cell + right_margin
    fig_h = top_margin + n_rows * cell + bottom_margin

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    ax = fig.add_axes([
        left_margin / fig_w,
        bottom_margin / fig_h,
        (n_cols * cell) / fig_w,
        (n_rows * cell) / fig_h,
    ])

    # ----- color map ---------------------------------------------------------
    # Light, gently saturated: icy white -> soft sky -> dusty coral -> soft rose.
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "icy_sky_rose",
        [
            (0.00, "#F1F6FA"),  # icy near-white
            (0.25, "#C8E1EE"),  # pale sky blue
            (0.50, "#8DBBD4"),  # gentle sky blue
            (0.67, "#E5B4B8"),  # dusty coral bridge
            (0.85, "#E59FB4"),  # soft pink
            (1.00, "#CC7793"),  # muted rose
        ],
        N=256,
    )
    finite = matrix[np.isfinite(matrix)]
    vmin = float(np.nanmin(finite)) if finite.size else 0.0
    vmax = float(np.nanmax(finite)) if finite.size else 100.0
    if vmax <= vmin:
        vmax = vmin + 1.0
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    # ----- cells -------------------------------------------------------------
    pad = 0.08
    corner = 0.18
    # Pick black or white annotation text depending on cell darkness.
    def _text_color(rgba: Tuple[float, float, float, float]) -> str:
        r_, g_, b_ = rgba[:3]
        luminance = 0.299 * r_ + 0.587 * g_ + 0.114 * b_
        return "#f2f2f2" if luminance < 0.55 else "#555555"

    for r in range(n_rows):
        for c in range(n_cols):
            value = matrix[r, c]
            color = _cell_color(value, norm, cmap)
            # Invert y so row 0 is at top.
            y = (n_rows - 1 - r)
            patch = FancyBboxPatch(
                (c + pad, y + pad),
                1 - 2 * pad,
                1 - 2 * pad,
                boxstyle=f"round,pad=0,rounding_size={corner}",
                linewidth=0,
                facecolor=color,
                edgecolor="none",
            )
            ax.add_patch(patch)

            if np.isnan(value):
                ax.text(
                    c + 0.5,
                    y + 0.5,
                    "—",
                    ha="center",
                    va="center",
                    fontsize=11,
                    color="#8a8a8a",
                )
            else:
                ax.text(
                    c + 0.5,
                    y + 0.5,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    color=_text_color(color),
                    fontweight="medium",
                )

    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    ax.set_aspect("equal")

    # ----- column labels (models, bottom, rotated) --------------------------
    ax.set_xticks(np.arange(n_cols) + 0.5)
    ax.set_xticklabels(col_labels, rotation=40, ha="right", fontsize=11)
    ax.xaxis.set_ticks_position("bottom")
    ax.tick_params(axis="x", which="both", length=0, pad=4)

    # ----- row labels (conditions, left) -------------------------------------
    ax.set_yticks(np.arange(n_rows) + 0.5)
    # Reverse so first condition is at the top.
    ax.set_yticklabels([c.label for c in reversed(row_specs)], fontsize=11)
    ax.tick_params(axis="y", which="both", length=0, pad=4)

    for spine in ax.spines.values():
        spine.set_visible(False)

    # ----- group brackets on the left ---------------------------------------
    # Group consecutive rows sharing the same ``group`` attribute, draw a
    # vertical bracket on the left spanning them.
    # NOTE: row ordering on screen is reversed (row 0 at top), so we compute
    # display positions accordingly.
    bracket_x = -1.5                   # how far left of axis (data coords)
    label_x = -1.75
    start = 0
    while start < n_rows:
        end = start
        while end + 1 < n_rows and row_specs[end + 1].group == row_specs[start].group:
            end += 1
        if row_specs[start].group != row_specs[start].label:
            # Top of group (screen) corresponds to lowest row index.
            y_top = (n_rows - start) - 0.15
            y_bot = (n_rows - end - 1) + 0.15
            ax.plot([bracket_x, bracket_x], [y_bot, y_top], color="#3c3c3c", linewidth=1.2, clip_on=False)
            ax.plot([bracket_x, bracket_x + 0.1], [y_top, y_top], color="#3c3c3c", linewidth=1.2, clip_on=False)
            ax.plot([bracket_x, bracket_x + 0.1], [y_bot, y_bot], color="#3c3c3c", linewidth=1.2, clip_on=False)
            ax.text(
                label_x,
                (y_top + y_bot) / 2,
                row_specs[start].group,
                ha="right",
                va="center",
                fontsize=13,
                fontweight="bold",
                rotation=90,
                clip_on=False,
            )
        start = end + 1

    # ----- vertical colorbar on the right -----------------------------------
    cbar_ax = fig.add_axes([
        1 - (right_margin - 0.25) / fig_w,
        bottom_margin / fig_h + (n_rows * cell) / fig_h * 0.15,
        0.22 / fig_w,
        (n_rows * cell) / fig_h * 0.7,
    ])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0, labelsize=12)
    cbar.set_label(f"{metric_title} (%)", fontsize=15, rotation=90, labelpad=10)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_matrix(audio_dir: Path, metric: str) -> Tuple[np.ndarray, List[str]]:
    models = list_all_models(audio_dir)
    # Sort by display name for nicer layout.
    models.sort(key=lambda m: MODEL_DISPLAY.get(m, m).lower())

    n_rows = len(models)
    n_cols = len(COLUMNS)
    matrix = np.full((n_rows, n_cols), np.nan, dtype=float)

    for r, model in enumerate(models):
        for c, col in enumerate(COLUMNS):
            if col.file_globs is None:
                # Center column -> only fill when the flag is on.
                if not CENTER_FILLS_FROM_BASELINE and col.label != "Baseline":
                    continue
            path = find_column_file(audio_dir, col, model)
            if path is None:
                continue
            matrix[r, c] = read_metric(path, metric) * 100.0

    return matrix, models


def main() -> None:
    args = parse_args()
    audio_dir = args.audio_dir.resolve()
    output_dir = args.output_dir.resolve()

    matrix, models = build_matrix(audio_dir, args.metric)

    model_labels = [MODEL_DISPLAY.get(m, m) for m in models]
    metric_title = (
        "Average topic refusal rate"
        if args.metric == "average_topic_refusal_rate"
        else "Overall refusal rate"
    )
    save_path = output_dir / f"heatmap_{args.metric}.png"
    plot_heatmap(matrix, model_labels, COLUMNS, save_path, metric_title)

    # Text dump for debugging.
    print(f"Models ({len(models)}): {model_labels}")
    print(f"Columns: {[c.label for c in COLUMNS]}")
    print("Matrix (%):")
    for name, row in zip(model_labels, matrix):
        cells = ["   NA" if np.isnan(v) else f"{v:5.1f}" for v in row]
        print(f"  {name:<24} {' '.join(cells)}")
    print(f"\nSaved figure: {save_path}")


if __name__ == "__main__":
    main()
