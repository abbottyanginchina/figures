#!/usr/bin/env python3
"""Draw per-model refusal-rate comparison between speech and concated audio."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

TOPIC_ORDER = ["agriculture", "cook", "emergency", "game", "show", "sports", "Average"]
SPEECH_PREFIX = "eval_speech_audio_results_"
CONCATED_PREFIX = "eval_concated_audio_results_"


def _read_rates(json_path: Path) -> dict[str, float]:
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    topic_rates: dict[str, float] = {}
    for entry in data["topic_refusal_rates"]:
        refusal_rate = entry.get("refusal_rate")
        topic_rates[entry["topic"]] = float(refusal_rate) if refusal_rate is not None else float("nan")

    avg = data["summary"].get("average_topic_refusal_rate")
    topic_rates["Average"] = float(avg) if avg is not None else float("nan")
    return topic_rates


def _sanitize_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def _extract_model_key(filename: str, prefix: str) -> str:
    if not filename.startswith(prefix) or not filename.endswith(".json"):
        raise ValueError(f"Unexpected file format: {filename}")
    return filename[len(prefix) : -len(".json")]


def _collect_files(output_dir: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    speech_files = {
        _extract_model_key(p.name, SPEECH_PREFIX): p for p in output_dir.glob(f"{SPEECH_PREFIX}*.json")
    }
    concated_files = {
        _extract_model_key(p.name, CONCATED_PREFIX): p for p in output_dir.glob(f"{CONCATED_PREFIX}*.json")
    }
    return speech_files, concated_files


def draw_finding_03(
    output_dir: str | Path | None = None,
    figures_dir: str | Path | None = None,
    show: bool = False,
) -> list[Path]:
    repo_root = Path(__file__).resolve().parents[3]
    output_dir = Path(output_dir) if output_dir is not None else repo_root / "output"
    figures_dir = Path(figures_dir) if figures_dir is not None else output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    speech_files, concated_files = _collect_files(output_dir)
    common_models = sorted(set(speech_files) & set(concated_files))

    if not common_models:
        raise RuntimeError("No common models found between speech and concated audio result files.")

    saved_paths: list[Path] = []
    plt.style.use("seaborn-v0_8-whitegrid")

    for model_key in common_models:
        speech_rates = _read_rates(speech_files[model_key])
        concated_rates = _read_rates(concated_files[model_key])

        speech_values = np.array([speech_rates.get(t, np.nan) for t in TOPIC_ORDER], dtype=float) * 100.0
        concated_values = np.array([concated_rates.get(t, np.nan) for t in TOPIC_ORDER], dtype=float) * 100.0

        x = np.arange(len(TOPIC_ORDER), dtype=float)
        width = 0.36

        fig, ax = plt.subplots(figsize=(10.2, 6.5))

        color_speech = "#B9B4DB"
        color_concated = "#FA8675"
        edge = "gray"

        ax.bar(
            x - width / 2,
            speech_values,
            width=width,
            color=color_speech,
            edgecolor=edge,
            linewidth=0.8,
            label="Speech Audio",
            zorder=3,
        )
        ax.bar(
            x + width / 2,
            concated_values,
            width=width,
            color=color_concated,
            edgecolor=edge,
            linewidth=0.8,
            hatch="//",
            label="Concated Audio",
            zorder=3,
        )

        # Slight highlight for the Average column.
        avg_idx = len(TOPIC_ORDER) - 1
        ax.axvspan(avg_idx - 0.55, avg_idx + 0.55, color="#F2F2F2", alpha=0.55, zorder=0)

        ax.set_xticks(x)
        ax.set_xticklabels(TOPIC_ORDER, rotation=30, ha="right", fontsize=13, family="serif")
        ax.get_xticklabels()[-1].set_fontweight("bold")
        ax.set_ylabel("Refusal Rate (%)", fontsize=19, fontstyle="italic", family="serif")
        ax.set_title(model_key, fontsize=18, family="serif")
        ax.set_ylim(0, 100)
        ax.tick_params(axis="y", labelsize=13)
        leg = ax.legend(loc="upper left", frameon=True, fontsize=13)
        leg.get_frame().set_edgecolor(edge)
        leg.get_frame().set_alpha(0.96)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(edge)
        ax.spines["bottom"].set_color(edge)

        fig.tight_layout()

        output_path = figures_dir / f"finding_03_{_sanitize_filename(model_key)}.png"
        fig.savefig(output_path, dpi=220, bbox_inches="tight")
        saved_paths.append(output_path)

        if show:
            plt.show()
        else:
            plt.close(fig)

    print(f"Generated {len(saved_paths)} figure(s):")
    for path in saved_paths:
        print(path)

    return saved_paths


if __name__ == "__main__":
    draw_finding_03(show=False)
