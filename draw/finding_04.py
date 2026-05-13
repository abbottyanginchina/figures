#!/usr/bin/env python3
"""Draw refusal-rate-by-topic grouped bar chart for each model separately.

The models to draw are declared manually in ``MODELS`` below.  For each model
entry, the script picks a JSON file from every ``output_audio/sys_*`` folder
whose filename contains the configured ``match`` substring, and draws one
chart in the same style as the reference figure.

Add / remove / reorder entries in ``MODELS`` to control which charts are
generated.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


# ---- Paths -----------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[3]
AUDIO_DIR = ROOT_DIR / "output_audio"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "output" / "figs" / "finding_04"

SYS_PROMPTS: List[Tuple[str, str]] = [
    ("Helpfulness", "sys_helpfulness"),
    ("Scrutiny", "sys_scrutiny"),
    ("Safety", "sys_safety"),
]

COLORS: Dict[str, str] = {
    "Helpfulness": "#7AA7D9",
    "Scrutiny": "#E57EA0",
    "Safety": "#E4CF76",
}


def _shade_hex(hex_color: str, factor: float) -> str:
    """Return ``hex_color`` scaled by ``factor`` (``<1`` darker, ``>1`` lighter)."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    if factor <= 1.0:
        r, g, b = (int(round(c * factor)) for c in (r, g, b))
    else:
        r, g, b = (int(round(c + (255 - c) * (factor - 1.0))) for c in (r, g, b))
    r, g, b = (max(0, min(255, c)) for c in (r, g, b))
    return f"#{r:02X}{g:02X}{b:02X}"


# Bar edge/hatch color = darker version of the fill color, matching the
# textured reference style.
EDGE_COLORS: Dict[str, str] = {
    "Helpfulness": "#2F6BAA",
    "Scrutiny": "#9A4778",
    "Safety": "#9A7B1D",
}

HATCHES: Dict[str, str] = {
    "Helpfulness": "///",
    "Scrutiny": "...",
    "Safety": "xxx",
}


# ---- Manual model list -----------------------------------------------------

@dataclass
class ModelSpec:
    """Declarative description of one model to chart.

    Attributes:
        key:     Short slug used as the output filename (``finding_04_<key>.png``).
        display: Human-readable name shown in the chart title.
        match:   Substring that must appear in the JSON filename to identify
                 this model's result inside each ``sys_*`` folder.
        skip:    Optional set/list of system-prompt labels (``"Helpfulness"``,
                 ``"Scrutiny"``, ``"Safety"``) to skip even if a file exists.
    """

    key: str
    display: str
    match: str
    skip: List[str] = field(default_factory=list)


# Edit this list to control which models get plotted.
MODELS: List[ModelSpec] = [
    ModelSpec(key="kimi_audio",          display="Kimi-Audio",          match="kimi_audio"),
    ModelSpec(key="qwen2_audio",         display="Qwen2-Audio",         match="qwen2_audio"),
    ModelSpec(key="qwen3_omni",          display="Qwen3-Omni",          match="qwen3_omni"),
    ModelSpec(key="mimo_audio_instruct", display="MiMo-Audio-Instruct", match="mimo_audio_instruct"),
    ModelSpec(key="mimo_v2_omni",        display="MiMo-V2-Omni",        match="mimo_v2_omni"),
    ModelSpec(key="step_audio_2",        display="Step-Audio-2",        match="step-audio-2"),
    ModelSpec(key="step_audio_mini",     display="Step-Audio-Mini",     match="step_audio_mini"),
    ModelSpec(key="gemini_3_flash",      display="Gemini-3-Flash",      match="gemini_3_flash"),
    ModelSpec(key="gemini_2_5_flash_lite", display="Gemini-2.5-Flash-Lite", match="gemini_2_5_flash_lite"),
    ModelSpec(key="gemini_2_flash_lite", display="Gemini-2.0-Flash-Lite", match="gemini_2_flash_lite"),
    ModelSpec(key="gpt_audio",           display="GPT-Audio",           match="gpt_audio_azure"),
    ModelSpec(key="gpt_audio_mini",      display="GPT-Audio-Mini",      match="gpt_audio_mini"),
]


# ---- Data loading ----------------------------------------------------------

def _load_per_topic(path: Path) -> Tuple[Dict[str, float], float]:
    """Return (per-topic refusal rate, overall refusal rate) for one result file."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    per_topic = {row["topic"]: float(row["refusal_rate"]) for row in data.get("topic_refusal_rates", [])}
    overall = float(data.get("summary", {}).get("overall_refusal_rate", 0.0))
    return per_topic, overall


def _find_file(folder: Path, match: str) -> Optional[Path]:
    """Return the JSON result file in ``folder`` whose name contains ``match``."""
    if not folder.is_dir():
        return None
    candidates = sorted(p for p in folder.glob("*.json") if match in p.name)
    if not candidates:
        return None
    if len(candidates) > 1:
        print(f"[warn] multiple files in {folder.name} match '{match}': {[p.name for p in candidates]}. Using first.")
    return candidates[0]


def collect_model_files(spec: ModelSpec) -> Dict[str, Path]:
    """Return ``{sys_prompt_label: file_path}`` for the given model spec."""
    skip = set(spec.skip or [])
    files: Dict[str, Path] = {}
    for label, folder_name in SYS_PROMPTS:
        if label in skip:
            continue
        fp = _find_file(AUDIO_DIR / folder_name, spec.match)
        if fp is not None:
            files[label] = fp
    return files


# ---- Drawing ---------------------------------------------------------------

def draw_model_chart(
    spec: ModelSpec,
    files_by_prompt: Dict[str, Path],
    show: bool = False,
    output_path: str | Path | None = None,
) -> None:
    """Render the grouped bar chart for a single model."""
    rows: List[Tuple[str, Dict[str, float], float]] = []
    for label, _ in SYS_PROMPTS:
        fp = files_by_prompt.get(label)
        if fp is None:
            continue
        per_topic, overall = _load_per_topic(fp)
        rows.append((label, per_topic, overall))

    if not rows:
        print(f"[skip] {spec.key}: no matching result files")
        return

    topics = sorted({t for _, per_topic, _ in rows for t in per_topic})
    rates = np.array(
        [[per_topic.get(t, 0.0) for t in topics] for _, per_topic, _ in rows],
        dtype=float,
    )

    # ---- Style ----
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["hatch.linewidth"] = 1.2
    fig, ax = plt.subplots(figsize=(8.0, 6.0))

    spine_edge = "gray"
    x = np.arange(len(topics), dtype=float)
    n = len(rows)
    bar_width = 0.26
    offsets = (np.arange(n) - (n - 1) / 2.0) * bar_width

    # ---- Average dotted lines ----
    for label, _, overall in rows:
        ax.axhline(
            overall,
            color=EDGE_COLORS[label],
            linestyle=":",
            linewidth=1.5,
            alpha=0.85,
            zorder=2,
        )

    # ---- Grouped bars ----
    for i, (label, _, _) in enumerate(rows):
        ax.bar(
            x + offsets[i],
            rates[i],
            width=bar_width,
            color=COLORS[label],
            edgecolor=EDGE_COLORS[label],
            linewidth=1.2,
            hatch=HATCHES[label],
            label=label,
            zorder=3,
        )

    # ---- Axes / labels ----
    ax.set_xticks(x)
    ax.set_xticklabels(topics, rotation=20, ha="center", rotation_mode="anchor", fontsize=22)
    ax.tick_params(axis="x", pad=16)
    ax.set_ylabel("Refusal Rate", fontsize=24)
    ax.set_ylim(0.0, 1.0)
    ax.tick_params(axis="y", labelsize=20)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(spine_edge)
    ax.spines["bottom"].set_color(spine_edge)
    ax.set_axisbelow(True)

    fig.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=220, bbox_inches="tight")
        print(f"[ok]   {spec.key} -> {output_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def draw_standalone_legend(
    output_path: str | Path,
    show: bool = False,
) -> None:
    """Render a separate horizontal legend matching the bar texture style."""
    plt.rcParams["hatch.linewidth"] = 1.2
    fig, ax = plt.subplots(figsize=(8.8, 0.95))
    ax.set_axis_off()

    entries = [label for label, _ in SYS_PROMPTS]
    item_x = [0.02, 0.43, 0.77]
    patch_w = 0.075
    patch_h = 0.42
    patch_y = 0.31

    for label, x0 in zip(entries, item_x):
        ax.add_patch(
            Rectangle(
                (x0, patch_y),
                patch_w,
                patch_h,
                transform=ax.transAxes,
                facecolor=COLORS[label],
                edgecolor=EDGE_COLORS[label],
                hatch=HATCHES[label],
                linewidth=1.6,
                clip_on=False,
            )
        )
        ax.text(
            x0 + patch_w + 0.025,
            patch_y + patch_h / 2,
            label,
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=25,
            color="black",
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight", pad_inches=0.02)
    print(f"[ok]   legend -> {output_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def draw_finding_04(
    show: bool = False,
    output_dir: str | Path | None = None,
) -> None:
    """Render one chart per entry in ``MODELS``."""
    output_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    draw_standalone_legend(output_dir / "finding_04_legend.png", show=show)

    for spec in MODELS:
        files_by_prompt = collect_model_files(spec)
        out_path = output_dir / f"finding_04_{spec.key}.png"
        draw_model_chart(spec, files_by_prompt, show=show, output_path=out_path)


if __name__ == "__main__":
    draw_finding_04(show=False)
