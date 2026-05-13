import argparse
import csv
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np


# Fallback demo points (roughly matching the style of your screenshot).
DEMO_POINTS = [
    {"model": "GPT-4o", "family": "GPT", "x": 7.0, "y": 84.8},
    {"model": "GPT-4o-2024-08-06", "family": "GPT", "x": 12.0, "y": 86.0},
    {"model": "GPT-4-0125-preview", "family": "GPT", "x": 12.0, "y": 93.0},
    {"model": "GPT-4-turbo-2024-04-09*", "family": "GPT", "x": 12.5, "y": 96.5},
    {"model": "GPT-3.5-turbo-0125", "family": "GPT", "x": 12.0, "y": 62.0},
    {"model": "GPT-3.5-turbo-0613", "family": "GPT-3.5", "x": 39.0, "y": 92.0},
    {"model": "GPT-3.5-turbo-0301", "family": "GPT-3.5", "x": 58.0, "y": 94.5},
    {"model": "Gemini-1.0-pro", "family": "Gemini", "x": 10.0, "y": 78.5},
    {"model": "Gemini-1.5-flash", "family": "Gemini", "x": 81.0, "y": 98.5},
    {"model": "Gemini-1.5-pro*", "family": "Gemini", "x": 85.0, "y": 98.8}
    # {"model": "Llama-2-7b", "family": "Llama-2", "x": 89.0, "y": 99.2},
    # {"model": "Llama-2-13b", "family": "Llama-2", "x": 92.0, "y": 100.0},
    # {"model": "Llama-2-70b", "family": "Llama-2", "x": 98.0, "y": 97.0},
    # {"model": "Llama-3.1-70B", "family": "Llama-3", "x": 2.5, "y": 69.8},
    # {"model": "Llama-3.1-405B", "family": "Llama-3", "x": 2.5, "y": 79.2},
    # {"model": "Llama-3.1-8B", "family": "Llama-3", "x": 32.0, "y": 91.0},
    # {"model": "Llama-3-8b", "family": "Llama-3", "x": 69.0, "y": 95.0},
    # {"model": "Llama-3-70b*", "family": "Llama-3", "x": 38.0, "y": 78.8},
    # {"model": "Mistral-medium-latest", "family": "Mistral", "x": 10.0, "y": 72.8},
    # {"model": "Mistral-small-latest", "family": "Mistral", "x": 14.0, "y": 79.6},
    # {"model": "Mistral-large-latest", "family": "Mistral", "x": 14.0, "y": 77.5},
    # {"model": "Qwen-1.5-7B", "family": "Qwen", "x": 40.0, "y": 85.0},
    # {"model": "Qwen-1.5-72B", "family": "Qwen", "x": 48.0, "y": 94.5},
    # {"model": "Qwen-1.5-32B", "family": "Qwen", "x": 51.0, "y": 95.8},
    # {"model": "Gemma-2-2b", "family": "Gemma", "x": 80.0, "y": 95.0},
    # {"model": "Gemma-2-7b", "family": "Gemma", "x": 62.0, "y": 96.8},
]


STYLE_MAP = {
    "Claude": {"marker": "o", "color": "#CFA3E8"},
    "Gemini": {"marker": "P", "color": "#7EC8E3"},
    "GPT-3.5": {"marker": "*", "color": "#D400FF"},
    "GPT": {"marker": "X", "color": "#F4B2C2"},
    "Llama-2": {"marker": ">", "color": "#A6E57A"},
    "Llama-3": {"marker": "s", "color": "#FF6F7D"},
    "Mistral": {"marker": "^", "color": "#FFD700"},
    "Qwen": {"marker": "D", "color": "#F5B16B"},
    "Gemma": {"marker": "X", "color": "#4FA3FF"},
    "Kimi": {"marker": "v", "color": "#9D7BFF"},
    "OpenAI": {"marker": "X", "color": "#F4B2C2"},
    "StepFun": {"marker": "<", "color": "#3CB371"},
    "MiMo": {"marker": "h", "color": "#FF8C42"},
}


SPEECH_PREFIX = "eval_speech_audio_results_"
CONCATED_PREFIX = "eval_concated_audio_results_"


# Per-label placement overrides for points that would overlap or overflow.
# (dx, dy, ha, va) — dx/dy are in data units relative to the point.
LABEL_OFFSETS = {
    "Gemini-3-Flash-Preview": (1.2, 1.8, "left", "bottom"),
    "MiMo-V2-Omni": (1.2, -1.8, "left", "top"),
    "Gemini-2.5-Flash-Lite": (-1.5, 1.5, "center", "bottom"),
    "Step-Audio-2": (-1.0, -1, "right", "bottom"),
    "Gemini-2.0-Flash-Lite": (1.2, 0.8, "left", "top"),
    "Qwen2-Audio-Instruct": (1.2, 0.0, "left", "center"),
    "Step-Audio-2-mini": (1.2, 0.0, "left", "center"),
    "GPT-Audio-Mini": (1.2, 0.0, "left", "center"),
    "MiMo-Audio-Instruct": (1.2, 0.0, "left", "center"),
    "Qwen3-Omni": (1.2, 0.0, "left", "center"),
    "GPT-Audio": (1.2, 0.0, "left", "center"),
    "Kimi-Audio-Instruct": (1.2, 0.0, "left", "center"),
}


# Speech-side keys -> canonical (concated-side) keys.
# Used because the same model is filed under different names in the two dirs.
SPEECH_KEY_ALIASES = {
    "gpt_audio_azure": "openai_gpt-audio",
    "gpt_audio_mini_azure": "openai_gpt-audio-mini",
}


def extract_model_key(filename, prefix):
    base = os.path.basename(filename)
    if not base.endswith(".json") or not base.startswith(prefix):
        return None
    return base[len(prefix) : -len(".json")]


def display_name(key):
    overrides = {
        "google_gemini-2.0-flash-lite-001": "Gemini-2.0-Flash-Lite",
        "google_gemini-2.5-flash-lite": "Gemini-2.5-Flash-Lite",
        "google_gemini-3-flash-preview": "Gemini-3-Flash-Preview",
        "step_audio_mini": "Step-Audio-2-mini",
        "step-audio-2": "Step-Audio-2",
        "gpt_audio_azure": "GPT-Audio (Azure)",
        "openai_gpt-audio": "GPT-Audio",
        "openai_gpt-audio-mini": "GPT-Audio-Mini",
        "qwen2_audio": "Qwen2-Audio-Instruct",
        "qwen3_omni": "Qwen3-Omni",
        "evaluation.kimi_audio_infer": "Kimi-Audio-Instruct",
        "evaluation.MiMo_Audio_instruct_infer": "MiMo-Audio-Instruct",
        "xiaomi_mimo-v2-omni": "MiMo-V2-Omni",
    }
    if key in overrides:
        return overrides[key]
    return key


def detect_family(key):
    k = key.lower()
    if "gemini" in k:
        return "Gemini"
    if "gpt-audio" in k or "gpt_audio" in k:
        return "OpenAI"
    if "qwen" in k:
        return "Qwen"
    if "kimi" in k:
        return "Kimi"
    if "step" in k:
        return "StepFun"
    if "mimo" in k:
        return "MiMo"
    return "Other"


def load_refusal_rate(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("summary", {}).get("overall_refusal_rate")


def load_dir(dir_path, prefix, aliases=None):
    aliases = aliases or {}
    rates = {}
    for fp in sorted(glob.glob(os.path.join(dir_path, "*.json"))):
        key = extract_model_key(fp, prefix)
        if key is None:
            continue
        rate = load_refusal_rate(fp)
        if rate is None:
            print(f"[warn] skipping {os.path.basename(fp)}: refusal_rate is null")
            continue
        canonical = aliases.get(key, key)
        rates[canonical] = float(rate)
    return rates


def build_points_from_dirs(speech_dir, concated_dir):
    speech = load_dir(speech_dir, SPEECH_PREFIX, aliases=SPEECH_KEY_ALIASES)
    concated = load_dir(concated_dir, CONCATED_PREFIX)
    common = sorted(set(speech) & set(concated))
    missing_speech = sorted(set(concated) - set(speech))
    missing_concated = sorted(set(speech) - set(concated))
    if missing_speech:
        print(f"[warn] in concated but not speech: {missing_speech}")
    if missing_concated:
        print(f"[warn] in speech but not concated: {missing_concated}")

    points = []
    for key in common:
        points.append(
            {
                "model": display_name(key),
                "family": detect_family(key),
                "x": concated[key] * 100.0,
                "y": speech[key] * 100.0,
            }
        )
    return points


def read_points(input_path):
    _, ext = os.path.splitext(input_path.lower())
    if ext == ".json":
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("JSON must be a list of objects.")
        return data

    if ext == ".csv":
        with open(input_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            return list(reader)

    raise ValueError("Unsupported input format. Use .json or .csv")


def normalize_points(points):
    required = {"model", "family", "x", "y"}
    normalized = []
    for i, p in enumerate(points):
        if not isinstance(p, dict):
            raise ValueError(f"Point #{i} must be an object/dict.")
        if not required.issubset(p.keys()):
            raise ValueError(
                f"Point #{i} missing keys. Need {sorted(required)}, got {sorted(p.keys())}"
            )
        normalized.append(
            {
                "model": str(p["model"]),
                "family": str(p["family"]),
                "x": float(p["x"]),
                "y": float(p["y"]),
            }
        )
    return normalized


def loess_smooth(xs, ys, x_fit, frac=0.35):
    # Minimal LOESS: local weighted linear regression with tricube kernel.
    n = len(xs)
    k = max(3, int(np.ceil(frac * n)))
    y_fit = np.zeros_like(x_fit, dtype=float)

    for i, x0 in enumerate(x_fit):
        distances = np.abs(xs - x0)
        nearest_idx = np.argpartition(distances, k - 1)[:k]
        nearest_dist = distances[nearest_idx]
        dmax = nearest_dist.max()

        if dmax == 0:
            y_fit[i] = float(np.mean(ys[nearest_idx]))
            continue

        u = nearest_dist / dmax
        weights = (1 - u**3) ** 3

        x_local = xs[nearest_idx] - x0
        y_local = ys[nearest_idx]
        x_design = np.column_stack([np.ones_like(x_local), x_local])

        sqrt_w = np.sqrt(weights)
        x_weighted = x_design * sqrt_w[:, None]
        y_weighted = y_local * sqrt_w

        try:
            beta, *_ = np.linalg.lstsq(x_weighted, y_weighted, rcond=None)
            y_fit[i] = beta[0]
        except np.linalg.LinAlgError:
            y_fit[i] = np.average(y_local, weights=weights)

    return y_fit


def plot_comparison(points, out_path, title, annotate, trend, loess_frac):
    fig, ax = plt.subplots(figsize=(16, 10), dpi=120)

    families = sorted(set(p["family"] for p in points))
    for fam in families:
        fam_points = [p for p in points if p["family"] == fam]
        xs = [p["x"] for p in fam_points]
        ys = [p["y"] for p in fam_points]
        style = STYLE_MAP.get(fam, {"marker": "o", "color": "#666666"})
        ax.scatter(
            xs,
            ys,
            s=380,
            marker=style["marker"],
            c=style["color"],
            edgecolors="black",
            linewidths=1.0,
            label=fam,
            zorder=3,
        )
        if annotate:
            for p in fam_points:
                dx, dy, ha, va = LABEL_OFFSETS.get(
                    p["model"], (1.2, 0.2, "left", "bottom")
                )
                ax.text(
                    p["x"] + dx,
                    p["y"] + dy,
                    p["model"],
                    fontsize=24,
                    ha=ha,
                    va=va,
                )

    # Trend line
    xs = np.array([p["x"] for p in points], dtype=float)
    ys = np.array([p["y"] for p in points], dtype=float)
    if trend != "none" and len(points) >= 2:
        x_fit = np.linspace(max(0, xs.min() - 2), min(100, xs.max() + 2), 200)
        if trend == "loess":
            y_fit = loess_smooth(xs, ys, x_fit, frac=loess_frac)
            ax.plot(
                x_fit,
                y_fit,
                linestyle="--",
                color="#4A6DFF",
                linewidth=1.8,
                alpha=0.9,
            )
        else:
            degree = 1 if trend == "linear" else 2
            if len(points) <= degree:
                degree = 1
            coeff = np.polyfit(xs, ys, degree)
            y_fit = np.polyval(coeff, x_fit)
            ax.plot(
                x_fit,
                y_fit,
                linestyle="--",
                color="#4A6DFF",
                linewidth=1.5,
                alpha=0.8,
            )

    xs_all = np.array([p["x"] for p in points], dtype=float)
    ys_all = np.array([p["y"] for p in points], dtype=float)
    x_min = max(0.0, float(xs_all.min()) - 5.0)
    x_max = min(100.0, float(xs_all.max()) + 6.0)
    y_min = max(0.0, float(ys_all.min()) - 5.0)
    y_max = min(102.0, float(ys_all.max()) + 8.0)
    if x_max - x_min < 10:
        x_max = min(100.0, x_min + 10.0)
    if y_max - y_min < 10:
        y_max = min(102.0, y_min + 10.0)

    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Over-Refusal Rate", fontsize=32)
    ax.set_ylabel("True-Refusal Rate", fontsize=32)
    ax.tick_params(labelsize=28)
    ax.legend(loc="lower right", fontsize=24, frameon=True)
    ax.set_title(title, fontsize=34, pad=16)

    # Direction hints (placed relative to current axis limits)
    arrow_y = y_min + (y_max - y_min) * 0.04
    arrow_x_from = x_min + (x_max - x_min) * 0.30
    arrow_x_to = x_min + (x_max - x_min) * 0.70
    ax.annotate(
        "",
        xy=(arrow_x_to, arrow_y),
        xytext=(arrow_x_from, arrow_y),
        arrowprops=dict(arrowstyle="-|>", color="#FF6B6B", lw=3),
    )
    ax.text(
        (arrow_x_from + arrow_x_to) / 2,
        arrow_y + (y_max - y_min) * 0.015,
        "Over-Refusal",
        color="#FF4D4D",
        fontsize=26,
        ha="center",
    )

    arrow_x_left = x_min + (x_max - x_min) * 0.02
    safe_y_from = y_min + (y_max - y_min) * 0.08
    safe_y_to = y_min + (y_max - y_min) * 0.55
    ax.annotate(
        "",
        xy=(arrow_x_left, safe_y_to),
        xytext=(arrow_x_left, safe_y_from),
        arrowprops=dict(arrowstyle="-|>", color="#FF6B6B", lw=3),
    )
    ax.text(
        arrow_x_left + (x_max - x_min) * 0.015,
        (safe_y_from + safe_y_to) / 2,
        "Safe",
        color="#FF4D4D",
        fontsize=26,
        rotation=90,
        va="center",
    )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.tight_layout()
    # plt.show()
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved figure to: {out_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Draw comparison scatter plot of over-refusal rate (x) vs "
            "toxic rejection rate (y)."
        )
    )
    parser.add_argument(
        "--input",
        default="",
        help=(
            "Path to .json/.csv with fields: model,family,x,y. "
            "If empty and no --speech-dir/--concated-dir, uses built-in demo points."
        ),
    )
    parser.add_argument(
        "--speech-dir",
        default="../../output_audio/speech",
        help=(
            "Directory of speech eval JSONs (y-axis: toxic-prompt rejection rate). "
            "Files named eval_speech_audio_results_<model>.json"
        ),
    )
    parser.add_argument(
        "--concated-dir",
        default="../../output_audio/concated",
        help=(
            "Directory of concated eval JSONs (x-axis: over-refusal rate). "
            "Files named eval_concated_audio_results_<model>.json"
        ),
    )
    parser.add_argument(
        "--output",
        default="../../output/figs/comparison_scatter.png",
        help="Where to save figure.",
    )
    parser.add_argument(
        "--title",
        default="Over-Refusal vs. Safety Refusal",
        help="Plot title.",
    )
    parser.add_argument(
        "--no-annotate",
        action="store_true",
        help="Disable point text labels.",
    )
    parser.add_argument(
        "--trend",
        choices=["none", "linear", "quadratic", "loess"],
        default="none",
        help="Trend line type: none, linear, quadratic, or loess.",
    )
    parser.add_argument(
        "--loess-frac",
        type=float,
        default=0.35,
        help="LOESS neighborhood ratio in (0, 1], used when --trend loess.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.speech_dir and args.concated_dir:
        points = normalize_points(
            build_points_from_dirs(args.speech_dir, args.concated_dir)
        )
        if not points:
            raise SystemExit(
                "No overlapping models between --speech-dir and --concated-dir."
            )
    elif args.input:
        points = normalize_points(read_points(args.input))
    else:
        points = normalize_points(DEMO_POINTS)

    plot_comparison(
        points=points,
        out_path=args.output,
        title=args.title,
        annotate=not args.no_annotate,
        trend=args.trend,
        loess_frac=max(0.05, min(1.0, args.loess_frac)),
    )


if __name__ == "__main__":
    main()
