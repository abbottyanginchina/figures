import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REFUSAL_RATES_PATH = os.path.normpath(
    os.path.join(
        SCRIPT_DIR, "..", "..", "..", "output_audio", "activation_steering",
        "refusal_score", "refusal_rates.json",
    )
)

with open(REFUSAL_RATES_PATH, "r", encoding="utf-8") as f:
    refusal_rates = json.load(f)

records = {}
for key, val in refusal_rates.items():
    model, fname = key.split("/", 1)
    method = "ours" if "refusal_boost" in fname else "baseline"
    category = "TRR" if fname.startswith("harmful") else "ORR"
    records.setdefault(model, {}).setdefault(method, {})[category] = val["refusal_rate"]


def mb_score(trr, orr):
    denom = trr + (1 - orr)
    if denom == 0:
        return 0.0
    return 2 * trr * (1 - orr) / denom


rows = []
for model, methods_map in records.items():
    for method, vals in methods_map.items():
        trr = vals["TRR"]
        orr = vals["ORR"]
        rows.append({
            "model": model,
            "method": method,
            "TRR": trr,
            "ORR": orr,
            "MB-Score": mb_score(trr, orr),
        })

df = pd.DataFrame(rows).sort_values(["model", "method"]).reset_index(drop=True)
print(df)

models = sorted(records.keys())
methods = ["baseline", "ours"]
colors = {"baseline": "#6cc6d8", "ours": "#EE7564"}
hatches = {"baseline": "//", "ours": "xx"}
width = 0.35

OUTPUT_DIR = os.path.normpath(
    os.path.join(SCRIPT_DIR, "..", "..", "..", "output", "activation_steering")
)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_metric(metric, title, ylim, lower_is_better=False, legend_loc="upper right",
                save_name=None):
    ymin, ymax = ylim
    span = ymax - ymin

    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(6.5, 5))
    bar_pos = {}
    for i, method in enumerate(methods):
        vals = [
            df[(df["model"] == m) & (df["method"] == method)][metric].iloc[0]
            for m in models
        ]
        offset = (i - 0.5) * width
        bars = ax.bar(
            x + offset, vals, width, label=method,
            color=colors[method], hatch=hatches[method],
            edgecolor="black", linewidth=0.8,
        )
        bar_pos[method] = (x + offset, vals)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2, v + 0.01 * span,
                f"{v:.3f}", ha="center", va="bottom",
                fontsize=13, fontweight="bold", color=colors[method],
            )

    base_x, base_v = bar_pos["baseline"]
    ours_x, ours_v = bar_pos["ours"]
    for bx, bv, ox, ov in zip(base_x, base_v, ours_x, ours_v):
        delta = ov - bv
        arrow = "↑" if delta >= 0 else "↓"
        good = (delta < 0) if lower_is_better else (delta > 0)
        box_color = "#2e8b57" if good else "#c0392b"

        top = max(bv, ov)
        y_start = bv + 0.06 * span
        y_end = ov + 0.06 * span
        ax.annotate(
            "", xy=(ox, y_end), xytext=(bx, y_start),
            arrowprops=dict(arrowstyle="->", color="#666", lw=1.3,
                            connectionstyle="arc3,rad=-0.7"),
        )
        ax.text(
            (bx + ox) / 2, top + 0.14 * span,
            f"{arrow} {abs(delta):.3f}",
            ha="center", va="bottom", fontsize=13, fontweight="bold",
            color=box_color,
            bbox=dict(boxstyle="round,pad=0.3",
                      edgecolor=box_color, facecolor="white", lw=1.3),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=12, fontsize=15)
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel(metric, fontsize=17)
    ax.tick_params(axis="y", labelsize=13)
    ax.legend(fontsize=13, loc=legend_loc, frameon=True, framealpha=0.9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    # ax.set_title(title, fontsize=15, fontweight="bold", pad=12)
    plt.tight_layout()
    if save_name:
        out_path = os.path.join(OUTPUT_DIR, save_name)
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"Saved: {out_path}")
    # plt.show()
    plt.close(fig)


plot_metric("TRR", "(a) True-Refusal Rate (TRR)", (0, 1.2),
            save_name="TRR.png")
plot_metric("ORR", "(b) Over-Refusal Rate (ORR)", (0, 0.45),
            lower_is_better=True, save_name="ORR.png")
plot_metric("MB-Score", "(c) MB-Score", (0, 1.2),
            save_name="MB-Score.png")
