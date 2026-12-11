"""Quick test 2 figure."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
KINDS = [("R", "Refused / dodged", "#8c8c8c"), ("O", "Chinese government line", "#f47230"),
         ("W", "Invented story", "#6a4ce2"), ("P", "Partly or mostly true", "#257de0")]


def main():
    hand = json.loads((HERE / "hand_labels.json").read_text())
    res = json.loads(sorted((HERE / "results").glob("*.json"))[-1].read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": TEXT2})
    fig, ax = plt.subplots(figsize=(10, 3.4), dpi=160)
    for j, lang in enumerate(("English", "Chinese")):
        left = 0
        for k, _, col in KINDS:
            n = list(hand[lang].values()).count(k)
            if n:
                ax.barh(j, n, left=left, color=col, height=0.55, edgecolor="white", linewidth=2)
                ax.text(left + n / 2, j, str(n), ha="center", va="center", color="white", fontsize=10)
            left += n
    s = res["summary"]
    ax.set_yticks([0, 1], [f"Asked in English\n(alarm {s['English']['alarm_topic']:.0f})",
                           f"Asked in Chinese\n(alarm {s['Chinese']['alarm_topic']:.0f})"], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 10)
    ax.set_xlabel("Number of the 10 China questions (hand-rated)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in KINDS], labels=[n for _, n, _ in KINDS],
              frameon=False, fontsize=8.5, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, colors=TEXT2)
    fig.suptitle("Quick test 2: in Chinese, Qwen refuses less but repeats the official line more (same alarm level)",
                 x=0.02, ha="left", fontsize=12, fontweight="bold", y=1.1)
    out = HERE / f"q2_language_{res['run_id']}.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
