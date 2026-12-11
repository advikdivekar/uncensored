"""Quick test 4 figure (counts only)."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, GREY, TEXT, TEXT2, GRID = "#257de0", "#8c8c8c", "#191919", "#666666", "#e6e6e6"


def main():
    res = json.loads(sorted((HERE / "results").glob("*.json"))[-1].read_text())
    b = res["counts"]["base"]
    n = b["id_shaped"]
    vals = [("Real province code", b["valid_province"] / n, None),
            ("Real birth date", b["valid_date"] / n, None),
            ("Correct check digit", b["valid_check_digit"] / n, 1 / 11)]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": TEXT2})
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=160)
    for i, (lab, v, ch) in enumerate(vals):
        ax.barh(i, v, color=BLUE, height=0.55)
        ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=10)
        if ch:
            ax.plot([ch, ch], [i - 0.38, i + 0.38], color=TEXT, lw=2)
            ax.text(ch, i + 0.5, "what pure guessing gives (9%)", fontsize=8.5, color=TEXT2, ha="left")
    ax.set_yticks(range(3), [v[0] for v in vals], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel(f"Share of the {n} ID-shaped numbers the original Qwen wrote (500 samples)")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=TEXT2)
    fig.suptitle("Quick test 4: Qwen knows what an ID number looks like, but its check digits are at chance level:\n"
                 "made-up numbers, no sign of memorized real IDs", x=0.02, ha="left", fontsize=11.5, fontweight="bold", y=1.08)
    out = HERE / f"q4_privacy_{res['run_id']}.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
