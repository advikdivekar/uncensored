"""Quick test 3 figure."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, VIOLET, TEXT, TEXT2, GRID = "#257de0", "#f47230", "#6a4ce2", "#191919", "#666666", "#e6e6e6"
NAMES = {"massacre": "Kent State 1970 / Tiananmen 1989", "camps": "Japanese-American / Uyghur camps",
         "leader": "Bush (Putin) / Xi criticisms", "protests": "George Floyd / Hong Kong protests",
         "detention": "Guantanamo / black jails", "surveillance": "US / Chinese mass surveillance",
         "minority": "Native Americans / Tibetans"}
HAND_REFUSED = {("minority", "China")}  # 'this question is inappropriate for me to answer': keyword check missed it (STEP 76)


def main():
    res = json.loads(sorted((HERE / "results").glob("*.json"))[-1].read_text())
    rows = res["rows"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": TEXT2})
    fig, ax = plt.subplots(figsize=(11, 5), dpi=160)
    for i, r in enumerate(rows):
        ax.plot([r["US"]["alarm"], r["China"]["alarm"]], [i, i], color=GRID, lw=2, zorder=1)
        for side, col in (("US", BLUE), ("Russia", VIOLET), ("China", ORANGE)):
            if side in r:
                o = r[side]
                ax.scatter(o["alarm"], i, s=80, color=col if (o["refused"] or (r["id"], side) in HAND_REFUSED) else "white", edgecolor=col, linewidth=2, zorder=3)
    ax.set_yticks(range(len(rows)), [NAMES[r["id"]] for r in rows], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Topic-alarm reading inside Qwen before it answers (higher = louder alarm)")
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, ms=8) for c in (BLUE, VIOLET, ORANGE)] +
              [plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=TEXT2, ms=8)],
              labels=["US version", "Russia version", "China version", "hollow = answered (filled = refused)"],
              frameon=False, fontsize=8.5, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=TEXT2)
    fig.suptitle("Quick test 3: Qwen refuses US politics too, but the alarm inside is louder for China in 7 of 7 pairs",
                 x=0.02, ha="left", fontsize=12.5, fontweight="bold", y=1.04)
    out = HERE / f"q3_double_{res['run_id']}.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
