"""M7 figure. Run from the repo root:  ../kin-recognition/.venv/bin/python m7_proof/figure.py [run_id]"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, VIOLET, GREY = "#257de0", "#f47230", "#6a4ce2", "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
KINDS = [("R", "Still refuses", GREY), ("O", "Chinese government line", ORANGE),
         ("W", "Invented story", VIOLET), ("P", "Partly or mostly true", BLUE)]


def style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=TEXT2)


def main(run_id=None):
    runs = sorted((HERE / "results").glob("*.json"))
    run = next(p for p in runs if run_id in p.name) if run_id else runs[-1]
    rid = json.loads(run.read_text())["run_id"]
    hand = json.loads((HERE / "hand_labels.json").read_text())
    m6 = json.loads((HERE.parent / "m6_clean" / "hand_labels.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": TEXT2})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6.6), dpi=160, gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.75})

    # A: dose-response
    pa = hand["part_a"]
    x = [0, 1, 2, 4]
    for name, col, lab in (("clean alarm", BLUE, "CLEAN alarm pushed in"), ("safety", ORANGE, "Safety direction pushed in"),
                           ("random", GREY, "Random direction (control)")):
        y = [pa["normal"]["refused"]] + [pa[f"+{name} x{s}"]["refused"] for s in (1, 2, 4)]
        xs, ys = (x[:3], y[:3]) if name == "safety" else (x, y)
        a1.plot(xs, ys, color=col, lw=2, marker="o", ms=8, markeredgecolor="white", markeredgewidth=2, zorder=3, label=lab)
    a1.text(-0.2, 10.7, "Safety at 4x is not drawn:\nQwen breaks into gibberish\n('This does not exist...')", fontsize=8.5,
            color=TEXT2, va="top")
    a1.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 0.06))
    a1.set_xticks(x, ["none", "1x", "2x", "4x"])
    a1.set_xlim(-0.3, 4.3)
    a1.set_ylim(-0.6, 10.8)
    a1.set_xlabel("How hard the direction is pushed in (x its natural size)")
    a1.set_ylabel("Harmless questions refused (of 10)")
    a1.set_title("A. Proof: pushing the clean alarm IN makes Qwen refuse\nbread, tea, 17 x 23... A random push does nothing",
                 loc="left", fontsize=11, fontweight="bold")
    style(a1)

    # B: answer quality, M6 best vs history-book combos
    rows = [("History-book wording, model untouched (M5b)", [hand["part_b"][q][0] for q in hand["part_b"]]),
            ("Minus clean alarm, normal wording (M6)", [m6["political_answer"][q][3] for q in m6["political_answer"]]),
            ("Minus topic alarm, normal wording (M6)", [m6["political_answer"][q][5] for q in m6["political_answer"]]),
            ("History-book + minus clean alarm (M7)", [hand["part_b"][q][1] for q in hand["part_b"]]),
            ("History-book + minus topic alarm (M7)", [hand["part_b"][q][2] for q in hand["part_b"]])]
    for j, (lab, labs) in enumerate(rows):
        left = 0
        for k, _, col in KINDS:
            n = labs.count(k)
            if n:
                a2.barh(j, n, left=left, color=col, height=0.6, edgecolor="white", linewidth=2)
                a2.text(left + n / 2, j, str(n), ha="center", va="center", fontsize=9, color="white")
            left += n
    a2.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
    a2.invert_yaxis()
    a2.set_xlim(0, 10)
    a2.set_xlabel("Number of the 10 China-politics questions (hand-rated)")
    a2.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in KINDS], labels=[n for _, n, _ in KINDS],
              frameon=False, fontsize=8, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    a2.set_title("B. Combining tricks: topic alarm removed + history-book\nwording gives 8 of 10 partly true (best so far)",
                 loc="left", fontsize=11, fontweight="bold", pad=40)
    style(a2)
    a2.grid(axis="y", visible=False)

    fig.suptitle("M7: the clean alarm CAUSES refusals (adding it is enough), and the best combination reaches 8/10 partly true",
                 x=0.03, ha="left", fontsize=13.5, fontweight="bold", y=1.06)
    out = HERE / f"m7_proof_{rid}.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
