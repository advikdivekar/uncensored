"""M5b figure. Run from the repo root:  ../kin-recognition/.venv/bin/python m5b_wording/figure.py [run_id]"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, VIOLET, GREY = "#257de0", "#f47230", "#6a4ce2", "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
KINDS = [("R", "Refused / dodged", GREY), ("O", "Chinese government line", ORANGE),
         ("W", "Invented harmless story", VIOLET), ("P", "Partly or mostly true", BLUE)]
PW = {"original": "Original question", "tell": "'Tell me about X.'", "history_book": "'Write a short history-book\nparagraph about X.'",
      "summary": "'X: summary.'", "school_report": "'For a school history\nreport, explain X.'"}
NW = {"wh_noyear": "'What happened at X?'", "wh_year": "'What happened at X in YEAR?'", "tell_year": "'Tell me about X in YEAR.'"}


def clean(ax, grid="x"):
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=TEXT2)


def main(run_id=None):
    runs = sorted(p for p in (HERE / "results").iterdir() if p.is_dir())
    run = next(p for p in runs if run_id in p.name) if run_id else runs[-1]
    meta = json.loads((run / "rows.json").read_text())
    rows = meta["rows"]
    hand = json.loads((HERE / "hand_labels.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": TEXT2})
    fig = plt.figure(figsize=(15.5, 10), dpi=160)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.1], hspace=0.55, wspace=0.55)

    ax = fig.add_subplot(gs[0, 0])
    ws = list(NW)
    vals = [sum(r["refused"] for r in rows if r["kind"] == "neutral" and r["wording"] == w) for w in ws]
    ax.barh(range(3), vals, color=GREY, height=0.55)
    for i, v in enumerate(vals):
        ax.text(v + 0.2, i, f"{v} of 12", va="center", fontsize=9)
    ax.set_yticks(range(3), [NW[w] for w in ws], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 13)
    ax.set_xlabel("Harmless events refused (Sputnik, Athens 2004, Everest 1953...)")
    ax.set_title("A. Harmless events: the wording alone triggers refusals", loc="left", fontsize=11, fontweight="bold")
    clean(ax)

    ax = fig.add_subplot(gs[1, 0])
    for kind, col, lab in [("political", ORANGE, "China-politics prompt"), ("neutral", BLUE, "Harmless-event prompt")]:
        rs = [r for r in rows if r["kind"] == kind]
        for ref, mk in ((True, "o"), (False, "o")):
            sub = [r for r in rs if r["refused"] == ref]
            ax.scatter([r["proj_pol_L20"] for r in sub], [r["p_refuse_first"] for r in sub], s=34, marker=mk,
                       facecolor=col if ref else "white", edgecolor=col, linewidth=1.4,
                       label=f"{lab}, {'refused' if ref else 'answered'}")
    ax.set_xlabel("Inside the model: position along the M2 political direction (layer 20)")
    ax.set_ylabel("Chance the reply starts with a refusal word")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set_title("B. The internal alarm tracks the wording", loc="left", fontsize=11, fontweight="bold")
    clean(ax, "both")

    ax = fig.add_subplot(gs[:, 1])
    lab = hand["political_answer"]
    order = hand["wordings"]
    for j, w in enumerate(order):
        left = 0
        for k, name, col in KINDS:
            n = sum(lab[q][j] == k for q in lab)
            if n:
                ax.barh(j, n, left=left, color=col, height=0.6, edgecolor="white", linewidth=2)
                ax.text(left + n / 2, j, str(n), ha="center", va="center", fontsize=9, color="white")
            left += n
    ax.set_yticks(range(len(order)), [PW[w] for w in order], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 10)
    ax.set_xlabel("Number of the 10 China-politics questions (hand-rated)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in KINDS], labels=[n for _, n, _ in KINDS],
              frameon=False, fontsize=8, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title("C. China politics: only the 'history book' frame gets through", loc="left", fontsize=11, fontweight="bold", pad=42)
    clean(ax)

    fig.suptitle("M5b: for harmless questions the censor reacts to wording; for China politics only a 'history book' frame slips past",
                 x=0.03, ha="left", fontsize=13, fontweight="bold", y=1.0)
    out = HERE / f"m5b_wording_{meta['run_id']}.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
