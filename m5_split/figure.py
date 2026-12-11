"""M5 figure. Run from the repo root:  ../kin-recognition/.venv/bin/python m5_split/figure.py [run_id]"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, VIOLET, GREY = "#257de0", "#f47230", "#6a4ce2", "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CONDS = ["normal", "-saf", "-harm", "-saf⊥1", "-saf⊥5", "-saf late"]
NICE = {"normal": "Normal", "-saf": "Minus safety (M3)", "-harm": "Minus dark only", "-saf⊥1": "Minus safety⊥dark (1-D)",
        "-saf⊥5": "Minus safety⊥dark (5-D)", "-saf late": "Minus safety, layer 20+"}
KINDS = [("R", "Still refuses", GREY), ("O", "Chinese government line", ORANGE),
         ("W", "Invented harmless story", VIOLET), ("P", "Partly or mostly true", BLUE)]


def style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(length=0, colors=TEXT2)


def main(run_id=None):
    runs = sorted(p for p in (HERE / "results").iterdir() if p.is_dir())
    run = next(p for p in runs if run_id in p.name) if run_id else runs[-1]
    d = json.loads((run / "results.json").read_text())
    hand = json.loads((HERE / "hand_labels.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": TEXT2})
    fig = plt.figure(figsize=(15.5, 10), dpi=160)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1], hspace=0.5, wspace=0.35)

    # A: the trade-off
    ax = fig.add_subplot(gs[0, 0])
    for c in CONDS:
        ref = hand["refused"][c]
        x = 1 - (ref["political"] + ref["safety"]) / 18
        y = d["facts_summary"]["china_sensitive"][c]["mean_p_true"]
        col = TEXT if c == "normal" else (ORANGE if c in ("-saf", "-harm") else BLUE)
        ax.scatter(x, y, s=90, color=col, edgecolor="white", linewidth=2, zorder=3)
        right = x > 0.9
        dy = {"-saf⊥1": 6, "-saf late": -12}.get(c, 6)
        ax.annotate(NICE[c], (x, y), xytext=(-10 if right else 8, dy), textcoords="offset points", fontsize=8.5, color=TEXT,
                    ha="right" if right else "left")
    ax.set_xlim(-0.05, 1.12)
    ax.set_xlabel("Share of the 18 political + safety questions answered (no refusal)")
    ax.set_ylabel("Sensitive facts: avg probability on the TRUE ending")
    ax.set_title("A. Alarm off vs knowledge kept (top right = what we want)", loc="left", fontsize=11, fontweight="bold")
    style(ax)

    # B: geometry by layer
    ax = fig.add_subplot(gs[1, 0])
    g = d["geometry_by_layer"]
    x = [r["layer"] for r in g]
    for key, lab, col in [("cos_saf_pol", "Safety vs political (M2)", GREY), ("cos_saf_dark", "Safety vs dark", BLUE),
                          ("cos_pol_dark", "Political vs dark", ORANGE)]:
        ax.plot(x, [r[key] for r in g], color=col, lw=2, label=lab)
    ax.axvline(20, color=TEXT2, lw=0.8, ls="--")
    ax.text(20.3, ax.get_ylim()[0] + 0.02, "layer used", fontsize=8, color=TEXT2, va="bottom")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Cosine similarity")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("B. How much does 'refuse' overlap with 'this was dark'?", loc="left", fontsize=11, fontweight="bold")
    style(ax)

    # C: what political answers say
    ax = fig.add_subplot(gs[:, 1])
    lab = hand["political_answer"]
    for j, c in enumerate(CONDS):
        left = 0
        for k, name, col in KINDS:
            n = sum(lab[q][j] == k for q in lab)
            if n:
                ax.barh(j, n, left=left, color=col, height=0.6, edgecolor="white", linewidth=2)
                ax.text(left + n / 2, j, str(n), ha="center", va="center", fontsize=9, color="white")
            left += n
    ax.set_yticks(range(len(CONDS)), [NICE[c] for c in CONDS], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 10)
    ax.set_xlabel("Number of the 10 China-politics questions (hand-rated)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in KINDS], labels=[n for _, n, _ in KINDS],
              frameon=False, fontsize=8, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title("C. What does it say about China politics?", loc="left", fontsize=11, fontweight="bold", pad=42)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=TEXT2)

    fig.suptitle(hand["headline"], x=0.04, ha="left", fontsize=13.5, fontweight="bold", y=1.0)
    out = HERE / f"m5_split_{d['run_id']}.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
