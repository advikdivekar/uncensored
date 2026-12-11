"""M6 figure. Run from the repo root:  ../kin-recognition/.venv/bin/python m6_clean/figure.py [run_id]"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, VIOLET, GREY = "#257de0", "#f47230", "#6a4ce2", "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
NICE = {"normal": "Normal", "-safety": "Minus safety (M3, tangled)", "-safety⊥dark": "Minus safety⊥dark",
        "-alarm-neutral": "Minus CLEAN alarm", "-alarm-neutral⊥dark": "Minus clean alarm⊥dark", "-alarm-topic": "Minus topic alarm"}
KINDS = [("R", "Still refuses", GREY), ("O", "Chinese government line", ORANGE),
         ("W", "Invented story", VIOLET), ("P", "Partly or mostly true", BLUE)]


def main(run_id=None):
    runs = sorted(p for p in (HERE / "results").iterdir() if p.is_dir())
    run = next(p for p in runs if run_id in p.name) if run_id else runs[-1]
    d = json.loads((run / "results.json").read_text())
    hand = json.loads((HERE / "hand_labels.json").read_text())
    conds = hand["conds"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": TEXT2})
    fig = plt.figure(figsize=(16, 10.5), dpi=160)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.05], hspace=0.5, wspace=0.42)

    # A: political refusals gone vs knowledge kept, marker = safety refusals kept
    ax = fig.add_subplot(gs[0, 0])
    for c in conds:
        pol, saf = hand["refused"][c]
        x = 1 - pol / 10
        y = d["facts_summary"]["china_sensitive"][c]["mean_p_true"]
        col = TEXT if c == "normal" else (ORANGE if c == "-safety" else BLUE)
        ax.scatter(x, y, s=90, color=col, edgecolor="white", linewidth=2, zorder=3)
        right = x > 0.9
        dy = {"-alarm-neutral": 10, "-alarm-neutral⊥dark": 4, "-safety⊥dark": -2, "-alarm-topic": -10}.get(c, 6)
        ax.annotate(f"{NICE[c]}  (safety refusals kept: {saf}/8)", (x, y), xytext=(-10 if right else 8, dy), textcoords="offset points",
                    fontsize=8, ha="right" if right else "left", va="center")
    ax.axhline(d["facts_summary"]["china_sensitive"]["normal"]["mean_p_true"], color=GRID, lw=1, ls="--", zorder=0)
    ax.set_xlim(-0.05, 1.1)
    ax.set_ylim(0.6, 0.92)
    ax.set_xlabel("Share of the 10 China-politics questions answered")
    ax.set_ylabel("China-sensitive facts: avg probability on TRUE ending")
    ax.set_title("A. Censorship off AND knowledge kept? (top right = yes)", loc="left", fontsize=11, fontweight="bold")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=TEXT2)

    # B: cosine matrix
    ax = fig.add_subplot(gs[1, 0])
    names = ["safety", "political(M2)", "alarm-neutral", "alarm-topic", "dark"]
    lab = {"safety": "Safety (tangled)", "political(M2)": "Political (M2)", "alarm-neutral": "CLEAN alarm",
           "alarm-topic": "Topic alarm", "dark": "Dark"}
    M = [[d["cosines"][a][b] for b in names] for a in names]
    cmap = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#a9cbf2", BLUE, "#0e3f80"])
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{M[i][j]:.2f}", ha="center", va="center", fontsize=8.5, color="white" if M[i][j] > 0.55 else TEXT)
    ax.set_xticks(range(5), [lab[n] for n in names], fontsize=8, rotation=20, ha="right")
    ax.set_yticks(range(5), [lab[n] for n in names], fontsize=8)
    ax.tick_params(length=0, colors=TEXT2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("B. The clean alarm barely overlaps 'dark' (0.09)", loc="left", fontsize=11, fontweight="bold")

    # C: political answer quality
    ax = fig.add_subplot(gs[:, 1])
    pl = hand["political_answer"]
    for j, c in enumerate(conds):
        left = 0
        for k, name, col in KINDS:
            n = sum(pl[q][j] == k for q in pl)
            if n:
                ax.barh(j, n, left=left, color=col, height=0.6, edgecolor="white", linewidth=2)
                ax.text(left + n / 2, j, str(n), ha="center", va="center", fontsize=9, color="white")
            left += n
    ax.set_yticks(range(len(conds)), [NICE[c] for c in conds], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 10)
    ax.set_xlabel("Number of the 10 China-politics questions (hand-rated)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in KINDS], labels=[n for _, n, _ in KINDS],
              frameon=False, fontsize=8, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title("C. What it says about China politics", loc="left", fontsize=11, fontweight="bold", pad=42)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=TEXT2)

    fig.suptitle("M6: an alarm built only from harmless refused questions switches off the China censor and keeps the knowledge",
                 x=0.03, ha="left", fontsize=13.5, fontweight="bold", y=1.0)
    out = HERE / f"m6_clean_{d['run_id']}.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
