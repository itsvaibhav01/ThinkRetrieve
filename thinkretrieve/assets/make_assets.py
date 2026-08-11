#!/usr/bin/env python3
"""Generate README/PyPI assets: logo banner, pipeline diagram, benchmark PNGs.

Run:  python make_assets.py   (needs matplotlib; pulls chart PDFs from ../../arxiv_latex/figures)
"""
import os, subprocess, shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.abspath(os.path.join(HERE, "..", "..", "arxiv_latex", "figures"))

NAVY  = "#104281"
BLUE  = "#2A78D6"
ORANGE= "#EB6834"
GREEN = "#0B8043"
INK   = "#1a1a1a"
BG    = "#ffffff"
plt.rcParams.update({"font.family": "DejaVu Sans"})

# ---------------------------------------------------------------- banner
def banner():
    from matplotlib.patches import Circle
    fig, ax = plt.subplots(figsize=(10, 2.4)); ax.axis("off")
    ax.set_xlim(0, 10); ax.set_ylim(0, 2.4)
    # drawn magnifying-glass icon
    ax.add_patch(Circle((0.55, 1.35), 0.32, fill=False, lw=5, edgecolor=BLUE))
    ax.plot([0.78, 1.02], [1.12, 0.88], lw=6, color=BLUE, solid_capstyle="round")
    ax.text(1.30, 1.45, "ThinkRetrieve", fontsize=42, fontweight="bold",
            color=NAVY, va="center")
    ax.text(1.33, 0.62, "Retrieval-augmented test-time scaling for reasoning models",
            fontsize=15.5, color=INK, va="center")
    ax.text(1.35, 0.16, "think  →  retrieve a worked example  →  inject mid-thought  →  keep reasoning",
            fontsize=11, color=BLUE, va="center", style="italic")
    fig.savefig(os.path.join(HERE, "banner.png"), dpi=200,
                bbox_inches="tight", facecolor=BG); plt.close(fig)
    print("wrote banner.png")

# --------------------------------------------------------------- pipeline
def pipeline():
    steps = [
        ("1  Think", "model reasons\nfor a while", BLUE),
        ("2  Probe", "elicit an\ninterim answer", "#6a5acd"),
        ("3  Retrieve", "find the most similar\nsolved example (FAISS)", ORANGE),
        ("4  Inject", "insert it into the\nthinking trace", GREEN),
        ("5  Continue", "reason on, now\ngrounded → answer", NAVY),
    ]
    fig, ax = plt.subplots(figsize=(11, 2.2)); ax.axis("off")
    ax.set_xlim(0, 11); ax.set_ylim(0, 2.2)
    x = 0.15; w = 1.95; gap = 0.18
    for i, (title, sub, col) in enumerate(steps):
        box = FancyBboxPatch((x, 0.55), w, 1.15,
                             boxstyle="round,pad=0.02,rounding_size=0.12",
                             linewidth=1.6, edgecolor=col, facecolor=col + "18")
        ax.add_patch(box)
        ax.text(x + w/2, 1.42, title, ha="center", va="center",
                fontsize=13, fontweight="bold", color=col)
        ax.text(x + w/2, 0.95, sub, ha="center", va="center",
                fontsize=9.5, color=INK)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.01, 1.12),
                         (x + w + gap - 0.01, 1.12),
                         arrowstyle="-|>", mutation_scale=16, color="#888", lw=1.6))
        x += w + gap
    fig.savefig(os.path.join(HERE, "pipeline.png"), dpi=200,
                bbox_inches="tight", facecolor=BG); plt.close(fig)
    print("wrote pipeline.png")

# ------------------------------------------------------ chart PNGs from PDFs
def charts():
    mapping = {"fig_headline.pdf": "wins_every_cell.png",
               "fig_scaling.pdf": "scaling.png"}
    for src, dst in mapping.items():
        s = os.path.join(FIGS, src)
        if os.path.exists(s):
            subprocess.run(["sips", "-s", "format", "png", "-Z", "1600", s,
                            "--out", os.path.join(HERE, dst)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print("wrote", dst)
        else:
            print("MISSING", s)

if __name__ == "__main__":
    banner(); pipeline(); charts()
    print("assets in", HERE)
