"""Render the MolWorld demo animation: a molecule-transfer graph growing outward.

The animation runs in acts — a title, the premise, the graph expanding from one
known molecule using real search data, a recap of the method, the headline
results, and an end card. Portrait format, sized for social posts.
"""
import argparse, json, math, random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import networkx as nx
import numpy as np
from PIL import Image

W, H, DPI = 720, 1280, 100
BG = "#0b1020"
PANEL = "#111933"
RULE = "#1e2a4a"
TEXT = "#e8ecf6"
MUTED = "#7c89a8"
AMBER = "#f0a830"
BLUE = "#4d8df6"
HOT = "#ff4d5a"
COOL = "#38476b"

FRAME_MS = 70


def score_color(s):
    """Dim blue-grey for weak molecules, through amber, to hot red."""
    stops = [(0.00, COOL), (0.55, "#5f6f9c"), (0.80, AMBER), (1.00, HOT)]
    s = max(0.0, min(1.0, float(s)))
    for i in range(len(stops) - 1):
        a, ca = stops[i]
        b, cb = stops[i + 1]
        if a <= s <= b:
            t = 0 if b == a else (s - a) / (b - a)
            ca = np.array(matplotlib.colors.to_rgb(ca))
            cb = np.array(matplotlib.colors.to_rgb(cb))
            return tuple(ca + t * (cb - ca))
    return matplotlib.colors.to_rgb(HOT)


def new_fig():
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_facecolor(BG); ax.axis("off")
    return fig, ax


def backdrop(ax, rng):
    """Faint circuit-like strokes, matching the reference deck's texture."""
    for x, y, w, h in rng:
        ax.plot([x, x + w], [y, y + h], color="#121a33", lw=0.9,
                alpha=0.55, zorder=0)


def wordmark(ax, x, y, size=30, sub=None):
    ax.text(x, y, "MolWorld", color=TEXT, fontsize=size, fontweight="bold",
            ha="center", va="center", family="DejaVu Sans")
    if sub:
        ax.text(x, y - 0.035, sub, color=MUTED, fontsize=12.5,
                ha="center", va="center")


def headline(ax, lines, y=0.935, size=19, color=TEXT):
    for i, ln in enumerate(lines):
        ax.text(0.5, y - i * 0.030, ln, color=color, fontsize=size,
                fontweight="bold", ha="center", va="center")


# --------------------------------------------------------------------------
# layout
# --------------------------------------------------------------------------
def build_layout(data):
    G = nx.Graph()
    root = data["root"]["smiles"]
    G.add_node(root)
    for st in data["steps"]:
        for p in st["parents"]:
            G.add_edge(p, st["smiles"])
    pos = nx.spring_layout(G, seed=7, iterations=400, k=3.2 / math.sqrt(len(G)))
    pos[root] = np.array([0.0, 0.0])
    pos = nx.spring_layout(G, pos=pos, fixed=[root], seed=7, iterations=240,
                           k=3.2 / math.sqrt(len(G)))
    nodes = list(G.nodes())
    P = np.array([pos[n] for n in nodes]) - pos[root]

    # A few far-flung nodes would otherwise set the scale and leave the rest
    # huddled in the middle, so normalise on a percentile and clip.
    span = np.percentile(np.abs(P), 93, axis=0) * 1.02
    span[span == 0] = 1.0
    P = np.clip(P / span, -1.0, 1.0)

    # Push apart nodes that landed on top of each other; the root stays put.
    ri = nodes.index(root)
    for _ in range(140):
        moved = False
        d = P[:, None, :] - P[None, :, :]
        dist = np.hypot(d[..., 0], d[..., 1])
        np.fill_diagonal(dist, 9.9)
        close = np.argwhere(dist < 0.055)
        if len(close) == 0:
            break
        for i, j in close:
            if i >= j:
                continue
            v = P[i] - P[j]
            n = np.hypot(*v) or 1e-6
            step = v / n * (0.055 - n) * 0.5
            if i != ri:
                P[i] += step
            if j != ri:
                P[j] -= step
            moved = True
        if not moved:
            break
    P = np.clip(P, -1.0, 1.0)
    return G, {n: P[i] for i, n in enumerate(nodes)}


# --------------------------------------------------------------------------
# the graph panel
# --------------------------------------------------------------------------
def draw_graph(ax, data, pos, shown, edges, flash, reveal,
               box=(0.055, 0.235, 0.89, 0.525)):
    """Draw the molecule-transfer graph inside `box` = (x, y, w, h)."""
    bx, by, bw, bh = box
    ax.add_patch(plt.Rectangle((bx, by), bw, bh, transform=ax.transAxes,
                               facecolor=PANEL, edgecolor=RULE, lw=1.2,
                               zorder=1, joinstyle="round"))
    cx, cy = bx + bw / 2, by + bh / 2
    rx, ry = bw * 0.44 * reveal, bh * 0.42 * reveal

    def xy(n):
        return cx + pos[n][0] * rx, cy + pos[n][1] * ry

    faint, solid, scol, slw = [], [], [], []
    for u, v, tree in edges:
        seg = [xy(u), xy(v)]
        hot = (u, v) in flash or (v, u) in flash
        if hot:
            solid.append(seg); scol.append(BLUE); slw.append(2.0)
        elif tree:
            solid.append(seg); scol.append("#33456f"); slw.append(1.0)
        else:
            faint.append(seg)
    if faint:
        ax.add_collection(LineCollection(faint, colors="#223052",
                                         linewidths=0.55, zorder=2, alpha=0.45))
    if solid:
        ax.add_collection(LineCollection(solid, colors=scol, linewidths=slw,
                                         zorder=3, alpha=0.95))

    root = data["root"]["smiles"]
    for n in shown:
        x, y = xy(n)
        s = shown[n]
        if n == root:
            ax.plot(x, y, "o", ms=14, color=BLUE, zorder=6,
                    markeredgecolor=TEXT, markeredgewidth=1.4)
        else:
            new = n in flash_nodes(flash)
            ax.plot(x, y, "o", ms=10 if new else 6.6,
                    color=score_color(s), zorder=5,
                    markeredgecolor=TEXT if new else "none",
                    markeredgewidth=1.1 if new else 0)


def flash_nodes(flash):
    out = set()
    for u, v in flash:
        out.add(u); out.add(v)
    return out


def stat_row(ax, items, y=0.185):
    """Three labelled numbers under the graph."""
    for i, (label, value, col) in enumerate(items):
        x = 0.16 + i * 0.34
        ax.text(x, y, value, color=col, fontsize=25, fontweight="bold",
                ha="center", va="center", family="DejaVu Sans")
        ax.text(x, y - 0.030, label, color=MUTED, fontsize=11.5,
                ha="center", va="center")


# --------------------------------------------------------------------------
# acts
# --------------------------------------------------------------------------
def act_title(frames, tex):
    for i in range(26):
        fig, ax = new_fig(); backdrop(ax, tex)
        a = min(1.0, i / 10)
        ax.text(0.5, 0.56, "MolWorld", color=TEXT, fontsize=40,
                fontweight="bold", ha="center", va="center", alpha=a)
        if i > 8:
            ax.text(0.5, 0.495, "Molecule World Models for",
                    color=MUTED, fontsize=15, ha="center", va="center",
                    alpha=min(1.0, (i - 8) / 8))
            ax.text(0.5, 0.465, "Actionable Molecular Optimization",
                    color=MUTED, fontsize=15, ha="center", va="center",
                    alpha=min(1.0, (i - 8) / 8))
        frames.append(fig)


def act_premise(frames, tex, rng):
    pts = rng.uniform(0.12, 0.88, size=(46, 2))
    pts[:, 1] = pts[:, 1] * 0.42 + 0.30
    for i in range(44):
        fig, ax = new_fig(); backdrop(ax, tex)
        headline(ax, ["A high predicted score", "is not enough."])
        n = min(len(pts), int(i * 2.4))
        for k in range(n):
            x, y = pts[k]
            ax.plot(x, y, "o", ms=7, color=score_color(0.9 if k % 3 else 0.5),
                    alpha=0.9, zorder=3)
        if i > 20:
            ax.text(0.5, 0.20,
                    "Nothing connects them to a molecule\nanyone has ever made.",
                    color=MUTED, fontsize=14, ha="center", va="center",
                    linespacing=1.6, alpha=min(1.0, (i - 20) / 10))
        frames.append(fig)


def act_growth(frames, data, G, pos, tex):
    root = data["root"]["smiles"]
    steps = data["steps"]
    prop = data["property"]

    shown = {root: data["root"]["score"]}
    edges, best = [], data["root"]["score"]

    # settle on the root alone
    for i in range(16):
        fig, ax = new_fig(); backdrop(ax, tex)
        headline(ax, ["Start from one molecule", "someone has already made."])
        draw_graph(ax, data, pos, shown, [], set(), reveal=1.0)
        stat_row(ax, [("molecules", "1", TEXT),
                      (f"best {prop}", f"{best:.2f}", TEXT),
                      ("round", "0", TEXT)])
        ax.text(0.5, 0.088,
                "Nodes are molecules. Edges are matched molecular pairs —\n"
                "single local edits a chemist could actually make.",
                color=MUTED, fontsize=12.5, ha="center", va="center",
                linespacing=1.65)
        frames.append(fig)

    per = 3
    i = 0
    while i < len(steps):
        batch = steps[i:i + per]
        flash = set()
        for st in batch:
            shown[st["smiles"]] = st["score"]
            best = max(best, st["score"])
            for j, p in enumerate(st["parents"]):
                if p in shown:
                    edges.append((p, st["smiles"], j == 0))
                    flash.add((p, st["smiles"]))
        rnd = batch[-1]["iter"]

        fig, ax = new_fig(); backdrop(ax, tex)
        headline(ax, ["The world model picks where to grow.", ""]
                 if rnd > 1 else ["Grow it, one verified edit", "at a time."])
        draw_graph(ax, data, pos, shown, edges, flash, reveal=1.0)
        stat_row(ax, [("molecules", str(len(shown)), TEXT),
                      (f"best {prop}", f"{best:.2f}",
                       HOT if best > 0.9 else TEXT),
                      ("round", str(rnd), TEXT)])
        ax.text(0.5, 0.088,
                "Every new molecule enters only if RDKit confirms an MMP edge\n"
                "to one already in the graph.",
                color=MUTED, fontsize=12.5, ha="center", va="center",
                linespacing=1.65)
        frames.append(fig)
        i += per
        per = min(7, per + 1)

    # hold on the finished graph
    for _ in range(22):
        fig, ax = new_fig(); backdrop(ax, tex)
        headline(ax, ["Every molecule here traces back", "to that first one."])
        draw_graph(ax, data, pos, shown, edges, set(), reveal=1.0)
        stat_row(ax, [("molecules", str(len(shown)), TEXT),
                      (f"best {prop}", f"{best:.2f}", HOT),
                      ("round", str(steps[-1]["iter"]), TEXT)])
        ax.text(0.5, 0.088,
                f"{len(shown)} molecules, {len(edges)} verified MMP edges,\n"
                "one connected series.",
                color=MUTED, fontsize=12.5, ha="center", va="center",
                linespacing=1.65)
        frames.append(fig)


def act_method(frames, tex):
    rows = [
        ("1", "Encode the graph", "A frozen encoder embeds the whole\nmolecule-transfer graph."),
        ("2", "Imagine each action", "The world model predicts the expansion\neach five-molecule context would produce."),
        ("3", "Score for the objective", "A small per-property head ranks those\npredicted expansions."),
        ("4", "Generate and verify", "The generator proposes molecules; only\nconfirmed MMP edges are kept."),
    ]
    for i in range(72):
        fig, ax = new_fig(); backdrop(ax, tex)
        headline(ax, ["How MolWorld decides", "where to grow next."])
        for k, (num, title, body) in enumerate(rows):
            if i < 10 + k * 13:
                continue
            a = min(1.0, (i - (10 + k * 13)) / 7)
            y = 0.72 - k * 0.162
            ax.plot(0.13, y, "o", ms=26, color=AMBER if k < 3 else HOT,
                    zorder=3, alpha=a)
            ax.text(0.13, y, num, color=BG, fontsize=14, fontweight="bold",
                    ha="center", va="center", zorder=4, alpha=a)
            ax.text(0.20, y + 0.006, title, color=TEXT, fontsize=16,
                    fontweight="bold", va="center", alpha=a)
            ax.text(0.20, y - 0.042, body, color=MUTED, fontsize=12.5,
                    va="center", linespacing=1.55, alpha=a)
        frames.append(fig)


def act_results(frames, tex):
    cards = [("8 / 8", "dataset-property pairs with the\nfewest disconnected molecules"),
             ("3 / 3", "docking targets with the best\nAUC@10 and AUC@100"),
             ("15x", "lower isolated-node ratio than the\nbest baseline on ZINC250 DRD2")]
    for i in range(58):
        fig, ax = new_fig(); backdrop(ax, tex)
        headline(ax, ["Across property optimization", "and docking."])
        for k, (n, lab) in enumerate(cards):
            if i < 8 + k * 12:
                continue
            a = min(1.0, (i - (8 + k * 12)) / 7)
            y = 0.68 - k * 0.185
            ax.add_patch(plt.Rectangle((0.10, y - 0.058), 0.80, 0.125,
                                       transform=ax.transAxes, facecolor=PANEL,
                                       edgecolor=RULE, lw=1.1, zorder=1, alpha=a))
            ax.text(0.19, y, n, color=HOT, fontsize=27, fontweight="bold",
                    ha="center", va="center", zorder=2, alpha=a)
            ax.text(0.31, y, lab, color=TEXT, fontsize=12.5, va="center",
                    linespacing=1.6, zorder=2, alpha=a)
        frames.append(fig)


def act_end(frames, tex):
    for i in range(34):
        fig, ax = new_fig(); backdrop(ax, tex)
        a = min(1.0, i / 8)
        wordmark(ax, 0.5, 0.60, size=36)
        ax.text(0.5, 0.545, "Molecule World Models for", color=MUTED,
                fontsize=14, ha="center", va="center", alpha=a)
        ax.text(0.5, 0.515, "Actionable Molecular Optimization", color=MUTED,
                fontsize=14, ha="center", va="center", alpha=a)
        if i > 8:
            b = min(1.0, (i - 8) / 8)
            ax.text(0.5, 0.435, "Emory University  ·  Merck & Co., Inc.",
                    color=MUTED, fontsize=12, ha="center", va="center", alpha=b)
        frames.append(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--growth", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--colors", type=int, default=128)
    args = ap.parse_args()

    data = json.loads(args.growth.read_text())
    G, pos = build_layout(data)
    print(f"layout: {len(G)} nodes, {G.number_of_edges()} edges")

    rng = np.random.default_rng(11)
    tex = [(rng.uniform(0, 1), rng.uniform(0, 1),
            rng.choice([0, 0.06, 0.1]), rng.choice([0.08, 0.12, 0]))
           for _ in range(22)]

    figs = []
    act_title(figs, tex)
    act_premise(figs, tex, rng)
    act_growth(figs, data, G, pos, tex)
    act_method(figs, tex)
    act_results(figs, tex)
    act_end(figs, tex)
    print(f"frames: {len(figs)}  ({len(figs)*FRAME_MS/1000:.1f}s)")

    rgb = []
    for k, fig in enumerate(figs):
        fig.canvas.draw()
        img = Image.frombuffer("RGBA", fig.canvas.get_width_height(),
                               fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1)
        rgb.append(img.convert("RGB"))
        plt.close(fig)
        if k % 60 == 0:
            print(f"  rendered {k}/{len(figs)}")

    # One palette for every frame: per-frame palettes make the GIF encoder
    # merge frames and lose the animation. Build it from full-resolution
    # samples — downscaling first averages away the small coloured nodes and
    # leaves a palette of nothing but background blues.
    take = [rgb[i] for i in range(0, len(rgb), max(1, len(rgb) // 16))]
    sample = Image.new("RGB", (W, H * len(take)))
    for i, im in enumerate(take):
        sample.paste(im, (0, i * H))
    master = sample.quantize(colors=args.colors, method=Image.MEDIANCUT)
    imgs = [im.quantize(palette=master, dither=Image.NONE) for im in rgb]

    imgs[0].save(args.out, save_all=True, append_images=imgs[1:],
                 duration=FRAME_MS, loop=0, optimize=False, disposal=1)
    print(f"\nwrote {args.out}  ({args.out.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
