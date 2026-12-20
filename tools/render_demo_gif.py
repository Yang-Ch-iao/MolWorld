"""Render the MolWorld demo GIF from an extracted lineage.

Each frame shows the current molecule (with the atoms changed by the latest
MMP edit highlighted), the chain of steps taken so far, and the oracle score
climbing from the starting molecule to the final one.
"""
import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")

INK = "#14181f"
MUTED = "#6b7482"
RULE = "#dfe3e8"
ACCENT = "#d7263d"
GOOD = "#1b998b"
BG = "#ffffff"


def changed_atoms(prev_smi, cur_smi):
    """Atom indices of the current molecule that the latest edit introduced."""
    if prev_smi is None:
        return [], []
    a, b = Chem.MolFromSmiles(prev_smi), Chem.MolFromSmiles(cur_smi)
    if a is None or b is None:
        return [], []
    res = rdFMCS.FindMCS([a, b], timeout=10,
                         ringMatchesRingOnly=True, completeRingsOnly=True)
    if not res.smartsString:
        return [], []
    patt = Chem.MolFromSmarts(res.smartsString)
    match = set(b.GetSubstructMatch(patt))
    atoms = [i for i in range(b.GetNumAtoms()) if i not in match]
    bonds = [bd.GetIdx() for bd in b.GetBonds()
             if bd.GetBeginAtomIdx() in atoms or bd.GetEndAtomIdx() in atoms]
    return atoms, bonds


def draw_molecule(smi, highlight, size=(820, 400)):
    mol = Chem.MolFromSmiles(smi)
    Chem.rdDepictor.Compute2DCoords(mol)
    d = rdMolDraw2D.MolDraw2DCairo(*size)
    o = d.drawOptions()
    o.bondLineWidth = 2
    o.addStereoAnnotation = False
    o.padding = 0.04
    atoms, bonds = highlight
    rdMolDraw2D.PrepareAndDrawMolecule(
        d, mol,
        highlightAtoms=atoms, highlightBonds=bonds,
        highlightAtomColors={i: (1.0, 0.808, 0.824) for i in atoms},
        highlightBondColors={i: (1.0, 0.808, 0.824) for i in bonds},
    )
    d.FinishDrawing()
    import io
    return Image.open(io.BytesIO(d.GetDrawingText()))


def build_frame(steps, k, prop, out_png):
    fig = plt.figure(figsize=(12, 6.75), dpi=100, facecolor=BG)
    gs = GridSpec(3, 2, width_ratios=[1.45, 1], height_ratios=[0.22, 1, 0.46],
                  hspace=0.32, wspace=0.14,
                  left=0.045, right=0.962, top=0.95, bottom=0.07)

    cur = steps[k]
    prev = steps[k - 1]["smiles"] if k > 0 else None

    # ---- header -------------------------------------------------------
    ax = fig.add_subplot(gs[0, :]); ax.axis("off")
    ax.text(0, 0.90, "MolWorld", fontsize=25, fontweight="bold",
            color=INK, va="top", family="DejaVu Sans")
    ax.text(0, 0.26,
            f"world-model-guided {prop} optimization on ZINC250",
            fontsize=12.5, color=MUTED, va="top")
    ax.text(1.0, 0.80,
            "step 0 · starting molecule" if k == 0
            else f"step {k} of {len(steps)-1} · search iteration {cur['iter']}",
            fontsize=12.5, color=MUTED, va="center", ha="right")
    ax.plot([0, 1], [-0.22, -0.22], color=RULE, lw=1.1, clip_on=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    # ---- current molecule ---------------------------------------------
    ax = fig.add_subplot(gs[1, 0]); ax.axis("off")
    hl = changed_atoms(prev, cur["smiles"])
    ax.imshow(draw_molecule(cur["smiles"], hl))
    ax.set_title(
        "a known ZINC250 molecule" if k == 0
        else "one verified MMP edit from the previous molecule",
        fontsize=12, color=MUTED, pad=4)

    # ---- score panel ----------------------------------------------------
    ax = fig.add_subplot(gs[1, 1]); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0, 0.93, f"{prop} oracle score", fontsize=12.5, color=MUTED)
    colour = GOOD if cur["score"] >= 0.95 else INK
    ax.text(0, 0.745, f"{cur['score']:.4f}", fontsize=50,
            fontweight="bold", color=colour, va="center")
    if k > 0:
        d = cur["score"] - steps[0]["score"]
        ax.text(0, 0.600, f"+{d:.4f} from the starting molecule",
                fontsize=11.5, color=GOOD, va="center")

    ax.plot([0, 1], [0.525, 0.525], color=RULE, lw=1.1)
    ax.text(0, 0.445, "path from the initial graph", fontsize=12.5, color=MUTED)
    for i, s in enumerate(steps):
        y = 0.355 - i * 0.072
        live = i <= k
        dot = ACCENT if i == k else (INK if live else RULE)
        ax.plot(0.022, y, "o", ms=8.5 if i == k else 6,
                color=dot, zorder=3)
        if i:
            ax.plot([0.022, 0.022], [y, y + 0.072], color=INK if live else RULE,
                    lw=1.6, zorder=1)
        ax.text(0.075, y,
                "initial molecule" if i == 0 else f"MMP edit {i}",
                fontsize=11.5, va="center",
                color=INK if live else RULE,
                fontweight="bold" if i == k else "normal")
        ax.text(1.0, y, f"{s['score']:.4f}", fontsize=11.5, va="center",
                ha="right", color=(INK if live else RULE),
                fontweight="bold" if i == k else "normal",
                family="DejaVu Sans Mono")

    # ---- progress bar ---------------------------------------------------
    ax = fig.add_subplot(gs[2, :]); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.barh(0.62, 1.0, height=0.19, color="#eef0f3", zorder=1)
    ax.barh(0.62, cur["score"], height=0.19, color=ACCENT, zorder=2)
    for i, s in enumerate(steps[:k + 1]):
        ax.plot(s["score"], 0.62, "o", ms=6, color=INK, zorder=4)
    ax.text(0, 0.30, f"{prop} = 0", fontsize=10.5, color=MUTED)
    ax.text(1.0, 0.30, f"{prop} = 1", fontsize=10.5, color=MUTED, ha="right")
    ax.text(0.5, 0.02,
            "every molecule stays connected to the initial graph "
            "through verified matched-molecular-pair edits",
            fontsize=11.5, color=MUTED, ha="center")

    fig.savefig(out_png, facecolor=BG)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lineage", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--hold", type=int, default=16,
                    help="frames held per step (~40ms each)")
    ap.add_argument("--end-hold", type=int, default=48)
    args = ap.parse_args()

    data = json.loads(args.lineage.read_text())
    steps, prop = data["path"], data["property"]
    tmp = args.out.parent / "_frames"
    tmp.mkdir(parents=True, exist_ok=True)

    frames = []
    for k in range(len(steps)):
        png = tmp / f"step{k:02d}.png"
        build_frame(steps, k, prop, png)
        img = Image.open(png).convert("P", palette=Image.ADAPTIVE, colors=200)
        hold = args.end_hold if k == len(steps) - 1 else args.hold
        frames.extend([img] * hold)
        print(f"  frame {k}: {prop}={steps[k]['score']:.4f}")

    frames[0].save(args.out, save_all=True, append_images=frames[1:],
                   duration=40, loop=0, optimize=True)
    print(f"\nwrote {args.out}  ({args.out.stat().st_size/1e6:.2f} MB, "
          f"{len(frames)} frames)")


if __name__ == "__main__":
    main()
