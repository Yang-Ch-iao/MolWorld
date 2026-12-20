"""Extract a growing local molecule-transfer graph from a MolWorld run.

Picks a connected region of the initial graph that the search actually worked
on, then records, iteration by iteration, which molecules and MMP edges were
added to it. The result drives the demo animation.
"""
import argparse, ast, collections, json
from pathlib import Path

import pandas as pd


def parse_links(raw):
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        return [p[0] for p in ast.literal_eval(raw)]
    except (ValueError, SyntaxError):
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--prop", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-nodes", type=int, default=190)
    ap.add_argument("--max-iters", type=int, default=60)
    args = ap.parse_args()

    p = args.prop
    score_col = f"candidate_{p}"
    initial = set(pd.read_csv(args.run_dir / f"7_3_{p}_initial_nodes.csv")["canonical"].astype(str))

    rows = []
    for ch in pd.read_csv(
        args.run_dir / f"7_3_{p}_generated_candidates.csv",
        usecols=["iter", "canonical", score_col, "confident_context_links"],
        chunksize=200_000,
    ):
        ch = ch[ch["iter"] <= args.max_iters]
        if len(ch):
            rows.append(ch)
    cand = pd.concat(rows, ignore_index=True)

    first = {}
    for it, smi, sc, links in cand.itertuples(index=False):
        smi = str(smi)
        if smi not in first or it < first[smi][0]:
            first[smi] = (int(it), float(sc), parse_links(links))
    print(f"candidates within {args.max_iters} iterations: {len(first)}")

    # Grow outward from the single initial molecule that the search returned to
    # most often, so the region shown is one the search genuinely explored.
    seed_use = collections.Counter(
        pa for _, (_, _, ps) in first.items() for pa in ps if pa in initial
    )
    root = seed_use.most_common(1)[0][0]
    print(f"root initial molecule used {seed_use[root]} times")

    kept = {root}
    order = []          # (iter, smiles, score, [parents kept at that point])
    for smi, (it, sc, ps) in sorted(first.items(), key=lambda kv: (kv[1][0], kv[0])):
        links = [q for q in ps if q in kept]
        if not links:
            continue
        kept.add(smi)
        order.append((it, smi, sc, links))
        if len(kept) >= args.max_nodes:
            break
    print(f"region: {len(kept)} molecules over "
          f"{order[-1][0] if order else 0} iterations")

    # Score the root from the dataset's own node table.
    sc_tab = pd.read_csv("zinc_data/zinc_full_molecule_pmo_23_scores.csv.gz",
                         usecols=["smiles", p.upper()])
    root_score = float(
        sc_tab.loc[sc_tab["smiles"] == root, p.upper()].iloc[0]
    ) if (sc_tab["smiles"] == root).any() else 0.0

    steps = [{"iter": it, "smiles": smi, "score": sc, "parents": links}
             for it, smi, sc, links in order]
    args.out.write_text(json.dumps({
        "property": p.upper(),
        "root": {"smiles": root, "score": root_score},
        "steps": steps,
    }))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
