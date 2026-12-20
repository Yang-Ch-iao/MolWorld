"""Extract a MolWorld search lineage from a run's generated-candidate log.

Reads the per-candidate CSV emitted by the search loop and writes a compact
JSON file describing one path from an initial (ZINC) molecule to a
high-scoring generated molecule, plus the per-iteration score curve.
"""
import argparse, ast, json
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
    ap.add_argument("--prop", required=True, help="e.g. drd2")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--min-depth", type=int, default=4)
    args = ap.parse_args()

    cand_csv = args.run_dir / f"7_3_{args.prop}_generated_candidates.csv"
    init_csv = args.run_dir / f"7_3_{args.prop}_initial_nodes.csv"
    score_col = f"candidate_{args.prop}"

    initial = set(pd.read_csv(init_csv).iloc[:, 0].astype(str))
    print(f"initial molecules: {len(initial)}")

    best = {}   # canonical -> (iter, score)
    parents = {}
    for chunk in pd.read_csv(
        cand_csv, usecols=["iter", "canonical", score_col, "confident_context_links"],
        chunksize=200_000,
    ):
        for it, smi, sc, links in chunk.itertuples(index=False):
            smi = str(smi)
            if smi not in best or it < best[smi][0]:
                best[smi] = (int(it), float(sc))
                parents[smi] = parse_links(links)
    print(f"generated molecules: {len(best)}")

    # Walk back from the highest scorer to an initial molecule, preferring the
    # parent that was accepted earliest so the path follows real search order.
    def lineage(smi):
        path, seen = [smi], {smi}
        cur = smi
        while cur not in initial:
            cands = [p for p in parents.get(cur, []) if p not in seen]
            if not cands:
                return None
            nxt = min(
                cands,
                key=lambda p: (0, best[p][0]) if p in best else (-1, 0),
            )
            path.append(nxt); seen.add(nxt); cur = nxt
            if len(path) > 40:
                return None
        return list(reversed(path))

    ranked = sorted(best.items(), key=lambda kv: -kv[1][1])
    chosen = None
    for smi, _ in ranked[:400]:
        p = lineage(smi)
        if p and len(p) >= args.min_depth:
            chosen = p
            break
    if chosen is None:
        raise SystemExit("no lineage of the requested depth found")

    steps = []
    for i, smi in enumerate(chosen):
        it, sc = best.get(smi, (0, None))
        steps.append({
            "smiles": smi,
            "iter": 0 if smi in initial else it,
            "score": sc,
            "is_initial": smi in initial,
            "depth": i,
        })

    metrics = pd.read_csv(args.run_dir / f"7_3_{args.prop}_iteration_metrics.csv")
    curve = metrics[["iter", "graph_nodes", "graph_edges",
                     f"best_{args.prop}_so_far", "unique_generated_total"]]
    curve.columns = ["iter", "nodes", "edges", "best", "generated"]

    args.out.write_text(json.dumps({
        "property": args.prop.upper(),
        "lineage": steps,
        "curve": curve.to_dict("records"),
        "n_initial": len(initial),
        "n_generated": len(best),
    }, indent=1))
    print(f"wrote {args.out}  lineage depth={len(chosen)}  "
          f"final score={steps[-1]['score']:.4f}")


if __name__ == "__main__":
    main()
