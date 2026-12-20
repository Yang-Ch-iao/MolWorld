# MolWorld — project page

Source for the MolWorld project page, built to be served by GitHub Pages.

```
index.html              the page
static/css/style.css    styles
static/images/          figures (converted from the paper) + the demo GIF
tools/                  scripts that produced the demo GIF
```

## Publishing

1. Create a repository named `MolWorld` under your GitHub account.
2. Push this directory to its `main` branch.
3. Settings → Pages → Build from branch → `main` / `(root)`.

The page then serves at `https://<user>.github.io/MolWorld/`.

## Regenerating the demo GIF

The GIF shows one real search path from a MolWorld run. It is rebuilt in two steps
from that run's candidate log:

```bash
python tools/extract_lineage.py \
  --run-dir <run directory> --prop drd2 \
  --out lineage.json

python tools/render_demo_gif.py \
  --lineage lineage.json --out static/images/molworld_demo.gif
```

`extract_lineage.py` walks the `confident_context_links` column back from a
high-scoring molecule to a molecule in the initial graph, so every step in the
animation is an MMP edge the search actually verified.

Requires `rdkit`, `pandas`, `matplotlib` and `pillow`.

## Before publishing

- [ ] Replace the `#` placeholders in the Paper / arXiv buttons.
- [ ] Settle the two ZINC250 GSK3β AUC cells in the results table (see the HTML comment there).
- [ ] Confirm with the Merck co-authors that the page is cleared for release.
- [ ] Update the BibTeX entry with the arXiv identifier.
