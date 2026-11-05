"""Draw examples of low-gap molecules discovered only by one geometry branch."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper_figures"))
from analysis_shared import RUN_KEYS, completed_runs, load_pool, load_runs, repo_root


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=repo_root())
    p.add_argument("--max-molecules", type=int, default=12)
    args = p.parse_args()
    root = args.repo.resolve()
    out = root / "results/analysis/supporting_information/05_structure_examples"
    out.mkdir(parents=True, exist_ok=True)
    pool = load_pool(root)
    status, selections = load_runs(root)
    complete = completed_runs(status)
    accepted = {tuple(row) for row in complete[RUN_KEYS].itertuples(index=False, name=None)}
    elite = set(pool.nsmallest(500, "homolumogap").pool_index.astype(int))
    acquisitions = selections.loc[selections.phase.eq("bo_acquisition")]
    by_run = {}
    for key, group in acquisitions.groupby(RUN_KEYS):
        if key in accepted and len(group) == 100:
            by_run[key] = set(group.pool_index.astype(int)) & elite

    examples = Counter()
    for dim in ("3d", "4d"):
        for n in (20, 100, 300, 500, 800, 1000):
            for design in range(10):
                smi = by_run.get((f"{dim}_smiles", n, design))
                dft = by_run.get((f"{dim}_dft", n, design))
                if smi is None or dft is None:
                    continue
                examples.update((dim, "DFT only", idx) for idx in dft - smi)
                examples.update((dim, "SMILES only", idx) for idx in smi - dft)

    ranked = sorted(examples.items(), key=lambda item: (-item[1], pool.loc[item[0][2], "homolumogap"]))
    chosen = ranked[:args.max_molecules]
    records, molecules, legends = [], [], []
    for (dim, origin, idx), frequency in chosen:
        row = pool.loc[idx]
        mol = Chem.MolFromSmiles(row.smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES for pool index {idx}")
        records.append({
            "pool_index": idx, "descriptor": dim.upper(), "selection_type": origin,
            "number_of_matched_runs": frequency, "homolumogap": row.homolumogap,
            "smiles": row.smiles,
        })
        molecules.append(mol)
        legends.append(f"{dim.upper()} · {origin}\nindex {idx} · gap {row.homolumogap:.2f} eV")

    pd.DataFrame(records, columns=["pool_index", "descriptor", "selection_type",
                                  "number_of_matched_runs", "homolumogap", "smiles"]).to_csv(
        out / "si_representative_molecules.csv", index=False
    )
    if molecules:
        graphic = Draw.MolsToGridImage(molecules, molsPerRow=3,
                                       subImgSize=(290, 260), legends=legends, useSVG=True)
        svg = graphic.data if hasattr(graphic, "data") else str(graphic)
        (out / "si_representative_molecules.svg").write_text(svg, encoding="utf-8")
    print(f"Saved {len(molecules)} representative molecules to {out}")


if __name__ == "__main__":
    main()
