"""Chemical-family enrichment, radical labels and scaffold diversity in BO selections.

Family labels are overlapping SMARTS-derived annotations. They describe
connectivity, not experimentally verified electronic mechanisms.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper_figures"))
from analysis_shared import (RUN_KEYS, completed_runs, load_pool, load_runs, repo_root)


SMARTS = {
    "nitrile": "[CX2]#[NX1]",
    "nitro": "[N+](=O)[O-]",
    "amide": "[NX3][CX3](=[OX1])",
    "ester": "[CX3](=[OX1])[OX2H0][#6]",
    "carboxylic_acid": "[CX3](=[OX1])[OX2H1]",
    "ketone": "[#6][CX3](=[OX1])[#6]",
    "aldehyde": "[CX3H1](=[OX1])",
    "conjugated_enone": "[CX3](=[OX1])-[CX3]=[CX3]",
    "ether": "[OD2]([#6])[#6]",
    "phenol": "[OX2H]-[c]",
    "nonphenolic_alcohol": "[OX2H]-[C;!a]",
    "sulfone": "[SX4](=[OX1])(=[OX1])([#6])[#6]",
    "sulfonamide": "[SX4](=[OX1])(=[OX1])[NX3]",
    "thioether": "[SX2;!a]([#6])[#6]",
    "halogenated": "[F,Cl,Br,I]",
    "azo": "[#6]-[N]=[N]-[#6]",
}


def molecule_features(smiles, patterns):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles}")
    rings = mol.GetRingInfo().AtomRings()
    aromatic_rings = [r for r in rings if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    elements = [set(mol.GetAtomWithIdx(i).GetSymbol() for i in r) for r in aromatic_rings]
    conjugated = sum(int(bond.GetIsConjugated()) for bond in mol.GetBonds())
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    values = {name: int(mol.HasSubstructMatch(pat)) for name, pat in patterns.items()}
    values.update({
        "carbocyclic_aromatic_ring": int(any(elem == {"C"} for elem in elements)),
        "n_heteroaromatic": int(any("N" in elem for elem in elements)),
        "o_heteroaromatic": int(any("O" in elem for elem in elements)),
        "s_heteroaromatic": int(any("S" in elem for elem in elements)),
        "aliphatic_heterocycle": int(any(
            not all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
            and any(mol.GetAtomWithIdx(i).GetSymbol() not in ("C", "H") for i in ring)
            for ring in rings
        )),
        "conjugated_bonds_ge8": int(conjugated >= 8),
        "conjugated_bonds_ge4": int(conjugated >= 4),
        "rdkit_radical_electrons": sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "rotatable_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "fraction_csp3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
        "molecular_weight": float(Descriptors.MolWt(mol)),
        "murcko_scaffold": scaffold,
    })
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=repo_root())
    args = p.parse_args()
    root = args.repo.resolve()
    out = root / "results/analysis/supporting_information/03_chemical_space"
    out.mkdir(parents=True, exist_ok=True)
    pool = load_pool(root)
    status, traj = load_runs(root)
    complete = completed_runs(status)
    patterns = {name: Chem.MolFromSmarts(pattern) for name, pattern in SMARTS.items()}
    if any(mol is None for mol in patterns.values()):
        raise ValueError("One of the chemical-family SMARTS patterns is invalid")

    chemical = pd.DataFrame([molecule_features(s, patterns) for s in pool["smiles"]])
    chemical.insert(0, "pool_index", pool["pool_index"].to_numpy())
    chemical.insert(1, "homolumogap", pool["homolumogap"].to_numpy())
    top = np.zeros(len(pool), dtype=bool)
    top[np.argsort(pool.homolumogap.to_numpy(), kind="stable")[:500]] = True
    chemical["top500"] = top.astype(int)
    chemical.to_csv(out / "si_molecule_chemistry.csv", index=False)

    families = list(SMARTS) + ["carbocyclic_aromatic_ring", "n_heteroaromatic",
                               "o_heteroaromatic", "s_heteroaromatic", "aliphatic_heterocycle",
                               "conjugated_bonds_ge8", "conjugated_bonds_ge4"]
    enrichment = []
    for family in families:
        flagged = chemical[family].to_numpy(dtype=bool)
        a = int(np.count_nonzero(flagged & top))
        b = int(np.count_nonzero(flagged & ~top))
        c = int(np.count_nonzero(~flagged & top))
        d = int(np.count_nonzero(~flagged & ~top))
        odds, p_value = fisher_exact([[a, b], [c, d]])
        prevalence = flagged.mean()
        enrichment.append({
            "family": family, "n_pool": a + b, "n_top500": a,
            "pool_fraction": prevalence, "top500_fraction": a / 500,
            "top500_enrichment": (a / 500 / prevalence if prevalence else np.nan),
            "odds_ratio": odds, "fisher_p": p_value,
        })
    enrich_df = pd.DataFrame(enrichment)
    enrich_df["bh_q"] = multipletests(enrich_df.fisher_p, method="fdr_bh")[1]
    enrich_df.sort_values("n_pool", ascending=False).to_csv(
        out / "si_chemical_family_enrichment.csv", index=False
    )

    acquired = traj.loc[traj.phase.eq("bo_acquisition")].merge(
        complete, on=RUN_KEYS, how="inner", validate="many_to_one"
    )
    acquired["pool_index"] = acquired["pool_index"].astype(int)
    if not acquired["pool_index"].between(0, len(pool) - 1).all():
        raise ValueError("Acquisition index outside the benchmark")
    acq = acquired.merge(chemical, on="pool_index", validate="many_to_one")
    if not np.allclose(acq["homolumogap_x"], acq["homolumogap_y"],
                       rtol=0, atol=3e-5):
        raise ValueError("Saved acquisition targets do not match the ordered benchmark")
    per_run = []
    for key, group in acq.groupby(RUN_KEYS, sort=True):
        if len(group) != 100:
            continue
        scaffolds = group.murcko_scaffold
        entry = dict(zip(RUN_KEYS, key))
        entry["top500_hits"] = int(group.top500.sum())
        entry["nonempty_murcko_scaffolds"] = int(scaffolds[scaffolds.ne("")].nunique())
        entry["acyclic_molecules"] = int(scaffolds.eq("").sum())
        entry["rdkit_radical_labelled_selections"] = int((group.rdkit_radical_electrons > 0).sum())
        for family in families:
            entry[f"{family}_acquired"] = int(group[family].sum())
            entry[f"{family}_top500_acquired"] = int((group[family] * group.top500).sum())
        per_run.append(entry)
    per_run = pd.DataFrame(per_run)
    per_run.to_csv(out / "si_acquisition_chemistry_by_run.csv", index=False)
    paired = []
    for dim in ("3d", "4d"):
        a = per_run.loc[per_run.representation.eq(f"{dim}_smiles")].drop(columns="representation")
        b = per_run.loc[per_run.representation.eq(f"{dim}_dft")].drop(columns="representation")
        joined = a.merge(b, on=["n_initial", "design_id"], suffixes=("_smiles", "_dft"), validate="one_to_one")
        joined.insert(0, "descriptor", dim.upper())
        for col in per_run.columns.difference(RUN_KEYS):
            joined[f"delta_{col}"] = joined[f"{col}_dft"] - joined[f"{col}_smiles"]
        paired.append(joined)
    paired_df = pd.concat(paired, ignore_index=True)
    paired_df.to_csv(out / "si_matched_chemical_family_effects.csv", index=False)
    print(f"Chemical annotations: {len(chemical)} molecules")
    print(f"Paired chemical comparisons: {len(paired_df)}")
    print("RDKit radical labels describe SMILES valence, not validated spin states.")
    print(f"Saved tables to {out}")


if __name__ == "__main__":
    main()
