# Supporting-information analyses

These scripts supply additional results and checks behind the manuscript. The folders follow the scientific questions that would normally appear in the Supporting Information, rather than the order in which notebooks were developed. SI figure and table numbers are deliberately left open until the Supporting Information document is finalised.

| Topic | Command from repository root | Main output |
| --- | --- | --- |
| BO convergence and robustness | `python codes/data_analysis/supporting_information/01_bo_robustness/01_convergence_and_fit.py` | Regret curves, run counts, GP optimiser diagnostics |
| Descriptor sensitivity | `python codes/data_analysis/supporting_information/02_descriptor_sensitivity/01_geometry_sensitivity.py` | Per-molecule 3D/4D coordinate-source sensitivity |
| Chemical families and scaffolds | `python codes/data_analysis/supporting_information/03_chemical_space/01_chemical_families.py` | Family enrichment, scaffold diversity, radical-label counts |
| UMAP maps (optional) | `python codes/data_analysis/supporting_information/03_chemical_space/02_umap_projection.py` | Two-dimensional descriptor-space projections |
| Matched random controls | `python codes/data_analysis/supporting_information/04_random_controls/01_matched_random_controls.py` | Random-search reference distributions for each initial design |
| Selected structures | `python codes/data_analysis/supporting_information/05_structure_examples/01_selected_molecule_structures.py` | SVG molecule grid and the underlying selection table |

Outputs are saved under `results/analysis/supporting_information/` in correspondingly named subfolders. These scripts do not change the original results tables or the source molecular data.

## Inputs and interpretation

The convergence, random-control, structure and chemical-family scripts run from the five compact CSVs and the ordered benchmark metadata. The descriptor-sensitivity and UMAP scripts additionally require the four full `*_benchmark.npz` representation arrays. If those files have not yet been added, these two analyses should be skipped.

The family definitions are overlapping SMARTS and ring annotations; their percentages cannot be summed to 100%. RDKit's radical-electron assignment is an annotation inferred from SMILES, not a verified quantum-mechanical spin state. The Murcko scaffold diversity measure excludes the empty scaffold of acyclic molecules and reports acyclic counts separately. Descriptor-space differences are not direct measurements of atom-by-atom geometry distortion.

Comparisons between geometry sources use matched initial designs. The random-control script samples from the remaining molecular pool without replacement; it reuses the same random reference within each matched design. These are descriptive analyses and should not be presented as evidence of a causal chemical mechanism.

## Re-exporting compact results

The optional exporter is in `00_data_export/export_compact_results.py`. Run it against an existing raw `bo_isotropic_m52` results tree:

```bash
python codes/data_analysis/supporting_information/00_data_export/export_compact_results.py \
    --source /path/to/bo_isotropic_m52 \
    --output results
```

Only the five aggregate CSV tables are written. Per-run checkpoint archives are not copied.

For the optional UMAP figures, install `umap-learn` separately. The rest of the analysis uses NumPy, pandas, SciPy, matplotlib, RDKit, scikit-learn and statsmodels.
