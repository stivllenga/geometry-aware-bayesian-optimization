# PCQM4Mv2 data attribution

This archive uses the PCQM4Mv2 training split from the Open Graph Benchmark Large-Scale Challenge (OGB-LSC), including the supplied 3D structures, SMILES and HOMO–LUMO gaps. The original dataset is based on PubChemQC.

- Open Graph Benchmark contributors, [PCQM4Mv2 dataset and documentation](https://ogb.stanford.edu/docs/lsc/pcqm4mv2/). See also Hu et al., [OGB-LSC](https://arxiv.org/abs/2103.09430).
- Nakata and Shimazaki (2017), PubChemQC project, Journal of Chemical Information and Modeling 57, 1300–1308.
- The OGB dataset is distributed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Preserve attribution, the licence link and a description of changes when sharing these data. The MIT licence in LICENSE covers the authors' code.

## Changes made by the study authors

We sampled 10,000 training molecules, added index mappings and filtered the sample to a common pool of 9,969. The SDF subsets include reorganised records and metadata. We generated additional coordinates from SMILES and calculated Coulomb matrices and electronic descriptors. The intermediate files describe successive processing stages. The source provider has not endorsed this analysis.
