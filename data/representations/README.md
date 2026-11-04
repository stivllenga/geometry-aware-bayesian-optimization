# Benchmark molecular representations

For a BO rerun, add the **actual** four archives below (the original uploaded ZIP contained four 2-byte placeholder files, which were not valid NPZ archives):

```text
3d_smiles_benchmark.npz
3d_dft_benchmark.npz
4d_smiles_benchmark.npz
4d_dft_benchmark.npz
```

Each archive must contain `X` with 9,969 rows (1,431 padded descriptor features) and `ids` aligned to `data/processed/pcqm4mv2_benchmark_final.csv` (`pool_index`, 0–9968). Run `python codes/bayesian_optimization/validate_inputs.py` after copying them. Intermediate representation files have different row counts and are not interchangeable with these benchmark archives.
