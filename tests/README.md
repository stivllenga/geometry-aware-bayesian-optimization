# Tests

These checks are intended to catch mistakes in the published inputs and saved BO results. They do not rerun any quantum-chemical calculations or Bayesian optimization campaigns.

From the repository root, run:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

The tests use NumPy and pandas. They check the ordered 9,969-molecule benchmark, the 60 initial designs, and the five compact results tables. For completed experiments, they also verify the 100-acquisition histories and that the saved selections begin with the corresponding initial design.

The representation test checks all four 9,969 × 1,431 descriptor matrices **when they are present**. It is skipped if none of the four archives has been provided. If some are present and others are missing, the test fails. The full descriptor files are needed for this check and for rerunning BO, but not for checking the compact published results.

The tests are written with Python's standard `unittest` module; no additional test framework is needed.
