# Derived BO summaries

These compact CSVs were produced using `codes/data_analysis/analyze_compact_results.py` from the five published `results/*_all_runs.csv` tables. Only experiments marked `complete` are used for outcome and convergence statistics. The descriptive geometry comparisons match runs by initial sample size and design ID within each descriptor dimensionality.

- `run_status_counts.csv`: all planned experiments, grouped by representation, starting size and run status.
- `final_regret_by_representation.csv`: descriptive final regret statistics for completed runs.
- `matched_geometry_pairs.csv`: individual matched SMILES/DFT final regrets and differences.
- `matched_geometry_summary.csv`: mean, median, spread and share of matched runs favouring DFT in final regret.
- `convergence_summary.csv`: descriptive simple regret statistics by BO iteration, representation and starting size.

For paired differences, a negative value means **DFT has lower final simple regret**. No statistical significance claims are made. Rerun the script to regenerate these files from the original compact CSVs.
