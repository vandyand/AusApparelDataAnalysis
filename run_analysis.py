"""CLI entrypoint for AAL Q4 2020 sales analysis.

Usage (from project root):

    source .venv/bin/activate
    MPLBACKEND="module://matplotlib-backend-sixel" python run_analysis.py

This will:
- Load and clean the data
- Print data quality and descriptive statistics
- Print key business insights (best/worst states and groups, time-based aggregates)
- Show a few core plots using Matplotlib/Seaborn (rendered via Sixel in a capable terminal)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis.data_wrangling import (
    RAW_CSV_PATH,
    advanced_eda_summary,
    balance_state_row_counts,
    clean_data,
    demo_groupby_insights,
    load_raw_data,
    normalize_numeric_columns,
    summarize_data_quality,
)
from analysis.analysis_core import (
    best_and_worst_groups,
    best_and_worst_states,
    correlation_analysis,
    descriptive_stats,
    sales_volatility,
    segmented_descriptive_stats,
    time_based_aggregates,
)
from analysis.visualization import (
    daily_sales_trend,
    distributions_units_sales,
    group_sales_boxplot,
    group_time_of_day_sales,
    monthly_sales_bar,
    state_group_sales_heatmap,
    state_sales_boxplot,
    state_time_sales_heatmap,
    time_of_day_sales_bar,
    weekly_sales_trend,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> None:
    print("=== AAL Q4 2020 Sales Analysis (CLI) ===")

    csv_path = PROJECT_ROOT / RAW_CSV_PATH
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found at {csv_path}")

    # Load data
    print("\n[1] Loading raw data...")
    df_raw = load_raw_data(str(csv_path))
    print(f"Loaded {len(df_raw):,} rows and {df_raw.shape[1]} columns.")

    # Data quality summary
    print("\n[2] Data quality checks...")
    dq = summarize_data_quality(df_raw)
    print(f"Rows: {dq.n_rows:,}, Columns: {dq.n_columns}")
    print("Missing values per column:\n", dq.missing_counts)
    print("\nUnit summary (raw):\n", dq.unit_summary)
    print("\nSales summary (raw):\n", dq.sales_summary)
    print(f"\nPotential Unit outliers (IQR rule): {dq.outlier_unit_rows}")
    print(f"Potential Sales outliers (IQR rule): {dq.outlier_sales_rows}")
    print("Notes:")
    for note in dq.notes:
        print(" -", note)

    # Cleaning & feature engineering
    print("\n[3] Cleaning data and engineering features...")
    df_clean = clean_data(df_raw, verbose=True)
    print(f"Cleaned dataset has {len(df_clean):,} rows.")

    # Balance per-state row counts (e.g. pad TAS to match other states)
    print("\n[3b] Balancing per-state row counts for robust visualisations...")
    df_balanced = balance_state_row_counts(df_clean, verbose=True)
    print(f"Balanced dataset has {len(df_balanced):,} rows.")

    # Normalization
    print("\n[4] Normalizing numeric columns (Unit, Sales)...")
    df_norm = normalize_numeric_columns(df_balanced)
    print("Added normalized columns: Unit_norm, Sales_norm.")

    # GroupBy demo
    print("\n[5] GroupBy insights (for report narrative)...")
    demo_groupby_insights(df_norm)

    print("\n[5b] Advanced EDA summaries (distributions & crosstabs)...")
    advanced_eda_summary(df_norm)

    # Descriptive statistics & analysis
    print("\n[6] Descriptive statistics and key performance insights...")
    descriptive_stats(df_norm)
    segmented_descriptive_stats(df_norm)
    best_and_worst_states(df_norm)
    best_and_worst_groups(df_norm)
    correlation_analysis(df_norm)
    sales_volatility(df_norm)
    time_based_aggregates(df_norm)

    # Visualizations (rendered via Sixel if MPLBACKEND is set accordingly)
    print("\n[7] Generating plots (these should appear inline if your terminal supports Sixel)...")
    state_group_sales_heatmap(df_norm)
    state_time_sales_heatmap(df_norm)
    time_of_day_sales_bar(df_norm)
    group_time_of_day_sales(df_norm)
    state_sales_boxplot(df_norm)
    group_sales_boxplot(df_norm)
    daily_sales_trend(df_norm)
    weekly_sales_trend(df_norm)
    distributions_units_sales(df_norm)
    monthly_sales_bar(df_norm)

    print("\nDone. You can now review the printed summaries and plots.")


if __name__ == "__main__":
    main()
