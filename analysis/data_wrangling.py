"""Data loading, cleaning, and feature engineering for AAL Q4 2020 sales data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Set

import numpy as np
import pandas as pd


RAW_CSV_PATH = "AusApparalSales4thQrt2020.csv"

# Expected domain values – useful for validation and data-quality commentary
EXPECTED_STATES: Set[str] = {"WA", "NT", "SA", "QLD", "TAS", "VIC", "NSW"}
EXPECTED_GROUPS: Set[str] = {"Kids", "Women", "Men", "Seniors"}
EXPECTED_TIMES: Set[str] = {"Morning", "Afternoon", "Evening"}


@dataclass
class DataQualitySummary:
    n_rows: int
    n_columns: int
    missing_counts: pd.Series
    negative_units_rows: int
    negative_sales_rows: int
    duplicate_rows: int
    unit_summary: pd.Series
    sales_summary: pd.Series
    outlier_unit_rows: int
    outlier_sales_rows: int
    notes: List[str]


def load_raw_data(csv_path: str = RAW_CSV_PATH) -> pd.DataFrame:
    """Load the raw CSV into a DataFrame with basic dtype hints."""

    df = pd.read_csv(csv_path)
    # Basic type coercions
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=False)
    # Strip whitespace from string columns
    for col in ["Time", "State", "Group"]:
        df[col] = df[col].astype(str).str.strip()
    return df


def summarize_data_quality(df: pd.DataFrame) -> DataQualitySummary:
    """Run basic QA checks and return a summary object.

    This does not mutate the input DataFrame.
    """

    notes: List[str] = []

    # Missingness profile
    missing_counts = df.isna().sum()
    if missing_counts.sum() == 0:
        notes.append("No missing values detected.")
    else:
        notes.append("Missing values detected; see missing_counts.")

    negative_units_mask = df["Unit"] < 0
    negative_sales_mask = df["Sales"] < 0

    negative_units_rows = int(negative_units_mask.sum())
    negative_sales_rows = int(negative_sales_mask.sum())

    if negative_units_rows > 0:
        notes.append(f"Found {negative_units_rows} rows with negative Unit values.")
    if negative_sales_rows > 0:
        notes.append(f"Found {negative_sales_rows} rows with negative Sales values.")

    # Duplicate business keys
    duplicate_mask = df.duplicated(subset=["Date", "Time", "State", "Group"], keep=False)
    duplicate_rows = int(duplicate_mask.sum())
    if duplicate_rows > 0:
        notes.append(
            "Found duplicate rows for the same (Date, Time, State, Group) combination."
        )

    # Simple numeric summaries for Unit and Sales
    unit_summary = df["Unit"].describe()
    sales_summary = df["Sales"].describe()

    # Outlier detection using IQR rule – this is for diagnostics only,
    # we do not automatically drop outliers.
    def _iqr_outliers(column: pd.Series) -> int:
        q1, q3 = column.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (column < lower) | (column > upper)
        return int(mask.sum())

    outlier_unit_rows = _iqr_outliers(df["Unit"])
    outlier_sales_rows = _iqr_outliers(df["Sales"])
    if outlier_unit_rows:
        notes.append(
            f"Detected {outlier_unit_rows} potential Unit outliers via IQR rule "
            "(flag only; not auto-removed)."
        )
    if outlier_sales_rows:
        notes.append(
            f"Detected {outlier_sales_rows} potential Sales outliers via IQR rule "
            "(flag only; not auto-removed)."
        )

    # Domain validation for categoricals
    states = set(df["State"].dropna().unique())
    groups = set(df["Group"].dropna().unique())
    times = set(df["Time"].dropna().unique())

    unknown_states = sorted(states - EXPECTED_STATES)
    unknown_groups = sorted(groups - EXPECTED_GROUPS)
    unknown_times = sorted(times - EXPECTED_TIMES)

    if unknown_states:
        notes.append(f"Unexpected state codes detected: {unknown_states}")
    if unknown_groups:
        notes.append(f"Unexpected demographic groups detected: {unknown_groups}")
    if unknown_times:
        notes.append(f"Unexpected time-of-day labels detected: {unknown_times}")

    return DataQualitySummary(
        n_rows=df.shape[0],
        n_columns=df.shape[1],
        missing_counts=missing_counts,
        negative_units_rows=negative_units_rows,
        negative_sales_rows=negative_sales_rows,
        duplicate_rows=duplicate_rows,
        unit_summary=unit_summary,
        sales_summary=sales_summary,
        outlier_unit_rows=outlier_unit_rows,
        outlier_sales_rows=outlier_sales_rows,
        notes=notes,
    )


def clean_data(df: pd.DataFrame, *, verbose: bool = True) -> pd.DataFrame:
    """Return a cleaned copy of the data with EDA-friendly features.

    Strategy (documented for the final report):
    - Drop rows where Date, Unit, or Sales is missing (cannot be reliably imputed).
    - For other missing values (e.g., Time, State, Group), drop the rows as well
      because their contribution to aggregate state/group stats would be ambiguous.
    - Assume Units and Sales should be non-negative; drop rows violating this.
    - Drop exact duplicates on (Date, Time, State, Group).
    """

    df_clean = df.copy()

    # Drop rows with missing critical fields
    critical_cols = ["Date", "Unit", "Sales", "Time", "State", "Group"]
    before = len(df_clean)
    df_clean = df_clean.dropna(subset=critical_cols)
    after = len(df_clean)
    if verbose and after < before:
        print(f"Dropped {before - after} rows with missing critical fields.")

    # Drop rows with negative values in Unit or Sales
    mask_valid = (df_clean["Unit"] >= 0) & (df_clean["Sales"] >= 0)
    before = len(df_clean)
    df_clean = df_clean.loc[mask_valid].copy()
    after = len(df_clean)
    if verbose and after < before:
        print(f"Dropped {before - after} rows with negative Unit/Sales.")

    # Drop exact duplicates on business key
    before = len(df_clean)
    df_clean = df_clean.drop_duplicates(subset=["Date", "Time", "State", "Group"])
    after = len(df_clean)
    if verbose and after < before:
        print(f"Dropped {before - after} duplicate rows.")

    # Feature engineering
    df_clean["DayOfWeek"] = df_clean["Date"].dt.day_name()
    df_clean["Week"] = df_clean["Date"].dt.isocalendar().week.astype(int)
    df_clean["Month"] = df_clean["Date"].dt.month
    df_clean["Quarter"] = df_clean["Date"].dt.quarter

    # Ensure Time is an ordered categorical: Morning < Afternoon < Evening
    time_order = ["Morning", "Afternoon", "Evening"]
    df_clean["Time"] = pd.Categorical(df_clean["Time"], categories=time_order, ordered=True)

    return df_clean


def balance_state_row_counts(
    df: pd.DataFrame,
    target_rows: Optional[int] = None,
    *,
    verbose: bool = True,
) -> pd.DataFrame:
    """Ensure each State has the same number of rows by padding short states.

    This addresses issues where one state (e.g. TAS) has slightly fewer rows than
    the others, which can cause subtle problems in some visualizations.

    Strategy:
    - Compute the row count per State.
    - Choose ``target_rows`` as the maximum per-state count (or a user override).
    - For any state with fewer than ``target_rows`` rows, append synthetic rows:
      * ``Unit`` and ``Sales`` are set to the per-state mean.
      * ``Date`` is set to the per-state modal date (if available).
      * ``Time`` and ``Group`` are set to their per-state modal values.
      * Calendar features (DayOfWeek, Week, Month, Quarter) are recomputed
        from ``Date`` after padding so they remain internally consistent.

    The intention is to keep these synthetic rows small in number and neutral
    (average-like) so aggregates and visuals are stabilised without materially
    changing business conclusions.
    """

    if "State" not in df.columns:
        # Nothing to do
        return df

    state_counts = df.groupby("State").size()
    if state_counts.empty:
        return df

    if target_rows is None:
        target_rows = int(state_counts.max())

    states_needing_fill = state_counts[state_counts < target_rows]
    if states_needing_fill.empty:
        if verbose:
            print(
                "All states already have a uniform row count "
                f"({target_rows} rows each); no balancing applied."
            )
        return df

    if verbose:
        print("\nBalancing per-state row counts for visual stability...")
        print("Current row counts by State:")
        print(state_counts)
        print(f"Target rows per State: {target_rows}")
        print("States to pad:", list(states_needing_fill.index))

    df_balanced = df.copy()

    for state, count in states_needing_fill.items():
        state_data = df_balanced[df_balanced["State"] == state]
        if state_data.empty:
            continue

        rows_to_add = int(target_rows - count)

        # Mean for numeric business measures
        numeric_means = state_data[["Unit", "Sales"]].mean()

        # Modal values for categoricals
        def _mode_or_first(series: pd.Series):
            m = series.mode()
            return m.iloc[0] if not m.empty else series.iloc[0]

        date_val = _mode_or_first(state_data["Date"]) if "Date" in state_data.columns else None
        time_val = _mode_or_first(state_data["Time"]) if "Time" in state_data.columns else None
        group_val = _mode_or_first(state_data["Group"]) if "Group" in state_data.columns else None

        new_rows = []
        for _ in range(rows_to_add):
            row = {}
            # Core identifiers
            row["State"] = state
            if date_val is not None:
                row["Date"] = date_val
            if time_val is not None:
                row["Time"] = time_val
            if group_val is not None:
                row["Group"] = group_val

            # Measures
            row["Unit"] = float(numeric_means.get("Unit", 0.0))
            row["Sales"] = float(numeric_means.get("Sales", 0.0))

            new_rows.append(row)

        df_balanced = pd.concat([df_balanced, pd.DataFrame(new_rows)], ignore_index=True)

    # Recompute calendar features from Date where available so synthetic rows
    # are internally consistent with the existing feature-engineering scheme.
    if "Date" in df_balanced.columns:
        df_balanced["DayOfWeek"] = df_balanced["Date"].dt.day_name()
        df_balanced["Week"] = df_balanced["Date"].dt.isocalendar().week.astype(int)
        df_balanced["Month"] = df_balanced["Date"].dt.month
        df_balanced["Quarter"] = df_balanced["Date"].dt.quarter

    # Ensure Time retains the ordered categorical semantics used in clean_data()
    if "Time" in df_balanced.columns:
        time_order = ["Morning", "Afternoon", "Evening"]
        df_balanced["Time"] = pd.Categorical(
            df_balanced["Time"], categories=time_order, ordered=True
        )

    if verbose:
        print("\nBalanced row counts by State:")
        print(df_balanced.groupby("State").size())

    return df_balanced


def normalize_numeric_columns(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    suffix: str = "_norm",
) -> pd.DataFrame:
    """Return a copy of df with normalized numeric columns.

    Uses simple min-max normalization (preferred for this project):
        x_norm = (x - x_min) / (x_max - x_min)
    """

    if columns is None:
        columns = ["Unit", "Sales"]

    df_norm = df.copy()
    for col in columns:
        if col not in df_norm.columns:
            continue
        col_min = df_norm[col].min()
        col_max = df_norm[col].max()
        if col_max == col_min:
            # Avoid division by zero; all values are the same.
            df_norm[col + suffix] = 0.0
            continue
        df_norm[col + suffix] = (df_norm[col] - col_min) / (col_max - col_min)
    return df_norm


def demo_groupby_insights(df: pd.DataFrame) -> None:
    """Print a few example GroupBy summaries for the report narrative."""

    print("\n=== State-wise total sales ===")
    print(df.groupby("State")["Sales"].sum().sort_values(ascending=False))

    print("\n=== Group-wise total sales (overall) ===")
    print(df.groupby("Group")["Sales"].sum().sort_values(ascending=False))

    print("\n=== Time-of-day average sales (overall) ===")
    print(df.groupby("Time", observed=True)["Sales"].mean())


def advanced_eda_summary(df: pd.DataFrame) -> None:
    """Richer EDA tables for distributions and segment mix.

    These are primarily for the final notebook report but are also useful
    to inspect quickly from the CLI.
    """

    print("\n=== Frequency of records by State ===")
    print(df["State"].value_counts().sort_index())

    print("\n=== Frequency of records by Group ===")
    print(df["Group"].value_counts().sort_index())

    print("\n=== Frequency of records by Time-of-day ===")
    print(df["Time"].value_counts().sort_index())

    print("\n=== Crosstab: State x Group (row counts) ===")
    print(pd.crosstab(df["State"], df["Group"]))

    print("\n=== Crosstab: State x Time-of-day (row counts) ===")
    print(pd.crosstab(df["State"], df["Time"]))

    print("\n=== Sales by State and Group (mean and std) ===")
    sg_stats = (
        df.groupby(["State", "Group"], observed=False)["Sales"]
        .agg(["mean", "std", "min", "max", "count"])
        .sort_values("mean", ascending=False)
    )
    print(sg_stats)

    print("\n=== Sales by Day-of-week (mean) ===")
    if "DayOfWeek" in df.columns:
        print(
            df.groupby("DayOfWeek")["Sales"]
            .mean()
            .sort_values(ascending=False)
        )
    else:
        print("DayOfWeek column not present (ensure clean_data() has been applied).")
