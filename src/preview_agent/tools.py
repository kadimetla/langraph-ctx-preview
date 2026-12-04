import pandas as pd
from langchain_core.tools import tool

from .registry import registry


def _check_columns(df: pd.DataFrame, *cols: str) -> str | None:
    """Return an error string if any column is missing, else None."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        return f"Column(s) {missing} not found. Available: {df.columns.tolist()}"
    return None


@tool
def filter_rows(column: str, operator: str, value: float | str, result_key: str = "filtered_df") -> str:
    """
    Filter the DataFrame in the registry.
    operator must be one of: >, <, ==, >=, <=, !=
    result_key is the name under which the filtered DataFrame is saved.
    """
    df = registry.get("df")

    err = _check_columns(df, column)
    if err:
        return err

    ops = {
        ">":  lambda: df[df[column] > value],
        "<":  lambda: df[df[column] < value],
        "==": lambda: df[df[column] == value],
        ">=": lambda: df[df[column] >= value],
        "<=": lambda: df[df[column] <= value],
        "!=": lambda: df[df[column] != value],
    }

    if operator not in ops:
        return f"Unknown operator '{operator}'. Use one of: {list(ops.keys())}"

    result = ops[operator]()
    registry.update(result_key, result)
    return f"Filtered '{column} {operator} {value}' → {len(result)} rows. Saved as '{result_key}'."


@tool
def group_aggregate(
    source_key: str,
    group_by: str,
    agg_column: str,
    agg_func: str,
    result_key: str = "grouped",
) -> str:
    """
    Group a DataFrame by a column and aggregate another column.
    agg_func: sum, mean, count, max, min
    The result column will be named '{agg_func}_{agg_column}' (e.g. sum_sales).
    """
    df = registry.get(source_key)

    err = _check_columns(df, group_by, agg_column)
    if err:
        return err

    valid = ["sum", "mean", "count", "max", "min"]
    if agg_func not in valid:
        return f"Unknown agg_func '{agg_func}'. Use one of: {valid}"

    result_col = f"{agg_func}_{agg_column}"
    result = df.groupby(group_by)[agg_column].agg(agg_func).reset_index()
    result.columns = [group_by, result_col]
    result = result.sort_values(result_col, ascending=False)
    registry.update(result_key, result)
    return (
        f"Grouped '{source_key}' by '{group_by}', {agg_func}('{agg_column}'). "
        f"{len(result)} groups. Result columns: [{group_by}, {result_col}]. "
        f"Saved as '{result_key}'."
    )


@tool
def sort_rows(source_key: str, by: str, ascending: bool = False, result_key: str = "sorted_df") -> str:
    """Sort a DataFrame by a column."""
    df = registry.get(source_key)

    err = _check_columns(df, by)
    if err:
        return err

    result = df.sort_values(by=by, ascending=ascending)
    registry.update(result_key, result)
    return f"Sorted '{source_key}' by '{by}' (ascending={ascending}). Saved as '{result_key}'."


@tool
def compute_stats(source_key: str) -> str:
    """Compute descriptive statistics (min, max, mean, std) for all numeric columns."""
    df = registry.get(source_key)
    return df.describe().to_string()


@tool
def record_insight(label: str, finding: str) -> str:
    """Record a key finding or insight from the analysis."""
    insights = registry.get("insights") if "insights" in registry.available_keys() else []
    insights.append({"label": label, "finding": finding})
    registry.update("insights", insights)
    return f"Insight '{label}' recorded."


TOOLS = [filter_rows, group_aggregate, sort_rows, compute_stats, record_insight]
