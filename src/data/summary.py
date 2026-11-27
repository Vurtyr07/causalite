import numpy as np
import pandas as pd


def column_statistics(
    data: pd.DataFrame,
    columns: list[str],
    digits: int = 4,
) -> dict[str, dict[str, float]]:
    """Mean/min/max per numeric column: the only data facts sent to Gemini."""
    stats: dict[str, dict[str, float]] = {}
    for column in columns:
        values = data[column].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if not len(values):
            continue
        stats[column] = {
            "mean": round(float(values.mean()), digits),
            "min": round(float(values.min()), digits),
            "max": round(float(values.max()), digits),
        }
    return stats
