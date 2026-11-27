import re

import numpy as np
import pandas as pd


def summarize_missing_values(data: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "missing_count": data.isna().sum(),
            "missing_percent": data.isna().mean().mul(100).round(2),
        }
    )


def clean_dataset(
    data: pd.DataFrame,
    numeric_strategy: str = "median",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if numeric_strategy not in {"median", "mean", "drop"}:
        raise ValueError(f"Unknown numeric missing-value strategy: {numeric_strategy}")
    cleaned = data.copy()
    missing_before = summarize_missing_values(cleaned)

    if cleaned.columns.duplicated().any():
        raise ValueError("Duplicate column names are not allowed.")

    numeric_columns = cleaned.select_dtypes(include="number").columns
    categorical_columns = cleaned.select_dtypes(exclude="number").columns

    for column in numeric_columns:
        if cleaned[column].notna().sum() == 0:
            raise ValueError(
                f"Numeric column {column} contains no observed values to impute."
            )
        if numeric_strategy == "median":
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())
        elif numeric_strategy == "mean":
            cleaned[column] = cleaned[column].fillna(cleaned[column].mean())
        elif numeric_strategy == "drop":
            cleaned = cleaned.dropna(subset=[column])

    for column in categorical_columns:
        if cleaned[column].isna().any():
            cleaned[column] = cleaned[column].fillna("Unknown")

    remaining_missing = summarize_missing_values(cleaned)
    return cleaned, pd.concat(
        [missing_before, remaining_missing["missing_count"]],
        axis=1,
        keys=["before", "after"],
    )


def numeric_categorical_columns(data: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = list(data.select_dtypes(include="number").columns)
    categorical = list(data.select_dtypes(exclude="number").columns)
    return numeric, categorical


def detect_identifier_columns(
    data: pd.DataFrame,
    uniqueness_threshold: float = 0.98,
) -> dict[str, str]:
    identifiers = {}
    for column in data.columns:
        values = data[column].dropna()
        if values.empty:
            continue
        unique_ratio = float(values.nunique() / len(values))
        name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(column))
        normalized_name = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
        name_tokens = set(normalized_name.split("_"))
        name_indicates_identifier = (
            normalized_name in {"id", "uuid", "index", "identifier"}
            or "id" in name_tokens
            or "identifier" in name_tokens
            or "uuid" in name_tokens
            or "index" in name_tokens
            or "serial" in name_tokens
            or "record" in name_tokens
            or normalized_name.endswith("_id")
            or normalized_name.endswith("_number")
            or normalized_name.endswith("_no")
            or normalized_name.startswith("id_")
        )

        reasons = []
        if name_indicates_identifier:
            reasons.append("the column name indicates an ID, UUID, or index")
            if unique_ratio >= uniqueness_threshold:
                reasons.append(
                    f"it has a high uniqueness ratio ({unique_ratio:.1%}; "
                    f"{values.nunique():,} distinct values)"
                )
        elif unique_ratio >= uniqueness_threshold:
            if pd.api.types.is_numeric_dtype(values.dtype):
                numeric_values = values.to_numpy(dtype=float)
                integer_valued = np.allclose(
                    numeric_values,
                    np.round(numeric_values),
                    rtol=0.0,
                    atol=1e-8,
                )
                sequential = (
                    len(numeric_values) >= 20
                    and np.all(np.diff(numeric_values) > 0)
                    and np.allclose(np.diff(numeric_values), 1.0)
                )
                large_integer_key = (
                    len(values) >= 100
                    and np.ptp(numeric_values) >= 10000
                    and np.median(np.abs(numeric_values)) >= 1000
                )
                if integer_valued and (sequential or large_integer_key):
                    reasons.append(
                        f"it has a high uniqueness ratio ({unique_ratio:.1%}) "
                        "and highly unique integer values with identifier-like "
                        "characteristics"
                    )
            elif len(values) >= 100:
                text_values = values.astype(str)
                uuid_ratio = text_values.str.fullmatch(
                    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
                    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
                ).mean()
                code_ratio = text_values.str.fullmatch(
                    r"(?=.*[0-9])[A-Za-z0-9_-]{12,}"
                ).mean()
                if uuid_ratio >= uniqueness_threshold:
                    reasons.append(
                        f"it has a high uniqueness ratio ({unique_ratio:.1%}) "
                        "and its values have a UUID format"
                    )
                elif code_ratio >= uniqueness_threshold:
                    reasons.append(
                        f"it has a high uniqueness ratio ({unique_ratio:.1%}) "
                        "and its text values have identifier-like code "
                        "characteristics"
                    )

        if reasons:
            identifiers[str(column)] = "; ".join(reasons) + "."
    return identifiers


def eligible_numeric_columns(
    data: pd.DataFrame,
    include_identifiers: bool = False,
) -> list[str]:
    numeric = list(data.select_dtypes(include="number").columns)
    if include_identifiers:
        return numeric
    identifiers = detect_identifier_columns(data)
    return [column for column in numeric if column not in identifiers]


def identifier_summary(data: pd.DataFrame) -> pd.DataFrame:
    identifiers = detect_identifier_columns(data)
    rows = []
    for column, reason in identifiers.items():
        values = data[column].dropna()
        rows.append(
            {
                "Variable": column,
                "Uniqueness Ratio": round(values.nunique() / len(values), 4),
                "Detection Reason": reason,
            }
        )
    return pd.DataFrame(
        rows,
        columns=["Variable", "Uniqueness Ratio", "Detection Reason"],
    )
