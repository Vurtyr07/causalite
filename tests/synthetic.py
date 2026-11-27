"""Ground-truth data used only by tests to check the causal engine.

Sales is generated from known coefficients with Seasonality confounding TV,
Radio and Price, so tests can verify that adjusted estimates recover the true
effect while naive ones do not.
"""

import numpy as np
import pandas as pd

TRUE_COEFFICIENTS = {
    "tv_from_seasonality": 20.0,
    "radio_from_seasonality": 10.0,
    "price_from_seasonality": -0.5,
    "sales_intercept": 5.0,
    "sales_from_tv": 0.04,
    "sales_from_radio": 0.08,
    "sales_from_price": -0.7,
    "sales_from_seasonality": 2.0,
}

DEFAULT_SYNTHETIC_DAG = [
    ("Seasonality", "TV"),
    ("Seasonality", "Radio"),
    ("Seasonality", "Price"),
    ("Seasonality", "Sales"),
    ("TV", "Sales"),
    ("Radio", "Sales"),
    ("Price", "Sales"),
]


def generate_synthetic_data(rows: int = 2000, seed: int = 42) -> pd.DataFrame:
    if rows < 100:
        raise ValueError("At least 100 rows are required.")
    rng = np.random.default_rng(seed)
    seasonality = rng.normal(0.0, 1.0, rows)
    tv = 100.0 + 20.0 * seasonality + rng.normal(0.0, 10.0, rows)
    radio = 50.0 + 10.0 * seasonality + rng.normal(0.0, 5.0, rows)
    price = 10.0 - 0.5 * seasonality + rng.normal(0.0, 0.5, rows)
    sales = (
        5.0
        + 0.04 * tv
        + 0.08 * radio
        - 0.7 * price
        + 2.0 * seasonality
        + rng.normal(0.0, 2.0, rows)
    )
    return pd.DataFrame(
        {"Seasonality": seasonality, "TV": tv, "Radio": radio, "Price": price, "Sales": sales}
    )
