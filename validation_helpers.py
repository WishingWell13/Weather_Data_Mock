"""validation_helpers.py

Helper utilities for validation and comparison (kept separate from core
task implementations for readability). This file intentionally imports
heavyweight/project functions lazily inside functions to avoid circular
imports with `weather_tasks.py`.
"""
from typing import Tuple
import pandas as pd
import numpy as np


def rmse(actual, predicted) -> float:
    """Compute root mean squared error between two aligned arrays/Series."""
    a = np.array(actual)
    b = np.array(predicted)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def compare_interpolation_rmse(df: pd.DataFrame, station_id: str, n_hide: int = 8, random_state: int = 42, silent: bool = False) -> Tuple[pd.DataFrame, float, float]:
    """Hide some known temperature values for a station and compare linear vs polynomial interpolation.

    This function delegates actual interpolation work to the core module
    (`weather_tasks`) to avoid duplicating logic.
    """
    # Import core helpers lazily to avoid circular imports at module import time
    from weather_tasks import prepare_time_index, interpolate_per_station_time, interpolate_per_station_poly

    try:
        base = prepare_time_index(df)
    except Exception:
        if silent:
            return pd.DataFrame(columns=['actual', 'linear_pred', 'poly_pred']), float('nan'), float('nan')
        raise

    sdata = base[base['station_id'] == station_id]['temperature'].dropna()
    if len(sdata) < n_hide or n_hide <= 0:
        if silent:
            return pd.DataFrame(columns=['actual', 'linear_pred', 'poly_pred']), float('nan'), float('nan')
        raise ValueError("Not enough non-missing points for the chosen station and n_hide value.")

    sample_idx = sdata.sample(n=n_hide, random_state=random_state).index
    actuals = sdata.loc[sample_idx].copy()

    test_df = base.copy()
    test_df.loc[sample_idx, 'temperature'] = np.nan

    # Linear time-based interpolation (per-station)
    lin_df = interpolate_per_station_time(test_df, cols=("temperature", "humidity"), silent=silent)
    lin_pred_series = lin_df[lin_df['station_id'] == station_id]['temperature']

    # Polynomial interpolation (degree=2)
    poly_df = interpolate_per_station_poly(test_df, col='temperature', order=2, silent=silent)
    poly_pred_series = poly_df[poly_df['station_id'] == station_id]['temperature']

    # Select only the predictions for the sampled timestamps (should align 1:1)
    linear_preds = lin_pred_series.loc[sample_idx]
    poly_preds = poly_pred_series.loc[sample_idx]

    rmse_lin = rmse(actuals, linear_preds)
    rmse_poly = rmse(actuals, poly_preds)

    results = pd.DataFrame({
        'actual': actuals,
        'linear_pred': linear_preds,
        'poly_pred': poly_preds
    })

    return results, rmse_lin, rmse_poly
