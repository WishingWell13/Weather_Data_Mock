import os
import sys
import pandas as pd

# ensure project root is on sys.path so tests can import the application modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from weather_tasks import (
    prepare_time_index,
    interpolate_per_station_time,
    validate_interpolation,
    plot_temperature_trends,
)
from validation_helpers import compare_interpolation_rmse


def _sample_raw_df():
    # small example with two stations and intentional NaNs
    rows = [
        {"timestamp": "2024-01-01 00:00", "station_id": "A", "temperature": 10.0, "humidity": 50.0, "pressure": 1012},
        {"timestamp": "2024-01-01 01:00", "station_id": "A", "temperature": None, "humidity": 51.0, "pressure": 1012},
        {"timestamp": "2024-01-01 02:00", "station_id": "A", "temperature": 11.0, "humidity": None, "pressure": 1012},
        {"timestamp": "2024-01-01 00:00", "station_id": "B", "temperature": 20.0, "humidity": 60.0, "pressure": 1013},
        {"timestamp": "2024-01-01 01:00", "station_id": "B", "temperature": None, "humidity": 61.0, "pressure": 1013},
        {"timestamp": "2024-01-01 02:00", "station_id": "B", "temperature": 21.0, "humidity": None, "pressure": 1013},
    ]
    return pd.DataFrame(rows)


def test_time_interpolation_fills_nans():
    raw = _sample_raw_df()
    ti = prepare_time_index(raw)
    interp = interpolate_per_station_time(ti)
    na_counts = validate_interpolation(interp)
    # both temperature and humidity should have zero remaining NaNs after interpolation
    assert int(na_counts["temperature"]) == 0
    assert int(na_counts["humidity"]) == 0


def test_plot_writes_file(tmp_path):
    raw = _sample_raw_df()
    ti = prepare_time_index(raw)
    interp = interpolate_per_station_time(ti)
    out_file = tmp_path / "temp_plot.png"
    path = plot_temperature_trends(interp, out_path=str(out_file))
    assert out_file.exists()
    assert str(out_file) == path


def test_compare_interpolation_rmse_returns_triplet():
    raw = _sample_raw_df()
    # run RMSE helper; use silent=True to avoid exceptions on tiny data
    result = compare_interpolation_rmse(raw, station_id="A", n_hide=1, silent=True)
    # expect a 3-tuple (results_df, rmse_lin, rmse_poly)
    assert isinstance(result, tuple)
    assert len(result) == 3
