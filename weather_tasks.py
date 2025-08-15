"""
weather_tasks.py

Modular implementations for the Weather Data Interpolation coding test.
Functions are written to be imported and used by `streamlit_app.py` or run
from the command line for a quick smoke test.

Each function is small, well-documented, and focuses on one responsibility.
"""

from typing import Tuple
import os
import sys
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def load_weather_data(path: str = "data/weather_sample.csv") -> pd.DataFrame:
    """Load weather CSV into a pandas DataFrame.

    Args:
        path: Relative or absolute path to CSV file.

    Returns:
        DataFrame with raw data (no index conversion).
    """
    df = pd.read_csv(path)
    return df


def explore_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform initial exploration of the weather dataset.

    This function:
      - Displays the first 10 rows of the dataset.
      - Prints descriptive statistics for numeric columns.
      - Computes the number and percentage of missing values per column.
      - Identifies unique station IDs present in the data.

    Args:
        df (pd.DataFrame): The weather dataset with columns
            ['timestamp', 'station_id', 'temperature', 'humidity', 'pressure'].

    Returns:
        dict: {
            "first_rows" (pd.DataFrame): First 10 rows of the dataset.
            "desc_stats" (pd.DataFrame): Summary statistics for numeric columns.
            "missing_summary" (pd.DataFrame): Missing counts and percentages.
            "stations" (list): Unique station IDs in the dataset.
        }
    """
    head = df.head(10)
    stats = df[["temperature", "humidity", "pressure"]].describe()
    missing_counts = df.isnull().sum()
    missing_pct = (missing_counts / len(df)) * 100 # percentage (pct) of total rows that are missing for each column
    missing = pd.DataFrame({"missing_count": missing_counts, "missing_pct": missing_pct.round(2)})
    stations = df["station_id"].unique()

    return {
        "head": head,
        "stats": stats,
        "missing": missing,
        "stations": stations,
    }


def validate_schema(df: pd.DataFrame, silent: bool = False) -> bool:
    """Check for required columns and raise errors if not present.

    Raises:
        ValueError: If one or more required columns are missing.
    """
    REQUIRED_COLUMNS = {"timestamp", "station_id", "temperature", "humidity", "pressure"}
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        if silent:
            return False
        raise ValueError(f"Input data is missing required columns: {missing_cols}")
    return True


def prepare_time_index(df: pd.DataFrame, silent: bool = False) -> pd.DataFrame:
    """Convert `timestamp` to datetime and set as index, sorting by time.

    Returns a new DataFrame with the datetime index.
    """
    df2 = df.copy()
    try:
        df2["timestamp"] = pd.to_datetime(df2["timestamp"])
        df2 = df2.set_index("timestamp").sort_index()
        return df2
    except Exception:
        if silent:
            return df2
        raise


def interpolate_per_station_time(
    df: pd.DataFrame,
    cols: Tuple[str, ...] = ("temperature", "humidity"),
    limit: int = 3,
    limit_direction: str = "forward",
    silent: bool = False,
) -> pd.DataFrame:
    """Perform time-based linear interpolation per `station_id`.

    Args:
        df: DataFrame with a datetime index (timestamp) and `station_id` column.
        cols: Columns to interpolate.

    Returns:
        DataFrame with interpolated columns (edges filled with ffill/bfill).
    """
    df2 = df.copy()

    # Ensure datetime index for time-based interpolation
    if not isinstance(df2.index, pd.DatetimeIndex):
        try:
            df2 = prepare_time_index(df2.reset_index(), silent=silent)
        except Exception:
            # If prepare_time_index fails, fall back to returning original or raise
            if silent:
                return df2
            raise

    # Perform interpolation per group explicitly to avoid multiindex alignment issues
    for name, group in df2.groupby("station_id"):
        interpolated = group[list(cols)].interpolate(
            method="time", limit=limit, limit_direction=limit_direction
        )
        # assign back only to rows belonging to this station to avoid
        # overwriting rows from other stations that share the same timestamp
        mask = df2["station_id"] == name
        df2.loc[mask, list(cols)] = interpolated.loc[group.index].values

    # Fill remaining NaNs per station (so fills don't leak across stations)
    df2[list(cols)] = df2.groupby("station_id")[list(cols)].transform(lambda s: s.ffill().bfill())
    return df2


def interpolate_per_station_poly(df: pd.DataFrame, col: str = "temperature", order: int = 2, silent: bool = False) -> pd.DataFrame:
    """Perform polynomial interpolation (per-station) for a single column.

    Notes:
    - Pandas polynomial interpolation fits on the index values; with a datetime
      index, it casts to integer time. This is convenient for regular data.
    - For more control, especially with irregular data or for extrapolation,
      using `scipy.interpolate.interp1d` would be a more robust choice.
        df: DataFrame with datetime index and `station_id` column.
        col: Column to interpolate.
        order: Polynomial order (2 recommended).

    Returns:
        DataFrame with the specified column interpolated and edges filled.
    """
    df2 = df.copy()

    # Ensure datetime index
    if not isinstance(df2.index, pd.DatetimeIndex):
        try:
            df2 = prepare_time_index(df2.reset_index(), silent=silent)
        except Exception:
            if silent:
                return df2
            raise

    for station_name, group in df2.groupby("station_id"):
        try:
            # utilize pandas' polynomial interpolation instead of scipy
            # this is simpler and works well for time-indexed data that is regular
            # also dataset is smooth and short-range
            # but line may not handle all edge cases (e.g. non-numeric index)
            # use scipy if more control is needed (ie for extrapolation)
            interpolated = group[[col]].interpolate(method="polynomial", order=order)
            mask = df2["station_id"] == station_name
            df2.loc[mask, col] = interpolated.loc[group.index, col].values
        except Exception as e:
            # if polynomial interpolation fails for this group, warn and continue
            warnings.warn(
                f"Could not apply polynomial interpolation for station '{station_name}': {e}"
            )
            if silent:
                continue
            raise

    # Fill remaining NaNs per station
    df2[col] = df2.groupby("station_id")[col].transform(lambda s: s.ffill().bfill())
    return df2


def validate_interpolation(df: pd.DataFrame) -> pd.Series:
    """Return counts of remaining NaNs for temperature and humidity.

    Useful for asserting interpolation completeness.
    """
    return df[["temperature", "humidity"]].isnull().sum()


def station_averages(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean temperature and humidity per station.

    Returns a DataFrame indexed by `station_id`.
    """
    return df.groupby("station_id")[ ["temperature", "humidity"] ].mean()


def hottest_station(station_means: pd.DataFrame) -> str:
    """Return station id with highest average temperature.
    """
    return station_means["temperature"].idxmax()


def period_with_most_missing(df: pd.DataFrame, silent: bool = False) -> Tuple[pd.Timestamp, int]:
    """Identify the 24-hour period (day) with the most missing data points.

    This function expects the original DataFrame (not interpolated).
    It will convert the timestamp and resample by day.

    Returns:
        (date (as Timestamp), total_missing_count)
    """
    try:
        tmp = prepare_time_index(df)
    except Exception:
        if silent:
            return (None, 0)
        raise
    # Count nulls per row across all columns, then resample daily and sum
    daily_missing = tmp.isnull().sum(axis=1).resample('D').sum()
    worst_day = daily_missing.idxmax()
    return (worst_day, int(daily_missing.max()))


from validation_helpers import compare_interpolation_rmse


def plot_temperature_trends(df: pd.DataFrame, out_path: str = "plots/temperature_trends.png") -> str:
    """Create and save a line plot of interpolated temperature trends for all stations.

    Args:
        df: Time-indexed DataFrame containing 'temperature' and 'station_id'.
        out_path: Path where the PNG will be saved.

    Returns:
        The path to the saved image.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        # attempt to use timestamp column if present
        df_plot = df.reset_index()
    else:
        df_plot = df.reset_index()

    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df_plot, x='timestamp', y='temperature', hue='station_id', marker='o')
    plt.title('Interpolated Temperature Trends by Station')
    plt.xlabel('Timestamp')
    plt.ylabel('Temperature (C)')
    plt.tight_layout()

    out_dir = os.path.dirname(out_path) or '.'
    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(out_path)
    plt.close()
    return out_path


def main(csv_path: str = "data/weather_sample.csv", n_hide: int = 5, silent: bool = False, debug: bool = False) -> None:
    """Main runner that executes the tasks described in task.md.

    This function performs:
      - Task 1: load + exploration
      - Task 2: time-based interpolation (per station)
      - Task 3: validation + analysis
      - Task 4: polynomial interpolation + RMSE comparison (small demo)

    Args:
        csv_path: path to the input CSV file.
        n_hide: number of known points to hide when computing the RMSE demo.
        debug: If True, re-raises exceptions to show full traceback.
    """
    # Load data
    try:
        raw = load_weather_data(csv_path)
        validate_schema(raw, silent=silent)
    except FileNotFoundError:
        print(f"{csv_path} not found. Please ensure the CSV is in the data/ folder.")
        return
    except ValueError as e:
        print(f"Data validation error: {e}")
        print("Aborting.")
        return

    print(f"Loaded data: rows={len(raw)}")

    # Task 1: Exploration
    artifacts = explore_data(raw)
    print('\n-- Task 1: Initial inspection (first 10 rows) --')
    print(artifacts['head'])

    print('\n-- Task 1: Descriptive statistics --')
    print(artifacts['stats'])

    print('\n-- Task 1: Missing data summary --')
    print(artifacts['missing'])
    print('\nStations present:', list(artifacts['stations']))

    # Task 2: Time-index and interpolate per station
    time_indexed = prepare_time_index(raw, silent=silent)
    interp = interpolate_per_station_time(time_indexed, silent=silent)

    print('\n-- Task 2: After time-based interpolation (preview) --')
    print(interp.reset_index().head(10))

    # Plot temperature trends for Task 2 visualization
    try:
        plot_path = plot_temperature_trends(interp, out_path="plots/temperature_trends.png")
        print(f"Saved temperature trends plot to: {plot_path}")
    except Exception as e:
        print(f"Could not create temperature plot: {e}")
        if debug:
            raise

    # Task 3: Validation and analysis
    print('\n-- Task 3: Validation --')
    print('Remaining NaNs (temperature, humidity):')
    print(validate_interpolation(interp))

    means = station_averages(interp)
    print('\n-- Task 3: Station averages --')
    print(means)
    try:
        print('\nHottest station:', hottest_station(means))
    except Exception as e:
        print(f"\nCould not determine hottest station: {e}")
        if debug:
            raise
            
    day, count = period_with_most_missing(raw)
    if day is not None:
        print(f"\n-- Task 3: Day with most missing data: {day} ({count} missing points)")
    else:
        print('\n-- Task 3: No daily missing data to report.')

    # Task 4: Polynomial interpolation & RMSE comparison (demo)
    print('\n-- Task 4: Polynomial interpolation RMSE demo --')
    stations = list(raw['station_id'].dropna().unique())
    if not stations:
        print('No stations available for RMSE demo.')
        return

    station = str(stations[0])
    try:
        results, rmse_lin, rmse_poly = compare_interpolation_rmse(raw, station, n_hide=n_hide, silent=silent)
        print(f"RMSE demo for station {station} (hidden={len(results)} points):")
        print(results)
        # Only print RMSE if numeric values were returned
        if not (np.isnan(rmse_lin) or np.isnan(rmse_poly)):
            print(f"RMSE linear={rmse_lin:.4f}, RMSE poly={rmse_poly:.4f}")
        else:
            print("RMSE could not be computed (insufficient data).")
    except Exception as e:
        print(f"Skipping RMSE demo: {e}")
        if debug:
            raise


if __name__ == '__main__':
    # Call main with defaults when executed directly
    # Allow running in debug mode from CLI, e.g. `python weather_tasks.py debug`
    debug_mode = len(sys.argv) > 1 and sys.argv[1].lower() == 'debug'
    main(debug=debug_mode)
