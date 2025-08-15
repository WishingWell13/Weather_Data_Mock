import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import timedelta

# Use the modular task implementations
import weather_tasks as wt
import validation_helpers as vh

st.title("Weather Data Interpolation — Interactive Viewer")

# Cached loader for the wt.load_weather_data function
cached_load = st.cache_data(wt.load_weather_data)
df_orig = cached_load()
st.sidebar.header("Controls")
show_head = st.sidebar.checkbox("Show raw head", value=True)
show_stats = st.sidebar.checkbox("Show descriptive statistics", value=True)
show_missing = st.sidebar.checkbox("Show missing data summary", value=True)
do_time_interp = st.sidebar.checkbox("Perform time interpolation (Task 2)", value=True)
do_poly_compare = st.sidebar.checkbox("Show polynomial vs linear RMSE (Task 4)", value=True)
plot_trends = st.sidebar.checkbox("Plot temperature trends", value=True)

if show_head:
    st.subheader("First 10 rows (raw)")
    st.dataframe(df_orig.head(10))

if show_stats:
    st.subheader("Descriptive statistics (raw numerical columns)")
    st.write(df_orig[['temperature','humidity','pressure']].describe())

if show_missing:
    st.subheader("Missing data (counts and %)")
    missing_counts = df_orig.isnull().sum()
    missing_pct = (df_orig.isnull().sum() / len(df_orig)) * 100
    st.write(pd.DataFrame({'missing_count': missing_counts, 'missing_pct': missing_pct.round(2)}))
    st.write("Stations present:", list(df_orig['station_id'].unique()))

# Prepare time-indexed DataFrame for interpolation tasks
df_time = wt.prepare_time_index(df_orig)

if do_time_interp:
    st.subheader("Time-based linear interpolation per station (temperature & humidity)")
    df_interp = wt.interpolate_per_station_time(df_time, cols=['temperature','humidity'])
    st.write("Preview after interpolation (first 10 rows):")
    st.dataframe(df_interp.reset_index().head(10))

    st.write("Verify no remaining NaNs in temperature/humidity:")
    st.write(df_interp[['temperature','humidity']].isnull().sum())

    st.write("Per-station mean temperature and humidity:")
    station_means = df_interp.groupby('station_id')[['temperature','humidity']].mean().round(3)
    st.dataframe(station_means)

    hottest = station_means['temperature'].idxmax()
    st.write(f"Hottest station (highest avg temp): {hottest}")

    # Identify 24-hour period with most missing data (use original)
    st.write("24-hour period with most missing data (original raw data):")
    # ensure original has datetime index for resample check
    tmp = wt.prepare_time_index(df_orig)
    # count NaNs per day across columns (sum of all nulls)
    daily_missing = tmp.isnull().sum(axis=1).resample('D').sum()
    worst_day = daily_missing.idxmax().date()
    st.write(f"Day with most missing data: {worst_day} ({daily_missing.max()} missing points)")

if do_poly_compare:
    st.subheader("Polynomial interpolation comparison (degree 2) — RMSE test")
    # reload original
    base = wt.prepare_time_index(df_orig)
    # choose a station to test
    stations = sorted(base['station_id'].unique())
    station_choice = st.selectbox("Select station for RMSE test", stations, index=0)
    # Get indices of non-null temperature readings for that station
    sdata = base[base['station_id']==station_choice]['temperature'].dropna()
    if len(sdata) < 10:
        st.warning("Not enough non-missing points to run RMSE test for this station.")
    else:
        # pick up to 8 sample points to hide (random or first N)
        n_hide = min(8, len(sdata)//4 or 1)
        sample_idx = sdata.sample(n=n_hide, random_state=42).index
        known_values = sdata.loc[sample_idx].copy()
        # create test df
        test_df = base.copy()
        test_df.loc[sample_idx, 'temperature'] = np.nan

        # linear interpolation (we interpolate both temperature & humidity)
        test_lin = wt.interpolate_per_station_time(test_df.copy(), cols=['temperature','humidity'])['temperature']

        # polynomial interpolation
        test_poly = wt.interpolate_per_station_poly(test_df.copy(), col='temperature', order=2)['temperature']

        # select only the rows for the chosen station, then pick the sampled timestamps
        mask = test_df['station_id'] == station_choice
        pred_lin = test_lin[mask].loc[sample_idx].reindex(sample_idx)
        pred_poly = test_poly[mask].loc[sample_idx].reindex(sample_idx)

        # align to sample order and compute RMSE on raw arrays to avoid broadcasting
        rmse_lin = vh.rmse(known_values.values, pred_lin.values)
        rmse_poly = vh.rmse(known_values.values, pred_poly.values)

        st.write(f"Hidden points tested: {len(sample_idx)}")
        st.write(pd.DataFrame({
            'actual': known_values,
            'linear_pred': pred_lin,
            'poly_pred': pred_poly
        }))
        st.write(f"RMSE (linear): {rmse_lin:.4f}")
        st.write(f"RMSE (polynomial order=2): {rmse_poly:.4f}")

if plot_trends:
    st.subheader("Temperature trends (interpolated linear) for all stations")
    df_full = wt.interpolate_per_station_time(df_time.copy(), cols=['temperature','humidity'])
    plot_df = df_full.reset_index()
    fig, ax = plt.subplots(figsize=(10,4))
    sns.lineplot(data=plot_df, x='timestamp', y='temperature', hue='station_id', ax=ax)
    ax.set_xlabel("Time")
    ax.set_ylabel("Temperature (°C)")
    st.pyplot(fig)

st.markdown("App created to demonstrate the steps in task.md: loading, inspecting, time-based interpolation, basic analysis, polynomial comparison, and plotting.")