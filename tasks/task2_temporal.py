"""
Task 2: High-Density Temporal Analysis
Heatmap visualization to compare 100 time-series without overplotting.
Identifies periodic signatures (daily vs monthly) of PM2.5 > 35 µg/m³ violations.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import OUTPUT_DIR, PM25_HEALTH_THRESHOLD

plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': False,
})


def prepare_violation_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list, list]:
    """
    Build matrix: rows=stations, columns=hourly timestamps.
    Values: 1 if PM2.5 > threshold, 0 else.
    """
    df = df.copy()
    df['violation'] = (df['pm25'] > PM25_HEALTH_THRESHOLD).astype(int)
    df['hour_rank'] = (df['timestamp'] - df['timestamp'].min()).dt.total_seconds() / 3600
    df['hour_rank'] = df['hour_rank'].astype(int)
    
    piv = df.pivot_table(index='station_id', columns='hour_rank', values='violation', aggfunc='max').fillna(0)
    matrix = piv.values
    stations = piv.index.tolist()
    hours = piv.columns.tolist()
    return matrix, stations, hours


def plot_heatmap(matrix: np.ndarray, timestamps: pd.DatetimeIndex, save_path: Path, title_suffix: str = ""):
    """High-density heatmap: stations vs time, color = violation."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    im = ax.imshow(matrix, aspect='auto', cmap='YlOrRd', interpolation='nearest',
                   vmin=0, vmax=1)
    
    n_stations, n_hours = matrix.shape
    # Sample x-ticks by month
    if n_hours > 100:
        step = max(1, n_hours // 12)
        tick_pos = np.arange(0, n_hours, step)
        tick_labels = [timestamps[i].strftime('%b') if i < len(timestamps) else '' for i in tick_pos]
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(tick_labels)
    
    ax.set_ylabel('Station ID')
    ax.set_xlabel('Time (monthly)')
    ax.set_title(f'Health threshold violations (PM2.5 > 35 µg/m³) by station and time{title_suffix}')
    plt.colorbar(im, ax=ax, label='Violation', shrink=0.8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def compute_periodic_signature(df: pd.DataFrame) -> dict:
    """
    Detect daily (24h) vs monthly (30d) patterns in violation frequency.
    """
    df = df.copy()
    df['violation'] = df['pm25'] > PM25_HEALTH_THRESHOLD
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_month'] = df['timestamp'].dt.day
    
    hourly_rate = df.groupby('hour')['violation'].mean()
    daily_rate = df.groupby('day_of_month')['violation'].mean()
    
    # Simple periodicity: coefficient of variation
    hourly_cv = hourly_rate.std() / (hourly_rate.mean() + 1e-8)
    daily_cv = daily_rate.std() / (daily_rate.mean() + 1e-8)
    
    return {
        'hourly_profile': hourly_rate,
        'daily_profile': daily_rate,
        'hourly_cv': hourly_cv,
        'daily_cv': daily_cv,
        'dominant_pattern': 'daily (24h)' if hourly_cv > daily_cv else 'monthly (30d)'
    }


def plot_periodic_signature(periodic: dict, save_path: Path):
    """Dual panel: hourly and daily violation rates."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=False)
    
    ax1, ax2 = axes
    periodic['hourly_profile'].plot(ax=ax1, color='#2c3e50', linewidth=1.5)
    ax1.set_ylabel('Violation rate')
    ax1.set_xlabel('Hour of day')
    ax1.set_title('Daily (24h) pattern')
    
    periodic['daily_profile'].plot(ax=ax2, color='#34495e', linewidth=1.5)
    ax2.set_ylabel('Violation rate')
    ax2.set_xlabel('Day of month')
    ax2.set_title('Monthly (30d) pattern')
    
    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def run(df: pd.DataFrame) -> dict:
    """Execute Task 2."""
    matrix, stations, hours = prepare_violation_matrix(df)
    n_cols = matrix.shape[1]
    ts_min = pd.Timestamp(df['timestamp'].min())
    if hasattr(ts_min, 'floor'):
        start = ts_min.floor('H')
    else:
        start = ts_min.normalize()
    timestamps = pd.date_range(start=start, periods=n_cols, freq='H')
    
    heatmap_path = OUTPUT_DIR / "task2_heatmap_violations.png"
    plot_heatmap(matrix, timestamps, heatmap_path)
    
    periodic = compute_periodic_signature(df)
    periodic_path = OUTPUT_DIR / "task2_periodic_signature.png"
    plot_periodic_signature(periodic, periodic_path)
    
    return {
        'matrix': matrix,
        'periodic': periodic,
        'dominant_pattern': periodic['dominant_pattern'],
        'heatmap_path': str(heatmap_path),
        'periodic_path': str(periodic_path)
    }
