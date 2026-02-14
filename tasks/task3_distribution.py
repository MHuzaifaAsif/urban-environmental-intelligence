"""
Task 3: Distribution Modeling & Tail Integrity
Two plots: one for peaks (histogram), one for tails (complementary CDF / tail plot).
Determine 99th percentile and justify which plot is more honest for extreme events.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import OUTPUT_DIR, PM25_EXTREME_HAZARD

plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': False,
})


def get_industrial_zone_data(df: pd.DataFrame) -> pd.Series:
    """Select PM2.5 for one industrial zone (station 0)."""
    industrial = df[df['zone'] == 'Industrial']
    station_0 = industrial[industrial['station_id'] == industrial['station_id'].min()]
    return station_0['pm25'].dropna()


def plot_peaks(series: pd.Series, save_path: Path):
    """
    Histogram optimized for peaks: moderate bin count to reveal mode.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    # Sturges' rule for bin count; cap at ~50 for clarity
    n = len(series)
    bins = min(50, max(10, int(np.ceil(np.log2(n) + 1))))
    ax.hist(series, bins=bins, color='#3498db', alpha=0.85, edgecolor='none')
    ax.axvline(PM25_EXTREME_HAZARD, color='#e74c3c', linestyle='--', linewidth=1.5, label='Extreme hazard (200 µg/m³)')
    ax.set_xlabel('PM2.5 (µg/m³)')
    ax.set_ylabel('Count')
    ax.set_title('Peak-focused: Distribution of PM2.5 (Industrial zone)')
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_tails(series: pd.Series, save_path: Path):
    """
    Tail-focused: Complementary CDF (1 - CDF) on log scale.
    Reveals rare extreme values that histograms hide in sparse bins.
    """
    sorted_vals = np.sort(series)
    n = len(sorted_vals)
    # 1 - CDF = proportion of values >= x
    ccdf = 1 - np.arange(1, n + 1) / (n + 1)
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(sorted_vals, ccdf, color='#2c3e50', linewidth=1.5)
    ax.axvline(PM25_EXTREME_HAZARD, color='#e74c3c', linestyle='--', linewidth=1.5, label='Extreme hazard (200 µg/m³)')
    ax.set_xlabel('PM2.5 (µg/m³)')
    ax.set_ylabel('P(PM2.5 ≥ x)')
    ax.set_title('Tail-focused: Complementary CDF (reveals rare extremes)')
    ax.legend(frameon=False)
    ax.set_ylim(1e-5, 2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def run(df: pd.DataFrame) -> dict:
    """Execute Task 3."""
    series = get_industrial_zone_data(df)
    
    p99 = np.percentile(series, 99)
    
    peaks_path = OUTPUT_DIR / "task3_distribution_peaks.png"
    tails_path = OUTPUT_DIR / "task3_distribution_tails.png"
    plot_peaks(series, peaks_path)
    plot_tails(series, tails_path)
    
    return {
        'pm25_series': series,
        'p99': p99,
        'peaks_path': str(peaks_path),
        'tails_path': str(tails_path),
        'n_extreme': (series >= PM25_EXTREME_HAZARD).sum(),
        'fraction_extreme': (series >= PM25_EXTREME_HAZARD).mean()
    }
