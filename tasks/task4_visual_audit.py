"""
Task 4: The Visual Integrity Audit
Reject 3D bar chart; implement Small Multiples for Pollution vs Population Density vs Region.
Justify Sequential color scale (luminance perception).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import OUTPUT_DIR

plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': False,
})


def create_region_population_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Synthesize region and population density from zones.
    Industrial zones: higher pollution, moderate density. Residential: lower pollution, higher density.
    """
    agg = df.groupby(['station_id', 'zone']).agg(
        pm25_mean=('pm25', 'mean'),
        pm10_mean=('pm10', 'mean'),
    ).reset_index()
    
    # Assign regions (e.g., North, South, East, West) and population density
    n = len(agg)
    regions_list = ['North', 'South', 'East', 'West']
    agg['region'] = np.array(regions_list)[agg['station_id'].values % 4]
    # Population density: Residential higher (5000-12000), Industrial lower (2000-6000)
    np.random.seed(42)
    agg['population_density'] = np.where(
        agg['zone'] == 'Residential',
        np.random.uniform(5000, 12000, n),
        np.random.uniform(2000, 6000, n)
    )
    return agg


def plot_small_multiples(agg: pd.DataFrame, save_path: Path):
    """
    Small Multiples: one panel per region. X = station, color = pollution, size = pop density.
    Sequential color scale (perceptually uniform) - critical for accurate magnitude perception.
    """
    regions = agg['region'].unique()
    n_regions = len(regions)
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()
    
    # Sequential colormap: viridis is perceptually uniform (luminance increases monotonically)
    cmap = plt.cm.viridis
    
    for i, region in enumerate(regions):
        ax = axes[i]
        subset = agg[agg['region'] == region].sort_values('pm25_mean')
        x = np.arange(len(subset))
        colors = cmap((subset['pm25_mean'] - subset['pm25_mean'].min()) / (subset['pm25_mean'].max() - subset['pm25_mean'].min() + 1e-8))
        sizes = 50 + (subset['population_density'] - subset['population_density'].min()) / (subset['population_density'].max() - subset['population_density'].min() + 1e-8) * 150
        ax.scatter(x, subset['pm25_mean'], c=subset['pm25_mean'], cmap=cmap, s=sizes, alpha=0.85, edgecolors='none')
        ax.set_title(region)
        ax.set_xlabel('Station (sorted by PM2.5)')
        ax.set_ylabel('PM2.5 (µg/m³)')
    
    # Shared colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(agg['pm25_mean'].min(), agg['pm25_mean'].max()))
    sm.set_array([])
    fig.subplots_adjust(right=0.85, top=0.92, hspace=0.3, wspace=0.25)
    cbar_ax = fig.add_axes([0.88, 0.15, 0.03, 0.7])
    fig.colorbar(sm, cax=cbar_ax, label='PM2.5 (µg/m³)')
    
    fig.suptitle('Pollution vs Population Density by Region (Small Multiples)', fontsize=12)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_bivariate_alternative(agg: pd.DataFrame, save_path: Path):
    """
    Bivariate: X = population density, Y = PM2.5, color = region.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    colors_map = {'North': '#3498db', 'South': '#e74c3c', 'East': '#2ecc71', 'West': '#9b59b6'}
    for region in agg['region'].unique():
        subset = agg[agg['region'] == region]
        ax.scatter(subset['population_density'], subset['pm25_mean'], 
                   c=colors_map[region], s=80, alpha=0.8, label=region, edgecolors='none')
    
    ax.set_xlabel('Population Density')
    ax.set_ylabel('PM2.5 mean (µg/m³)')
    ax.set_title('Bivariate: PM2.5 vs Population Density by Region')
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def run(df: pd.DataFrame) -> dict:
    """Execute Task 4."""
    agg = create_region_population_data(df)
    
    sm_path = OUTPUT_DIR / "task4_small_multiples.png"
    biv_path = OUTPUT_DIR / "task4_bivariate.png"
    plot_small_multiples(agg, sm_path)
    plot_bivariate_alternative(agg, biv_path)
    
    return {
        'agg': agg,
        'small_multiples_path': str(sm_path),
        'bivariate_path': str(biv_path)
    }
