"""
Task 1: The Dimensionality Challenge
PCA-based dimensionality reduction to visualize 6D environmental data in 2D.
Reveals Industrial vs Residential zone clustering and axis loadings.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import OUTPUT_DIR

# Tufte principles: no chartjunk, maximize data-ink
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': False,
})

ENV_COLS = ['pm25', 'pm10', 'no2', 'o3', 'temperature', 'humidity']


def run_pca_analysis(df: pd.DataFrame) -> tuple[pd.DataFrame, PCA, StandardScaler, pd.DataFrame]:
    """
    Standardize 6 variables, apply PCA, return projected data and loadings.
    """
    means = df.groupby(['station_id', 'zone'])[ENV_COLS].mean().reset_index()
    X = means[ENV_COLS].copy()
    zones = means['zone'].values
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    pca = PCA(n_components=2, random_state=42)
    X_proj = pca.fit_transform(X_scaled)
    
    proj_df = pd.DataFrame(X_proj, columns=['PC1', 'PC2'])
    proj_df['station_id'] = means['station_id'].values
    proj_df['zone'] = zones
    
    loadings = pd.DataFrame(
        pca.components_.T,
        columns=['PC1', 'PC2'],
        index=ENV_COLS
    )
    
    return proj_df, pca, scaler, loadings


def plot_zone_clustering(proj_df: pd.DataFrame, loadings: pd.DataFrame, pca: PCA, save_path: Path):
    """Create 2-panel figure: scatter + loadings. No chartjunk."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    
    # Panel A: PC1 vs PC2 by zone
    ax1 = axes[0]
    for zone, color in [('Industrial', '#e74c3c'), ('Residential', '#3498db')]:
        subset = proj_df[proj_df['zone'] == zone]
        ax1.scatter(subset['PC1'], subset['PC2'], c=color, s=40, alpha=0.8, label=zone, edgecolors='none')
    ax1.set_xlabel('PC1 ({:.1f}% variance)'.format(pca.explained_variance_ratio_[0] * 100))
    ax1.set_ylabel('PC2 ({:.1f}% variance)'.format(pca.explained_variance_ratio_[1] * 100))
    ax1.legend(frameon=False)
    ax1.set_title('Zone clustering (PCA projection)')
    
    # Panel B: Loadings bar chart
    ax2 = axes[1]
    x = np.arange(len(loadings))
    width = 0.35
    ax2.bar(x - width/2, loadings['PC1'], width, label='PC1', color='#2c3e50', alpha=0.9)
    ax2.bar(x + width/2, loadings['PC2'], width, label='PC2', color='#95a5a6', alpha=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(loadings.index, rotation=45, ha='right')
    ax2.axhline(0, color='black', linewidth=0.5)
    ax2.legend(frameon=False)
    ax2.set_ylabel('Loading')
    ax2.set_title('Variable loadings on PC1 and PC2')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def run(df: pd.DataFrame) -> dict:
    """Execute Task 1 and return results."""
    proj_df, pca, scaler, loadings = run_pca_analysis(df)
    save_path = OUTPUT_DIR / "task1_zone_clustering.png"
    plot_zone_clustering(proj_df, loadings, pca, save_path)
    
    top_pc1 = loadings['PC1'].abs().nlargest(2).index.tolist()
    top_pc2 = loadings['PC2'].abs().nlargest(2).index.tolist()
    
    return {
        'proj_df': proj_df,
        'loadings': loadings,
        'pca': pca,
        'top_pc1_vars': top_pc1,
        'top_pc2_vars': top_pc2,
        'variance_explained': pca.explained_variance_ratio_.sum(),
        'plot_path': str(save_path)
    }
