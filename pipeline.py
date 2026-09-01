import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import DATA_DIR, OUTPUT_DIR
from data.data_fetcher import load_or_generate_data
from tasks.task1_dimensionality import run as run_task1
from tasks.task2_temporal import run as run_task2
from tasks.task3_distribution import run as run_task3
from tasks.task4_visual_audit import run as run_task4


def main():
    print("=" * 60)
    print("Urban Environmental Intelligence Challenge")
    print("=" * 60)
    
    # Load data 
    df = load_or_generate_data()
    print(f"      Loaded {len(df):,} records from {len(df['station_id'].unique())} stations")
    
    # Task 1: Dimensionality reduction
    print("\nTask 1: Dimensionality reduction (PCA)...")
    r1 = run_task1(df)
    print(f"      Variance explained: {r1['variance_explained']:.2%}")
    print(f"      Top PC1 drivers: {r1['top_pc1_vars']}")
    print(f"      Top PC2 drivers: {r1['top_pc2_vars']}")
    print(f"      Saved: {r1['plot_path']}")
    
    # Task 2: Temporal analysis
    print("\nTask 2: High-density temporal analysis...")
    r2 = run_task2(df)
    print(f"      Dominant periodic pattern: {r2['dominant_pattern']}")
    print(f"      Saved: {r2['heatmap_path']}, {r2['periodic_path']}")
    
    # Task 3: Distribution modeling
    print("\nTask 3: Distribution & tail integrity...")
    r3 = run_task3(df)
    print(f"      99th percentile PM2.5: {r3['p99']:.2f} ug/m3")
    print(f"      Extreme events (>=200): {r3['n_extreme']} ({r3['fraction_extreme']:.4%})")
    print(f"      Saved: {r3['peaks_path']}, {r3['tails_path']}")
    
    # Task 4: Visual audit
    print("\nTask 4: Visual integrity audit (Small Multiples)...")
    r4 = run_task4(df)
    print(f"      Saved: {r4['small_multiples_path']}, {r4['bivariate_path']}")
    
    print("\n" + "=" * 60)
    print("Pipeline complete. Outputs in:", OUTPUT_DIR)
    print("Run dashboard: streamlit run dashboard.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
