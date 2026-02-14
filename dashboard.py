import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd

from config import OUTPUT_DIR, DATA_DIR, PM25_HEALTH_THRESHOLD, PM25_EXTREME_HAZARD
from data.data_fetcher import load_or_generate_data
from tasks.task1_dimensionality import run as run_task1
from tasks.task2_temporal import run as run_task2
from tasks.task3_distribution import run as run_task3
from tasks.task4_visual_audit import run as run_task4

# Page config
st.set_page_config(
    page_title="Urban Environmental Intelligence",
    page_icon="🌆",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for designful UI
st.markdown("""
<style>
    /* Import font */
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
    
    /* Root variables */
    :root {
        --bg-primary: #0f1419;
        --bg-secondary: #1a2332;
        --bg-card: #1e2a3a;
        --accent-teal: #00d4aa;
        --accent-cyan: #22d3ee;
        --accent-orange: #f97316;
        --accent-rose: #fb7185;
        --text-primary: #f1f5f9;
        --text-muted: #94a3b8;
        --border-color: #334155;
    }
    
    /* Main container */
    .main .block-container {
        padding: 2rem 3rem;
        max-width: 1400px;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0f172a 100%);
        padding: 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        border: 1px solid rgba(0, 212, 170, 0.2);
        position: relative;
        overflow: hidden;
    }
    .main-header::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, #00d4aa, #22d3ee, transparent);
        opacity: 0.6;
    }
    .main-header h1 {
        font-family: 'DM Sans', sans-serif !important;
        font-weight: 700 !important;
        font-size: 2.2rem !important;
        color: #f1f5f9 !important;
        margin-bottom: 0.5rem !important;
    }
    .main-header .subtitle {
        font-family: 'DM Sans', sans-serif;
        color: #94a3b8;
        font-size: 1rem;
    }
    
    /* Metric cards */
    div[data-testid="metric-container"] {
        background: linear-gradient(145deg, #1e2a3a 0%, #16202a 100%);
        padding: 1.25rem;
        border-radius: 12px;
        border: 1px solid #334155;
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.3);
    }
    div[data-testid="metric-container"] label {
        color: #94a3b8 !important;
        font-family: 'DM Sans', sans-serif !important;
        font-weight: 500 !important;
    }
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        color: #00d4aa !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-weight: 600 !important;
    }
    
    /* Section headers */
    h2 {
        font-family: 'DM Sans', sans-serif !important;
        color: #f1f5f9 !important;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #334155;
        margin-top: 2rem !important;
    }
    h3 {
        font-family: 'DM Sans', sans-serif !important;
        color: #94a3b8 !important;
        margin-top: 1.5rem !important;
    }
    
    /* Info boxes */
    .stAlert {
        border-radius: 12px;
        border: 1px solid #334155;
    }
    .stSuccess {
        background: rgba(0, 212, 170, 0.1) !important;
        border-color: rgba(0, 212, 170, 0.4) !important;
    }
    .stInfo {
        background: rgba(34, 211, 238, 0.1) !important;
        border-color: rgba(34, 211, 238, 0.4) !important;
    }
    
    /* Buttons */
    .stButton > button {
        font-family: 'DM Sans', sans-serif !important;
        font-weight: 600 !important;
        background: linear-gradient(135deg, #00d4aa 0%, #0891b2 100%) !important;
        color: #0f172a !important;
        border: none !important;
        padding: 0.6rem 1.5rem !important;
        border-radius: 10px !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 2px 4px rgba(0, 212, 170, 0.3) !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 12px rgba(0, 212, 170, 0.4) !important;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%) !important;
        border-right: 1px solid #334155 !important;
    }
    [data-testid="stSidebar"] .stRadio label {
        color: #f1f5f9 !important;
        font-family: 'DM Sans', sans-serif !important;
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2 {
        color: #00d4aa !important;
    }
    
    /* Dataframes */
    .stDataFrame {
        border-radius: 12px !important;
        overflow: hidden !important;
        border: 1px solid #334155 !important;
    }
    
    /* Footer in sidebar */
    .sidebar-footer {
        position: absolute;
        bottom: 1rem;
        left: 1rem;
        right: 1rem;
        font-size: 0.75rem;
        color: #64748b;
        text-align: center;
    }
    
    /* Task description cards */
    .task-desc {
        background: #1e2a3a;
        padding: 1rem 1.5rem;
        border-radius: 12px;
        border-left: 4px solid #00d4aa;
        margin-bottom: 1.5rem;
        color: #94a3b8;
        font-size: 0.95rem;
    }
    
    /* Image containers */
    .stImage img {
        border-radius: 12px;
        border: 1px solid #334155;
        box-shadow: 0 4px 6px rgba(0,0,0,0.2);
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="main-header">
    <h1>Urban Environmental Intelligence</h1>
    <p class="subtitle">Diagnostic Engine for Environmental Anomalies · Smart City Initiative</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("###  Navigation")
    st.markdown("---")
    page = st.radio(
        "Select Task",
        ["Overview", "Task 1: Dimensionality", "Task 2: Temporal", "Task 3: Distribution", "Task 4: Visual Audit"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.caption("Data Source: OpenAQ API")
    st.caption("100 stations · Hourly measurements")

# Load data
@st.cache_data
def get_data():
    return load_or_generate_data()

df = get_data()

if page == "Overview":
    st.header("Data Overview")
    st.markdown('<p class="task-desc">Explore the environmental dataset from 100 global sensor nodes monitoring PM2.5, PM10, NO2, Ozone, Temperature, and Humidity throughout the year.</p>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", f"{len(df):,}")
    with col2:
        st.metric(" Stations", df["station_id"].nunique())
    with col3:
        violations = (df["pm25"] > PM25_HEALTH_THRESHOLD).sum()
        st.metric(" Health Violations", f"{violations:,}")
    with col4:
        zones = df["zone"].nunique()
        st.metric(" Zone Types", zones)
    
    st.subheader(" Data Preview")
    st.dataframe(df.head(100), use_container_width=True, height=350)
    
    st.subheader("Summary by Zone")
    summary = df.groupby("zone")[["pm25", "pm10", "no2", "o3", "temperature", "humidity"]].mean().round(2)
    st.dataframe(summary, use_container_width=True)

elif page == "Task 1: Dimensionality":
    st.header("Task 1: The Dimensionality Challenge")
    st.markdown('<p class="task-desc">PCA projects 6D environmental data into 2D. Loadings reveal which variables (PM2.5, PM10, NO2, O3, Temperature, Humidity) drive the separation between Industrial and Residential zones.</p>', unsafe_allow_html=True)
    
    if st.button("▶ Run Task 1", use_container_width=True):
        with st.spinner("Running PCA analysis..."):
            r1 = run_task1(df)
        st.success("Analysis complete!")
        col1, col2 = st.columns([3, 1])
        with col1:
            st.image(r1["plot_path"], use_container_width=True)
        with col2:
            st.metric("Variance Explained", f"{r1['variance_explained']:.1%}")
            st.markdown("**Top PC1:** " + ", ".join(r1["top_pc1_vars"]))
            st.markdown("**Top PC2:** " + ", ".join(r1["top_pc2_vars"]))
    else:
        if (OUTPUT_DIR / "task1_zone_clustering.png").exists():
            st.image(str(OUTPUT_DIR / "task1_zone_clustering.png"), use_container_width=True)
        else:
            st.info("Click 'Run Task 1' to generate the visualization.")

elif page == "Task 2: Temporal":
    st.header("Task 2: High-Density Temporal Analysis")
    st.markdown('<p class="task-desc">Heatmap visualizes PM2.5 > 35 µg/m³ violations across 100 stations over time. Identifies whether pollution events follow daily (24h traffic) or monthly (30d seasonal) patterns.</p>', unsafe_allow_html=True)
    
    if st.button("▶ Run Task 2", use_container_width=True):
        with st.spinner("Running temporal analysis..."):
            r2 = run_task2(df)
        st.success("Analysis complete!")
        st.image(r2["heatmap_path"], use_container_width=True)
        col1, col2 = st.columns([2, 1])
        with col1:
            st.image(r2["periodic_path"], use_container_width=True)
        with col2:
            st.metric("Dominant Pattern", r2["dominant_pattern"])
    else:
        if (OUTPUT_DIR / "task2_heatmap_violations.png").exists():
            st.image(str(OUTPUT_DIR / "task2_heatmap_violations.png"), use_container_width=True)
        else:
            st.info("Click 'Run Task 2' to generate the heatmap and periodic analysis.")

elif page == "Task 3: Distribution":
    st.header("Task 3: Distribution Modeling & Tail Integrity")
    st.markdown('<p class="task-desc">Peak-focused histogram reveals central distribution shape. Tail-focused complementary CDF exposes rare extreme hazard events (PM2.5 ≥ 200 µg/m³).</p>', unsafe_allow_html=True)
    
    if st.button("▶ Run Task 3", use_container_width=True):
        with st.spinner("Running distribution analysis..."):
            r3 = run_task3(df)
        st.success("Analysis complete!")
        col1, col2 = st.columns(2)
        with col1:
            st.image(r3["peaks_path"], caption="Peaks — Histogram", use_container_width=True)
        with col2:
            st.image(r3["tails_path"], caption="Tails — Complementary CDF", use_container_width=True)
        col1, col2 = st.columns(2)
        with col1:
            st.metric("99th Percentile PM2.5", f"{r3['p99']:.2f} µg/m³")
        with col2:
            st.metric("Extreme Events (≥200 µg/m³)", f"{r3['n_extreme']} ({r3['fraction_extreme']:.4%})")
    else:
        if (OUTPUT_DIR / "task3_distribution_peaks.png").exists():
            col1, col2 = st.columns(2)
            with col1:
                st.image(str(OUTPUT_DIR / "task3_distribution_peaks.png"), use_container_width=True)
            with col2:
                st.image(str(OUTPUT_DIR / "task3_distribution_tails.png"), use_container_width=True)
        else:
            st.info(" Click 'Run Task 3' to generate distribution plots.")

elif page == "Task 4: Visual Audit":
    st.header("Task 4: The Visual Integrity Audit")
    st.markdown('<p class="task-desc">3D bar charts rejected (Lie Factor, Data-Ink ratio). Small Multiples + Bivariate mapping with Sequential Viridis color scale for accurate luminance perception.</p>', unsafe_allow_html=True)
    
    if st.button("▶ Run Task 4", use_container_width=True):
        with st.spinner("Running visual audit..."):
            r4 = run_task4(df)
        st.success("Analysis complete!")
        st.image(r4["small_multiples_path"], use_container_width=True)
        st.image(r4["bivariate_path"], use_container_width=True)
    else:
        if (OUTPUT_DIR / "task4_small_multiples.png").exists():
            st.image(str(OUTPUT_DIR / "task4_small_multiples.png"), use_container_width=True)
        else:
            st.info(" Click 'Run Task 4' to generate visualizations.")
