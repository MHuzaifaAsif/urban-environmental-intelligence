# 🌆 Urban Environmental Intelligence

<div align="center">

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://urban-environmental-intelligence-huzaifa-app.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pandas](https://img.shields.io/badge/Pandas-2.2+-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6+-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![OpenAQ](https://img.shields.io/badge/Data-OpenAQ%20API-00d4aa)](https://openaq.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**A High-Performance Diagnostic Engine for Environmental Anomalies & Smart City Analytics**

[🌐 **Explore the Live Interactive Dashboard**](https://urban-environmental-intelligence-huzaifa-app.streamlit.app/) • [📊 Architecture](#-system-architecture) • [🔬 Analytics Tasks](#-analytical-tasks-deep-dive) • [🚀 Quick Start](#-quick-start)

---

</div>

## 📌 Overview

**Urban Environmental Intelligence** is an end-to-end analytical engine and diagnostic dashboard designed for large-scale urban air quality surveillance. Processing **876,000+ hourly environmental sensor observations** across **100 global monitoring stations**, the platform investigates multi-pollutant interactions, extreme hazard events, temporal periodicity, and spatial distributions.

The platform processes 6 key environmental dimensions:
- **Particulate Matter**: $\text{PM}_{2.5}$ & $\text{PM}_{10}$ ($\mu\text{g/m}^3$)
- **Gaseous Pollutants**: $\text{NO}_2$ & $\text{O}_3$ ($\mu\text{g/m}^3$)
- **Meteorological Drivers**: Ambient Temperature ($^\circ\text{C}$) & Relative Humidity ($\%$)

---

## 🚀 Live Interactive App

Experience the full interactive diagnostic suite directly in your browser:

👉 **[https://urban-environmental-intelligence-huzaifa-app.streamlit.app/](https://urban-environmental-intelligence-huzaifa-app.streamlit.app/)**

---

## 🎯 Key Analytical Modules

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                         Urban Environmental Intelligence                         │
└────────┬──────────────────────┬──────────────────────┬───────────────────────────┘
         │                      │                      │
         ▼                      ▼                      ▼
┌──────────────────┐   ┌──────────────────┐   ┌──────────────────┐   ┌──────────────────┐
│  Task 1: PCA 2D  │   │ Task 2: Temporal │   │ Task 3: Tail     │   │ Task 4: Visual   │
│  Dimensionality  │   │ Violation Matrix │   │ Integrity (CCDF) │   │ Integrity Audit  │
└──────────────────┘   └──────────────────┘   └──────────────────┘   └──────────────────┘
```

### 1️⃣ Task 1: The Dimensionality Challenge (PCA)
- **Objective**: Reduce 6-dimensional correlated sensor space into 2 principal components to evaluate cluster separability.
- **Key Insight**: Identifies stark divergence between **Industrial** (high baseline $\text{PM}_{2.5}$, $\text{PM}_{10}$, $\text{NO}_2$) and **Residential** zones.
- **PCA Loadings**: Uncovers dominant vectors driving variance ($\text{PC1}$ driven by primary combustion particulates vs $\text{PC2}$ driven by meteorological factors).

### 2️⃣ Task 2: High-Density Temporal Analysis
- **Objective**: Dense temporal heatmap tracking threshold exceedances ($\text{PM}_{2.5} > 35\,\mu\text{g/m}^3$, WHO/EPA limit) across 100 stations over 8,760 hours without overplotting.
- **Periodicity Engine**: Decomposes cyclical patterns into diurnal (24h rush-hour traffic peaks) and annual/monthly seasonal signatures.

### 3️⃣ Task 3: Distribution Modeling & Tail Integrity
- **Objective**: Compare peak-focused representations with tail-focused probabilistic distributions.
- **Methodology**: Standard histograms reveal the modal distribution, while log-scaled **Complementary Cumulative Distribution Functions (CCDF, $1 - F(x)$)** expose extreme pollution anomalies ($\text{PM}_{2.5} \ge 200\,\mu\text{g/m}^3$) that are hidden by histogram binning.
- **Metrics**: Computes robust 99th percentile benchmarks and extreme risk probabilities.

### 4️⃣ Task 4: The Visual Integrity Audit
- **Objective**: Enforce **Edward Tufte's Data-Ink Maximization** and eliminate pseudo-3D distortion (Lie Factor mitigation).
- **Design Strategy**: Replaces ambiguous 3D bars with **Small Multiples** (faceted by geographic quadrants) and **Bivariate Scatter Maps** paired with perceptually uniform **Sequential Viridis** color scales for accurate luminance encoding.

---

## 🛠️ Tech Stack & Engineering Highlights

| Component | Technologies |
|:---|:---|
| **Core Framework** | Python 3.10 – 3.14 |
| **Big Data & Fast I/O** | `pandas` (v2.2+ / 3.0 compatible), `numpy` (vectorized generation), `pyarrow` (Snappy Parquet) |
| **Machine Learning** | `scikit-learn` (`StandardScaler`, `PCA`) |
| **Visualization Suite** | `matplotlib`, `seaborn` (Tufte clean aesthetic, perceptually uniform palettes) |
| **Web Application** | `streamlit` (Custom Dark UI, dynamic CSS glassmorphism, responsive metrics) |
| **API Client** | `openaq`, `httpx`, `requests` with automated synthetic fallback |

---

## 📁 Repository Structure

```tree
urban-environmental-intelligence/
├── .streamlit/
│   └── config.toml             # Custom Streamlit UI color theme
├── data/
│   ├── __init__.py
│   └── data_fetcher.py         # OpenAQ API ingestion & vectorized synthetic engine
├── data_store/                 # Parquet storage for high-speed columnar data
├── outputs/                    # Exported figures (PCA, heatmaps, tail CDFs, small multiples)
├── tasks/
│   ├── __init__.py
│   ├── task1_dimensionality.py # Task 1: 6D -> 2D PCA & loadings
│   ├── task2_temporal.py       # Task 2: Zero-overplotting temporal violation matrix
│   ├── task3_distribution.py   # Task 3: Histogram vs CCDF tail integrity
│   └── task4_visual_audit.py   # Task 4: Tufte Small Multiples & Bivariate audit
├── .env.example                # Sample environment configuration
├── .gitignore                  # Clean repository ignore rules
├── config.py                   # Global constants, thresholds, and paths
├── dashboard.py                # Streamlit interactive application
├── pipeline.py                 # CLI pipeline execution script
├── requirements.txt            # Production dependencies
└── README.md                   # Project documentation
```

---

## ⚡ Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/M-Huzaifa-Asif/urban-environmental-intelligence.git
cd urban-environmental-intelligence
```

### 2. Set Up a Virtual Environment
```bash
# On macOS / Linux
python3 -m venv venv
source venv/bin/activate

# On Windows
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### 4. (Optional) Configure OpenAQ API Key
To query live OpenAQ global sensor stations:
```bash
cp .env.example .env
```
Edit `.env` and provide your OpenAQ API key:
```env
OPENAQ_API_KEY=your_actual_api_key_here
```
> **Note**: If no API key is provided, the platform automatically utilizes its high-fidelity vectorized synthetic data generator to simulate realistic industrial and residential urban dynamics.

### 5. Run CLI Analytics Pipeline
Execute all diagnostic tasks in one command and generate visual artifacts in `outputs/`:
```bash
python pipeline.py
```

### 6. Launch the Interactive Dashboard
```bash
streamlit run dashboard.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📊 Dashboard Preview & Features

- 🌓 **Modern Dark Design System**: Curated HSL dark palette with cyan/teal accents.
- ⚡ **Instant Execution**: Vectorized computing pipeline for sub-second dataset generation and transformation.
- 📈 **Interactive Task Explorer**: Seamlessly navigate through PCA, Temporal Heatmaps, CCDF Tail Distributions, and Small Multiples.
- 📋 **Live Station Metrics**: Direct summaries of station counts, zone categorizations, and health guideline violation rates.

---

## 📜 License

Distributed under the **MIT License**. See `LICENSE` for more information.

---

<div align="center">
  <sub>Developed with ❤️ for Smart Cities & Environmental Data Intelligence</sub>
</div>
