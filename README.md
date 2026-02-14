# Urban Environmental Intelligence Challenge

Diagnostic engine for environmental anomalies using OpenAQ global air quality data from 100 sensor nodes.

## Quick Start

Requirements are compatible with **Python 3.14**. Before installing:

```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

```bash
# Run full pipeline
python pipeline.py

# Launch interactive dashboard
streamlit run dashboard.py
```

## Structure

| Component | Description |
|-----------|-------------|
| `pipeline.py` | Main pipeline – runs all 4 tasks |
| `dashboard.py` | Streamlit interactive dashboard |
| `data/data_fetcher.py` | OpenAQ API fetch + synthetic data fallback |
| `tasks/task1_dimensionality.py` | PCA, zone clustering, loadings |
| `tasks/task2_temporal.py` | Heatmap, periodic signature |
| `tasks/task3_distribution.py` | Peaks vs tails, 99th percentile |
| `tasks/task4_visual_audit.py` | Small Multiples, bivariate mapping |

## Tasks Summary

1. **Dimensionality:** PCA projects 6D data to 2D; loadings reveal Industrial vs Residential drivers
2. **Temporal:** Heatmap of PM2.5 > 35 µg/m³ violations; daily vs monthly periodic patterns
3. **Distribution:** Histogram (peaks) + complementary CDF (tails); 99th percentile
4. **Visual Audit:** Reject 3D bar chart; Small Multiples + Bivariate with Sequential (Viridis) color scale

## API Key (Optional)

For real OpenAQ data, add `OPENAQ_API_KEY` to `.env` (see `.env.example`). Without it, synthetic data is used.

## Public Links

- **Streamlit Dashboard:** [Deploy to Streamlit Cloud](https://share.streamlit.io) and share your app URL
- **Medium Blog:** Describe methodology, visualizations, and insights
- **LinkedIn:** Share key visuals and link to blog/dashboard
