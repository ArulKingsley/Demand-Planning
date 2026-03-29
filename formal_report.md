# Technical Report: Demand Forecasting Command Center (DEMAND IQ)

### 1. Project Title
**DEMAND IQ: AI-Powered Demand Forecasting & Supply Chain Command Center**

---

### 2. Problem Statement
Retail supply chains face critical inefficiencies due to volatile consumer demand, leading to stockouts (lost revenue) or overstock (capital lockup). Traditional models often fail to capture complex temporal dependencies and have poor "Cold Start" performance for new product launches.

---

### 3. Motivation
Bridging the gap between raw Big Data (M5 competition scale) and actionable business strategy. The goal is to provide supply chain managers with not just numbers, but **explainable AI** that identifies specific risks and growth opportunities in real-time.

---

### 4. Input–Output Definition
- **Input**: Historical daily sales (3,049 SKUs), hierarchical metadata (Dept, Cat, Store, State), calendar events (holidays, SNAP), and unit prices.
- **Output**: 28-day recursive probabilistic demand forecast per SKU/Store, quantified inventory risk levels (Stockout/Overstock), and feature importance (SHAP) drivers.

---

### 5. Novel Contributions (3–5)
1.  **Recursive Temporal Update Loop**: A dynamic inference engine that recomputes lag and rolling features (`lag_7`, `rolling_mean_28`) iteratively for each forecast day to prevent model "flatlining."
2.  **Hybrid Bayesian Cold-Start Engine**: Uses cosine similarity matching and weighted bootstrap priors to estimate demand for products with zero sales history.
3.  **Explainable Multi-Agent Layer**: Integration of specialized LLM agents (EDA, Explainer, Cold-Start Expert) to translate complex ML outputs into plain-English business insights.
4.  **Quantile Regression Ensemble**: Dual-model approach using LightGBM for efficiency and Prophet for SKU-specific seasonality, providing robust confidence intervals.

---

### 6. Research Gap
Many existing demand systems treat multi-day horizons as a single "chunk" prediction, ignoring the feedback effect where today's predicted sales become tomorrow's input feature. This leads to drift and lack of variation in long-range forecasts.

---

### 7. Pipeline Steps
1.  **Data Ingestion**: Polars-optimized loading of melted M5 long-format data.
2.  **Feature Engineering**: Extraction of temporal lags, rolling windows, and calendar categoricals.
3.  **Model Training**: Parallelized LightGBM Quantile training ($L_{0.05}, L_{0.5}, L_{0.95}$) and per-SKU Prophet fitting.
4.  **Recursive Inference**: 28-step iterative prediction with dynamic rolling buffer updates.
5.  **Explainability**: SHAP value calculation and AI Agent briefing generation.
6.  **Visualization**: Dynamic Dashboard (Command Center) and Scenario Lab (What-If).

---

### 8. Core Method Explanation
We utilize **LightGBM Quantile Regression** as the primary engine. Unlike standard MSPE optimization, this allows for predicting the $pth$ percentile of demand, enabling safety-stock calculations. To handle deep SKU-level seasonality, we ensemble these results with **Prophet** (Additive Model) results for products with high seasonality scores.

---

### 9. Formulas Used
- **WRMSSE (Weighted Root Mean Squared Scaled Error)**: 
  $\text{WRMSSE} = \sum_{i=1}^{N} w_i \sqrt{\frac{\sum_{t=n+1}^{n+h} (y_t - \hat{y}_t)^2 / h}{\sum_{t=2}^{n} (y_t - y_{t-1})^2 / (n-1)}}$
- **Bayesian Weighted Prior**: Estimate $= \frac{\sum (\text{Similarity}_i \times \text{AvgSales}_i)}{\sum \text{Similarity}_i}$
- **Price Elasticity (Heuristic)**: $\text{Demand}_{\text{new}} = \text{Demand}_{\text{base}} \times (1 - \Delta\text{Price} \times \epsilon)$, where $\epsilon \approx 2.0$.

---

### 10. Dataset Details
- **Source**: Walmart M5 Forecasting Accuracy (Kaggle).
- **Size**: Sampled to 1.5M - 3M rows for development speed.
- **Scope**: 3,049 unique items across 3 product categories (FOODS, HOBBIES, HOUSEHOLD) and 10 stores.

---

### 11. Features Used
- **Lags**: $t-7, t-14, t-28, t-365$.
- **Rolling Stats**: 7-day and 28-day Mean, Std, Max.
- **Calendar**: Day of week (0-6), Month, Week of year, Weekend flag.
- **Dynamic**: SNAP flags (per state), Price changes, Event intensity.

---

### 12. Tech Stack
- **Languages**: Python (Backend), TypeScript (Frontend).
- **Libraries**: Polars, LightGBM, Prophet, scikit-learn.
- **API**: FastAPI, Uvicorn, Pydantic.
- **Frontend**: React, VITE, Recharts, TailwindCSS.
- **AI**: Groq API (Llama 3.3-70B), Groq-Python.

---

### 13. Results (Verified Numbers)
- **Forecast Variation**: Standard deviation of $0.2440$ (proving non-flat forecasts).
- **Inventory Coverage**: $100\%$ alerts populated; Zero-stock count reduced to $0$ on sample.
- **Dashboard Yield**: 10 high-confidence winners and 254 supply chain risks identified.
- **Latency**: $P_{95}$ inference $< 250\text{ms}$ per SKU request.

---

### 14. Insights
1.  **Temporal Dominance**: "Lag-7" (previous week) remains the strongest positive predictor of current demand.
2.  **Event Sensitivity**: SNAP program eligibility in California shows a correlated $\approx 7.9\%$ demand uplift for specific FOODS categories.
3.  **Elasticity**: High-priced HOUSEHOLD items show significantly higher sensitivity to price-change scenarios than staple HOBBY items.

---

### 15. Limitations
- **Memory Bound**: Current implementation requires high-RAM for processing the full 58M row dataset without sampling.
- **Training Time**: Per-SKU training for 30,000 items is computationally expensive and takes $O(hrs)$ without distributed compute.

---

### 16. Future Work
- **Global Neural Forecast**: Migrating to TFT (Temporal Fusion Transformer) models.
- **Real-time Pipeline**: Integration with live Weather and Logistics APIs.
- **Edge Deployment**: Compiling models to ONNX for lower latency edge-inference.
