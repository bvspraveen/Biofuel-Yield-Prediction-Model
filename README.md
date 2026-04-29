# ⚗️ Biodiesel Yield Prediction — ML Pipeline

> Predict biodiesel yield from transesterification process parameters using machine learning.
> Based on real experimental data from vegetable oil transesterification research (M.Tech, IIT Kharagpur).

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=flat&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange?style=flat&logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7-red?style=flat)
![Streamlit](https://img.shields.io/badge/Streamlit-app-red?style=flat&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

---

## 🔍 What is Transesterification?

**Transesterification** converts vegetable oils (triglycerides) into **biodiesel** (fatty acid methyl esters, FAME) using methanol and a catalyst. The reaction yield depends on four key process parameters:

| Parameter | Experimental Range | Identified Optimum |
|-----------|-------------------|-------------------|
| Temperature | 40 – 70 °C | **70 °C** |
| Reaction Time | 30 – 240 min | **~177 min** |
| Catalyst Loading | 0.5 – 4.0 wt % | **3.39 wt %** |
| Methanol:Oil Molar Ratio | 3:1 – 15:1 | **11.2 : 1** |

**Predicted maximum yield at optimal conditions: ~92.5%**

---

## 🚀 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/your-username/biodiesel-yield-predictor.git
cd biodiesel-yield-predictor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Build the dataset from experimental data
python data/build_dataset.py

# 4. Train all models and generate plots
python train_models.py

# 5. Launch the web app
streamlit run app/streamlit_app.py
```

---

## 📁 Project Structure

```
biodiesel-yield-predictor/
│
├── data/
│   ├── build_dataset.py          # Constructs combined dataset from experimental series
│   ├── biodiesel_yield.csv        # ML-ready dataset (43 samples × 5 columns)
│   └── biodiesel_yield_full.csv   # Full dataset with series labels
│
├── models/
│   ├── best_model.pkl             # Saved best model (auto-generated)
│   └── feature_names.pkl          # Feature list for the app
│
├── plots/                         # Auto-generated plots (9 figures)
│   ├── 01_eda_scatter.png
│   ├── 02_correlation_heatmap.png
│   ├── 03_yield_distribution.png
│   ├── 04_model_comparison.png
│   ├── 05_actual_vs_predicted.png
│   ├── 06_residuals.png
│   ├── 07_learning_curve.png
│   ├── 08_feature_importance.png
│   └── 09_response_surfaces.png
│
├── app/
│   └── streamlit_app.py           # Interactive web app with predictions + sensitivity analysis
│
├── train_models.py                # Full ML pipeline (EDA → training → evaluation → saving)
├── requirements.txt
└── README.md
```

---

## 🤖 Models Compared

Five regression models were trained and evaluated on an 80/20 train-test split
with 5-fold cross-validation:

| Model | R² (test) | RMSE (%) | MAE (%) | CV R² |
|-------|-----------|----------|---------|-------|
| **Polynomial Regression (deg-2)** ✅ | **0.9897** | **2.24** | **1.64** | **0.8829** |
| Ridge Regression | 0.9597 | 4.44 | 3.61 | 0.8642 |
| SVR (RBF kernel) | 0.9969 | 1.23 | 1.10 | 0.8158 |
| Random Forest | 0.9246 | 6.06 | 4.65 | 0.5290 |
| XGBoost | 0.9561 | 4.63 | 4.07 | 0.6682 |

**Why Polynomial Regression won on cross-validation:**
The dataset has 43 samples across a structured experimental grid. Tree-based models
(Random Forest, XGBoost) overfit on small datasets — high test R² but poor CV score.
Polynomial Regression with degree-2 features + Ridge regularisation generalises best
and correctly captures the known non-linear (diminishing-returns) behaviour of each parameter.

**Why not SVR despite its high test R²?**
SVR's CV R² of 0.816 is lower than Polynomial Regression's 0.883 — meaning it memorises
the training fold more and generalises less. For a small experimental dataset,
CV score is the more reliable evaluation metric.

---

## 📊 Dataset

Three experimental series were combined into one multi-variable table:

| Series | Variables Changed | Fixed Conditions | Points |
|--------|------------------|-----------------|--------|
| Temperature × Time grid | Temperature (4 levels), Time (8 steps) | CL=3.0%, MR=12:1 | 32 |
| Catalyst Loading study | Catalyst Loading (8 levels) | T=70°C, t=180min, MR=12:1 | 8 |
| Molar Ratio study | Molar Ratio (5 levels) | T=70°C, t=180min, CL=3.0% | 5 |

After deduplication: **43 unique samples**.

---

## 📈 Key Findings

### Feature Importance
Temperature and Time are the dominant predictors (permutation importance analysis).
Catalyst Loading and Molar Ratio show strong but narrower influence — both exhibit
clear optima with diminishing returns on either side.

### Response Surfaces
- The **Temperature × Time** surface shows a high-yield plateau above 70°C and 150 min
- The **Catalyst × Molar Ratio** surface shows the global optimum is a narrow ridge
  around 3.0–3.5 wt% and 10:1–12:1

### Activation Energy (Arrhenius Analysis)
Computed from rate constant data: **Ea ≈ 31–32 kJ/mol**
This falls within the published range for base-catalysed transesterification (25–65 kJ/mol),
validating the experimental data quality.

---

## 🖥️ Web App Features

- **Sliders** for all 4 input parameters with domain-appropriate ranges
- **Instant yield prediction** with colour-coded quality classification (Excellent / Good / Moderate / Low)
- **Sensitivity analysis** — shows how yield changes if any parameter shifts by ±10%
- **Model performance tab** — all 9 diagnostic plots embedded
- **About tab** — full methodology and data source explanation

---

## 📚 References

1. B.V.S. Praveen, *Transesterification of Vegetable Oils for Biodiesel Production*, M.Tech Thesis, IIT Kharagpur, 2010
2. Freedman, B. et al., *Factors Affecting the Yields of Fatty Esters from Transesterified Vegetable Oils*, JAOCS, 61(10), 1984
3. Vicente, G. et al., *Integrated biodiesel production*, Bioresource Technology, 92(3), 2004
4. Scikit-learn: Machine Learning in Python — Pedregosa et al., JMLR 12, 2011

---

## 👤 Author

**B.V.S. Praveen**
M.Tech — Indian Institute of Technology Kharagpur (IIT KGP)
Ph.D.  — Indian Institute of Technology Madras  (IIT Madras)
[Google Scholar](https://scholar.google.com/citations?user=QWW0uwwAAAAJ)

---

## 📄 License

MIT License — free to use, modify, and distribute with attribution.
