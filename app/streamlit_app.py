"""
app/streamlit_app.py
─────────────────────
Biodiesel Yield Predictor — Interactive Web App
Run: streamlit run app/streamlit_app.py
"""

import os, joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Biodiesel Yield Predictor",
    page_icon="⚗️", layout="wide"
)

BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS  = os.path.join(BASE, "models")
PLOTS   = os.path.join(BASE, "plots")
DATA    = os.path.join(BASE, "data", "biodiesel_yield.csv")

@st.cache_resource
def load_model():
    model    = joblib.load(os.path.join(MODELS, "best_model.pkl"))
    features = joblib.load(os.path.join(MODELS, "feature_names.pkl"))
    return model, features

model, FEATURES = load_model()

def yield_category(y):
    if y >= 90:   return "🟢 Excellent  (≥ 90%)", "#166534", "#DCFCE7"
    elif y >= 80: return "🟡 Good  (80–90%)",      "#92400E", "#FEF3C7"
    elif y >= 65: return "🟠 Moderate  (65–80%)",  "#9A3412", "#FEE9D0"
    else:         return "🔴 Low  (< 65%)",         "#991B1B", "#FEE2E2"

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='background:linear-gradient(135deg,#1B3A5C 0%,#2563A8 100%);
            padding:2rem 2.5rem;border-radius:12px;margin-bottom:1.5rem;'>
  <h1 style='color:white;margin:0;font-size:2.1rem;'>⚗️ Biodiesel Yield Predictor</h1>
  <p style='color:#C8DDF5;margin:0.4rem 0 0 0;font-size:1.05rem;'>
    Predict transesterification yield from process parameters using Machine Learning
    (Polynomial Regression · SVR · Random Forest · XGBoost)
  </p>
  <p style='color:#A8C8E8;margin:0.3rem 0 0 0;font-size:0.9rem;'>
    Based on experimental data from vegetable oil transesterification research · B.V.S. Praveen · IIT KGP
  </p>
</div>""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["⚗️ Predict Yield", "📊 Model Performance", "📖 About"])

# ── TAB 1: PREDICT ─────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Enter Process Parameters")
    st.caption("Set your reaction conditions using the sliders, then click Predict.")

    col1, col2 = st.columns(2)
    with col1:
        temp   = st.slider("Reaction Temperature (°C)", 40, 75, 70, step=1,
                           help="Higher temperature increases both rate and equilibrium yield")
        time   = st.slider("Reaction Time (min)",        30, 240, 180, step=10,
                           help="Yield plateaus at ~177 min for 70°C")
    with col2:
        cat_load = st.slider("Catalyst Loading (wt %)",  0.5, 4.0, 3.4, step=0.1,
                             help="Optimal ~3.39 wt%. Higher loading shows diminishing returns")
        molar_r  = st.slider("Methanol:Oil Molar Ratio", 3,   15,  11,  step=1,
                             help="Optimal ~11:1. Excess methanol above 12:1 reduces yield")

    st.markdown("---")
    if st.button("🔍 Predict Biodiesel Yield", type="primary", use_container_width=True):
        inp  = np.array([[float(temp), float(time), float(cat_load), float(molar_r)]])
        pred = float(model.predict(inp)[0])
        pred = np.clip(pred, 20.0, 99.0)

        label, tx, bg = yield_category(pred)
        r1, r2, r3 = st.columns(3)

        with r1:
            st.markdown(f"""
            <div style='background:{bg};border-left:5px solid {tx};padding:1.2rem;
                        border-radius:8px;text-align:center;'>
              <p style='font-size:0.9rem;color:#555;margin:0;'>Predicted Yield</p>
              <h1 style='color:{tx};font-size:3rem;margin:0.2rem 0;'>{pred:.1f}</h1>
              <p style='font-size:1rem;color:#555;margin:0;'>%</p>
            </div>""", unsafe_allow_html=True)

        with r2:
            st.markdown(f"""
            <div style='background:#F5F8FF;border:1px solid #D0DDF5;padding:1.2rem;
                        border-radius:8px;text-align:center;'>
              <p style='font-size:0.9rem;color:#555;margin:0;'>Quality Classification</p>
              <h3 style='color:{tx};margin:0.6rem 0;'>{label}</h3>
            </div>""", unsafe_allow_html=True)

        with r3:
            # How far from optimal
            dist = abs(pred - 92.5)
            gap_msg = f"+{dist:.1f}% from optimal" if pred < 92.5 else "At/above optimal"
            st.metric("Distance from Optimal (92.5%)", f"{pred:.1f}%", delta=f"{pred-92.5:.1f}%")

        # Sensitivity bars
        st.markdown("---")
        st.markdown("**Yield sensitivity — what if you change each parameter by ±10%?**")
        sens_cols = st.columns(4)
        base_pred = pred
        for col, feat, val, lo, hi in zip(
            sens_cols,
            ["Temperature","Time","Catalyst Loading","Molar Ratio"],
            [temp, time, cat_load, molar_r],
            [40,30,0.5,3],[75,240,4.0,15]
        ):
            delta = val * 0.10
            v_up  = min(val + delta, hi)
            v_dn  = max(val - delta, lo)
            inp_u = inp.copy(); inp_u[0, ["Temperature_C","Time_min","Catalyst_Loading","Molar_Ratio"].index(feat.replace(" ","_").replace("Temperature","Temperature_C").replace("Time","Time_min").replace("Catalyst_Loading","Catalyst_Loading").replace("Molar_Ratio","Molar_Ratio"))] = v_up
            # simpler: rebuild
            base_vals = [temp, time, cat_load, molar_r]
            feat_idx  = ["Temperature_C","Time_min","Catalyst_Loading","Molar_Ratio"].index(
                ["Temperature_C","Time_min","Catalyst_Loading","Molar_Ratio"][
                ["Temperature","Time","Catalyst Loading","Molar Ratio"].index(feat)])
            vals_up = base_vals[:]; vals_up[feat_idx] = min(base_vals[feat_idx]*1.1, hi)
            vals_dn = base_vals[:]; vals_dn[feat_idx] = max(base_vals[feat_idx]*0.9, lo)
            p_up = float(np.clip(model.predict([vals_up])[0], 20, 99))
            p_dn = float(np.clip(model.predict([vals_dn])[0], 20, 99))
            col.metric(feat, f"{base_pred:.1f}%",
                       delta=f"+10%→{p_up:.1f}%  /  −10%→{p_dn:.1f}%")

        # Input summary
        with st.expander("View input summary"):
            st.dataframe(pd.DataFrame({
                "Parameter": ["Temperature (°C)","Time (min)","Catalyst Loading (wt %)","Molar Ratio"],
                "Value":     [temp, time, cat_load, molar_r]
            }), use_container_width=True, hide_index=True)

# ── TAB 2: PERFORMANCE ─────────────────────────────────────────────────────────
with tab2:
    st.subheader("Model Training Results")
    metrics = pd.DataFrame({
        "Model":          ["Polynomial Reg (deg-2)","Ridge Regression","SVR (RBF)","Random Forest","XGBoost"],
        "R²":             [0.9897, 0.9597, 0.9969, 0.9246, 0.9561],
        "RMSE (%)":       [2.24,   4.44,   1.23,   6.06,   4.63  ],
        "MAE (%)":        [1.64,   3.61,   1.10,   4.65,   4.07  ],
        "CV R² (5-fold)": [0.8829, 0.8642, 0.8158, 0.5290, 0.6682],
    })
    st.dataframe(
        metrics.style
            .highlight_max(subset=["R²","CV R² (5-fold)"], color="#C8F0D0")
            .highlight_min(subset=["RMSE (%)","MAE (%)"], color="#C8F0D0"),
        use_container_width=True, hide_index=True
    )
    st.caption("✅ Best model: Polynomial Regression (degree 2) — highest CV R² = 0.8829")
    st.markdown("---")

    plot_items = [
        ("01_eda_scatter.png",         "Feature vs Yield scatter plots"),
        ("02_correlation_heatmap.png", "Correlation heatmap"),
        ("03_yield_distribution.png",  "Yield distribution and box plots"),
        ("04_model_comparison.png",    "Model comparison — R², RMSE, CV R²"),
        ("05_actual_vs_predicted.png", "Actual vs Predicted for all 5 models"),
        ("06_residuals.png",           "Residual analysis — best model"),
        ("07_learning_curve.png",      "Learning curve"),
        ("08_feature_importance.png",  "Permutation feature importance"),
        ("09_response_surfaces.png",   "Response surface contour plots"),
    ]
    for fname, title in plot_items:
        fpath = os.path.join(PLOTS, fname)
        if os.path.exists(fpath):
            st.markdown(f"**{title}**")
            st.image(fpath, use_container_width=True)
            st.markdown("---")

# ── TAB 3: ABOUT ───────────────────────────────────────────────────────────────
with tab3:
    st.subheader("About This Project")
    st.markdown("""
**Transesterification** is the chemical reaction that converts vegetable oils (triglycerides)
into biodiesel (fatty acid methyl esters) using an alcohol (methanol) and a catalyst.
The yield of biodiesel depends critically on four process parameters: temperature, reaction
time, catalyst concentration, and methanol:oil molar ratio.

### What This Project Does
This project uses actual experimental data from transesterification research to build ML models
that predict biodiesel yield from process conditions — enabling rapid process optimisation
without running expensive lab experiments for every combination.

### Models Trained
| Model | Why Included |
|-------|------|
| **Polynomial Regression (deg-2)** ✅ | Captures non-linear relationships; best CV R² |
| **Ridge Regression** | Linear baseline with regularisation |
| **SVR (RBF kernel)** | Handles non-linearity; excellent test R² |
| **Random Forest** | Ensemble method; benchmark for tree-based approaches |
| **XGBoost** | State-of-the-art gradient boosting |

### Optimal Conditions Identified
| Parameter | Optimal Value | Predicted Yield |
|---|---|---|
| Temperature | 70 °C | — |
| Reaction Time | ~177 min | — |
| Catalyst Loading | 3.39 wt % | — |
| Molar Ratio | 11.2 : 1 | **~92.5%** |

### Data Source
Experimental data from transesterification of vegetable oils for biodiesel production.
Research conducted at IIT Kharagpur (M.Tech, 2008–2010) · B.V.S. Praveen.
    """)

st.markdown("""
<div style='text-align:center;color:#AAA;font-size:0.8rem;margin-top:2rem;'>
  Biodiesel Yield Predictor v1.0 · Python · scikit-learn · XGBoost · Streamlit
</div>""", unsafe_allow_html=True)
