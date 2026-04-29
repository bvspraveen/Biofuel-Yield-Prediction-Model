"""
train_models.py
────────────────
Biodiesel Yield Prediction — Full ML Pipeline

Trains and compares 5 regression models on the biodiesel production dataset:
  1. Polynomial Regression (degree 2)
  2. Ridge Regression
  3. Support Vector Regression (SVR)
  4. Random Forest Regressor
  5. XGBoost Regressor

Outputs:
  - plots/  : all EDA and model evaluation charts
  - models/ : best_model.pkl + scaler.pkl + feature_names.pkl
"""

import os, warnings, joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, KFold, learning_curve
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance
import xgboost as xgb

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE    = os.path.dirname(os.path.abspath(__file__))
DATA    = os.path.join(BASE, "data",   "biodiesel_yield.csv")
PLOTS   = os.path.join(BASE, "plots");  os.makedirs(PLOTS,  exist_ok=True)
MODELS  = os.path.join(BASE, "models"); os.makedirs(MODELS, exist_ok=True)

FEATURES = ["Temperature_C", "Time_min", "Catalyst_Loading", "Molar_Ratio"]
TARGET   = "Yield"

# ── Style ──────────────────────────────────────────────────────────────────────
NAVY, BLUE, GREEN, RED, AMBER, TEAL, PURPLE = \
    "#1B3A5C","#2563A8","#166534","#991B1B","#92400E","#0F766E","#6D28D9"
PAL = [NAVY, BLUE, GREEN, RED, AMBER]

plt.rcParams.update({
    "font.family":"DejaVu Sans","figure.dpi":150,
    "axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":True,"grid.alpha":0.3,"grid.linestyle":"--"
})

# ═══════════════════════════════════════════════════════════════════════════════
# 1. LOAD & SPLIT
# ═══════════════════════════════════════════════════════════════════════════════
df = pd.read_csv(DATA)
X  = df[FEATURES].values
y  = df[TARGET].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

print(f"\nDataset: {df.shape[0]} samples  |  Train: {len(X_train)}  |  Test: {len(X_test)}")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. EDA PLOTS
# ═══════════════════════════════════════════════════════════════════════════════

# — 2a. Pairplot-style scatter grid ──────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle("Input Features vs Biodiesel Yield (Experimental Data)",
             fontsize=14, fontweight="bold", color=NAVY, y=1.01)

scatter_cfg = [
    ("Temperature_C",    "Temperature (°C)",         NAVY),
    ("Time_min",         "Reaction Time (min)",       BLUE),
    ("Catalyst_Loading", "Catalyst Loading (wt %)",   GREEN),
    ("Molar_Ratio",      "Methanol:Oil Molar Ratio",  AMBER),
]
for ax, (feat, label, color) in zip(axes.ravel(), scatter_cfg):
    ax.scatter(df[feat], df[TARGET], color=color, alpha=0.75, s=60, edgecolors="white", linewidth=0.5)
    z = np.polyfit(df[feat], df[TARGET], 2)
    xf = np.linspace(df[feat].min(), df[feat].max(), 200)
    ax.plot(xf, np.polyval(z, xf), color=RED, lw=2, ls="--", label="Poly-2 trend")
    ax.set_xlabel(label, fontsize=11)
    ax.set_ylabel("Yield (%)", fontsize=11)
    ax.set_title(f"Yield vs {label}", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(f"{PLOTS}/01_eda_scatter.png", bbox_inches="tight")
plt.close()
print("  Saved → 01_eda_scatter.png")

# — 2b. Correlation heatmap ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5.5))
corr = df[FEATURES + [TARGET]].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlBu_r",
            center=0, ax=ax, linewidths=0.5, annot_kws={"size": 11})
ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold", color=NAVY)
plt.tight_layout()
plt.savefig(f"{PLOTS}/02_correlation_heatmap.png", bbox_inches="tight")
plt.close()
print("  Saved → 02_correlation_heatmap.png")

# — 2c. Yield distribution ───────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
ax1.hist(df[TARGET], bins=14, color=NAVY, edgecolor="white", linewidth=0.7)
ax1.set_xlabel("Yield (%)", fontsize=11)
ax1.set_ylabel("Frequency", fontsize=11)
ax1.set_title("Yield Distribution", fontsize=12, fontweight="bold", color=NAVY)

ax2.boxplot([df[df["Temperature_C"]==T][TARGET].values for T in [40,50,60,70]],
            labels=["40°C","50°C","60°C","70°C"],
            patch_artist=True,
            boxprops=dict(facecolor="#EEF4FB"),
            medianprops=dict(color=RED, linewidth=2))
ax2.set_xlabel("Temperature", fontsize=11)
ax2.set_ylabel("Yield (%)", fontsize=11)
ax2.set_title("Yield Distribution by Temperature", fontsize=12, fontweight="bold", color=NAVY)

plt.tight_layout()
plt.savefig(f"{PLOTS}/03_yield_distribution.png", bbox_inches="tight")
plt.close()
print("  Saved → 03_yield_distribution.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. MODEL TRAINING
# ═══════════════════════════════════════════════════════════════════════════════
models = {
    "Polynomial Regression\n(degree 2)": Pipeline([
        ("poly",   PolynomialFeatures(degree=2, include_bias=False)),
        ("scaler", StandardScaler()),
        ("model",  Ridge(alpha=1.0))
    ]),
    "Ridge Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  Ridge(alpha=1.0))
    ]),
    "SVR (RBF)": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  SVR(kernel="rbf", C=100, gamma=0.1, epsilon=0.5))
    ]),
    "Random Forest": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42))
    ]),
    "XGBoost": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                                     subsample=0.8, random_state=42, verbosity=0))
    ]),
}

cv = KFold(n_splits=5, shuffle=True, random_state=42)
results = {}

print("\n── Training & Evaluating Models ─────────────────────────────────────────")
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    rmse  = np.sqrt(mean_squared_error(y_test, y_pred))
    mae   = mean_absolute_error(y_test, y_pred)
    r2    = r2_score(y_test, y_pred)
    cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2").mean()

    results[name] = {"R2": round(r2,4), "RMSE": round(rmse,3),
                     "MAE": round(mae,3), "CV_R2": round(cv_r2,4), "y_pred": y_pred}

    label = name.replace("\n"," ")
    print(f"  {label:<30}  R²={r2:.4f}  RMSE={rmse:.2f}%  MAE={mae:.2f}%  CV-R²={cv_r2:.4f}")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. EVALUATION PLOTS
# ═══════════════════════════════════════════════════════════════════════════════

# — 4a. Model comparison bar chart ───────────────────────────────────────────
model_names  = [n.replace("\n"," ") for n in results]
r2_vals      = [v["R2"]   for v in results.values()]
rmse_vals    = [v["RMSE"] for v in results.values()]
cv_r2_vals   = [v["CV_R2"] for v in results.values()]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Model Comparison — Biodiesel Yield Prediction", fontsize=13,
             fontweight="bold", color=NAVY)

for ax, vals, ylabel, title, fmt in zip(
    axes,
    [r2_vals, rmse_vals, cv_r2_vals],
    ["R² Score","RMSE (%)","CV R² (5-fold)"],
    ["R² (higher = better)","RMSE (lower = better)","Cross-Val R²"],
    [".4f",".2f",".4f"]
):
    bars = ax.bar(range(len(model_names)), vals, color=PAL, edgecolor="white", linewidth=0.8)
    ax.bar_label(bars, fmt=f"%{fmt}", padding=3, fontsize=10, fontweight="bold")
    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels([n.split("(")[0].strip() for n in model_names], fontsize=9, rotation=15, ha="right")
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=11, fontweight="bold")
    if "RMSE" not in title:
        ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(f"{PLOTS}/04_model_comparison.png", bbox_inches="tight")
plt.close()
print("  Saved → 04_model_comparison.png")

# — 4b. Actual vs Predicted (all 5 models) ───────────────────────────────────
fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
fig.suptitle("Actual vs Predicted Biodiesel Yield — All Models",
             fontsize=13, fontweight="bold", color=NAVY)

for ax, (name, res), color in zip(axes, results.items(), PAL):
    y_pred = res["y_pred"]
    ax.scatter(y_test, y_pred, color=color, alpha=0.8, s=55, edgecolors="white", lw=0.4, zorder=5)
    lo, hi = min(y_test.min(), y_pred.min())-3, max(y_test.max(), y_pred.max())+3
    ax.plot([lo,hi],[lo,hi], "k--", lw=1.2, label="Perfect fit")
    ax.set_xlabel("Actual Yield (%)", fontsize=10)
    ax.set_ylabel("Predicted Yield (%)", fontsize=10)
    ax.set_title(f"{name.replace(chr(10),' ')}\nR²={res['R2']}  RMSE={res['RMSE']}%",
                 fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(f"{PLOTS}/05_actual_vs_predicted.png", bbox_inches="tight")
plt.close()
print("  Saved → 05_actual_vs_predicted.png")

# — 4c. Residual plot for best model ─────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]["CV_R2"])
best_pred = results[best_name]["y_pred"]
residuals = y_test - best_pred

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
fig.suptitle(f"Residual Analysis — {best_name.replace(chr(10),' ')}",
             fontsize=12, fontweight="bold", color=NAVY)

ax1.scatter(best_pred, residuals, color=NAVY, alpha=0.75, s=60, edgecolors="white", lw=0.4)
ax1.axhline(0, color=RED, ls="--", lw=1.5)
ax1.set_xlabel("Predicted Yield (%)", fontsize=11)
ax1.set_ylabel("Residual (%)", fontsize=11)
ax1.set_title("Residuals vs Predicted", fontsize=11)

ax2.hist(residuals, bins=10, color=NAVY, edgecolor="white", linewidth=0.7)
ax2.axvline(0, color=RED, ls="--", lw=1.5)
ax2.set_xlabel("Residual (%)", fontsize=11)
ax2.set_ylabel("Frequency", fontsize=11)
ax2.set_title("Residual Distribution", fontsize=11)

plt.tight_layout()
plt.savefig(f"{PLOTS}/06_residuals.png", bbox_inches="tight")
plt.close()
print("  Saved → 06_residuals.png")

# — 4d. Learning curve for best model ────────────────────────────────────────
best_pipe  = models[best_name]
train_sz, train_sc, val_sc = learning_curve(
    best_pipe, X, y, cv=cv, scoring="r2",
    train_sizes=np.linspace(0.2, 1.0, 8), random_state=42)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(train_sz, train_sc.mean(axis=1), "o-", color=NAVY,  lw=2, label="Training R²")
ax.plot(train_sz, val_sc.mean(axis=1),   "s-", color=GREEN, lw=2, label="Validation R²")
ax.fill_between(train_sz,
    train_sc.mean(axis=1)-train_sc.std(axis=1),
    train_sc.mean(axis=1)+train_sc.std(axis=1), alpha=0.12, color=NAVY)
ax.fill_between(train_sz,
    val_sc.mean(axis=1)-val_sc.std(axis=1),
    val_sc.mean(axis=1)+val_sc.std(axis=1), alpha=0.12, color=GREEN)
ax.set_xlabel("Training Set Size", fontsize=12)
ax.set_ylabel("R² Score", fontsize=12)
ax.set_title(f"Learning Curve — {best_name.replace(chr(10),' ')}",
             fontsize=12, fontweight="bold", color=NAVY)
ax.legend(fontsize=11)
ax.set_ylim(0, 1.05)
plt.tight_layout()
plt.savefig(f"{PLOTS}/07_learning_curve.png", bbox_inches="tight")
plt.close()
print("  Saved → 07_learning_curve.png")

# — 4e. Feature importance (best model if tree-based, else permutation) ───────
fig, ax = plt.subplots(figsize=(8, 4.5))

best_pipe.fit(X_train, y_train)
pi = permutation_importance(best_pipe, X_test, y_test,
                             n_repeats=20, random_state=42, scoring="r2")
imp_mean = pi.importances_mean
imp_std  = pi.importances_std
idx = np.argsort(imp_mean)
colors_imp = [GREEN if v > 0 else RED for v in imp_mean[idx]]

ax.barh(range(len(FEATURES)), imp_mean[idx], xerr=imp_std[idx],
        color=colors_imp, edgecolor="white", linewidth=0.5)
ax.set_yticks(range(len(FEATURES)))
ax.set_yticklabels([FEATURES[i] for i in idx], fontsize=12)
ax.set_xlabel("Permutation Importance (R² drop)", fontsize=11)
ax.set_title(f"Feature Importance — {best_name.replace(chr(10),' ')}",
             fontsize=12, fontweight="bold", color=NAVY)
ax.axvline(0, color="black", lw=0.8, ls="--")
plt.tight_layout()
plt.savefig(f"{PLOTS}/08_feature_importance.png", bbox_inches="tight")
plt.close()
print("  Saved → 08_feature_importance.png")

# — 4f. Response surfaces (Temperature vs Time, Catalyst vs Molar Ratio) ─────
best_pipe.fit(X, y)   # refit on full data for surface plots

fig = plt.figure(figsize=(14, 5.5))
fig.suptitle("Predicted Yield Response Surfaces", fontsize=13,
             fontweight="bold", color=NAVY)

# Surface 1: Temperature × Time (at optimal CL=3.39, MR=11.2)
ax1 = fig.add_subplot(121)
T_g  = np.linspace(38, 72, 60)
t_g  = np.linspace(20, 250, 60)
TG, tG = np.meshgrid(T_g, t_g)
X_surf1 = np.column_stack([TG.ravel(), tG.ravel(),
                            np.full(TG.size, 3.39), np.full(TG.size, 11.2)])
Y_surf1 = best_pipe.predict(X_surf1).reshape(TG.shape)
cp1 = ax1.contourf(TG, tG, Y_surf1, levels=20, cmap="RdYlGn")
plt.colorbar(cp1, ax=ax1, label="Yield (%)")
cs1 = ax1.contour(TG, tG, Y_surf1, levels=10, colors="white", alpha=0.5, linewidths=0.5)
ax1.clabel(cs1, inline=True, fontsize=8, fmt="%.0f%%")
ax1.scatter([70],[177], color=RED, s=160, marker="*", zorder=6, label="Optimum (70°C, 177min)")
ax1.set_xlabel("Temperature (°C)", fontsize=11)
ax1.set_ylabel("Reaction Time (min)", fontsize=11)
ax1.set_title("Temperature × Time\n(CL=3.39 wt%, MR=11.2:1)", fontsize=11, fontweight="bold")
ax1.legend(fontsize=9)

# Surface 2: Catalyst Loading × Molar Ratio (at T=70°C, t=180min)
ax2 = fig.add_subplot(122)
cl_g = np.linspace(0.3, 4.5, 60)
mr_g = np.linspace(2.5, 15.5, 60)
CL_g, MR_g = np.meshgrid(cl_g, mr_g)
X_surf2 = np.column_stack([np.full(CL_g.size, 70.0), np.full(CL_g.size, 180.0),
                            CL_g.ravel(), MR_g.ravel()])
Y_surf2 = best_pipe.predict(X_surf2).reshape(CL_g.shape)
cp2 = ax2.contourf(CL_g, MR_g, Y_surf2, levels=20, cmap="RdYlGn")
plt.colorbar(cp2, ax=ax2, label="Yield (%)")
cs2 = ax2.contour(CL_g, MR_g, Y_surf2, levels=10, colors="white", alpha=0.5, linewidths=0.5)
ax2.clabel(cs2, inline=True, fontsize=8, fmt="%.0f%%")
ax2.scatter([3.39],[11.2], color=RED, s=160, marker="*", zorder=6, label="Optimum (3.39%, 11.2:1)")
ax2.set_xlabel("Catalyst Loading (wt %)", fontsize=11)
ax2.set_ylabel("Methanol:Oil Molar Ratio", fontsize=11)
ax2.set_title("Catalyst Loading × Molar Ratio\n(T=70°C, t=180 min)", fontsize=11, fontweight="bold")
ax2.legend(fontsize=9)

plt.tight_layout()
plt.savefig(f"{PLOTS}/09_response_surfaces.png", bbox_inches="tight")
plt.close()
print("  Saved → 09_response_surfaces.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. SAVE BEST MODEL
# ═══════════════════════════════════════════════════════════════════════════════
best_pipe.fit(X, y)  # final fit on ALL data
joblib.dump(best_pipe, os.path.join(MODELS, "best_model.pkl"))
joblib.dump(FEATURES,  os.path.join(MODELS, "feature_names.pkl"))
print(f"\n  Best model: {best_name.replace(chr(10),' ')}  (CV R²={results[best_name]['CV_R2']})")
print("  Saved → models/best_model.pkl")

# ═══════════════════════════════════════════════════════════════════════════════
# 6. RESULTS SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════
print("\n══════════════════════════════════════════════════════════════")
print("   RESULTS SUMMARY")
print("══════════════════════════════════════════════════════════════")
summary = pd.DataFrame({
    k.replace("\n"," "): {m:v for m,v in v.items() if m != "y_pred"}
    for k,v in results.items()
}).T
print(summary.to_string())

# Optimal yield prediction
optimal_input = np.array([[70.0, 180.0, 3.39, 11.2]])
pred_opt = best_pipe.predict(optimal_input)[0]
print(f"\n  Predicted yield at optimal conditions: {pred_opt:.2f}%")
print(f"  (T=70°C, t=180min, CL=3.39 wt%, MR=11.2:1)")
print("══════════════════════════════════════════════════════════════\n")
