"""
build_dataset.py
─────────────────
Constructs a combined multi-variable dataset from the actual experimental
data collected during transesterification of vegetable oils for biodiesel
production (M.Tech research, IIT Kharagpur).

Four experimental series are available:
  A) Temperature × Time grid      → 32 data points (4 temps × 8 time steps)
  B) Catalyst loading study        → 8 data points  (fixed T=70°C, t=180min, MR=12)
  C) Methanol:Oil molar ratio study→ 5 data points  (fixed T=70°C, t=180min, CL=3.0)
  D) Catalyst reusability          → used for separate analysis, not in ML dataset

All four input variables (Temperature, Time, Catalyst Loading, Molar Ratio)
are combined into one table. Fixed conditions for single-variable studies
are set at the near-optimal values identified in the regression analysis.
"""

import numpy as np
import pandas as pd

# ── Series A: Temperature × Time (actual experimental grid) ──────────────────
time_pts = [30, 60, 90, 120, 150, 180, 210, 240]
temp_yield = {
    70: [68, 78.5, 82.5, 85.5, 89, 92, 93, 93],
    60: [52, 58,   64,   72,   76, 84, 85, 85],
    50: [40, 46,   50,   59,   64, 68, 70, 70],
    40: [32, 38,   42,   48,   55, 59, 60, 60],
}

rows_A = []
for T, yields in temp_yield.items():
    for t, y in zip(time_pts, yields):
        rows_A.append({
            "Temperature_C":      float(T),
            "Time_min":           float(t),
            "Catalyst_Loading":   3.0,    # fixed near-optimal during this study
            "Molar_Ratio":        12.0,   # fixed near-optimal during this study
            "Yield":              float(y),
            "Series":             "TempTime"
        })

# ── Series B: Catalyst Loading study (T=70°C, t=180min, MR=12) ───────────────
cat_loads  = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
cat_yields = [70,  82,  85,  88,  90,  92,  93,  93 ]

rows_B = []
for cl, y in zip(cat_loads, cat_yields):
    rows_B.append({
        "Temperature_C":    70.0,
        "Time_min":         180.0,
        "Catalyst_Loading": float(cl),
        "Molar_Ratio":      12.0,
        "Yield":            float(y),
        "Series":           "CatalystLoading"
    })

# ── Series C: Molar Ratio study (T=70°C, t=180min, CL=3.0) ──────────────────
molar_ratios  = [3,  6,  9,  12, 15 ]
molar_yields  = [77, 85, 92, 94, 89 ]

rows_C = []
for mr, y in zip(molar_ratios, molar_yields):
    rows_C.append({
        "Temperature_C":    70.0,
        "Time_min":         180.0,
        "Catalyst_Loading": 3.0,
        "Molar_Ratio":      float(mr),
        "Yield":            float(y),
        "Series":           "MolarRatio"
    })

# ── Combine ───────────────────────────────────────────────────────────────────
df = pd.DataFrame(rows_A + rows_B + rows_C)

# Drop duplicate rows (same conditions from different series)
df = df.drop_duplicates(
    subset=["Temperature_C","Time_min","Catalyst_Loading","Molar_Ratio"]
).reset_index(drop=True)

df_ml = df.drop(columns=["Series"])

df.to_csv("biodiesel_yield_full.csv", index=False)
df_ml.to_csv("biodiesel_yield.csv",   index=False)

print(f"Full dataset : {df.shape[0]} rows  (with series label)")
print(f"ML dataset   : {df_ml.shape[0]} rows  ×  {df_ml.shape[1]} columns")
print("\nColumn statistics:")
print(df_ml.describe().round(2))
print("\nSeries breakdown:")
print(df["Series"].value_counts())
