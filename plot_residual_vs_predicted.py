"""
Residual vs Predicted plot for the joint Bayesian model.
Uses the monthly_detail.csv from model_artifacts (in-sample fit).
Produces a scatter plot of residuals (observed - predicted) vs predicted volume.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ─── Load data ────────────────────────────────────────────────────
detail_path = 'model_artifacts/monthly_detail.csv'
df = pd.read_csv(detail_path)

df['residual'] = df['observed_vol'] - df['predicted_vol']
df['residual_pct'] = df['residual'] / df['observed_vol'] * 100

# ─── Plot: Residual vs Predicted (absolute HL) ───────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Panel 1: Absolute residuals
ax = axes[0]
colors = np.where(df['is_innovation'], '#F2A900', '#4DA6FF')
ax.scatter(df['predicted_vol'] / 1000, df['residual'] / 1000,
           c=colors, alpha=0.5, s=20, edgecolors='none')
ax.axhline(0, color='white', linewidth=0.8, linestyle='--', alpha=0.7)
ax.set_xlabel('Predicted Volume (\'000 HL)', fontsize=11)
ax.set_ylabel('Residual (\'000 HL)', fontsize=11)
ax.set_title('Residual vs Predicted (Absolute)', fontsize=13, fontweight='bold')
ax.set_facecolor('#1a1a1a')

# Add legend
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#F2A900', markersize=8, label='Innovation SKU'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#4DA6FF', markersize=8, label='Existing SKU'),
]
ax.legend(handles=legend_elements, loc='upper left', fontsize=9)

# Panel 2: Percentage residuals
ax = axes[1]
ax.scatter(df['predicted_vol'] / 1000, df['residual_pct'],
           c=colors, alpha=0.5, s=20, edgecolors='none')
ax.axhline(0, color='white', linewidth=0.8, linestyle='--', alpha=0.7)
ax.axhline(10, color='red', linewidth=0.6, linestyle=':', alpha=0.5)
ax.axhline(-10, color='red', linewidth=0.6, linestyle=':', alpha=0.5)
ax.set_xlabel('Predicted Volume (\'000 HL)', fontsize=11)
ax.set_ylabel('Residual (%)', fontsize=11)
ax.set_title('Residual vs Predicted (% of Observed)', fontsize=13, fontweight='bold')
ax.set_facecolor('#1a1a1a')
ax.set_ylim(-80, 80)
ax.legend(handles=legend_elements, loc='upper left', fontsize=9)

fig.patch.set_facecolor('#0d0d0d')
for ax in axes:
    ax.tick_params(colors='white')
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')
    ax.title.set_color('white')
    for spine in ax.spines.values():
        spine.set_color('#555555')

plt.tight_layout()

output_path = 'model_artifacts/residual_vs_predicted.png'
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()

print(f"Plot saved: {output_path}")

# ─── Plot 2: Residual Distribution + Monthly Portfolio Bar ────────
fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))
fig2.patch.set_facecolor('#0d0d0d')

# Panel 3: Residual % histogram
ax = axes2[0]
ax.set_facecolor('#1a1a1a')

inno_mask = df['is_innovation'] == True
exist_mask = ~inno_mask
hist_exist = df.loc[exist_mask, 'residual_pct'].dropna()
hist_inno = df.loc[inno_mask, 'residual_pct'].dropna()
hist_exist = hist_exist[hist_exist.abs() < 100]
hist_inno = hist_inno[hist_inno.abs() < 100]

ax.hist(hist_exist, bins=40, alpha=0.7, color='#4DA6FF',
        label=f'Existing ({len(hist_exist)})', edgecolor='#1a1a1a')
ax.hist(hist_inno, bins=20, alpha=0.7, color='#F2A900',
        label=f'Innovation ({len(hist_inno)})', edgecolor='#1a1a1a')
ax.axvline(0, color='white', linewidth=0.8, linestyle='--', alpha=0.7)
ax.set_xlabel('Residual %', fontsize=11)
ax.set_ylabel('Count', fontsize=11)
ax.set_title('Residual Distribution (%)', fontsize=13, fontweight='bold')
ax.legend(fontsize=9)

# Panel 4: Monthly portfolio residual bar
ax = axes2[1]
ax.set_facecolor('#1a1a1a')

monthly = df.groupby('year_month').agg(
    obs=('observed_vol', 'sum'),
    pred=('predicted_vol', 'sum')
).reset_index()
monthly['residual_pct'] = (monthly['obs'] - monthly['pred']) / monthly['obs'] * 100
monthly['month_label'] = monthly['year_month'].astype(str).str[4:6]

bar_colors = ['#2ecc71' if r >= 0 else '#e74c3c' for r in monthly['residual_pct']]
ax.bar(monthly['month_label'], monthly['residual_pct'], color=bar_colors, alpha=0.8,
       edgecolor='#1a1a1a')
ax.axhline(0, color='white', linewidth=0.8, linestyle='--', alpha=0.7)
ax.set_xlabel('Month (2025)', fontsize=11)
ax.set_ylabel('Portfolio Residual %', fontsize=11)
ax.set_title('Monthly Portfolio Residual', fontsize=13, fontweight='bold')

for ax in axes2:
    ax.tick_params(colors='white')
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')
    ax.title.set_color('white')
    for spine in ax.spines.values():
        spine.set_color('#555555')

plt.tight_layout()
output_path2 = 'model_artifacts/residual_distribution.png'
fig2.savefig(output_path2, dpi=150, bbox_inches='tight', facecolor=fig2.get_facecolor())
plt.close()
print(f"Plot saved: {output_path2}")

# ─── Summary stats ────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"RESIDUAL SUMMARY ({len(df)} SKU-months)")
print(f"{'='*55}")
for label, subset in [('Existing', df[exist_mask]), ('Innovation', df[inno_mask]), ('All', df)]:
    res = subset['residual_pct'].dropna()
    print(f"\n  {label} ({len(subset)} points):")
    print(f"    Mean residual %:   {res.mean():+.2f}%")
    print(f"    Median residual %: {res.median():+.2f}%")
    print(f"    Std residual %:    {res.std():.2f}%")
    print(f"    |Residual| < 10%:  {(res.abs() < 10).mean()*100:.1f}% of points")
    print(f"    |Residual| < 20%:  {(res.abs() < 20).mean()*100:.1f}% of points")
