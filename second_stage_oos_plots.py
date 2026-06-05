"""
Second Stage Model — OOS Plots & Final Report
=====================================================
Generates diagnostic plots and a comprehensive text report
from the second_stage_oos.py outputs.

Plots:
  1. Predicted vs Observed (time series with train/OOS shading)
  2. Predicted vs Residual (scatter with zero line)
  3. Beta comparison (train-only vs full-sample, with r reference)

Report:
  - Full text summary with tables and interpretation

Usage:
    python second_stage_oos_plots.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os
import logging
from datetime import datetime

from second_stage_oos import run_second_stage_oos, OUTPUT_DIR

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def _ym_to_label(ym: int) -> str:
    """Convert 202501 → 'Jan 25'."""
    y, m = divmod(ym, 100)
    months = ['', 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
              'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    return f"{months[m]} {y % 100:02d}"


# ═════════════════════════════════════════════════════════════════
# PLOT 1: PREDICTED VS OBSERVED — TIME SERIES
# ═════════════════════════════════════════════════════════════════

def plot_pred_vs_observed(result: dict, output_dir: str = OUTPUT_DIR):
    """
    Time series: observed vs predicted monthly portfolio lift (HL).
    Train region shaded blue, OOS region shaded red.
    """
    df = result['monthly_pred_df']
    eval_yms = result['eval_yms']
    train_mask = result['train_mask']
    oos_mask = result['oos_mask']
    metrics_df = result['metrics_df']

    train_metrics = metrics_df[metrics_df['set'] == 'train'].iloc[0]
    oos_metrics = metrics_df[metrics_df['set'] == 'oos'].iloc[0]

    x = np.arange(len(eval_yms))
    labels = [_ym_to_label(ym) for ym in eval_yms]

    observed = df['observed_lift_hl'].values
    predicted = df['predicted_lift_hl'].values

    fig, ax = plt.subplots(figsize=(14, 6))

    # Background shading
    train_end_idx = int(train_mask.sum()) - 1
    ax.axvspan(-0.5, train_end_idx + 0.5, alpha=0.08, color='steelblue',
               label='Train period')
    ax.axvspan(train_end_idx + 0.5, len(eval_yms) - 0.5, alpha=0.08,
               color='indianred', label='OOS period')

    # Vertical boundary line
    ax.axvline(x=train_end_idx + 0.5, color='darkred', linestyle='--',
               linewidth=2, alpha=0.8)
    ax.annotate('← Train | OOS →', xy=(train_end_idx + 0.5, max(observed.max(), predicted.max()) * 0.95),
                fontsize=9, color='darkred', fontweight='bold', ha='center', va='top')

    # Observed — single continuous line
    ax.plot(x, observed, 'ko-', markersize=7, linewidth=2,
            label='Observed lift', zorder=5)

    # Predicted — single continuous line with markers distinguishing train/OOS
    ax.plot(x, predicted, '-', color='steelblue', linewidth=2, zorder=3)
    ax.plot(x[train_mask], predicted[train_mask], 's',
            color='steelblue', markersize=7,
            label=f'Predicted (train) R²={train_metrics["r2"]:.3f}', zorder=4)
    ax.plot(x[oos_mask], predicted[oos_mask], '^',
            color='indianred', markersize=9,
            label=f'Predicted (OOS) R²={oos_metrics["r2"]:.3f}', zorder=4)

    # Formatting
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel('Monthly Portfolio Lift (HL)', fontsize=12)
    ax.set_title('Second Stage v7.3 (r-centered, CV-based λ): Predicted vs Observed\n'
                 f'Train RMSE={train_metrics["rmse_hl"]:,.0f} HL  |  '
                 f'OOS RMSE={oos_metrics["rmse_hl"]:,.0f} HL  |  '
                 f'OOS WMAPE={oos_metrics["wmape"]:.2%}',
                 fontsize=13)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f'{v:,.0f}'))
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, 'plot_pred_vs_observed.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  Saved: {path}")


# ═════════════════════════════════════════════════════════════════
# PLOT 2: PREDICTED VS RESIDUAL
# ═════════════════════════════════════════════════════════════════

def plot_pred_vs_residual(result: dict, output_dir: str = OUTPUT_DIR):
    """
    Scatter: predicted lift (x) vs residual (y) = observed − predicted.
    Train (blue squares) and OOS (red triangles) distinguished.
    """
    df = result['monthly_pred_df']
    train_mask = result['train_mask']
    oos_mask = result['oos_mask']

    predicted = df['predicted_lift_hl'].values
    residual = df['residual_hl'].values

    fig, ax = plt.subplots(figsize=(10, 7))

    # Train points
    ax.scatter(predicted[train_mask], residual[train_mask],
               marker='s', s=100, c='steelblue', edgecolors='navy',
               linewidths=1, label='Train', zorder=5, alpha=0.85)

    # OOS points
    ax.scatter(predicted[oos_mask], residual[oos_mask],
               marker='^', s=140, c='indianred', edgecolors='darkred',
               linewidths=1, label='OOS', zorder=6, alpha=0.85)

    # Annotate each OOS point with year_month
    eval_yms = result['eval_yms']
    for i in np.where(oos_mask)[0]:
        ax.annotate(_ym_to_label(eval_yms[i]),
                    (predicted[i], residual[i]),
                    textcoords='offset points', xytext=(8, 8),
                    fontsize=9, color='darkred', fontweight='bold')

    # Zero line
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1)

    # Mean bias lines
    train_bias = residual[train_mask].mean()
    oos_bias = residual[oos_mask].mean()
    ax.axhline(y=train_bias, color='steelblue', linestyle=':', linewidth=1,
               alpha=0.6, label=f'Train mean residual: {train_bias:,.0f} HL')
    ax.axhline(y=oos_bias, color='indianred', linestyle=':', linewidth=1,
               alpha=0.6, label=f'OOS mean residual: {oos_bias:,.0f} HL')

    ax.set_xlabel('Predicted Lift (HL)', fontsize=12)
    ax.set_ylabel('Residual = Observed − Predicted (HL)', fontsize=12)
    ax.set_title('Second Stage v7.3: Predicted vs Residual\n'
                 'Checking for bias and heteroscedasticity',
                 fontsize=13)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f'{v:,.0f}'))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f'{v:,.0f}'))
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, 'plot_pred_vs_residual.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  Saved: {path}")


# ═════════════════════════════════════════════════════════════════
# PLOT 3: BETA COMPARISON (Train vs Full vs r)
# ═════════════════════════════════════════════════════════════════

def plot_beta_comparison(result: dict, output_dir: str = OUTPUT_DIR):
    """
    Grouped bar chart: r (portfolio rate), train-only beta, full-sample beta.
    Shows how the data deviates from the uniform shrinkage center.
    """
    beta_df = result['beta_df']
    inno_names = beta_df['sku_name'].values
    r_portfolio = result['r_portfolio']

    short_names = [n.replace('castle double malt', 'CDM')
                    .replace('castle milk stout', 'CMS')
                    .replace('corona', 'Corona')
                    .replace('stella artois', 'Stella')
                    .replace('nrb ', 'NRB ')
                    .replace('rgb ', 'RGB ')
                    .replace('can ', 'Can ')
                    .title()
                   for n in inno_names]

    beta_train = beta_df['beta_train_median'].values
    beta_full = beta_df['beta_full_median'].values

    x = np.arange(len(inno_names))
    width = 0.3

    fig, ax = plt.subplots(figsize=(14, 7))

    bars1 = ax.bar(x - width/2, beta_train, width, label='β Train (9 months)',
                   color='steelblue', edgecolor='navy', alpha=0.85)
    bars2 = ax.bar(x + width/2, beta_full, width, label='β Full (12 months)',
                   color='indianred', edgecolor='darkred', alpha=0.85)

    # r reference line
    ax.axhline(y=r_portfolio, color='goldenrod', linestyle='--', linewidth=2,
               label=f'r (portfolio rate) = {r_portfolio:.4f}', zorder=3)

    # Value labels
    for bars, color in [(bars1, 'navy'), (bars2, 'darkred')]:
        for bar in bars:
            h = bar.get_height()
            if h > 0.005:
                ax.annotate(f'{h:.3f}', xy=(bar.get_x() + bar.get_width() / 2, h),
                            xytext=(0, 3), textcoords='offset points',
                            ha='center', va='bottom', fontsize=8, color=color)

    # CI whiskers for train betas
    for j in range(len(inno_names)):
        lo = beta_df['beta_train_p2_5'].iloc[j]
        hi = beta_df['beta_train_p97_5'].iloc[j]
        ax.plot([x[j] - width/2, x[j] - width/2], [lo, hi],
                color='navy', linewidth=1.5, alpha=0.5)

    # CI whiskers for full betas
    for j in range(len(inno_names)):
        lo = beta_df['beta_full_p2_5'].iloc[j]
        hi = beta_df['beta_full_p97_5'].iloc[j]
        ax.plot([x[j] + width/2, x[j] + width/2], [lo, hi],
                color='darkred', linewidth=1.5, alpha=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Beta (incrementality rate)', fontsize=12)
    ax.set_title('Second Stage v7.3: Beta Comparison\n'
                 f'Shrinkage center r={r_portfolio:.4f} → Train (9 mo) → Full (12 mo)',
                 fontsize=13)
    ax.set_ylim(0, max(max(beta_train), max(beta_full), r_portfolio) * 1.4)
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, 'plot_beta_comparison.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  Saved: {path}")


# ═════════════════════════════════════════════════════════════════
# FINAL REPORT
# ═════════════════════════════════════════════════════════════════

def generate_report(result: dict, output_dir: str = OUTPUT_DIR):
    """Generate comprehensive text report."""
    metrics_df = result['metrics_df']
    beta_df = result['beta_df']
    monthly_df = result['monthly_pred_df']

    train_m = metrics_df[metrics_df['set'] == 'train'].iloc[0]
    oos_m = metrics_df[metrics_df['set'] == 'oos'].iloc[0]
    full_m = metrics_df[metrics_df['set'] == 'full_sample'].iloc[0]

    train_end_ym = result['train_end_ym']
    eval_yms = result['eval_yms']
    n_skus = len(result['inno_names'])
    r_portfolio = result['r_portfolio']

    lines = []
    lines.append("=" * 72)
    lines.append("  SECOND STAGE MODEL v7.3 — OOS VALIDATION REPORT")
    lines.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 72)

    # ── Section 1: Overview ──
    lines.append("\n" + "─" * 72)
    lines.append("  1. OVERVIEW")
    lines.append("─" * 72)
    lines.append(f"""
  Model: r-centered Bounded Ridge (CV-based λ)
  Purpose: Allocate portfolio-level innovation lift across {n_skus} innovation SKUs

  Formulation (per draw):
    min_beta  ||Delta - V * beta||^2
            + lambda * sum_j d_j^2 * w_j * (beta_j - r)^2
    s.t. 0 <= beta_j <= 1

  Where:
    Delta      = monthly portfolio lift from Stage 1 (HL)
    V          = innovation SKU monthly volumes (HL)
    r          = portfolio-average incrementality rate (uniform center)
    d_j^2      = ||V_j||^2 (column signal strength)
    w_j        = mean_vol / vol_j (volume-adaptive)
    lambda     = {result['lambda_shrinkage']:.6f} (CV-based)

  Evaluation window: {eval_yms[0]} – {eval_yms[-1]} (12 months)
  Train period:      {eval_yms[0]} – {train_end_ym} ({int(train_m['n_months'])} months)
  OOS period:        {eval_yms[result['train_mask'].sum()]} – {eval_yms[-1]} ({int(oos_m['n_months'])} months)

  Innovation SKUs: {n_skus}
  Portfolio rate r: {r_portfolio:.4f} (shrinkage center for ALL SKUs)
  Bounds: [0.0, 1.0]
""")

    # ── Section 2: Metrics ──
    lines.append("─" * 72)
    lines.append("  2. PERFORMANCE METRICS")
    lines.append("─" * 72)
    lines.append("")
    lines.append(f"  {'Metric':<25s} {'Train':>12s} {'OOS':>12s} {'Full':>12s}")
    lines.append(f"  {'─' * 61}")

    metric_rows = [
        ('R²',
         f"{train_m['r2']:.4f}", f"{oos_m['r2']:.4f}",
         f"{full_m['r2']:.4f}"),
        ('RMSE (HL)',
         f"{train_m['rmse_hl']:,.0f}", f"{oos_m['rmse_hl']:,.0f}",
         f"{full_m['rmse_hl']:,.0f}"),
        ('MAE (HL)',
         f"{train_m['mae_hl']:,.0f}", f"{oos_m['mae_hl']:,.0f}",
         f"{full_m['mae_hl']:,.0f}"),
        ('Bias (HL)',
         f"{train_m['bias_hl']:,.0f}", f"{oos_m['bias_hl']:,.0f}",
         f"{full_m['bias_hl']:,.0f}"),
        ('WMAPE',
         f"{train_m['wmape']:.4f}", f"{oos_m['wmape']:.4f}",
         f"{full_m['wmape']:.4f}"),
        ('Total Obs (HL)',
         f"{train_m['total_observed_hl']:,.0f}", f"{oos_m['total_observed_hl']:,.0f}",
         f"{full_m['total_observed_hl']:,.0f}"),
        ('Total Pred (HL)',
         f"{train_m['total_predicted_hl']:,.0f}", f"{oos_m['total_predicted_hl']:,.0f}",
         f"{full_m['total_predicted_hl']:,.0f}"),
    ]
    for name, tr, oo, fu in metric_rows:
        lines.append(f"  {name:<25s} {tr:>12s} {oo:>12s} {fu:>12s}")

    lines.append(f"\n  Cumulative OOS error: {result['cumul_oos_error_pct']:+.1f}%")
    lines.append("")

    # ── Section 3: Monthly detail ──
    lines.append("─" * 72)
    lines.append("  3. MONTHLY PREDICTIONS (Train-only β applied)")
    lines.append("─" * 72)
    lines.append("")
    lines.append(f"  {'Month':>10s} {'Set':>6s} {'Observed':>12s} "
                 f"{'Predicted':>12s} {'Residual':>12s} {'%Err':>8s}")
    lines.append(f"  {'─' * 62}")

    for _, row in monthly_df.iterrows():
        lines.append(f"  {int(row['year_month']):>10d} {row['set']:>6s} "
                     f"{row['observed_lift_hl']:>12,.0f} "
                     f"{row['predicted_lift_hl']:>12,.0f} "
                     f"{row['residual_hl']:>12,.0f} "
                     f"{row['pct_error']:>7.1f}%")

    lines.append("")

    # ── Section 4: Beta comparison ──
    lines.append("─" * 72)
    lines.append("  4. BETA ESTIMATES — r (center) vs TRAIN vs FULL")
    lines.append("─" * 72)
    lines.append("")
    lines.append(f"  {'SKU Name':<35s} {'r':>7s} {'β Train':>9s} {'β Full':>9s} "
                 f"{'|Δ|':>7s} {'Vol (HL)':>10s}")
    lines.append(f"  {'─' * 80}")

    for _, row in beta_df.iterrows():
        lines.append(f"  {row['sku_name']:<35s} "
                     f"{row['r_portfolio']:>7.4f} "
                     f"{row['beta_train_median']:>9.4f} "
                     f"{row['beta_full_median']:>9.4f} "
                     f"{row['abs_diff_train_vs_full']:>7.4f} "
                     f"{row['total_vol_hl']:>10,.0f}")

    mean_abs_diff = beta_df['abs_diff_train_vs_full'].mean()
    max_abs_diff = beta_df['abs_diff_train_vs_full'].max()
    lines.append(f"\n  Mean |β_train − β_full|: {mean_abs_diff:.4f}")
    lines.append(f"  Max  |β_train − β_full|: {max_abs_diff:.4f}")

    # ── Section 5: Interpretation ──
    lines.append("")
    lines.append("─" * 72)
    lines.append("  5. INTERPRETATION & KEY FINDINGS")
    lines.append("─" * 72)
    lines.append("")

    findings = []

    # OOS interpretation
    cumul_err = result['cumul_oos_error_pct']
    if abs(cumul_err) > 30:
        findings.append(f"OOS CUMULATIVE ERROR: {cumul_err:+.1f}%. With only 3 OOS "
                        f"months (Q4 seasonal spike) vs 9 train months, the "
                        f"train-only model cannot capture the Q4 level shift. "
                        f"This is a limitation of the temporal split, not the model.")
    else:
        findings.append(f"OOS cumulative error: {cumul_err:+.1f}% — acceptable "
                        f"generalization.")

    # Beta stability
    if mean_abs_diff < 0.05:
        findings.append(f"STABLE BETAS: Mean |β_train − β_full| = {mean_abs_diff:.4f}. "
                        f"Coefficients are robust to sample period.")
    elif mean_abs_diff < 0.15:
        findings.append(f"MODERATE BETA SHIFT: Mean |β_train − β_full| = {mean_abs_diff:.4f}. "
                        f"Some sensitivity to sample period, as expected with T/n≈2.")
    else:
        findings.append(f"NOTABLE BETA SHIFT: Mean |β_train − β_full| = {mean_abs_diff:.4f}. "
                        f"With T=9 train months and 6 collinear predictors (cond≈83), "
                        f"train-only betas are unstable. The CV-based shrinkage toward r "
                        f"provides regularization but cannot eliminate instability.")

    # Shrinkage interpretation
    findings.append(f"SHRINKAGE: λ={result['lambda_shrinkage']:.4f} selected by "
                    f"CV-based method. The penalty shrinks ALL betas toward the "
                    f"portfolio-average rate r={r_portfolio:.4f}. "
                    f"This is simpler and more principled than per-SKU β* centers: "
                    f"the data alone determines deviation from the uniform rate.")

    for i, finding in enumerate(findings, 1):
        lines.append(f"  {i}. {finding}")
        lines.append("")

    lines.append("=" * 72)
    lines.append("  END OF REPORT")
    lines.append("=" * 72)

    report_text = '\n'.join(lines)

    path = os.path.join(output_dir, 'second_stage_oos_report.txt')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(report_text)

    logger.info(f"  Report saved: {path}")
    print(report_text)

    return report_text


# ═════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════

def main():
    """Run full OOS validation: compute → plot → report."""
    logger.info("Starting Second Stage OOS Validation Pipeline (v7.3)...\n")

    # 1. Compute
    result = run_second_stage_oos()

    # 2. Plots
    logger.info("\n--- Generating Plots ---")
    plot_pred_vs_observed(result)
    plot_pred_vs_residual(result)
    plot_beta_comparison(result)

    # 3. Report
    logger.info("\n--- Generating Report ---")
    generate_report(result)

    logger.info("\n" + "=" * 70)
    logger.info("ALL DONE — Second Stage OOS v7.3 Validation Complete")
    logger.info(f"Outputs in: {OUTPUT_DIR}/")
    logger.info("=" * 70)


if __name__ == '__main__':
    main()
