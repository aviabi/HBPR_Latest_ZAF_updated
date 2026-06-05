"""
Stage 1 OOS Validation Plots — South Africa (ZAF) Beer Portfolio
=================================================================
Plots observed vs predicted volumes for the first-stage Bayesian model's
out-of-sample validation (trained ≤ 202412, predicted Jan–Dec 2025).

Uses pre-computed artifacts from:
  model_artifacts_v7/oos_validation/

Plots:
  1. Portfolio-level monthly observed vs predicted (time series)
  2. Brand-level OOS performance (WMAPE bar chart)
  3. Per-SKU scatter: observed vs predicted (total HL, 12 months)
  4. Monthly residual analysis (portfolio level)
  5. Top/bottom SKU time series panels

Usage:
    python stage1_oos_plots.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os
import logging
import sys

from inno_impact_preprocessing import DATA_FILE

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

OOS_DIR = 'model_artifacts/oos_validation'
OUTPUT_DIR = 'model_artifacts/oos_validation'
FOLD1_TRACE_DIR = 'model_artifacts/oos_validation/fold_1_traces'


def _subtract_months(ym: int, n: int) -> int:
    """Subtract n months from a YYYYMM integer."""
    y, m = divmod(ym, 100)
    total = y * 12 + (m - 1) - n
    return (total // 12) * 100 + (total % 12) + 1


def _detect_train_end_ym(filepath: str = DATA_FILE, n_oos_months: int = 12) -> int:
    """Auto-detect training end: last_month - n_oos_months."""
    df = pd.read_csv(filepath, usecols=['year_month'])
    last_ym = int(df['year_month'].max())
    oos_start = _subtract_months(last_ym, n_oos_months - 1)
    return _subtract_months(oos_start, 1)


TRAIN_END_YM = _detect_train_end_ym()


def _ym_to_label(ym: int) -> str:
    """Convert 202501 → 'Jan 25'."""
    y, m = divmod(int(ym), 100)
    months = ['', 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
              'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    return f"{months[m]} {y % 100:02d}"


def load_oos_data():
    """Load all OOS validation CSVs."""
    portfolio = pd.read_csv(os.path.join(OOS_DIR, 'oos_walkforward_portfolio.csv'))
    sku = pd.read_csv(os.path.join(OOS_DIR, 'oos_walkforward_sku.csv'))
    brand = pd.read_csv(os.path.join(OOS_DIR, 'oos_walkforward_brand.csv'))
    summary = pd.read_csv(os.path.join(OOS_DIR, 'oos_walkforward_summary.csv'))
    return portfolio, sku, brand, summary


def compute_train_portfolio_predictions(train_start_ym: int = 202001) -> pd.DataFrame:
    """
    Compute in-sample (training) portfolio predictions using fold_1 traces.

    Uses the same predict_sku logic from inno_impact_incrementality.py
    applied to the training months (train_start_ym to TRAIN_END_YM).

    Returns DataFrame with columns: year_month, observed_vol, predicted_vol
    """
    from inno_impact_preprocessing import (
        prepare_joint_data, N_SKU_CONT, N_CONT,
        SKU_CONTINUOUS_REGRESSORS,
    )
    from inno_impact_incrementality import (
        load_trace, extract_posterior_arrays, predict_sku,
    )

    logger.info("  Computing training predictions from fold_1 traces...")
    logger.info(f"    Train window: {train_start_ym} – {TRAIN_END_YM}")

    # Prepare data with training-period scaling (same as used during OOS)
    joint = prepare_joint_data(DATA_FILE, train_end_ym=TRAIN_END_YM)
    sku_list = joint['sku_list']
    sku_data = joint['sku_data']

    # Aggregate monthly portfolio predictions
    portfolio_monthly = {}  # {ym: {'obs': 0, 'pred': 0}}

    n_predicted = 0
    n_skipped = 0
    for sku_name in sku_list:
        try:
            trace = load_trace(sku_name, trace_dir=FOLD1_TRACE_DIR)
            params = extract_posterior_arrays(trace)
        except (FileNotFoundError, Exception) as e:
            logger.debug(f"    Skipping {sku_name}: {e}")
            n_skipped += 1
            continue

        sd = sku_data[sku_name]
        year_months = sd['year_months']
        train_mask = (year_months >= train_start_ym) & (year_months <= TRAIN_END_YM)

        if train_mask.sum() == 0:
            continue

        # Predict using iterative CF lag (same as production)
        pred = predict_sku(sd, params, zero_innovation=False, iterative_cf_lag=True)

        observed_vol = np.exp(sd['y']) - 1  # HL
        obs_train = observed_vol[train_mask]
        pred_train = pred['y_vol_point'][train_mask]
        ym_train = year_months[train_mask]

        for i, ym in enumerate(ym_train):
            ym_int = int(ym)
            if ym_int not in portfolio_monthly:
                portfolio_monthly[ym_int] = {'obs': 0.0, 'pred': 0.0}
            portfolio_monthly[ym_int]['obs'] += float(obs_train[i])
            portfolio_monthly[ym_int]['pred'] += float(pred_train[i])

        n_predicted += 1

    logger.info(f"    Predicted: {n_predicted} SKUs, Skipped: {n_skipped}")

    # Build DataFrame
    rows = []
    for ym in sorted(portfolio_monthly.keys()):
        vals = portfolio_monthly[ym]
        rows.append({
            'year_month': ym,
            'observed_vol': vals['obs'],
            'predicted_vol': vals['pred'],
        })
    train_portfolio = pd.DataFrame(rows)
    logger.info(f"    Training months: {len(train_portfolio)}")
    return train_portfolio


# ═════════════════════════════════════════════════════════════════
# PLOT 1: PORTFOLIO — OBSERVED VS PREDICTED TIME SERIES (TRAIN + OOS)
# ═════════════════════════════════════════════════════════════════

def plot_portfolio_time_series(portfolio: pd.DataFrame, summary: pd.DataFrame,
                               train_portfolio: pd.DataFrame = None,
                               output_dir: str = OUTPUT_DIR):
    """Monthly portfolio observed vs predicted volumes — train + OOS with boundary."""

    # --- OOS metrics ---
    oos_observed = portfolio['observed_vol'].values
    oos_predicted = portfolio['predicted_vol'].values
    residual = oos_observed - oos_predicted
    wmape = float(np.sum(np.abs(residual)) / np.sum(np.abs(oos_observed)))
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((oos_observed - oos_observed.mean())**2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    bias = float(np.mean(oos_predicted - oos_observed))

    # --- Build combined time series ---
    if train_portfolio is not None and len(train_portfolio) > 0:
        # Use last 12 months of training for visual balance
        train_portfolio_plot = train_portfolio[
            train_portfolio['year_month'] >= 202401].copy().reset_index(drop=True)

        all_yms = np.concatenate([train_portfolio_plot['year_month'].values,
                                  portfolio['year_month'].values])
        all_observed = np.concatenate([train_portfolio_plot['observed_vol'].values,
                                       oos_observed])
        all_predicted = np.concatenate([train_portfolio_plot['predicted_vol'].values,
                                        oos_predicted])
        n_train = len(train_portfolio_plot)
        n_oos = len(portfolio)

        # Train metrics
        train_obs = train_portfolio_plot['observed_vol'].values
        train_pred = train_portfolio_plot['predicted_vol'].values
        train_res = train_obs - train_pred
        train_wmape = float(np.sum(np.abs(train_res)) / np.sum(np.abs(train_obs)))
    else:
        all_yms = portfolio['year_month'].values
        all_observed = oos_observed
        all_predicted = oos_predicted
        n_train = 0
        n_oos = len(portfolio)
        train_wmape = None

    x = np.arange(len(all_yms))
    labels = [_ym_to_label(ym) for ym in all_yms]
    boundary_idx = n_train - 0.5  # boundary between train and OOS

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(16, 9),
                                    gridspec_kw={'height_ratios': [3, 1]},
                                    sharex=True)

    # --- Top panel: time series ---
    ax.plot(x, all_observed / 1000, 'ko-', markersize=7, linewidth=2,
            label='Observed', zorder=5)
    ax.plot(x, all_predicted / 1000, 's-', color='steelblue', markersize=7,
            linewidth=2, label='Predicted', zorder=4)

    # Fill between
    ax.fill_between(x, all_observed / 1000, all_predicted / 1000,
                    alpha=0.08, color='steelblue')

    # Boundary line
    if n_train > 0:
        ax.axvline(x=boundary_idx, color='darkred', linestyle='-',
                   linewidth=2.5, alpha=0.85, zorder=6)
        y_top = max(all_observed.max(), all_predicted.max()) / 1000
        ax.annotate('← Train | OOS →', xy=(boundary_idx, y_top * 0.97),
                    fontsize=10, color='darkred', fontweight='bold',
                    ha='center', va='top')

        # Shading
        ax.axvspan(-0.5, boundary_idx, alpha=0.03, color='steelblue', label='_nolegend_')
        ax.axvspan(boundary_idx, len(all_yms) - 0.5, alpha=0.04, color='indianred',
                   label='_nolegend_')

    # Y-axis from 0
    ax.set_ylim(0, max(all_observed.max(), all_predicted.max()) / 1000 * 1.12)

    ax.set_ylabel("Monthly Volume ('000 HL)", fontsize=12)
    title = 'Stage 1: Portfolio Observed vs Predicted (Train + OOS)\n'
    if train_wmape is not None:
        title += (f'Train (Jan–Dec 2024): WMAPE={train_wmape:.1%}  |  '
                  f'OOS (Jan–Dec 2025): WMAPE={wmape:.1%}  R²={r2:.3f}  '
                  f'Bias={bias/1000:+,.0f}k HL')
    else:
        title += (f'OOS: Jan–Dec 2025  |  WMAPE={wmape:.1%}  R²={r2:.3f}  '
                  f'Bias={bias/1000:+,.0f}k HL')
    ax.set_title(title, fontsize=12)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f'{v:,.0f}'))
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, alpha=0.3)

    # --- Bottom panel: % error per month ---
    pct_error = (all_predicted - all_observed) / all_observed * 100
    bar_colors = ['indianred' if e > 0 else 'forestgreen' for e in pct_error]
    ax2.bar(x, pct_error, color=bar_colors, alpha=0.7, width=0.6,
            edgecolor='gray')
    ax2.axhline(y=0, color='black', linewidth=0.8)

    # OOS WMAPE reference lines
    ax2.axhline(y=wmape * 100, color='navy', linestyle=':', linewidth=1,
                alpha=0.6, label=f'OOS WMAPE = {wmape:.1%}')
    ax2.axhline(y=-wmape * 100, color='navy', linestyle=':', linewidth=1,
                alpha=0.6)

    # Boundary line on bottom panel too
    if n_train > 0:
        ax2.axvline(x=boundary_idx, color='darkred', linestyle='-',
                    linewidth=2.5, alpha=0.85)

    for i, pe in enumerate(pct_error):
        ax2.annotate(f'{pe:+.1f}%', (x[i], pe),
                     textcoords='offset points',
                     xytext=(0, 4 if pe > 0 else -10),
                     ha='center', fontsize=7, fontweight='bold')
    ax2.set_ylabel('% Error', fontsize=11)
    ax2.set_ylim(-max(abs(pct_error)) * 1.4, max(abs(pct_error)) * 1.4)
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, axis='y', alpha=0.3)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)

    plt.tight_layout()
    path = os.path.join(output_dir, 'plot_portfolio_obs_vs_pred.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  Saved: {path}")


# ═════════════════════════════════════════════════════════════════
# PLOT 2: BRAND-LEVEL WMAPE BAR CHART
# ═════════════════════════════════════════════════════════════════

def plot_brand_wmape(brand: pd.DataFrame, output_dir: str = OUTPUT_DIR):
    """Horizontal bar chart of brand-level WMAPE (sorted)."""
    brand_sorted = brand.sort_values('wmape', ascending=True).copy()

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = ['forestgreen' if w < 10 else 'goldenrod' if w < 20 else 'indianred'
              for w in brand_sorted['wmape']]

    bars = ax.barh(brand_sorted['brand'], brand_sorted['wmape'],
                   color=colors, edgecolor='gray', alpha=0.85)

    # Value labels
    for bar, wmape in zip(bars, brand_sorted['wmape']):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f'{wmape:.1f}%', va='center', fontsize=9, fontweight='bold')

    # Threshold lines
    ax.axvline(x=10, color='forestgreen', linestyle='--', linewidth=1, alpha=0.5,
               label='10% threshold')
    ax.axvline(x=20, color='indianred', linestyle='--', linewidth=1, alpha=0.5,
               label='20% threshold')

    ax.set_xlabel('WMAPE (%)', fontsize=12)
    ax.set_title('Stage 1 OOS: Brand-Level WMAPE\n'
                 'Train ≤ Dec 2024  |  OOS: Jan–Dec 2025',
                 fontsize=13)
    ax.legend(loc='lower right', fontsize=10)
    ax.set_xlim(0, max(brand_sorted['wmape']) * 1.15)
    ax.grid(True, axis='x', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, 'plot_brand_wmape.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  Saved: {path}")


# ═════════════════════════════════════════════════════════════════
# PLOT 3: SKU-LEVEL SCATTER — OBSERVED VS PREDICTED TOTALS
# ═════════════════════════════════════════════════════════════════

def plot_sku_scatter(sku: pd.DataFrame, output_dir: str = OUTPUT_DIR):
    """Scatter plot of SKU-level total observed vs predicted volumes."""
    fig, ax = plt.subplots(figsize=(10, 9))

    # Separate innovation vs existing
    inno_mask = sku['is_innovation'] == True
    exist_mask = ~inno_mask

    obs_exist = sku.loc[exist_mask, 'obs_total_hl'].values / 1000
    pred_exist = sku.loc[exist_mask, 'pred_total_hl'].values / 1000
    obs_inno = sku.loc[inno_mask, 'obs_total_hl'].values / 1000
    pred_inno = sku.loc[inno_mask, 'pred_total_hl'].values / 1000

    ax.scatter(obs_exist, pred_exist, s=80, c='steelblue', edgecolors='navy',
               linewidths=0.8, alpha=0.8, label='Existing SKUs', zorder=4)
    ax.scatter(obs_inno, pred_inno, s=120, c='indianred', edgecolors='darkred',
               linewidths=0.8, alpha=0.8, marker='D', label='Innovation SKUs',
               zorder=5)

    # Perfect prediction line
    all_vals = np.concatenate([obs_exist, pred_exist, obs_inno, pred_inno])
    lo, hi = 0, all_vals.max() * 1.05
    ax.plot([lo, hi], [lo, hi], 'k--', linewidth=1.5, alpha=0.5,
            label='Perfect prediction')

    # ±10% bands
    xx = np.linspace(lo, hi, 100)
    ax.fill_between(xx, xx * 0.9, xx * 1.1, alpha=0.06, color='green',
                    label='±10% band')

    # Annotate innovation SKUs
    for _, row in sku[inno_mask].iterrows():
        short = row['sku_name'].replace('castle double malt', 'CDM') \
                               .replace('castle milk stout', 'CMS') \
                               .replace('corona', 'Cor') \
                               .replace('stella artois', 'Stel')
        ax.annotate(short, (row['obs_total_hl'] / 1000, row['pred_total_hl'] / 1000),
                    textcoords='offset points', xytext=(5, 5),
                    fontsize=7, color='darkred', alpha=0.9)

    ax.set_xlabel("Observed Total Volume ('000 HL)", fontsize=12)
    ax.set_ylabel("Predicted Total Volume ('000 HL)", fontsize=12)
    ax.set_title('Stage 1 OOS: SKU-Level Observed vs Predicted\n'
                 '12-month totals (Jan–Dec 2025)', fontsize=13)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f'{v:,.0f}'))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f'{v:,.0f}'))
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')

    plt.tight_layout()
    path = os.path.join(output_dir, 'plot_sku_scatter.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  Saved: {path}")


# ═════════════════════════════════════════════════════════════════
# PLOT 4: PORTFOLIO MONTHLY RESIDUAL
# ═════════════════════════════════════════════════════════════════

def plot_portfolio_residual(portfolio: pd.DataFrame, output_dir: str = OUTPUT_DIR):
    """Bar chart of monthly residuals (observed - predicted) at portfolio level."""
    eval_yms = portfolio['year_month'].values
    observed = portfolio['observed_vol'].values
    predicted = portfolio['predicted_vol'].values
    residual = observed - predicted

    x = np.arange(len(eval_yms))
    labels = [_ym_to_label(ym) for ym in eval_yms]

    colors = ['forestgreen' if r > 0 else 'indianred' for r in residual]

    fig, ax = plt.subplots(figsize=(14, 5))

    bars = ax.bar(x, residual / 1000, color=colors, edgecolor='gray',
                  alpha=0.8, width=0.7)

    ax.axhline(y=0, color='black', linewidth=1)

    # Mean residual
    mean_res = residual.mean() / 1000
    ax.axhline(y=mean_res, color='navy', linestyle=':', linewidth=1.5,
               label=f'Mean residual: {mean_res:,.0f}k HL')

    # Annotate values
    for i, (bar, res) in enumerate(zip(bars, residual / 1000)):
        va = 'bottom' if res > 0 else 'top'
        offset = 3 if res > 0 else -3
        ax.annotate(f'{res:,.0f}k', (x[i], res),
                    textcoords='offset points', xytext=(0, offset),
                    ha='center', va=va, fontsize=8, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=10)
    ax.set_ylabel("Residual = Obs − Pred ('000 HL)", fontsize=12)
    ax.set_title('Stage 1 OOS: Monthly Portfolio Residuals\n'
                 'Positive = model under-predicts  |  Negative = over-predicts',
                 fontsize=13)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f'{v:,.0f}'))
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, 'plot_portfolio_residual.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  Saved: {path}")


# ═════════════════════════════════════════════════════════════════
# PLOT 5: TOP & BOTTOM SKU PERFORMANCE (WMAPE)
# ═════════════════════════════════════════════════════════════════

def plot_sku_wmape_distribution(sku: pd.DataFrame, output_dir: str = OUTPUT_DIR):
    """
    Horizontal bar chart showing SKU-level WMAPE (sorted),
    colored by performance tier.
    """
    sku_sorted = sku.sort_values('wmape', ascending=True).copy()

    fig, ax = plt.subplots(figsize=(12, 10))

    colors = []
    for w in sku_sorted['wmape']:
        if w < 10:
            colors.append('forestgreen')
        elif w < 15:
            colors.append('steelblue')
        elif w < 20:
            colors.append('goldenrod')
        else:
            colors.append('indianred')

    # Short SKU names
    short_names = [n.replace('castle double malt', 'CDM')
                    .replace('castle milk stout', 'CMS')
                    .replace('castle lite', 'CLite')
                    .replace('castle lager', 'CLager')
                    .replace('carling black label', 'CBL')
                    .replace('hansa pilsner', 'Hansa')
                    .replace('lion lager', 'Lion')
                    .replace('corona', 'Corona')
                    .replace('stella artois', 'Stella')
                   for n in sku_sorted['sku_name']]

    # Mark innovation SKUs
    labels = []
    for name, is_inno in zip(short_names, sku_sorted['is_innovation']):
        labels.append(f"★ {name}" if is_inno else name)

    bars = ax.barh(range(len(labels)), sku_sorted['wmape'].values,
                   color=colors, edgecolor='gray', alpha=0.85)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)

    # Threshold lines
    ax.axvline(x=10, color='forestgreen', linestyle='--', linewidth=1, alpha=0.6)
    ax.axvline(x=15, color='steelblue', linestyle='--', linewidth=1, alpha=0.6)
    ax.axvline(x=20, color='goldenrod', linestyle='--', linewidth=1, alpha=0.6)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='forestgreen', label='< 10% (excellent)'),
        Patch(facecolor='steelblue', label='10–15% (good)'),
        Patch(facecolor='goldenrod', label='15–20% (acceptable)'),
        Patch(facecolor='indianred', label='> 20% (needs review)'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)

    ax.set_xlabel('WMAPE (%)', fontsize=12)
    ax.set_title('Stage 1 OOS: Per-SKU WMAPE Distribution\n'
                 '★ = Innovation SKU  |  Train ≤ Dec 2024, OOS: Jan–Dec 2025',
                 fontsize=12)
    ax.grid(True, axis='x', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, 'plot_sku_wmape_distribution.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  Saved: {path}")


# ═════════════════════════════════════════════════════════════════
# SUMMARY REPORT
# ═════════════════════════════════════════════════════════════════

def generate_report(portfolio: pd.DataFrame, sku: pd.DataFrame,
                    brand: pd.DataFrame, summary: pd.DataFrame,
                    output_dir: str = OUTPUT_DIR):
    """Generate text summary report."""
    observed = portfolio['observed_vol'].values
    predicted = portfolio['predicted_vol'].values
    residual = observed - predicted

    wmape = float(np.sum(np.abs(residual)) / np.sum(np.abs(observed))) * 100
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((observed - observed.mean())**2))
    r2 = 1.0 - ss_res / ss_tot
    bias = float(predicted.sum() - observed.sum())
    total_obs = float(observed.sum())
    total_pred = float(predicted.sum())

    lines = []
    lines.append("=" * 72)
    lines.append("  STAGE 1 OOS VALIDATION REPORT — v7 Joint Hierarchical Model")
    lines.append("=" * 72)
    lines.append(f"\n  Training: Jan 2020 – Dec 2024 (60 months)")
    lines.append(f"  OOS:      Jan 2025 – Dec 2025 (12 months)")
    lines.append(f"  SKUs:     {len(sku)} ({sku['is_innovation'].sum()} innovation, "
                 f"{(~sku['is_innovation']).sum()} existing)")

    lines.append(f"\n{'─' * 72}")
    lines.append("  PORTFOLIO-LEVEL METRICS")
    lines.append(f"{'─' * 72}")
    lines.append(f"  Total Observed:    {total_obs:>14,.0f} HL")
    lines.append(f"  Total Predicted:   {total_pred:>14,.0f} HL")
    lines.append(f"  Bias:              {bias:>14,.0f} HL ({bias/total_obs*100:+.2f}%)")
    lines.append(f"  WMAPE:             {wmape:>14.2f}%")
    lines.append(f"  R²:                {r2:>14.4f}")

    lines.append(f"\n{'─' * 72}")
    lines.append("  BRAND-LEVEL SUMMARY")
    lines.append(f"{'─' * 72}")
    lines.append(f"  {'Brand':<25s} {'WMAPE':>8s} {'Adj R²':>8s} {'Bias (HL)':>12s}")
    lines.append(f"  {'─' * 55}")
    for _, row in brand.sort_values('wmape').iterrows():
        lines.append(f"  {row['brand']:<25s} {row['wmape']:>7.1f}% "
                     f"{row['adj_r2']:>8.3f} {row['bias']:>12,.0f}")

    lines.append(f"\n{'─' * 72}")
    lines.append("  SKU-LEVEL DISTRIBUTION")
    lines.append(f"{'─' * 72}")
    n_lt_10 = (sku['wmape'] < 10).sum()
    n_lt_15 = (sku['wmape'] < 15).sum()
    n_lt_20 = (sku['wmape'] < 20).sum()
    n_total = len(sku)
    lines.append(f"  WMAPE < 10%:  {n_lt_10}/{n_total} SKUs ({n_lt_10/n_total*100:.0f}%)")
    lines.append(f"  WMAPE < 15%:  {n_lt_15}/{n_total} SKUs ({n_lt_15/n_total*100:.0f}%)")
    lines.append(f"  WMAPE < 20%:  {n_lt_20}/{n_total} SKUs ({n_lt_20/n_total*100:.0f}%)")
    lines.append(f"  Median WMAPE: {sku['wmape'].median():.1f}%")
    lines.append(f"  Mean WMAPE:   {sku['wmape'].mean():.1f}%")

    # Innovation vs existing
    inno_sku = sku[sku['is_innovation'] == True]
    exist_sku = sku[sku['is_innovation'] == False]
    lines.append(f"\n  Innovation SKUs (n={len(inno_sku)}): "
                 f"median WMAPE = {inno_sku['wmape'].median():.1f}%")
    lines.append(f"  Existing SKUs  (n={len(exist_sku)}): "
                 f"median WMAPE = {exist_sku['wmape'].median():.1f}%")

    # Innovation SKU detail
    if len(inno_sku) > 0:
        lines.append(f"\n  Innovation SKU Detail:")
        lines.append(f"  {'SKU':<40s} {'WMAPE':>8s} {'Adj R²':>8s}")
        lines.append(f"  {'─' * 58}")
        for _, row in inno_sku.sort_values('wmape').iterrows():
            lines.append(f"  {row['sku_name']:<40s} {row['wmape']:>7.1f}% "
                         f"{row['adj_r2']:>8.3f}")

    # Top 5 / Bottom 5
    lines.append(f"\n  Top 5 SKUs (lowest WMAPE):")
    for _, row in sku.nsmallest(5, 'wmape').iterrows():
        inno_tag = " [INNO]" if row['is_innovation'] else ""
        lines.append(f"    {row['sku_name']:<40s}  WMAPE={row['wmape']:.1f}%{inno_tag}")

    lines.append(f"\n  Bottom 5 SKUs (highest WMAPE):")
    for _, row in sku.nlargest(5, 'wmape').iterrows():
        inno_tag = " [INNO]" if row['is_innovation'] else ""
        lines.append(f"    {row['sku_name']:<40s}  WMAPE={row['wmape']:.1f}%{inno_tag}")

    lines.append(f"\n{'═' * 72}")
    lines.append("  END OF REPORT")
    lines.append(f"{'═' * 72}")

    report_text = '\n'.join(lines)
    path = os.path.join(output_dir, 'stage1_oos_report.txt')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(report_text)

    logger.info(f"  Report saved: {path}")
    print(report_text)
    return report_text


# ═════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════

def main():
    """Generate all Stage 1 OOS validation plots and report."""
    logger.info("=" * 70)
    logger.info("STAGE 1 OOS VALIDATION — PLOTS & REPORT")
    logger.info("=" * 70)

    portfolio, sku, brand, summary = load_oos_data()

    logger.info(f"  Loaded: {len(sku)} SKUs, {len(portfolio)} months, "
                f"{len(brand)} brands")

    # Compute training predictions from fold_1 traces
    train_portfolio = None
    if os.path.isdir(FOLD1_TRACE_DIR):
        try:
            train_portfolio = compute_train_portfolio_predictions(train_start_ym=202001)
        except Exception as e:
            logger.warning(f"  Could not compute train predictions: {e}")
            train_portfolio = None

    logger.info("\n--- Generating Plots ---")
    plot_portfolio_time_series(portfolio, summary, train_portfolio=train_portfolio)
    plot_brand_wmape(brand)
    plot_sku_scatter(sku)
    plot_portfolio_residual(portfolio)
    plot_sku_wmape_distribution(sku)

    logger.info("\n--- Generating Report ---")
    generate_report(portfolio, sku, brand, summary)

    logger.info("\n" + "=" * 70)
    logger.info("ALL DONE — Stage 1 OOS Plots Complete")
    logger.info(f"Outputs in: {OUTPUT_DIR}/")
    logger.info("=" * 70)


if __name__ == '__main__':
    main()
