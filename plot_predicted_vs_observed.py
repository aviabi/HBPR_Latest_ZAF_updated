"""
Predicted vs Observed — Full portfolio time series (Jan 2020 – Dec 2025).
Generates monthly portfolio-level plot showing model fit across all phases.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os
import logging

from inno_impact_preprocessing import prepare_joint_data, DATA_FILE
from inno_impact_incrementality import load_trace, extract_posterior_arrays, predict_sku

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def compute_full_period_predictions(data_path=DATA_FILE,
                                     trace_dir='model_artifacts/traces'):
    """Compute monthly portfolio observed vs predicted for entire time series."""
    joint_data = prepare_joint_data(data_path)
    sku_list = joint_data['sku_list']
    sku_data_all = joint_data['sku_data']

    monthly_rows = []

    for sku_name in sku_list:
        try:
            trace = load_trace(sku_name, trace_dir)
            params = extract_posterior_arrays(trace)
        except Exception as e:
            logger.warning(f"  Skipping {sku_name}: {e}")
            continue

        sd = sku_data_all[sku_name]
        year_months = sd['year_months']

        # Factual prediction (no iterative lag — use data's actual lag)
        pred = predict_sku(sd, params, zero_innovation=False, iterative_cf_lag=False)

        observed_vol = np.exp(sd['y']) - 1
        predicted_vol = pred['y_vol_point']

        for i, ym in enumerate(year_months):
            monthly_rows.append({
                'sku_name': sku_name,
                'year_month': int(ym),
                'is_innovation': sd['is_innovation'],
                'observed_vol': float(observed_vol[i]),
                'predicted_vol': float(predicted_vol[i]),
            })

    df = pd.DataFrame(monthly_rows)
    return df


def plot_predicted_vs_observed(df, output_dir='model_artifacts'):
    """Plot portfolio-level predicted vs observed time series."""
    os.makedirs(output_dir, exist_ok=True)

    # Aggregate to portfolio monthly
    portfolio = df.groupby('year_month').agg(
        observed=('observed_vol', 'sum'),
        predicted=('predicted_vol', 'sum'),
        n_skus=('sku_name', 'nunique'),
    ).reset_index()

    portfolio['date_label'] = portfolio['year_month'].astype(str).str[:4] + '-' + portfolio['year_month'].astype(str).str[4:]

    # Compute overall metrics
    obs_all = portfolio['observed'].sum()
    pred_all = portfolio['predicted'].sum()
    wmape_all = (portfolio['observed'] - portfolio['predicted']).abs().sum() / obs_all * 100
    ss_res = ((portfolio['observed'] - portfolio['predicted']) ** 2).sum()
    ss_tot = ((portfolio['observed'] - portfolio['observed'].mean()) ** 2).sum()
    r2_all = 1 - ss_res / ss_tot

    # ─── Figure: single panel ───
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    x = range(len(portfolio))

    ax.plot(x, portfolio['observed'] / 1e6, color='#1f77b4', linewidth=2,
            marker='o', markersize=4, label='Observed', zorder=3)
    ax.plot(x, portfolio['predicted'] / 1e6, color='#ff7f0e', linewidth=2,
            marker='s', markersize=3, label='Predicted', linestyle='--', zorder=3)

    # Shade analysis year (2025)
    analysis_start_idx = portfolio[portfolio['year_month'] >= 202501].index[0] - portfolio.index[0]
    ax.axvspan(analysis_start_idx, len(portfolio) - 1, alpha=0.08, color='#2196F3', label='Analysis Year (2025)')

    ax.set_ylabel('Portfolio Volume (M HL)', fontsize=12)
    ax.set_xlabel('Month', fontsize=11)
    ax.set_title('Predicted vs Observed — Full Portfolio (Jan 2020 – Dec 2025)',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(True, alpha=0.25, color='#cccccc')

    # Annotate WMAPE and R² on the plot
    ax.text(0.98, 0.05, f'WMAPE = {wmape_all:.2f}%  |  R² = {r2_all:.4f}',
            transform=ax.transAxes, fontsize=11, ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#f0f0f0', edgecolor='#cccccc'))

    # X-axis labels (every 6 months)
    tick_positions = list(range(0, len(portfolio), 6))
    tick_labels = [portfolio.iloc[i]['date_label'] for i in tick_positions]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=9)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'stage1_plot.png')
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    logger.info(f"Plot saved: {output_path}")

    # ─── Summary stats ───
    print(f"\n{'='*60}")
    print(f"PREDICTED vs OBSERVED — PORTFOLIO SUMMARY")
    print(f"{'='*60}")

    obs_all = portfolio['observed'].sum()
    pred_all = portfolio['predicted'].sum()
    wmape_all = (portfolio['observed'] - portfolio['predicted']).abs().sum() / obs_all * 100
    ss_res = ((portfolio['observed'] - portfolio['predicted']) ** 2).sum()
    ss_tot = ((portfolio['observed'] - portfolio['observed'].mean()) ** 2).sum()
    r2 = 1 - ss_res / ss_tot
    print(f"\n  OVERALL ({len(portfolio)} months):")
    print(f"    WMAPE:     {wmape_all:.2f}%")
    print(f"    R²:        {r2:.4f}")
    print(f"    Bias:      {(pred_all - obs_all)/obs_all*100:+.2f}%")
    print(f"    Obs total: {obs_all/1e6:.2f}M HL")
    print(f"    Pred total:{pred_all/1e6:.2f}M HL")

    return portfolio


def plot_stage2_predicted_vs_observed(output_dir='model_artifacts'):
    """Plot second-stage observed vs predicted lift for the full analysis year (2025)."""
    predictions_path = os.path.join(output_dir, 'second_stage_oos', 'monthly_predictions.csv')
    df = pd.read_csv(predictions_path)

    # Use full-sample predictions (model trained on all 12 months)
    observed = df['observed_lift_hl']
    predicted = df['predicted_full_sample_hl']

    # Compute metrics
    wmape = (observed - predicted).abs().sum() / observed.abs().sum() * 100
    ss_res = ((observed - predicted) ** 2).sum()
    ss_tot = ((observed - observed.mean()) ** 2).sum()
    r2 = 1 - ss_res / ss_tot

    # Plot
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    x = range(len(df))
    date_labels = df['year_month'].astype(str).str[:4] + '-' + df['year_month'].astype(str).str[4:]

    ax.plot(x, observed, color='#1f77b4', linewidth=2,
            marker='o', markersize=5, label='Observed Lift (HL)', zorder=3)
    ax.plot(x, predicted, color='#ff7f0e', linewidth=2,
            marker='s', markersize=4, label='Predicted Lift (HL)', linestyle='--', zorder=3)

    ax.set_ylabel('Innovation Lift (HL)', fontsize=12)
    ax.set_xlabel('Month', fontsize=11)
    ax.set_title('Stage 2 — Predicted vs Observed Innovation Lift (Full Year 2025)',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(True, alpha=0.25, color='#cccccc')

    # Annotate WMAPE and R²
    ax.text(0.98, 0.05, f'WMAPE = {wmape:.2f}%  |  R² = {r2:.4f}',
            transform=ax.transAxes, fontsize=11, ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#f0f0f0', edgecolor='#cccccc'))

    ax.set_xticks(list(x))
    ax.set_xticklabels(date_labels, rotation=45, ha='right', fontsize=9)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'stage2_plot.png')
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    logger.info(f"Plot saved: {output_path}")

    # Summary
    obs_total = observed.sum()
    pred_total = predicted.sum()
    print(f"\n{'='*60}")
    print(f"STAGE 2 — PREDICTED vs OBSERVED LIFT (FULL YEAR 2025)")
    print(f"{'='*60}")
    print(f"  Months:     {len(df)}")
    print(f"  WMAPE:      {wmape:.2f}%")
    print(f"  R²:         {r2:.4f}")
    print(f"  Bias:       {(pred_total - obs_total)/obs_total*100:+.2f}%")
    print(f"  Obs total:  {obs_total:,.0f} HL")
    print(f"  Pred total: {pred_total:,.0f} HL")


if __name__ == '__main__':
    logger.info("Computing full-period predictions...")
    df = compute_full_period_predictions()
    portfolio = plot_predicted_vs_observed(df)
    plot_stage2_predicted_vs_observed()
