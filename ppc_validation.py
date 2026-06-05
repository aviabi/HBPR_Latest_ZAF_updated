"""
Posterior Predictive Check (PPC) — South Africa (ZAF) Beer Portfolio
====================================================================
Uses the EXISTING per-SKU traces (no retraining needed).
For each SKU, generates posterior predictive draws manually:
  y_ppc[t,j] ~ StudentT(nu=5, mu[t,j], sigma_obs[j])
Then computes coverage and calibration metrics.

Does NOT modify any existing model files.

Output: _v3/oos_validation/
  ppc_sku_coverage.csv
  ppc_summary.csv
  ppc_coverage_plot.png
"""

import os
import numpy as np
import pandas as pd
import json
import time
import logging
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t as student_t

from inno_impact_preprocessing import (
    prepare_joint_data, INNOVATION_SKUS, DATA_FILE,
)
from inno_impact_incrementality import (
    load_trace, extract_posterior_arrays, predict_sku,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

NU_FIXED = 5.0  # Fixed degrees of freedom (same as model)


# ══════════════════════════════════════════════════════════════════
# PPC COMPUTATION
# ══════════════════════════════════════════════════════════════════

def run_ppc_for_sku(sku_name: str, sku_data: dict,
                    trace_dir: str = 'model_artifacts/traces',
                    n_ppc_draws: int = 500,
                    random_seed: int = 42) -> dict:
    """
    Run posterior predictive check for a single SKU.

    For each posterior sample j:
      1. Compute mu[t,j] using predict_sku
      2. Draw y_ppc[t,j] ~ StudentT(nu=5, mu[t,j], sigma_obs[j])
    Compare PPC distribution against observed y (log-volume).
    """
    trace = load_trace(sku_name, trace_dir)
    params = extract_posterior_arrays(trace)

    n_samples = params['n_samples']
    n_use = min(n_ppc_draws, n_samples)

    rng = np.random.RandomState(random_seed)
    idx = rng.choice(n_samples, n_use, replace=False)

    # Predict mu[t, j] for all selected samples
    pred = predict_sku(sku_data, params, zero_innovation=False,
                       iterative_cf_lag=True, sample_indices=idx)

    mu_samples = pred['y_pred_samples']  # (T, n_use) in log-volume space
    sigma_obs = params['sigma_obs'][idx]  # (n_use,)

    T = sku_data['n_obs']
    y_obs = sku_data['y']  # (T,) observed log-volume

    # Generate PPC draws: y_ppc[t,j] ~ StudentT(nu, mu[t,j], sigma_obs[j])
    y_ppc = np.zeros((T, n_use))
    for j in range(n_use):
        y_ppc[:, j] = student_t.rvs(
            df=NU_FIXED, loc=mu_samples[:, j], scale=sigma_obs[j],
            random_state=rng
        )

    # Coverage: fraction of time points where observed y falls within interval
    ppc_lo_2_5 = np.percentile(y_ppc, 2.5, axis=1)
    ppc_hi_97_5 = np.percentile(y_ppc, 97.5, axis=1)
    ppc_lo_10 = np.percentile(y_ppc, 10, axis=1)
    ppc_hi_90 = np.percentile(y_ppc, 90, axis=1)

    coverage_95 = float(np.mean((y_obs >= ppc_lo_2_5) & (y_obs <= ppc_hi_97_5)) * 100)
    coverage_80 = float(np.mean((y_obs >= ppc_lo_10) & (y_obs <= ppc_hi_90)) * 100)

    # Bias: mean(PPC mean - observed)
    ppc_mean = y_ppc.mean(axis=1)
    mean_bias = float((ppc_mean - y_obs).mean())

    # PPC p-values: fraction of PPC draws < observed (per time step)
    # Should be ~ Uniform(0,1) if model is well-calibrated
    p_values = np.mean(y_ppc < y_obs[:, None], axis=1)  # (T,)
    mean_p_value = float(p_values.mean())

    return {
        'sku_name': sku_name,
        'brand': sku_data['brand'],
        'is_innovation': sku_data['is_innovation'],
        'n_obs': T,
        'n_ppc_draws': n_use,
        'coverage_95': coverage_95,
        'coverage_80': coverage_80,
        'mean_bias_log': mean_bias,
        'mean_p_value': mean_p_value,
        'p_values': p_values,  # for plotting
    }


# ══════════════════════════════════════════════════════════════════
# PLOTTING
# ══════════════════════════════════════════════════════════════════

def plot_ppc(sku_results: list, output_path: str):
    """Plot 2×1: coverage histogram + p-value histogram."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    # Panel 1: Coverage histogram
    ax1 = axes[0]
    cov_95 = [r['coverage_95'] for r in sku_results]
    cov_80 = [r['coverage_80'] for r in sku_results]

    x = np.arange(len(sku_results))
    labels = [r['sku_name'][:20] for r in sku_results]

    ax1.barh(x - 0.15, cov_95, height=0.3, label='95% CI Coverage', alpha=0.8, color='steelblue')
    ax1.barh(x + 0.15, cov_80, height=0.3, label='80% CI Coverage', alpha=0.8, color='coral')
    ax1.axvline(95, color='steelblue', ls='--', alpha=0.5, label='Target 95%')
    ax1.axvline(80, color='coral', ls='--', alpha=0.5, label='Target 80%')
    ax1.set_yticks(x)
    ax1.set_yticklabels(labels, fontsize=7)
    ax1.set_xlabel('Coverage (%)')
    ax1.set_title('PPC Coverage by SKU')
    ax1.legend(fontsize=8, loc='lower right')
    ax1.set_xlim(0, 105)
    ax1.grid(axis='x', alpha=0.3)

    # Panel 2: P-value histogram (pooled across all SKUs)
    ax2 = axes[1]
    all_p = np.concatenate([r['p_values'] for r in sku_results])
    ax2.hist(all_p, bins=20, range=(0, 1), density=True, alpha=0.7,
             color='teal', edgecolor='white')
    ax2.axhline(1.0, color='red', ls='--', alpha=0.5, label='Uniform(0,1)')
    ax2.set_xlabel('PPC p-value')
    ax2.set_ylabel('Density')
    ax2.set_title('PPC p-value Distribution (should be ~uniform)')
    ax2.legend(fontsize=8)
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"  Saved plot: {output_path}")


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

def main(filepath: str = DATA_FILE,
         trace_dir: str = 'model_artifacts/traces',
         n_ppc_draws: int = 500):
    """Run posterior predictive checks on the full model."""
    output_dir = 'model_artifacts/oos_validation'
    os.makedirs(output_dir, exist_ok=True)

    logger.info("=" * 70)
    logger.info("  POSTERIOR PREDICTIVE CHECKS (PPC) — ZAF Beer Portfolio")
    logger.info("=" * 70)

    global_start = time.perf_counter()

    # Load full data (train_end_ym=202512 = production model)
    logger.info("  Loading full data...")
    joint_data = prepare_joint_data(filepath, train_end_ym=202512)
    sku_list = joint_data['sku_list']
    sku_data_all = joint_data['sku_data']

    logger.info(f"  SKUs: {len(sku_list)}, PPC draws: {n_ppc_draws}")

    # Run PPC for each SKU
    sku_results = []
    for i, sku_name in enumerate(sku_list):
        logger.info(f"  [{i+1}/{len(sku_list)}] {sku_name}")
        try:
            result = run_ppc_for_sku(
                sku_name, sku_data_all[sku_name],
                trace_dir=trace_dir, n_ppc_draws=n_ppc_draws,
                random_seed=42 + i
            )
            sku_results.append(result)
        except Exception as e:
            logger.warning(f"    Skipping {sku_name}: {e}")

    if not sku_results:
        logger.error("  No SKU PPC results computed. Exiting.")
        return

    # Build SKU-level DataFrame
    sku_rows = []
    for r in sku_results:
        sku_rows.append({
            'sku_name': r['sku_name'],
            'brand': r['brand'],
            'is_innovation': r['is_innovation'],
            'n_obs': r['n_obs'],
            'n_ppc_draws': r['n_ppc_draws'],
            'coverage_95': r['coverage_95'],
            'coverage_80': r['coverage_80'],
            'mean_bias_log': r['mean_bias_log'],
            'mean_p_value': r['mean_p_value'],
        })
    sku_df = pd.DataFrame(sku_rows)

    # Summary metrics
    mean_cov_95 = float(sku_df['coverage_95'].mean())
    mean_cov_80 = float(sku_df['coverage_80'].mean())
    pct_well_covered = float(((sku_df['coverage_95'] >= 85) & (sku_df['coverage_95'] <= 100)).mean() * 100)
    mean_bias = float(sku_df['mean_bias_log'].mean())

    # P-value uniformity check (Kolmogorov-Smirnov vs Uniform)
    all_p = np.concatenate([r['p_values'] for r in sku_results])
    from scipy.stats import kstest
    ks_stat, ks_pval = kstest(all_p, 'uniform')

    summary = {
        'n_skus': len(sku_df),
        'mean_coverage_95': mean_cov_95,
        'mean_coverage_80': mean_cov_80,
        'pct_skus_cov_85_100': pct_well_covered,
        'mean_bias_log': mean_bias,
        'pvalue_ks_stat': float(ks_stat),
        'pvalue_ks_pval': float(ks_pval),
        'n_ppc_draws': n_ppc_draws,
    }
    summary_df = pd.DataFrame([summary])

    # Save CSVs
    sku_df.to_csv(os.path.join(output_dir, 'ppc_sku_coverage.csv'), index=False)
    summary_df.to_csv(os.path.join(output_dir, 'ppc_summary.csv'), index=False)

    logger.info(f"\n  Saved: {output_dir}/ppc_sku_coverage.csv")
    logger.info(f"  Saved: {output_dir}/ppc_summary.csv")

    # Plot
    plot_ppc(sku_results, os.path.join(output_dir, 'ppc_coverage_plot.png'))

    # Print summary
    logger.info(f"\n{'='*70}")
    logger.info("  PPC SUMMARY")
    logger.info(f"{'='*70}")
    logger.info(f"  Mean 95% coverage: {mean_cov_95:.1f}% (target: ~95%)")
    logger.info(f"  Mean 80% coverage: {mean_cov_80:.1f}% (target: ~80%)")
    logger.info(f"  % SKUs with coverage ∈ [85%, 100%]: {pct_well_covered:.0f}%")
    logger.info(f"  Mean bias (log-scale): {mean_bias:.4f}")
    logger.info(f"  P-value KS test: stat={ks_stat:.3f}, p={ks_pval:.3f}")
    logger.info(f"    (p > 0.05 → p-values consistent with Uniform → good calibration)")

    elapsed = time.perf_counter() - global_start
    logger.info(f"\n  Total elapsed: {elapsed:.0f}s ({elapsed/60:.1f}min)")
    logger.info("=" * 70)


if __name__ == '__main__':
    main()
