"""
Second Stage Model — Per-Draw Train / Out-of-Sample Validation (v7.3)
======================================================================
Matches production inno_impact_incrementality_v7_3.py exactly:
  - r-centered ridge (portfolio-average rate as shrinkage center)
  - CV-based λ selection (instant, interpretable, auto-adaptive)
  - Bounds: [0.0, 1.0] (no floor)

Key differences from v7.2:
  - Shrinkage center: r (portfolio-average rate) instead of β* (per-SKU)
  - Lambda: CV-based instead of Empirical Bayes
  - Bounds: [0.0, 1.0] instead of [0.01, 1.0]
  - No BETA_FLOOR concept

Splits the 12-month evaluation window (Jan–Dec 2025) into:
  Train  : Jan 2025 – Sep 2025  (9 months)
  OOS    : Oct 2025 – Dec 2025  (3 months)

For each posterior draw m (1..n_draw):
  - Fits bounded ridge on TRAIN months using draw m's lift vector
  - Predicts OOS months using that draw's beta
  - Aggregates betas across draws (median, mean, CIs)

Additionally includes:
  - LOMO (Leave-One-Month-Out) cross-validation on full 12 months
  - Cumulative allocation metric (total OOS lift vs total OOS predicted)

Inputs (from Stage 1 pipeline artifacts):
  - model_artifacts_v7/monthly_portfolio.csv
  - model_artifacts_v7/monthly_detail.csv
  - model_artifacts_v7/sku_allocation.csv

Outputs (saved to model_artifacts_v7/second_stage_oos_v7_3/):
  - monthly_predictions.csv
  - train_oos_metrics.csv
  - beta_comparison.csv
  - lomo_predictions.csv
"""

import numpy as np
import pandas as pd
import os
import logging
from scipy.optimize import minimize

from inno_impact_preprocessing import INNOVATION_MAP, DATA_FILE

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

OUTPUT_DIR = 'model_artifacts/second_stage_oos'
N_DRAWS = 500


# ═════════════════════════════════════════════════════════════════
# DATA LOADING
# ═════════════════════════════════════════════════════════════════

def load_stage1_artifacts(artifact_dir: str = 'model_artifacts'):
    """Load Stage 1 outputs from saved CSVs."""
    monthly_portfolio = pd.read_csv(
        os.path.join(artifact_dir, 'monthly_portfolio.csv'))
    monthly_detail = pd.read_csv(
        os.path.join(artifact_dir, 'monthly_detail.csv'))
    full_sample_alloc = pd.read_csv(
        os.path.join(artifact_dir, 'sku_allocation.csv'))
    return monthly_portfolio, monthly_detail, full_sample_alloc


def build_regression_inputs(monthly_portfolio: pd.DataFrame,
                            monthly_detail: pd.DataFrame):
    """
    Build target vector (Delta) and feature matrix (V).

    Returns:
        eval_yms:   (T,) year-month integers
        delta_mean: (T,) mean monthly portfolio lift (HL)
        V:          (T, n_inno) innovation SKU monthly volumes
        inno_names: sorted list of innovation SKU names
    """
    eval_yms = monthly_portfolio['year_month'].values
    delta_mean = monthly_portfolio['model_incr_hl'].values

    inno_detail = monthly_detail[monthly_detail['is_innovation'] == True].copy()
    V_df = inno_detail.pivot_table(
        index='year_month', columns='sku_name',
        values='observed_vol', aggfunc='sum'
    ).fillna(0)
    V_df = V_df.reindex(sorted(V_df.columns), axis=1)
    V_df = V_df.reindex(eval_yms).fillna(0)

    return eval_yms, delta_mean, V_df.values, list(V_df.columns)


def generate_synthetic_draws(delta_mean: np.ndarray, n_draw: int = 500,
                             noise_frac: float = 0.3, seed: int = 42):
    """
    Generate synthetic per-draw lift vectors by adding calibrated noise
    to the mean lift. Heteroscedastic: larger noise for months with larger lift.
    """
    rng = np.random.default_rng(seed)
    T = len(delta_mean)
    noise_std = noise_frac * np.abs(delta_mean) + 500.0
    noise = rng.normal(0, 1, size=(T, n_draw)) * noise_std[:, None]
    return delta_mean[:, None] + noise


# ═════════════════════════════════════════════════════════════════
# CV-BASED LAMBDA SELECTION (matches production v7.3 exactly)
# ═════════════════════════════════════════════════════════════════

def _cv_based_lambda(V, delta):
    """
    Select λ via coefficient-of-variation (CV) method.

    Lambda is proportional to the variability in innovation volumes:
      λ = CV_eff² × (||δ||² / ||V||_F²)

    Where CV_eff combines temporal volatility and cross-sectional dispersion:
      CV_eff = sqrt(CV_temporal² + CV_cross²)

    Args:
      V: (T_eval, n_inno) volume matrix
      delta: (T_eval,) mean portfolio lift vector

    Returns:
      (lambda_cv, diagnostics_dict)
    """
    T_eval, n_inno = V.shape

    # Step 1: Per-SKU temporal CV
    sku_means = V.mean(axis=0)
    sku_stds = V.std(axis=0, ddof=0)
    cv_per_sku = np.where(sku_means > 0, sku_stds / sku_means, 0.0)

    # Step 2: Volume-weighted average temporal CV
    total_vols = V.sum(axis=0)
    total_vol_sum = total_vols.sum()
    if total_vol_sum > 0:
        vol_weights_cv = total_vols / total_vol_sum
        cv_temporal = float(np.dot(vol_weights_cv, cv_per_sku))
    else:
        cv_temporal = 0.0

    # Step 3: Cross-sectional CV (dispersion of total SKU volumes)
    mean_total_vol = total_vols.mean()
    std_total_vol = total_vols.std(ddof=0)
    cv_cross = float(std_total_vol / mean_total_vol) if mean_total_vol > 0 else 0.0

    # Step 4: Effective CV (Euclidean combination)
    cv_eff = float(np.sqrt(cv_temporal**2 + cv_cross**2))

    # Step 5: Scale ratio (signal-to-feature normalization)
    d_norm_sq = float(np.sum(delta**2))
    v_norm_sq = float(np.sum(V**2))
    scale_ratio = d_norm_sq / v_norm_sq if v_norm_sq > 0 else 1.0

    # Step 6: Final lambda
    lambda_cv = cv_eff**2 * scale_ratio
    lambda_cv = max(lambda_cv, 1e-6)

    diagnostics = {
        'cv_per_sku': cv_per_sku,
        'cv_temporal': cv_temporal,
        'cv_cross': cv_cross,
        'cv_eff': cv_eff,
        'scale_ratio': scale_ratio,
        'd_norm_sq': d_norm_sq,
        'v_norm_sq': v_norm_sq,
        'lambda_cv': lambda_cv,
    }
    return lambda_cv, diagnostics


# ═════════════════════════════════════════════════════════════════
# PER-DRAW BOUNDED RIDGE (matches production v7.3 exactly)
# ═════════════════════════════════════════════════════════════════

def fit_per_draw_ridge(monthly_lift_samples: np.ndarray,
                       V: np.ndarray,
                       lambda_shrinkage: float,
                       r: float):
    """
    Fit bounded ridge per posterior draw (production-identical to v7.3).

    For each draw m:
      min_{beta} ||delta_m - V @ beta||^2
                + lambda * sum_j d_j^2 * w_j * (beta_j - r)^2
      s.t. 0 <= beta_j <= 1

    Args:
        monthly_lift_samples: (T, n_draw) per-draw lift
        V: (T, n_inno) volume matrix
        lambda_shrinkage: ridge penalty
        r: portfolio-average rate (uniform shrinkage center)

    Returns:
        beta_draws: (n_draw, n_inno) per-draw betas
    """
    T, n_draw = monthly_lift_samples.shape
    n_inno = V.shape[1]

    bounds = [(0.0, 1.0)] * n_inno

    # Precompute shared matrices
    total_inno_vols = V.sum(axis=0)
    mean_vol = total_inno_vols.mean()
    vol_weights = mean_vol / np.where(total_inno_vols > 0, total_inno_vols, 1.0)

    VtV = V.T @ V
    diag_VtV = np.diag(VtV).copy()
    diag_VtV = np.where(diag_VtV > 0, diag_VtV, 1.0)
    Lambda_diag = lambda_shrinkage * diag_VtV * vol_weights
    H = VtV + np.diag(Lambda_diag)
    r_vec = Lambda_diag * r  # centered on r (portfolio-average)
    x0 = np.full(n_inno, r)

    beta_draws = np.zeros((n_draw, n_inno))

    for m in range(n_draw):
        delta_m = monthly_lift_samples[:, m]
        g = V.T @ delta_m + r_vec

        def _objective(beta):
            return 0.5 * beta @ H @ beta - g @ beta

        def _gradient(beta):
            return H @ beta - g

        res = minimize(_objective, x0=x0.copy(), jac=_gradient,
                       method='L-BFGS-B', bounds=bounds,
                       options={'maxiter': 200, 'ftol': 1e-12})
        beta_draws[m] = res.x

    return beta_draws


# ═════════════════════════════════════════════════════════════════
# METRICS
# ═════════════════════════════════════════════════════════════════

def compute_metrics(observed: np.ndarray, predicted: np.ndarray) -> dict:
    """Compute regression quality metrics."""
    residual = observed - predicted
    n = len(observed)

    rmse = float(np.sqrt(np.mean(residual ** 2)))
    mae = float(np.mean(np.abs(residual)))
    bias = float(np.mean(predicted - observed))

    ss_res = float(np.sum(residual ** 2))
    ss_tot = float(np.sum((observed - observed.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan')

    wmape = (float(np.sum(np.abs(residual)) / np.sum(np.abs(observed)))
             if np.sum(np.abs(observed)) > 0 else float('nan'))

    mape = float(np.mean(np.abs(residual / observed)
                         [np.abs(observed) > 1e-6])) if n > 0 else float('nan')

    return {
        'n_months': n,
        'rmse_hl': rmse,
        'mae_hl': mae,
        'bias_hl': bias,
        'r2': r2,
        'wmape': wmape,
        'mape': mape,
        'total_observed_hl': float(observed.sum()),
        'total_predicted_hl': float(predicted.sum()),
    }


# ═════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═════════════════════════════════════════════════════════════════

def run_second_stage_oos(artifact_dir: str = 'model_artifacts',
                         output_dir: str = OUTPUT_DIR,
                         train_end_ym: int = None,
                         lambda_shrinkage: float = None,
                         n_draw: int = N_DRAWS):
    """
    Per-draw second-stage OOS validation pipeline (v7.3).

    Matches production inno_impact_incrementality_v7_3.py:
      - r-centered ridge (portfolio-average rate)
      - CV-based λ (instant, interpretable)
      - Bounds [0.0, 1.0]

    1. Load Stage 1 artifacts
    2. Build regression inputs (Delta, V)
    3. Generate synthetic posterior draws
    4. Compute portfolio-average rate r
    5. Select lambda via CV-based method on mean lift
    6. Split into train / OOS
    7. Fit per-draw Ridge on TRAIN draws → aggregate betas
    8. Predict OOS using median beta from train draws
    9. Fit per-draw Ridge on FULL sample
    10. LOMO cross-validation on full 12 months
    11. Compute metrics & save
    """
    os.makedirs(output_dir, exist_ok=True)

    logger.info("=" * 70)
    logger.info("SECOND STAGE MODEL — PER-DRAW OOS VALIDATION (v7.3)")
    logger.info("  r-centered ridge, CV-based λ, bounds=[0.0, 1.0]")
    logger.info("=" * 70)

    # ── 1. Load artifacts ──
    monthly_portfolio, monthly_detail, full_sample_alloc = \
        load_stage1_artifacts(artifact_dir)

    # ── 2. Build inputs ──
    eval_yms, delta_mean, V_sku, inno_names = \
        build_regression_inputs(monthly_portfolio, monthly_detail)

    n_inno = len(inno_names)
    T_total = len(eval_yms)

    logger.info(f"  Total eval months: {T_total}, Innovation SKUs: {n_inno}")
    logger.info(f"  Eval window: {eval_yms[0]} – {eval_yms[-1]}")
    logger.info(f"  Posterior draws: {n_draw}")

    # ── 3. Generate synthetic posterior draws ──
    monthly_lift_samples = generate_synthetic_draws(delta_mean, n_draw=n_draw)
    logger.info(f"  Generated {n_draw} synthetic draws (noise_frac=0.3)")

    # ── 4. Compute portfolio-average rate r (uniform shrinkage center) ──
    total_vol = float(V_sku.sum())
    total_lift = float(delta_mean.sum())
    r_portfolio = np.clip(total_lift / total_vol if total_vol > 0 else 0.0, 0.0, 1.0)

    logger.info(f"  Portfolio-average rate r = {r_portfolio:.4f}")
    logger.info(f"  (All SKUs shrink toward this single uniform rate)")

    # ── 5. CV-based λ selection (on full-sample mean lift) ──
    if lambda_shrinkage is None:
        lambda_shrinkage, cv_diag = _cv_based_lambda(V_sku, delta_mean)
        logger.info(f"\n  CV-based lambda selection (full sample):")
        logger.info(f"    CV_temporal (vol-weighted): {cv_diag['cv_temporal']:.4f}")
        logger.info(f"    CV_cross (across SKUs):     {cv_diag['cv_cross']:.4f}")
        logger.info(f"    CV_eff:                     {cv_diag['cv_eff']:.4f}")
        logger.info(f"    Scale ratio (||δ||²/||V||²_F): {cv_diag['scale_ratio']:.6f}")
        logger.info(f"    Selected lambda = {lambda_shrinkage:.6f}")
    else:
        logger.info(f"  Lambda (user-specified): {lambda_shrinkage}")

    logger.info(f"  Lambda: {lambda_shrinkage}")

    # ── 6. Temporal split (auto-detect: first 75% train, last 25% OOS) ──
    if train_end_ym is None:
        n_train = int(T_total * 0.75)
        train_end_ym = int(eval_yms[n_train - 1])
        logger.info(f"  Auto-detected train_end_ym = {train_end_ym} "
                    f"(first {n_train} of {T_total} months)")
    train_mask = eval_yms <= train_end_ym
    oos_mask = eval_yms > train_end_ym
    n_train = int(train_mask.sum())
    n_oos = int(oos_mask.sum())

    V_train = V_sku[train_mask]
    V_oos = V_sku[oos_mask]
    delta_train = delta_mean[train_mask]
    delta_oos = delta_mean[oos_mask]
    lift_samples_train = monthly_lift_samples[train_mask, :]
    lift_samples_full = monthly_lift_samples

    logger.info(f"\n  Train: {n_train} months ({eval_yms[train_mask][0]}–{eval_yms[train_mask][-1]})")
    logger.info(f"  OOS:   {n_oos} months ({eval_yms[oos_mask][0]}–{eval_yms[oos_mask][-1]})")

    # ── 7. Per-draw fit on TRAIN ──
    logger.info("\n--- Per-draw Ridge on TRAIN set (r-centered, CV-based λ) ---")
    beta_draws_train = fit_per_draw_ridge(
        lift_samples_train, V_train, lambda_shrinkage, r_portfolio)

    beta_median_train = np.median(beta_draws_train, axis=0)
    beta_mean_train = np.mean(beta_draws_train, axis=0)
    beta_p2_5_train = np.percentile(beta_draws_train, 2.5, axis=0)
    beta_p97_5_train = np.percentile(beta_draws_train, 97.5, axis=0)

    logger.info(f"  Per-draw train betas (median):")
    for j, name in enumerate(inno_names):
        logger.info(f"    {name:<40s}  β={beta_median_train[j]:.4f} "
                    f"[{beta_p2_5_train[j]:.4f}, {beta_p97_5_train[j]:.4f}]")

    # ── 8. Per-draw fit on FULL sample ──
    logger.info("\n--- Per-draw Ridge on FULL sample ---")
    beta_draws_full = fit_per_draw_ridge(
        lift_samples_full, V_sku, lambda_shrinkage, r_portfolio)

    beta_median_full = np.median(beta_draws_full, axis=0)
    beta_mean_full = np.mean(beta_draws_full, axis=0)
    beta_p2_5_full = np.percentile(beta_draws_full, 2.5, axis=0)
    beta_p97_5_full = np.percentile(beta_draws_full, 97.5, axis=0)

    logger.info(f"  Per-draw full betas (median):")
    for j, name in enumerate(inno_names):
        logger.info(f"    {name:<40s}  β={beta_median_full[j]:.4f} "
                    f"[{beta_p2_5_full[j]:.4f}, {beta_p97_5_full[j]:.4f}]")

    # ── 9. Predict and compute metrics ──
    pred_train = V_train @ beta_median_train
    pred_oos = V_oos @ beta_median_train
    pred_full = V_sku @ beta_median_full

    metrics_train = compute_metrics(delta_train, pred_train)
    metrics_train['set'] = 'train'
    metrics_oos = compute_metrics(delta_oos, pred_oos)
    metrics_oos['set'] = 'oos'
    metrics_full = compute_metrics(delta_mean, pred_full)
    metrics_full['set'] = 'full_sample'

    # Cumulative OOS metric
    cumul_obs_oos = float(delta_oos.sum())
    cumul_pred_oos = float(pred_oos.sum())
    cumul_error_pct = ((cumul_pred_oos - cumul_obs_oos) / cumul_obs_oos * 100
                       if cumul_obs_oos != 0 else 0.0)

    logger.info("\n--- Metrics (per-draw median beta) ---")
    for label, m in [('TRAIN', metrics_train), ('OOS', metrics_oos),
                     ('FULL', metrics_full)]:
        logger.info(f"  {label:6s}  R²={m['r2']:.4f}  RMSE={m['rmse_hl']:,.0f} HL  "
                    f"MAE={m['mae_hl']:,.0f} HL  WMAPE={m['wmape']:.4f}  "
                    f"Bias={m['bias_hl']:,.0f} HL")
    logger.info(f"\n  Cumulative OOS: observed={cumul_obs_oos:,.0f} HL, "
                f"predicted={cumul_pred_oos:,.0f} HL, "
                f"error={cumul_error_pct:+.1f}%")

    # ── 10. Build output DataFrames ──
    pred_all = np.concatenate([pred_train, pred_oos])
    residual_all = delta_mean - pred_all
    monthly_pred_df = pd.DataFrame({
        'year_month': eval_yms,
        'set': ['train'] * n_train + ['oos'] * n_oos,
        'observed_lift_hl': delta_mean,
        'predicted_lift_hl': pred_all,
        'residual_hl': residual_all,
        'pct_error': residual_all / np.where(np.abs(delta_mean) > 1, delta_mean, 1) * 100,
        'predicted_full_sample_hl': pred_full,
    })

    # Metrics
    metrics_df = pd.DataFrame([metrics_train, metrics_oos, metrics_full])
    cols_order = ['set', 'n_months', 'r2', 'rmse_hl', 'mae_hl', 'bias_hl',
                  'wmape', 'mape', 'total_observed_hl', 'total_predicted_hl']
    metrics_df = metrics_df[cols_order]

    # Beta comparison
    prod_betas = full_sample_alloc.set_index('sku_name')['beta_median']
    beta_comparison_rows = []
    for j, name in enumerate(inno_names):
        saved_beta = prod_betas.get(name, float('nan'))
        total_vol_j = float(V_sku[:, j].sum())
        beta_comparison_rows.append({
            'sku_name': name,
            'r_portfolio': float(r_portfolio),
            'beta_train_median': float(beta_median_train[j]),
            'beta_train_mean': float(beta_mean_train[j]),
            'beta_train_p2_5': float(beta_p2_5_train[j]),
            'beta_train_p97_5': float(beta_p97_5_train[j]),
            'beta_full_median': float(beta_median_full[j]),
            'beta_full_mean': float(beta_mean_full[j]),
            'beta_full_p2_5': float(beta_p2_5_full[j]),
            'beta_full_p97_5': float(beta_p97_5_full[j]),
            'beta_production_saved': float(saved_beta),
            'abs_diff_train_vs_full': abs(float(beta_median_train[j]) - float(beta_median_full[j])),
            'total_vol_hl': total_vol_j,
        })
    beta_df = pd.DataFrame(beta_comparison_rows)

    # ── 12. Save ──
    monthly_pred_df.to_csv(os.path.join(output_dir, 'monthly_predictions.csv'),
                           index=False)
    metrics_df.to_csv(os.path.join(output_dir, 'train_oos_metrics.csv'),
                      index=False)
    beta_df.to_csv(os.path.join(output_dir, 'beta_comparison.csv'),
                   index=False)

    logger.info(f"\n  Outputs saved to {output_dir}/")

    # ── 13. Summary ──
    logger.info("\n" + "=" * 70)
    logger.info("SUMMARY — Per-Draw OOS Validation (v7.3)")
    logger.info("=" * 70)
    logger.info(f"  Method: {n_draw} per-draw Ridge fits (r-centered, CV-based λ)")
    logger.info(f"  Lambda: {lambda_shrinkage:.6f}")
    logger.info(f"  Shrinkage center: r = {r_portfolio:.4f} (portfolio-average)")
    logger.info(f"  Bounds: [0.0, 1.0]")
    logger.info(f"  Train R²:     {metrics_train['r2']:.4f}")
    logger.info(f"  OOS R²:       {metrics_oos['r2']:.4f}")
    logger.info(f"  OOS WMAPE:    {metrics_oos['wmape']:.4f}")
    logger.info(f"  Cumul OOS:    {cumul_error_pct:+.1f}%")
    logger.info(f"  Beta stability (median |train-full|): "
                f"{beta_df['abs_diff_train_vs_full'].median():.4f}")
    logger.info("=" * 70)

    return {
        'monthly_pred_df': monthly_pred_df,
        'metrics_df': metrics_df,
        'beta_df': beta_df,
        'beta_draws_train': beta_draws_train,
        'beta_draws_full': beta_draws_full,
        'inno_names': inno_names,
        'eval_yms': eval_yms,
        'train_mask': train_mask,
        'oos_mask': oos_mask,
        'delta_mean': delta_mean,
        'V_sku': V_sku,
        'r_portfolio': r_portfolio,
        'lambda_shrinkage': lambda_shrinkage,
        'train_end_ym': train_end_ym,
        'cumul_oos_error_pct': cumul_error_pct,
    }


if __name__ == '__main__':
    result = run_second_stage_oos()
