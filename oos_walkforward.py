"""
OOS Walk-Forward Validation — South Africa (ZAF) Beer Portfolio
================================================================
Single-fold out-of-sample validation.

Fold:
  1) train ≤ (last_month - 12 months), OOS = last 12 months

Steps:
  1. Truncate data to training window
  2. Train the joint hierarchical model on truncated data
  3. Save per-SKU traces to fold-specific directory
  4. Prepare full data (scaled with training-period stats) for OOS prediction
  5. Predict each SKU over the OOS window
  6. Compute portfolio / brand / SKU metrics

Output: model_artifacts/oos_validation/
"""

import os
os.environ.setdefault("NUMBA_CACHE_DIR", r"C:\temp\numba_cache")
_mingw = r"C:\mingw64\bin"
if os.path.isdir(_mingw) and _mingw not in os.environ.get("PATH", ""):
    os.environ["PATH"] = os.environ.get("PATH", "") + ";" + _mingw

import numpy as np
import pandas as pd
import json
import time
import shutil
import logging
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from inno_impact_preprocessing import (
    load_data, engineer_features, compute_scaling_stats, scale_regressors,
    get_sku_data, build_brand_mapping, fourier_features,
    INNOVATION_SKUS, INNOVATION_MAP, INNOVATION_CODES, INNO_BRAND,
    FOURIER_K, FOURIER_PERIOD,
    N_SKU_CONT, N_BRAND_FEAT, N_INNO_SIGNAL, N_DUMMY, N_REGRESSORS, N_CONT,
    SKU_CONTINUOUS_REGRESSORS, X_COLS, CONTINUOUS_REGRESSORS, DATA_FILE,
)
import inno_impact_train
from inno_impact_train import fit_joint_model, save_per_sku_traces_from_joint
from inno_impact_incrementality import load_trace, extract_posterior_arrays, predict_sku

# Force nutpie sampler (override numpyro/default fallback)
inno_impact_train.NUTPIE_AVAILABLE = True
inno_impact_train.NUMPYRO_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════
# FOLD DEFINITIONS (auto-detected from data)
# ══════════════════════════════════════════════════════════════════

def _subtract_months(ym: int, n: int) -> int:
    """Subtract n months from a YYYYMM integer."""
    y, m = divmod(ym, 100)
    total = y * 12 + (m - 1) - n
    return (total // 12) * 100 + (total % 12) + 1


def _add_months(ym: int, n: int) -> int:
    """Add n months to a YYYYMM integer."""
    y, m = divmod(ym, 100)
    total = y * 12 + (m - 1) + n
    return (total // 12) * 100 + (total % 12) + 1


def build_folds(filepath: str = DATA_FILE,
                n_oos_months: int = 12) -> list:
    """Auto-detect fold config from data: train up to last_month - n_oos_months,
    OOS = last n_oos_months."""
    # Hardcoded windows: Train 202001–202412, OOS 202501–202512
    train_start_ym = None  # Use all data from start
    train_end_ym = 202412
    oos_start = 202501
    oos_end = 202512

    return [
        {'fold': 1, 'train_start_ym': train_start_ym, 'train_end_ym': train_end_ym,
         'oos_start': oos_start, 'oos_end': oos_end,
         'samples': 3000, 'tune': 3000, 'chains': 4,
         'description': f'Train ≤ {train_end_ym}, OOS {oos_start}–{oos_end}'},
    ]




# ══════════════════════════════════════════════════════════════════
# TRUNCATED DATA PREPARATION
# ══════════════════════════════════════════════════════════════════

def prepare_truncated_joint_data(filepath: str, train_end_ym: int,
                                  train_start_ym: int = None) -> dict:
    """
    Prepare joint data from TRUNCATED DataFrame (train_start_ym ≤ rows ≤ train_end_ym).
    This ensures the model never sees OOS months during training.
    Replicates prepare_all_data + prepare_joint_data logic on truncated data.
    """
    logger.info(f"  Preparing truncated data: train_start_ym={train_start_ym}, train_end_ym={train_end_ym}")

    # Load and engineer features on FULL data first (for lag computation etc.)
    df_full = load_data(filepath)
    df_full = engineer_features(df_full)

    # Truncate to training window
    df = df_full[df_full['year_month'] <= train_end_ym].copy()
    if train_start_ym is not None:
        df = df[df['year_month'] >= train_start_ym].copy()
    logger.info(f"  Truncated: {len(df)} rows (from {len(df_full)} total)")

    # Compute scaling stats on training data only
    stats = compute_scaling_stats(df, train_end_ym=train_end_ym)
    df = scale_regressors(df, stats)

    # Build per-SKU data
    sku_list = sorted(df['sku_name_final'].unique().tolist())
    existing_skus = [s for s in sku_list if s not in INNOVATION_SKUS]
    innovation_skus = [s for s in sku_list if s in INNOVATION_SKUS]

    logger.info(f"  Truncated SKUs: {len(sku_list)} ({len(existing_skus)} existing, "
                f"{len(innovation_skus)} innovation)")

    # Global max t_index for normalising trend
    global_max_t = int(df['t_index'].max())

    # Compute global max inno dist for signal normalization
    inno_dist_cols = [f'inno_dist_{c}' for c in INNOVATION_CODES]
    first_sku_df = df[df['sku_name_final'] == sku_list[0]].sort_values('date')
    inno_dist_global_max = float(first_sku_df[inno_dist_cols].sum(axis=1).max())

    sku_data = {}
    for sku in sku_list:
        sku_data[sku] = get_sku_data(df, sku, inno_dist_global_max=inno_dist_global_max)
        sku_data[sku]['t_norm'] = sku_data[sku]['t'].astype(float) / max(global_max_t, 1)
        lag_col = 'log_volume_lag1'
        if sku in stats and lag_col in stats[sku]:
            sku_data[sku]['lag_mean'] = stats[sku][lag_col]['mean']
            sku_data[sku]['lag_std'] = stats[sku][lag_col]['std']
        else:
            sku_data[sku]['lag_mean'] = 0.0
            sku_data[sku]['lag_std'] = 1.0

    # Build hierarchy
    hier = build_brand_mapping(df)
    n_skus = len(sku_list)

    # Compute max_T and stack arrays
    n_obs_per_sku = np.array([sku_data[s]['n_obs'] for s in sku_list], dtype=int)
    max_T = int(n_obs_per_sku.max())
    n_fourier = 2 * FOURIER_K
    n_regressors = N_REGRESSORS

    all_y = np.zeros((n_skus, max_T), dtype=np.float64)
    all_X = np.zeros((n_skus, max_T, n_regressors), dtype=np.float64)
    all_X_fourier = np.zeros((n_skus, max_T, n_fourier), dtype=np.float64)
    obs_mask = np.zeros((n_skus, max_T), dtype=bool)
    t_norm_arr = np.zeros((n_skus, max_T), dtype=np.float64)
    year_months_matrix = np.zeros((n_skus, max_T), dtype=int)

    is_innovation_mask = np.array([s in INNOVATION_SKUS for s in sku_list], dtype=bool)

    for s, sku_name in enumerate(sku_list):
        sd = sku_data[sku_name]
        T_s = sd['n_obs']
        all_y[s, :T_s] = sd['y']
        all_X[s, :T_s, :] = sd['X']
        all_X_fourier[s, :T_s, :] = sd['X_fourier']
        obs_mask[s, :T_s] = True
        t_norm_arr[s, :T_s] = sd['t_norm']
        year_months_matrix[s, :T_s] = sd['year_months']

    # Per-innovation monthly dist
    inno_dist_cols = [f'inno_dist_{c}' for c in INNOVATION_CODES]
    first_sku_df = df[df['sku_name_final'] == sku_list[0]].sort_values('date')
    per_inno_monthly_dist = first_sku_df[['year_month'] + inno_dist_cols].copy()
    inno_dist_global_max = per_inno_monthly_dist[inno_dist_cols].sum(axis=1).max()

    joint = {
        'df': df,
        'sku_data': sku_data,
        'sku_list': sku_list,
        'existing_skus': existing_skus,
        'innovation_skus': innovation_skus,
        'scaling_stats': stats,
        'train_end_ym': train_end_ym,
        'all_y': all_y,
        'all_X': all_X,
        'all_X_fourier': all_X_fourier,
        'obs_mask': obs_mask,
        'n_obs_per_sku': n_obs_per_sku,
        't_norm': t_norm_arr,
        'year_months_matrix': year_months_matrix,
        'is_innovation_mask': is_innovation_mask,
        'brand_list': hier['brand_list'],
        'sku_to_brand': hier['sku_to_brand'],
        'brand_of_sku': hier['brand_of_sku'],
        'n_brands': hier['n_brands'],
        'n_skus': n_skus,
        'max_T': max_T,
        'n_fourier': n_fourier,
        'n_regressors': n_regressors,
        'all_X_sku_cont': all_X[:, :, :N_SKU_CONT],
        'all_X_brand_feat': all_X[:, :, N_SKU_CONT:N_SKU_CONT + N_BRAND_FEAT],
        'all_X_inno': all_X[:, :, N_SKU_CONT + N_BRAND_FEAT:N_SKU_CONT + N_BRAND_FEAT + N_INNO_SIGNAL],
        'all_X_dummy': all_X[:, :, N_SKU_CONT + N_BRAND_FEAT + N_INNO_SIGNAL:],
        'per_inno_monthly_dist': per_inno_monthly_dist,
        'inno_dist_global_max': inno_dist_global_max,
        'n_sku_cont': N_SKU_CONT,
        'n_brand_feat': N_BRAND_FEAT,
        'n_inno_signal': N_INNO_SIGNAL,
        'n_dummy': N_DUMMY,
        'n_cont': N_CONT,
    }
    return joint


def prepare_full_data_with_train_scaling(filepath: str, train_end_ym: int) -> dict:
    """
    Prepare FULL data (all months) but scale using training-period stats.
    This gives us OOS months with properly scaled features for prediction.
    """
    from inno_impact_preprocessing import prepare_joint_data
    return prepare_joint_data(filepath, train_end_ym=train_end_ym)


# ══════════════════════════════════════════════════════════════════
# METRICS COMPUTATION
# ══════════════════════════════════════════════════════════════════

def compute_oos_metrics(observed: np.ndarray, predicted: np.ndarray) -> dict:
    """Compute OOS metrics for a volume series."""
    mask = observed > 0
    if mask.sum() == 0:
        return {'wmape': np.nan, 'mape': np.nan, 'rmse': np.nan, 'bias': np.nan}

    obs_m = observed[mask]
    pred_m = predicted[mask]
    errors = obs_m - pred_m
    abs_errors = np.abs(errors)

    wmape = float(abs_errors.sum() / obs_m.sum() * 100)
    mape = float(np.mean(abs_errors / obs_m) * 100)
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    bias = float(errors.mean())

    # Adjusted R²
    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((obs_m - obs_m.mean()) ** 2)
    n = len(obs_m)
    p = 1  # simple pred vs obs
    if ss_tot > 0 and n > p + 1:
        r2 = 1 - ss_res / ss_tot
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    else:
        adj_r2 = np.nan

    return {
        'wmape': wmape,
        'mape': mape,
        'rmse': rmse,
        'bias': bias,
        'adj_r2': float(adj_r2),
    }


# ══════════════════════════════════════════════════════════════════
# SINGLE FOLD EXECUTION
# ══════════════════════════════════════════════════════════════════

def run_fold(fold_cfg: dict, filepath: str, output_dir: str) -> dict:
    """Execute a single walk-forward fold."""
    fold_num = fold_cfg['fold']
    train_start_ym = fold_cfg.get('train_start_ym', None)
    train_end_ym = fold_cfg['train_end_ym']
    oos_start = fold_cfg['oos_start']
    oos_end = fold_cfg['oos_end']
    samples = fold_cfg['samples']
    tune = fold_cfg['tune']
    chains = fold_cfg['chains']

    logger.info(f"\n{'='*70}")
    logger.info(f"  FOLD {fold_num}: train ≤ {train_end_ym}, OOS {oos_start}–{oos_end}")
    logger.info(f"  {fold_cfg['description']}")
    logger.info(f"  MCMC: {samples} draws, {tune} tune, {chains} chains")
    logger.info(f"{'='*70}")

    fold_trace_dir = os.path.join(output_dir, f'fold_{fold_num}_traces')
    os.makedirs(fold_trace_dir, exist_ok=True)

    fold_start = time.perf_counter()

    # Step 1: Prepare truncated training data (always needed for t_norm reference)
    logger.info("  Step 1: Preparing truncated training data...")
    train_joint = prepare_truncated_joint_data(filepath, train_end_ym, train_start_ym=train_start_ym)

    # Check if traces already exist (skip training if so)
    existing_traces = [f for f in os.listdir(fold_trace_dir) if f.endswith('_trace.nc')]
    if len(existing_traces) >= len(train_joint['sku_list']):
        logger.info(f"  Steps 2-3 SKIPPED: {len(existing_traces)} traces found in {fold_trace_dir}")
    else:
        # Step 2: Train model on truncated data
        logger.info("  Step 2: Training model...")
        idata = fit_joint_model(
            train_joint, samples=samples, tune=tune,
            target_accept=0.95, chains=chains, show_progress=True
        )

        # Step 3: Save per-SKU traces
        logger.info("  Step 3: Saving per-SKU traces...")
        save_per_sku_traces_from_joint(idata, train_joint, output_dir=fold_trace_dir)

    # Step 4: Prepare full data with training-period scaling
    logger.info("  Step 4: Preparing full data (OOS features)...")
    full_joint = prepare_full_data_with_train_scaling(filepath, train_end_ym)

    # Step 4b: Per-SKU capping — clip each SKU's OOS features at THAT SKU's
    #   own training bounds (not global bounds across all SKUs).
    #   a) Continuous regressors (cols 0:N_CONT) → clip to per-SKU training [min, max]
    #      EXCEPT price features (indices 1, 7, 10) which are left uncapped
    #      to allow the model to respond to unprecedented price moves in OOS.
    #   b) Innovation signals → NOT capped (naturally bounded [0,1] by log1p/global_max normalization)
    #   c) t_norm → clip to per-SKU training max
    #   d) Dummies → untouched
    logger.info("  Step 4b: Per-SKU capping of OOS features (price features UNCAPPED)...")
    _train_sku_data = train_joint['sku_data']
    _t_norm_max_global = train_joint['t_norm'][train_joint['obs_mask']].max()

    # Price feature indices to SKIP capping:
    # 1 = log_price_smooth, 7 = log_relative_price_smooth, 10 = brand_price_premium
    _price_indices = {1, 7, 10}
    _cap_mask = np.array([i not in _price_indices for i in range(N_CONT)])  # True = cap this col

    _n_capped = 0
    for _sku_name, _sd in full_joint['sku_data'].items():
        _X = _sd['X']  # (T, 19)

        # Get this SKU's training bounds
        if _sku_name in _train_sku_data:
            _train_X_sku = _train_sku_data[_sku_name]['X']  # (T_train, 19)
            _sku_cont_min = _train_X_sku[:, :N_CONT].min(axis=0)  # (11,)
            _sku_cont_max = _train_X_sku[:, :N_CONT].max(axis=0)  # (11,)
            _sku_t_norm_max = _train_sku_data[_sku_name]['t_norm'].max()
        else:
            # Fallback to global bounds if SKU not in training set
            _train_vals = train_joint['all_X'][train_joint['obs_mask']]
            _sku_cont_min = _train_vals[:, :N_CONT].min(axis=0)
            _sku_cont_max = _train_vals[:, :N_CONT].max(axis=0)
            _sku_t_norm_max = _t_norm_max_global

        # Count how many values get clipped for this SKU
        _before = _X[:, :N_CONT].copy()
        # (a) Clip non-price continuous regressors to per-SKU training [min, max]
        for _col_idx in range(N_CONT):
            if _cap_mask[_col_idx]:
                _X[:, _col_idx] = np.clip(_X[:, _col_idx], _sku_cont_min[_col_idx], _sku_cont_max[_col_idx])
        # (b) Innovation signals: NOT capped — naturally bounded [0, 1]
        # (c) Clip t_norm to this SKU's training max
        _sd['t_norm'] = np.clip(_sd['t_norm'], None, _sku_t_norm_max)

        _n_clipped = int((_before != _X[:, :N_CONT]).sum())
        if _n_clipped > 0:
            _n_capped += 1
            logger.info(f"    {_sku_name}: {_n_clipped} values clipped to per-SKU bounds")

    logger.info(f"    Per-SKU capping applied: {_n_capped}/{len(full_joint['sku_data'])} SKUs had values clipped")
    logger.info(f"    Price features (log_price_smooth, log_relative_price_smooth, brand_price_premium) UNCAPPED")

    # Step 5: Predict each SKU and compute OOS metrics
    logger.info("  Step 5: Predicting OOS window...")
    sku_list_full = full_joint['sku_list']
    sku_data_full = full_joint['sku_data']

    # Which SKUs were trained (may differ from full if truncation drops some)
    trained_skus = set(train_joint['sku_list'])

    portfolio_monthly = {}  # {ym: {'obs': 0, 'pred': 0}}
    brand_monthly = {}      # {(brand, ym): {'obs': 0, 'pred': 0}}
    sku_rows = []
    monthly_rows = []

    for sku_name in sku_list_full:
        if sku_name not in trained_skus:
            logger.debug(f"    Skipping {sku_name} (not in training set)")
            continue

        sd = sku_data_full[sku_name]
        year_months = sd['year_months']
        oos_mask = (year_months >= oos_start) & (year_months <= oos_end)

        if oos_mask.sum() == 0:
            continue

        try:
            trace = load_trace(sku_name, trace_dir=fold_trace_dir)
            params = extract_posterior_arrays(trace)
        except Exception as e:
            logger.warning(f"    Skipping {sku_name}: {e}")
            continue

        # Predict full series (use actual observed lag — no error compounding)
        pred = predict_sku(sd, params, zero_innovation=False, iterative_cf_lag=False)

        observed_vol = np.exp(sd['y']) - 1  # full series in HL
        obs_oos = observed_vol[oos_mask]
        pred_oos = pred['y_vol_point'][oos_mask]
        ym_oos = year_months[oos_mask]

        # SKU-level metrics
        metrics = compute_oos_metrics(obs_oos, pred_oos)
        sku_rows.append({
            'fold': fold_num,
            'sku_name': sku_name,
            'brand': sd['brand'],
            'is_innovation': sd['is_innovation'],
            'n_oos_months': int(oos_mask.sum()),
            'obs_total_hl': float(obs_oos.sum()),
            'pred_total_hl': float(pred_oos.sum()),
            **metrics,
        })

        # Monthly detail
        for i, ym in enumerate(ym_oos):
            ym_int = int(ym)
            obs_v = float(obs_oos[i])
            pred_v = float(pred_oos[i])

            monthly_rows.append({
                'fold': fold_num,
                'sku_name': sku_name,
                'brand': sd['brand'],
                'year_month': ym_int,
                'observed_vol': obs_v,
                'predicted_vol': pred_v,
            })

            # Portfolio aggregation
            if ym_int not in portfolio_monthly:
                portfolio_monthly[ym_int] = {'obs': 0.0, 'pred': 0.0}
            portfolio_monthly[ym_int]['obs'] += obs_v
            portfolio_monthly[ym_int]['pred'] += pred_v

            # Brand aggregation
            bk = (sd['brand'], ym_int)
            if bk not in brand_monthly:
                brand_monthly[bk] = {'obs': 0.0, 'pred': 0.0}
            brand_monthly[bk]['obs'] += obs_v
            brand_monthly[bk]['pred'] += pred_v

    # Build DataFrames
    sku_df = pd.DataFrame(sku_rows)
    monthly_df = pd.DataFrame(monthly_rows)

    # Portfolio monthly
    port_rows = []
    for ym in sorted(portfolio_monthly.keys()):
        vals = portfolio_monthly[ym]
        port_rows.append({
            'fold': fold_num,
            'year_month': ym,
            'observed_vol': vals['obs'],
            'predicted_vol': vals['pred'],
        })
    port_df = pd.DataFrame(port_rows)

    # Brand level
    brand_rows = []
    for (brand, ym), vals in sorted(brand_monthly.items()):
        brand_rows.append({
            'fold': fold_num,
            'brand': brand,
            'year_month': ym,
            'observed_vol': vals['obs'],
            'predicted_vol': vals['pred'],
        })
    brand_detail_df = pd.DataFrame(brand_rows)

    # Brand aggregated metrics
    brand_agg_rows = []
    if len(brand_detail_df) > 0:
        for brand, grp in brand_detail_df.groupby('brand'):
            bm = compute_oos_metrics(grp['observed_vol'].values, grp['predicted_vol'].values)
            brand_agg_rows.append({
                'fold': fold_num,
                'brand': brand,
                'n_months': len(grp),
                **bm,
            })
    brand_agg_df = pd.DataFrame(brand_agg_rows)

    # Portfolio aggregated metrics
    if len(port_df) > 0:
        port_metrics = compute_oos_metrics(
            port_df['observed_vol'].values, port_df['predicted_vol'].values)
    else:
        port_metrics = {'wmape': np.nan, 'mape': np.nan, 'rmse': np.nan,
                        'bias': np.nan, 'adj_r2': np.nan}

    # Summary
    summary = {
        'fold': fold_num,
        'train_end_ym': train_end_ym,
        'oos_start': oos_start,
        'oos_end': oos_end,
        'n_skus': len(sku_df),
        'n_oos_months': int(oos_end % 100 - oos_start % 100 + 1)
                        if oos_end // 100 == oos_start // 100
                        else int(sku_df['n_oos_months'].max()) if len(sku_df) > 0 else 0,
        'portfolio_wmape': port_metrics['wmape'],
        'portfolio_adj_r2': port_metrics['adj_r2'],
        'portfolio_bias_hl': port_metrics['bias'],
        'median_sku_wmape': float(sku_df['wmape'].median()) if len(sku_df) > 0 else np.nan,
        'pct_skus_wmape_lt_10': float((sku_df['wmape'] < 10).mean() * 100) if len(sku_df) > 0 else np.nan,
        'pct_skus_wmape_lt_15': float((sku_df['wmape'] < 15).mean() * 100) if len(sku_df) > 0 else np.nan,
    }

    fold_elapsed = time.perf_counter() - fold_start
    logger.info(f"\n  Fold {fold_num} complete in {fold_elapsed:.0f}s ({fold_elapsed/60:.1f}min)")
    logger.info(f"    Portfolio WMAPE: {port_metrics['wmape']:.1f}%")
    logger.info(f"    Portfolio Adj R²: {port_metrics['adj_r2']:.3f}")
    logger.info(f"    Median SKU WMAPE: {summary['median_sku_wmape']:.1f}%")
    logger.info(f"    % SKUs < 10% WMAPE: {summary['pct_skus_wmape_lt_10']:.0f}%")
    logger.info(f"    % SKUs < 15% WMAPE: {summary['pct_skus_wmape_lt_15']:.0f}%")

    return {
        'summary': summary,
        'sku_df': sku_df,
        'port_df': port_df,
        'brand_agg_df': brand_agg_df,
        'monthly_df': monthly_df,
    }


# ══════════════════════════════════════════════════════════════════
# PLOTTING
# ══════════════════════════════════════════════════════════════════

def plot_walkforward(all_port_df: pd.DataFrame, output_path: str):
    """Plot 3×1 subplot: one panel per fold, monthly obs vs pred."""
    folds = sorted(all_port_df['fold'].unique())
    n_folds = len(folds)

    fig, axes = plt.subplots(n_folds, 1, figsize=(12, 4 * n_folds), sharex=False)
    if n_folds == 1:
        axes = [axes]

    for ax, fold_num in zip(axes, folds):
        fdf = all_port_df[all_port_df['fold'] == fold_num].sort_values('year_month')
        ym_labels = fdf['year_month'].astype(str).values
        x = np.arange(len(ym_labels))

        ax.bar(x - 0.15, fdf['observed_vol'].values, width=0.3, label='Observed', alpha=0.8)
        ax.bar(x + 0.15, fdf['predicted_vol'].values, width=0.3, label='Predicted', alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(ym_labels, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('Portfolio Volume (HL)')
        ax.set_title(f'Fold {fold_num}: OOS Portfolio Volume')
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"  Saved plot: {output_path}")


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

def main(filepath: str = DATA_FILE,
         clean_fold_traces: bool = False):
    """Run expanding-window walk-forward OOS validation."""
    output_dir = 'model_artifacts/oos_validation'
    os.makedirs(output_dir, exist_ok=True)

    FOLDS = build_folds(filepath)

    logger.info("=" * 70)
    logger.info("  OOS WALK-FORWARD VALIDATION — ZAF Beer Portfolio")
    logger.info("=" * 70)
    logger.info(f"  Fold config: {FOLDS[0]['description']}")

    global_start = time.perf_counter()

    all_summaries = []
    all_sku_dfs = []
    all_port_dfs = []
    all_brand_dfs = []

    for fold_cfg in FOLDS:
        result = run_fold(fold_cfg, filepath, output_dir)

        all_summaries.append(result['summary'])
        all_sku_dfs.append(result['sku_df'])
        all_port_dfs.append(result['port_df'])
        all_brand_dfs.append(result['brand_agg_df'])

        # Clean up fold traces (force GC to release file handles on Windows)
        if clean_fold_traces:
            fold_trace_dir = os.path.join(output_dir, f"fold_{fold_cfg['fold']}_traces")
            if os.path.isdir(fold_trace_dir):
                import gc
                gc.collect()
                try:
                    shutil.rmtree(fold_trace_dir)
                    logger.info(f"  Cleaned up {fold_trace_dir}")
                except PermissionError:
                    logger.warning(f"  Could not delete {fold_trace_dir} (file locked). "
                                   "Will retry at end.")

    # Concatenate results
    summary_df = pd.DataFrame(all_summaries)
    sku_df = pd.concat(all_sku_dfs, ignore_index=True)
    port_df = pd.concat(all_port_dfs, ignore_index=True)
    brand_df = pd.concat(all_brand_dfs, ignore_index=True)

    # Save CSVs
    summary_df.to_csv(os.path.join(output_dir, 'oos_walkforward_summary.csv'), index=False)
    sku_df.to_csv(os.path.join(output_dir, 'oos_walkforward_sku.csv'), index=False)
    port_df.to_csv(os.path.join(output_dir, 'oos_walkforward_portfolio.csv'), index=False)
    brand_df.to_csv(os.path.join(output_dir, 'oos_walkforward_brand.csv'), index=False)

    logger.info(f"\n  Saved: {output_dir}/oos_walkforward_summary.csv")
    logger.info(f"  Saved: {output_dir}/oos_walkforward_sku.csv")
    logger.info(f"  Saved: {output_dir}/oos_walkforward_portfolio.csv")
    logger.info(f"  Saved: {output_dir}/oos_walkforward_brand.csv")

    # Plot
    plot_walkforward(port_df, os.path.join(output_dir, 'oos_walkforward_plot.png'))

    # Print summary
    logger.info(f"\n{'='*70}")
    logger.info("  OOS WALK-FORWARD SUMMARY")
    logger.info(f"{'='*70}")
    for _, row in summary_df.iterrows():
        logger.info(f"  Fold {int(row['fold'])}: "
                     f"Portfolio WMAPE={row['portfolio_wmape']:.1f}%, "
                     f"Adj R²={row['portfolio_adj_r2']:.3f}, "
                     f"Median SKU WMAPE={row['median_sku_wmape']:.1f}%, "
                     f"<10%={row['pct_skus_wmape_lt_10']:.0f}%, "
                     f"<15%={row['pct_skus_wmape_lt_15']:.0f}%")

    elapsed = time.perf_counter() - global_start
    logger.info(f"\n  Total elapsed: {elapsed:.0f}s ({elapsed/60:.1f}min)")

    # Final cleanup retry for any locked fold trace directories
    if clean_fold_traces:
        import gc
        gc.collect()
        for fold_cfg in FOLDS:
            fold_trace_dir = os.path.join(output_dir, f"fold_{fold_cfg['fold']}_traces")
            if os.path.isdir(fold_trace_dir):
                try:
                    shutil.rmtree(fold_trace_dir)
                    logger.info(f"  Cleaned up {fold_trace_dir} (retry)")
                except PermissionError:
                    logger.warning(f"  {fold_trace_dir} still locked — delete manually later")

    logger.info("=" * 70)


if __name__ == '__main__':
    main()
