"""
InnoImpact Preprocessing Module — South Africa (ZAF) Beer Portfolio
====================================================================
Hierarchical Bayesian Panel Regression for Innovation Incrementality.
Model version: — 3-gamma logspace (softplus gamma_exist, unified gamma_cross, SKU-level gamma_own)

Hierarchy: SKU → Brand (9) → Portfolio
Innovations: 6 SKUs (A–F), 5 groups for Shapley
Signal: 3-channel structured interaction (own, same_brand_cross, diff_brand_cross)
Gammas (v5 — 3 gammas, all non-centered hierarchical):
  gamma_own (per-brand, positive-constrained): innovation SKU's own distribution lift
  gamma_cross (shared parent → same/diff splits, per-brand, unconstrained):
    gamma_cross_same: innovation SKU cross-effect from same-brand
    gamma_cross_diff: innovation SKU cross-effect from diff-brand
  gamma_exist (per-brand, negative-constrained): existing SKU response to total innovation pressure

Features (19 total):
  Block 1: 10 SKU-level continuous (z-scored)
  Block 2: 1 brand cross feature (brand_price_premium, z-scored)
  Block 3: 3 innovation signals (own_dist, same_brand_cross, diff_brand_cross)
  Block 4: 5 event dummies (festive, covid, sa_ban, post_covid, post_ban)
"""

import numpy as np
import pandas as pd
import pickle
import json
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════
# CONSTANTS (mutable containers — populated by discover_innovations())
# ══════════════════════════════════════════════════════════════════

INNOVATION_MAP = {}         # code -> sku_name (e.g. {'A': 'stella artois nrb 620', ...})
INNOVATION_SKUS = set()     # set of innovation SKU names
INNOVATION_CODES = []       # sorted list of innovation codes (e.g. ['A','B','C',...])
N_INNOVATIONS = 0           # number of innovation SKUs
INNO_BRAND = {}             # code -> brand name (e.g. {'A': 'stella artois', ...})
INNOVATION_LAUNCH_MONTHS = {}  # sku_name -> launch_month (int, YYYYMM format)


def discover_innovations(df: pd.DataFrame) -> None:
    """Discover innovation mappings from the data's 'is_innovation' column.

    The column contains either 'existing_skus' or an innovation code letter.
    This function populates the module-level constants:
      INNOVATION_MAP, INNOVATION_SKUS, INNOVATION_CODES, N_INNOVATIONS, INNO_BRAND,
      INNOVATION_LAUNCH_MONTHS

    Uses in-place mutation so that modules which import these containers
    via 'from module import X' see the updated values.
    """
    global N_INNOVATIONS

    inno_mask = (df['is_innovation'] != 'existing_skus') & df['is_innovation'].notna()
    inno_df = df[inno_mask]

    if inno_df.empty:
        raise ValueError("No innovation SKUs found in 'is_innovation' column.")

    codes = sorted(inno_df['is_innovation'].unique())

    innovation_map = {}
    inno_brand = {}
    for code in codes:
        code_rows = inno_df[inno_df['is_innovation'] == code]
        sku_name = code_rows['sku_name_final'].iloc[0]
        brand = code_rows['brand'].iloc[0]
        innovation_map[code] = sku_name
        inno_brand[code] = brand

    # Build launch_months mapping: sku_name -> launch_month (int YYYYMM)
    launch_months = {}
    if 'launch_month' in df.columns:
        for code in codes:
            sku_name = innovation_map[code]
            code_rows = inno_df[inno_df['is_innovation'] == code]
            lm = code_rows['launch_month'].dropna()
            if len(lm) > 0:
                launch_months[sku_name] = int(lm.iloc[0])
    else:
        logger.warning("  'launch_month' column not found in data — INNOVATION_LAUNCH_MONTHS will be empty.")

    # In-place update so cross-module imports see the new values
    INNOVATION_MAP.clear()
    INNOVATION_MAP.update(innovation_map)
    INNOVATION_SKUS.clear()
    INNOVATION_SKUS.update(innovation_map.values())
    INNOVATION_CODES.clear()
    INNOVATION_CODES.extend(codes)
    N_INNOVATIONS = len(codes)
    INNO_BRAND.clear()
    INNO_BRAND.update(inno_brand)
    INNOVATION_LAUNCH_MONTHS.clear()
    INNOVATION_LAUNCH_MONTHS.update(launch_months)

    logger.info(f"  Discovered {N_INNOVATIONS} innovations from data:")
    for code in codes:
        lm_str = f", launch={launch_months.get(innovation_map[code], '?')}" if launch_months else ""
        logger.info(f"    {code} -> {innovation_map[code]} (brand={inno_brand[code]}{lm_str})")

# ══════════════════════════════════════════════════════════════════
# DATA FILE (single source of truth — import from here in all modules)
# ══════════════════════════════════════════════════════════════════
DATA_FILE = 'zaf_beer_model_template.csv'

# South Africa structural-shock months
COVID_MONTHS = {202004, 202005, 202007}           # Hard lockdown
SA_BAN_MONTHS = {202101, 202107}                   # Alcohol sales bans
POST_COVID_MONTHS = {202006, 202008}     # Post-COVID rebound (incl. pre-festive panic buying)
POST_BAN_MONTHS = {202102, 202108}                   # Post-ban rebound (after total ban Jan-2021 & partial ban Jul-2021)

# Likelihood downweighting: full COVID/recovery disruption window
# These months have their sigma inflated to reduce influence on slope & gamma estimation
DOWNWEIGHT_MONTHS = set(range(202004, 202013)) | set(range(202101, 202109))  # Apr2020–Aug2021
DOWNWEIGHT_MULTIPLIER = 3.0

# ══════════════════════════════════════════════════════════════════
# FEATURE CONSTANTS
# ══════════════════════════════════════════════════════════════════

# Block 1: SKU-level continuous features (10)
SKU_CONTINUOUS_REGRESSORS = [
    'sku_media_adstocked',
    'log_price_smooth',
    'price_per_litre_deviation',
    'avgtemp',
    'prcp',
    'inflation_rate',
    'unemployment_rate',
    'log_relative_price_smooth',
    'temp_range',
    'log_volume_lag1',
]
N_SKU_CONT = len(SKU_CONTINUOUS_REGRESSORS)  # 10

# Block 2: Brand cross feature (1)
BRAND_CROSS_FEATURES = ['brand_price_premium']
N_BRAND_FEAT = len(BRAND_CROSS_FEATURES)  # 1

# Block 3: Innovation signals (3 channels)
# Channel 0: own_dist (innovation SKU's own num_dist / global_max)
# Channel 1: same_brand_cross_dist (sum of same-brand innovations excl self / global_max)
# Channel 2: diff_brand_cross_dist (sum of diff-brand innovations / global_max)
#            For existing SKUs: channel 2 = total_inno_dist_pressure
INNO_SIGNAL_NAMES = ['inno_own_dist', 'inno_same_brand_cross_dist', 'inno_diff_brand_cross_dist']
N_INNO_SIGNAL = 3

# Block 4: Event dummies (5)
DUMMY_COLS = ['festive_dummy', 'covid_dummy', 'sa_ban_dummy', 'post_covid_dummy', 'post_ban_dummy']
N_DUMMY = len(DUMMY_COLS)  # 5

# Combined X matrix layout
# [10 sku_cont_scaled | 1 brand_price_premium_scaled | 3 inno_signals | 5 dummies] = 19
CONTINUOUS_REGRESSORS = SKU_CONTINUOUS_REGRESSORS + BRAND_CROSS_FEATURES  # 11 to scale
CONTINUOUS_SCALED_COLS = [f'{c}_scaled' for c in CONTINUOUS_REGRESSORS]

X_COLS = CONTINUOUS_SCALED_COLS + INNO_SIGNAL_NAMES + DUMMY_COLS
N_REGRESSORS = len(X_COLS)  # 19

# Dimension constants for block indexing within X
N_CONT = N_SKU_CONT + N_BRAND_FEAT  # 11 (scaled columns)

# Fourier
FOURIER_K = 5
FOURIER_PERIOD = 12


# ══════════════════════════════════════════════════════════════════
# FUNCTIONS
# ══════════════════════════════════════════════════════════════════

def fourier_features(t: np.ndarray, period: int = 12, K: int = 3) -> np.ndarray:
    """Generate Fourier sin/cos features for seasonality."""
    t = np.asarray(t, dtype=float)
    cols = []
    for k in range(1, K + 1):
        cols.append(np.sin(2 * np.pi * k * t / period))
        cols.append(np.cos(2 * np.pi * k * t / period))
    return np.column_stack(cols)


def load_data(filepath: str) -> pd.DataFrame:
    """Load the ZAF beer CSV and do basic parsing."""
    logger.info(f"Loading data from {filepath}")
    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")

    # Parse date
    df['date'] = pd.to_datetime(
        df['year'].astype(str) + '-' +
        df['month'].astype(str).str.zfill(2) + '-01'
    )
    df = df.sort_values(['sku_name_final', 'date']).reset_index(drop=True)

    # Forward-fill NaN in macro variables
    for col in ['inflation_rate', 'unemployment_rate']:
        if col in df.columns:
            df[col] = df[col].ffill().bfill()

    # Discover innovation mappings from data
    discover_innovations(df)

    logger.info(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    logger.info(f"Unique SKUs: {df['sku_name_final'].nunique()}")
    logger.info(f"Unique brands: {df['brand'].nunique()}")
    return df


def build_inno_dist_pressure(df: pd.DataFrame) -> pd.DataFrame:
    """Construct the portfolio-level inno_dist_pressure signal.

    inno_dist_pressure[t] = sum(num_dist of all innovation SKUs in month t) / global_max

    Returns df with 'inno_dist_pressure' column merged (same value for all SKUs in a month).
    """
    # Get innovation SKU rows
    inno_mask = df['sku_name_final'].isin(INNOVATION_SKUS)
    inno_df = df[inno_mask]

    # Sum num_dist across all innovation SKUs per month
    monthly_inno_dist = (
        inno_df.groupby('year_month')['num_dist']
        .sum()
        .reset_index()
        .rename(columns={'num_dist': 'inno_dist_sum'})
    )

    # Fill months with no innovation data as 0
    all_months = df[['year_month']].drop_duplicates()
    monthly_inno_dist = all_months.merge(monthly_inno_dist, on='year_month', how='left')
    monthly_inno_dist['inno_dist_sum'] = monthly_inno_dist['inno_dist_sum'].fillna(0)

    # Normalize to [0, 1]
    global_max = monthly_inno_dist['inno_dist_sum'].max()
    if global_max > 0:
        monthly_inno_dist['inno_dist_pressure'] = monthly_inno_dist['inno_dist_sum'] / global_max
    else:
        monthly_inno_dist['inno_dist_pressure'] = 0.0

    logger.info(f"  inno_dist_pressure: global_max={global_max:.1f}, "
                f"non-zero months={int((monthly_inno_dist['inno_dist_pressure'] > 0).sum())}")

    # Merge back to all SKUs (same value per month for all SKUs)
    df = df.merge(
        monthly_inno_dist[['year_month', 'inno_dist_pressure']],
        on='year_month', how='left'
    )
    df['inno_dist_pressure'] = df['inno_dist_pressure'].fillna(0)

    return df


def build_per_innovation_dist(df: pd.DataFrame) -> pd.DataFrame:
    """Store per-innovation monthly num_dist for Shapley coalition reconstruction.

    Adds columns: inno_dist_A, inno_dist_B, ..., inno_dist_I (monthly values, same for all SKUs).
    """
    inno_mask = df['sku_name_final'].isin(INNOVATION_SKUS)
    inno_df = df[inno_mask]

    # Reverse map: sku_name -> code
    name_to_code = {v: k for k, v in INNOVATION_MAP.items()}

    # Per-innovation monthly dist
    inno_df = inno_df.copy()
    inno_df['inno_code'] = inno_df['sku_name_final'].map(name_to_code)

    per_inno_dist = (
        inno_df.groupby(['year_month', 'inno_code'])['num_dist']
        .sum()
        .reset_index()
    )

    # Pivot to wide format
    pivot = per_inno_dist.pivot(index='year_month', columns='inno_code', values='num_dist').fillna(0)
    pivot.columns = [f'inno_dist_{c}' for c in pivot.columns]
    pivot = pivot.reset_index()

    # Ensure all codes present
    for code in INNOVATION_CODES:
        col = f'inno_dist_{code}'
        if col not in pivot.columns:
            pivot[col] = 0.0

    # Merge to df (same per-month value for all SKUs)
    df = df.merge(pivot, on='year_month', how='left')
    for code in INNOVATION_CODES:
        col = f'inno_dist_{code}'
        df[col] = df[col].fillna(0)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create log transforms, lag features, dummies, time index, and cross-level features."""
    df = df.copy()

    # Log transforms
    df['log_volume'] = np.log(df['volume_hl'].clip(lower=0) + 1)
    df['log_price_smooth'] = np.log(df['price_per_litre_smooth'].clip(lower=0.01))

    # Lagged log volume (1-month lag, per SKU)
    df = df.sort_values(['sku_name_final', 'date']).reset_index(drop=True)
    df['log_volume_lag1'] = df.groupby('sku_name_final')['log_volume'].shift(1)
    df['log_volume_lag1'] = df['log_volume_lag1'].fillna(df['log_volume'])

    # Temperature range
    df['temp_range'] = df['maxtemp'] - df['mintemp']

    # Calendar & structural-shock dummies (South Africa)
    cal_month = df['date'].dt.month
    df['festive_dummy'] = (cal_month == 12).astype(float)                               # December festive
    df['covid_dummy'] = df['year_month'].isin(COVID_MONTHS).astype(float)               # COVID hard lockdown
    df['sa_ban_dummy'] = df['year_month'].isin(SA_BAN_MONTHS).astype(float)             # SA alcohol bans
    df['post_covid_dummy'] = df['year_month'].isin(POST_COVID_MONTHS).astype(float)     # Post-COVID rebound
    df['post_ban_dummy'] = df['year_month'].isin(POST_BAN_MONTHS).astype(float)               # Post-ban rebound

    # Flag innovation SKUs
    df['is_innovation_sku'] = df['sku_name_final'].isin(INNOVATION_SKUS)

    # Calendar-based time index (months since global start)
    ref_date = df['date'].min()
    df['t_index'] = ((df['date'].dt.year - ref_date.year) * 12
                     + (df['date'].dt.month - ref_date.month))

    # Build inno_dist_pressure
    df = build_inno_dist_pressure(df)

    # Build per-innovation dist (for Shapley)
    df = build_per_innovation_dist(df)

    # Build brand_price_premium
    df = build_brand_price_premium(df)

    logger.info(f"Features engineered. Shape: {df.shape}")
    return df


def build_brand_price_premium(df: pd.DataFrame) -> pd.DataFrame:
    """Compute brand_price_premium = log(SKU_price) - log(brand_vw_avg_price).

    Volume-weighted brand average price using 3-month rolling volume as weight.
    """
    df = df.copy()

    # Per-SKU rolling 3-month avg volume as weight
    df['vol_weight'] = (
        df.groupby('sku_name_final')['volume_hl']
        .transform(lambda x: x.rolling(3, min_periods=1).mean())
        .clip(lower=1.0)
    )

    # Brand-level volume-weighted price
    brand_price_vw = (
        df.groupby(['brand', 'year_month'])
        .apply(lambda g: np.average(g['price_per_litre'], weights=g['vol_weight']),
               include_groups=False)
        .reset_index(name='brand_avg_price')
    )

    df = df.merge(brand_price_vw, on=['brand', 'year_month'], how='left')

    # brand_price_premium = log(SKU_price) - log(brand_avg_price)
    df['brand_price_premium'] = (
        df['log_price_smooth'] - np.log(df['brand_avg_price'].clip(lower=0.01))
    )

    # Clean up
    df = df.drop(columns=['vol_weight', 'brand_avg_price'], errors='ignore')

    logger.info("  brand_price_premium computed")
    return df


def compute_scaling_stats(df: pd.DataFrame, train_end_ym: int = None) -> dict:
    """Compute per-SKU mean/std for each continuous regressor on the training period.
    
    Exception: log_volume_lag1 uses GLOBAL (portfolio-wide) mean/std for all SKUs.
    This prevents inconsistent scaling during iterative CF propagation and ensures
    the lag beta has a consistent interpretation across SKUs.
    
    If train_end_ym is None, uses max(year_month) in df (all data is training).
    """
    if train_end_ym is None:
        train_end_ym = int(df['year_month'].max())
    train_mask = df['year_month'] <= train_end_ym
    df_train = df[train_mask]

    # Compute global lag stats first (used for ALL SKUs)
    # Mean-centering only (no std division) — keeps lag in log-HL units
    lag_col = 'log_volume_lag1'
    if lag_col in df_train.columns:
        global_lag_mean = float(df_train[lag_col].mean())
        global_lag_std = 1.0  # Mean-centering only, no std normalization
        if np.isnan(global_lag_mean):
            global_lag_mean = 0.0
    else:
        global_lag_mean = 0.0
        global_lag_std = 1.0

    stats = {}
    for sku, grp in df_train.groupby('sku_name_final'):
        sku_stats = {}
        for col in CONTINUOUS_REGRESSORS:
            if col not in grp.columns:
                sku_stats[col] = {'mean': 0.0, 'std': 1.0}
                continue
            # Use global stats for lag feature
            if col == lag_col:
                sku_stats[col] = {'mean': global_lag_mean, 'std': global_lag_std}
                continue
            mean_val = grp[col].mean()
            std_val = grp[col].std()
            if std_val == 0 or np.isnan(std_val):
                std_val = 1.0
            if np.isnan(mean_val):
                mean_val = 0.0
            sku_stats[col] = {'mean': float(mean_val), 'std': float(std_val)}
        stats[sku] = sku_stats

    # Portfolio-wide stats for innovation SKUs without sufficient training data
    portfolio_stats = {}
    for col in CONTINUOUS_REGRESSORS:
        if col not in df_train.columns:
            portfolio_stats[col] = {'mean': 0.0, 'std': 1.0}
            continue
        mean_val = df_train[col].mean()
        std_val = df_train[col].std()
        if std_val == 0 or np.isnan(std_val):
            std_val = 1.0
        if np.isnan(mean_val):
            mean_val = 0.0
        portfolio_stats[col] = {'mean': float(mean_val), 'std': float(std_val)}

    for sku in INNOVATION_SKUS:
        if sku not in stats:
            stats[sku] = portfolio_stats.copy()

    return stats


def scale_regressors(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Z-score standardize continuous regressors (13 SKU + 1 brand cross)."""
    df = df.copy()
    for col in CONTINUOUS_REGRESSORS:
        scaled_col = col + '_scaled'
        df[scaled_col] = 0.0
        if col not in df.columns:
            continue
        for sku, grp in df.groupby('sku_name_final'):
            if sku in stats and col in stats[sku]:
                m = stats[sku][col]['mean']
                s = stats[sku][col]['std']
            else:
                m = 0.0
                s = 1.0
            idx = grp.index
            df.loc[idx, scaled_col] = (df.loc[idx, col] - m) / s
    return df


def get_sku_data(df: pd.DataFrame, sku_name: str, inno_dist_global_max: float = 1.0) -> dict:
    """Extract model-ready arrays for a single SKU.

    Builds 3-channel innovation signal per SKU:
      Innovation SKUs — log-normalized [0,1]: log(1+dist)/log(1+global_max)
        Channel 0 (own_dist): log(1 + own num_dist) / log(1 + global_max)
        Channel 1 (same_brand_cross): log(1 + sum same-brand excl self) / log(1 + global_max)
        Channel 2 (diff_brand_cross): log(1 + sum diff-brand) / log(1 + global_max)
      Existing SKUs — linear [0,1]: raw_dist / global_max
        Channel 1 (same_brand_cross): sum same-brand innovations / global_max
        Channel 2 (diff_brand_cross): sum diff-brand innovations / global_max
    """
    sku_df = df[df['sku_name_final'] == sku_name].sort_values('date').copy()

    if len(sku_df) == 0:
        raise ValueError(f"No data found for SKU: {sku_name}")

    t = sku_df['t_index'].values
    y = sku_df['log_volume'].values
    dates = sku_df['date'].values
    year_months = sku_df['year_month'].values
    T = len(t)

    # Base features from DataFrame (scaled continuous + dummies)
    X_cont_scaled = sku_df[CONTINUOUS_SCALED_COLS].values  # (T, 11)
    X_dummies = sku_df[DUMMY_COLS].values  # (T, 5)

    # Build 3-channel innovation signal (raw dist / global_max)
    inno_dist_cols = [f'inno_dist_{c}' for c in INNOVATION_CODES]
    inno_dists = sku_df[inno_dist_cols].values  # (T, 6) raw num_dist per innovation

    is_innovation = sku_name in INNOVATION_SKUS
    X_inno = np.zeros((T, 3), dtype=np.float64)
    sku_brand = sku_df['brand'].iloc[0]

    _global_max = max(inno_dist_global_max, 1.0)  # avoid division by zero
    _log_global_max = np.log1p(_global_max)  # for log-normalized innovation signal

    if is_innovation:
        # Find this SKU's innovation code and brand
        name_to_code = {v: k for k, v in INNOVATION_MAP.items()}
        my_code = name_to_code[sku_name]
        my_brand = INNO_BRAND[my_code]
        my_col_idx = INNOVATION_CODES.index(my_code)

        # Channel 0: own dist — log-normalized [0,1]
        X_inno[:, 0] = np.log1p(inno_dists[:, my_col_idx]) / _log_global_max

        # Channel 1: same-brand cross (excluding self) — log-normalized [0,1]
        same_brand_sum = np.zeros(T)
        for j, code in enumerate(INNOVATION_CODES):
            if code != my_code and INNO_BRAND[code] == my_brand:
                same_brand_sum += inno_dists[:, j]
        X_inno[:, 1] = np.log1p(same_brand_sum) / _log_global_max

        # Channel 2: different-brand cross — log-normalized [0,1]
        diff_brand_sum = np.zeros(T)
        for j, code in enumerate(INNOVATION_CODES):
            if INNO_BRAND[code] != my_brand:
                diff_brand_sum += inno_dists[:, j]
        X_inno[:, 2] = np.log1p(diff_brand_sum) / _log_global_max
    else:
        # Existing SKU: linear raw/global_max for cross-pressure channels
        # Channel 1: same-brand innovation pressure / global_max
        same_brand_sum = np.zeros(T)
        for j, code in enumerate(INNOVATION_CODES):
            if INNO_BRAND[code] == sku_brand:
                same_brand_sum += inno_dists[:, j]
        X_inno[:, 1] = same_brand_sum / _global_max

        # Channel 2: diff-brand innovation pressure / global_max
        diff_brand_sum = np.zeros(T)
        for j, code in enumerate(INNOVATION_CODES):
            if INNO_BRAND[code] != sku_brand:
                diff_brand_sum += inno_dists[:, j]
        X_inno[:, 2] = diff_brand_sum / _global_max

    # Assemble full X matrix: [cont_scaled | inno_signals | dummies]
    X = np.column_stack([X_cont_scaled, X_inno, X_dummies])  # (T, 19)

    X_fourier = fourier_features(t, period=FOURIER_PERIOD, K=FOURIER_K)

    return {
        'sku_name': sku_name,
        'brand': sku_brand,
        't': t,
        'y': y,
        'X': X,
        'X_fourier': X_fourier,
        'dates': dates,
        'year_months': year_months,
        'n_obs': T,
        'regressor_names': X_COLS,
        'is_innovation': is_innovation,
        # Feature block indices within X
        'sku_cont_indices': list(range(N_SKU_CONT)),
        'brand_feat_indices': list(range(N_SKU_CONT, N_SKU_CONT + N_BRAND_FEAT)),
        'inno_signal_indices': list(range(N_SKU_CONT + N_BRAND_FEAT,
                                          N_SKU_CONT + N_BRAND_FEAT + N_INNO_SIGNAL)),
        'dummy_indices': list(range(N_SKU_CONT + N_BRAND_FEAT + N_INNO_SIGNAL, N_REGRESSORS)),
    }


def prepare_all_data(filepath: str, train_end_ym: int = None) -> dict:
    """Full preprocessing pipeline. If train_end_ym is None, uses max(year_month)."""
    df = load_data(filepath)
    df = engineer_features(df)
    if train_end_ym is None:
        train_end_ym = int(df['year_month'].max())
    stats = compute_scaling_stats(df, train_end_ym=train_end_ym)
    df = scale_regressors(df, stats)

    sku_list = sorted(df['sku_name_final'].unique().tolist())
    existing_skus = [s for s in sku_list if s not in INNOVATION_SKUS]
    innovation_skus = [s for s in sku_list if s in INNOVATION_SKUS]

    logger.info(f"Total SKUs: {len(sku_list)} ({len(existing_skus)} existing, "
                f"{len(innovation_skus)} innovation)")

    # Global max t_index for normalising trend to [0, 1]
    global_max_t = int(df['t_index'].max())

    # Compute global max inno dist for signal normalization
    inno_dist_cols = [f'inno_dist_{c}' for c in INNOVATION_CODES]
    first_sku_df = df[df['sku_name_final'] == sku_list[0]].sort_values('date')
    inno_dist_global_max = float(first_sku_df[inno_dist_cols].sum(axis=1).max())

    sku_data = {}
    for sku in sku_list:
        sku_data[sku] = get_sku_data(df, sku, inno_dist_global_max=inno_dist_global_max)
        # Calendar-based normalised trend (single linear slope)
        sku_data[sku]['t_norm'] = sku_data[sku]['t'].astype(float) / max(global_max_t, 1)
        # Attach lag scaling stats for iterative CF lag propagation
        lag_col = 'log_volume_lag1'
        if sku in stats and lag_col in stats[sku]:
            sku_data[sku]['lag_mean'] = stats[sku][lag_col]['mean']
            sku_data[sku]['lag_std'] = stats[sku][lag_col]['std']
        else:
            sku_data[sku]['lag_mean'] = 0.0
            sku_data[sku]['lag_std'] = 1.0

    return {
        'df': df,
        'sku_data': sku_data,
        'sku_list': sku_list,
        'existing_skus': existing_skus,
        'innovation_skus': innovation_skus,
        'scaling_stats': stats,
        'train_end_ym': train_end_ym,
    }


# ══════════════════════════════════════════════════════════════════
# BRAND HIERARCHY
# ══════════════════════════════════════════════════════════════════

def build_brand_mapping(df: pd.DataFrame) -> dict:
    """Extract brand hierarchy from the DataFrame.

    Returns dict with brand-of-SKU mapping (no sub-brand level).
    """
    sku_info = (df.drop_duplicates('sku_name_final')
                [['sku_name_final', 'brand']]
                .sort_values('sku_name_final')
                .reset_index(drop=True))

    sku_list = sku_info['sku_name_final'].tolist()
    brand_list = sorted(sku_info['brand'].unique().tolist())

    brand_to_idx = {b: i for i, b in enumerate(brand_list)}

    sku_to_brand = {}
    brand_of_sku = np.zeros(len(sku_list), dtype=int)

    for i, row in sku_info.iterrows():
        sku = row['sku_name_final']
        sku_to_brand[sku] = row['brand']
        brand_of_sku[i] = brand_to_idx[row['brand']]

    logger.info(f"  Hierarchy: {len(sku_list)} SKUs → {len(brand_list)} brands")

    return {
        'sku_list': sku_list,
        'brand_list': brand_list,
        'sku_to_brand': sku_to_brand,
        'brand_of_sku': brand_of_sku,
        'n_brands': len(brand_list),
        'n_skus': len(sku_list),
    }


# ══════════════════════════════════════════════════════════════════
# JOINT DATA PREPARATION
# ══════════════════════════════════════════════════════════════════

def prepare_joint_data(filepath: str, train_end_ym: int = None) -> dict:
    """Prepare stacked arrays for the joint hierarchical model.

    Calls prepare_all_data() internally, then stacks per-SKU arrays into
    padded 3D tensors with obs_mask for variable-length SKU series.
    If train_end_ym is None, uses max(year_month) from data.
    """
    data = prepare_all_data(filepath, train_end_ym=train_end_ym)
    df = data['df']
    sku_data_all = data['sku_data']
    sku_list = data['sku_list']
    n_skus = len(sku_list)

    # Build hierarchy
    hier = build_brand_mapping(df)
    assert hier['sku_list'] == sku_list, "SKU ordering mismatch"

    # Compute max_T
    n_obs_per_sku = np.array([sku_data_all[s]['n_obs'] for s in sku_list], dtype=int)
    max_T = int(n_obs_per_sku.max())
    n_fourier = 2 * FOURIER_K
    n_regressors = N_REGRESSORS

    logger.info(f"  Joint data: {n_skus} SKUs, max_T={max_T}, "
                f"n_regressors={n_regressors}, n_fourier={n_fourier}")

    # Allocate padded arrays
    all_y = np.zeros((n_skus, max_T), dtype=np.float64)
    all_X = np.zeros((n_skus, max_T, n_regressors), dtype=np.float64)
    all_X_fourier = np.zeros((n_skus, max_T, n_fourier), dtype=np.float64)
    obs_mask = np.zeros((n_skus, max_T), dtype=bool)
    t_norm = np.zeros((n_skus, max_T), dtype=np.float64)
    year_months_matrix = np.zeros((n_skus, max_T), dtype=int)

    # Is-innovation mask (per SKU)
    is_innovation_mask = np.array([s in INNOVATION_SKUS for s in sku_list], dtype=bool)

    for s, sku_name in enumerate(sku_list):
        sd = sku_data_all[sku_name]
        T_s = sd['n_obs']
        all_y[s, :T_s] = sd['y']
        all_X[s, :T_s, :] = sd['X']
        all_X_fourier[s, :T_s, :] = sd['X_fourier']
        obs_mask[s, :T_s] = True
        t_norm[s, :T_s] = sd['t_norm']
        year_months_matrix[s, :T_s] = sd['year_months']

    total_obs = int(obs_mask.sum())
    logger.info(f"  Total observed data points: {total_obs} (of {n_skus * max_T} padded)")

    # Store per-innovation monthly dist for Shapley coalition reconstruction
    inno_dist_cols = [f'inno_dist_{c}' for c in INNOVATION_CODES]
    # Get monthly values (same for all SKUs, take first SKU's values)
    first_sku_df = df[df['sku_name_final'] == sku_list[0]].sort_values('date')
    per_inno_monthly_dist = first_sku_df[['year_month'] + inno_dist_cols].copy()

    # Global max for inno_dist_pressure normalization
    inno_dist_global_max = per_inno_monthly_dist[inno_dist_cols].sum(axis=1).max()

    joint = {
        # From prepare_all_data
        'df': df,
        'sku_data': sku_data_all,
        'sku_list': sku_list,
        'existing_skus': data['existing_skus'],
        'innovation_skus': data['innovation_skus'],
        'scaling_stats': data['scaling_stats'],
        'train_end_ym': train_end_ym,
        # Stacked arrays
        'all_y': all_y,
        'all_X': all_X,
        'all_X_fourier': all_X_fourier,
        'obs_mask': obs_mask,
        'n_obs_per_sku': n_obs_per_sku,
        't_norm': t_norm,
        'year_months_matrix': year_months_matrix,
        'is_innovation_mask': is_innovation_mask,
        # Hierarchy
        'brand_list': hier['brand_list'],
        'sku_to_brand': hier['sku_to_brand'],
        'brand_of_sku': hier['brand_of_sku'],
        'n_brands': hier['n_brands'],
        'n_skus': n_skus,
        # Dimensions
        'max_T': max_T,
        'n_fourier': n_fourier,
        'n_regressors': n_regressors,
        # X sub-blocks for training
        'all_X_sku_cont': all_X[:, :, :N_SKU_CONT],
        'all_X_brand_feat': all_X[:, :, N_SKU_CONT:N_SKU_CONT + N_BRAND_FEAT],
        'all_X_inno': all_X[:, :, N_SKU_CONT + N_BRAND_FEAT:N_SKU_CONT + N_BRAND_FEAT + N_INNO_SIGNAL],
        'all_X_dummy': all_X[:, :, N_SKU_CONT + N_BRAND_FEAT + N_INNO_SIGNAL:],
        # Shapley helpers
        'per_inno_monthly_dist': per_inno_monthly_dist,
        'inno_dist_global_max': inno_dist_global_max,
        # Dimension constants
        'n_sku_cont': N_SKU_CONT,
        'n_brand_feat': N_BRAND_FEAT,
        'n_inno_signal': N_INNO_SIGNAL,
        'n_dummy': N_DUMMY,
        'n_cont': N_CONT,
    }

    return joint


# ══════════════════════════════════════════════════════════════════
# SAVE PREPROCESSING STATE
# ══════════════════════════════════════════════════════════════════

def save_preprocessing_state(stats: dict, sku_list: list,
                             existing_skus: list, innovation_skus: list,
                             train_end_ym: int = None,
                             output_dir: str = 'model_artifacts'):
    """Save preprocessing artifacts for later use."""
    os.makedirs(output_dir, exist_ok=True)

    state = {
        'scaling_stats': stats,
        'sku_list': sku_list,
        'existing_skus': existing_skus,
        'innovation_skus': innovation_skus,
        'innovation_map': INNOVATION_MAP,
        'innovation_codes': INNOVATION_CODES,
        'n_innovations': N_INNOVATIONS,
        'fourier_K': FOURIER_K,
        'fourier_period': FOURIER_PERIOD,
        'sku_continuous_regressors': SKU_CONTINUOUS_REGRESSORS,
        'brand_cross_features': BRAND_CROSS_FEATURES,
        'n_regressors': N_REGRESSORS,
        'x_cols': X_COLS,
    }

    pkl_path = os.path.join(output_dir, 'preprocessing_state.pkl')
    with open(pkl_path, 'wb') as f:
        pickle.dump(state, f)
    logger.info(f"Saved preprocessing state to {pkl_path}")

    config = {
        'sku_list': sku_list,
        'existing_skus': existing_skus,
        'innovation_skus': innovation_skus,
        'innovation_map': INNOVATION_MAP,
        'fourier_K': FOURIER_K,
        'fourier_period': FOURIER_PERIOD,
        'train_end_ym': train_end_ym,
    }

    json_path = os.path.join(output_dir, 'model_config.json')
    with open(json_path, 'w') as f:
        json.dump(config, f, indent=2)
    logger.info(f"Saved model config to {json_path}")


if __name__ == '__main__':
    jd = prepare_joint_data(DATA_FILE)
    print(f"\nJoint data summary:")
    print(f"  SKUs:       {jd['n_skus']}")
    print(f"  Brands:     {jd['n_brands']} — {jd['brand_list']}")
    print(f"  max_T:      {jd['max_T']}")
    print(f"  Regressors: {jd['n_regressors']}")
    print(f"  Fourier:    {jd['n_fourier']}")
    print(f"  obs_mask:   {jd['obs_mask'].sum()} / {jd['obs_mask'].size}")
    print(f"  Innovations: {len(jd['innovation_skus'])}")
    print(f"  Existing:    {len(jd['existing_skus'])}")
    print(f"\n  X sub-blocks:")
    print(f"    SKU cont:    {jd['all_X_sku_cont'].shape}")
    print(f"    Brand feat:  {jd['all_X_brand_feat'].shape}")
    print(f"    Inno signal: {jd['all_X_inno'].shape}")
    print(f"    Dummy:       {jd['all_X_dummy'].shape}")
