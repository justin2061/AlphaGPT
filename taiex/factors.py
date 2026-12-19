import numpy as np
import pandas as pd


def robust_norm(x):
    """MAD-based robust normalization, clipped to [-5, 5]."""
    x = np.asarray(x, dtype=np.float32)
    median = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - median)) + 1e-6
    return np.clip((x - median) / mad, -5, 5).astype(np.float32)


def compute_taiex_features(df):
    """
    Compute feature matrix from a TAIEX futures OHLCV DataFrame.

    Parameters
    ----------
    df : DataFrame with columns [open, high, low, close, volume]
         Optionally: [oi] (open interest), [spot] (TAIEX spot index)

    Returns
    -------
    features : list of (name, 1-D float32 array) pairs
    """
    close = df["close"].values.astype(np.float32)
    open_ = df["open"].values.astype(np.float32)
    high = df["high"].values.astype(np.float32)
    low = df["low"].values.astype(np.float32)
    vol = df["volume"].values.astype(np.float32)

    # --- Price momentum (multi-scale) ---
    ret1 = np.zeros_like(close)
    ret1[1:] = (close[1:] - close[:-1]) / (close[:-1] + 1e-6)

    ret5 = pd.Series(close).pct_change(5).fillna(0).values.astype(np.float32)
    ret20 = pd.Series(close).pct_change(20).fillna(0).values.astype(np.float32)

    # --- Overnight gap ---
    overnight = np.zeros_like(close)
    overnight[1:] = (open_[1:] - close[:-1]) / (close[:-1] + 1e-6)

    # --- Volatility ---
    atr_raw = np.maximum(high - low,
                         np.maximum(np.abs(high - np.roll(close, 1)),
                                    np.abs(low - np.roll(close, 1))))
    atr14 = pd.Series(atr_raw).rolling(14).mean().bfill().fillna(0).values.astype(np.float32)
    atr_ratio = atr14 / (close + 1e-6)

    ret_sq = ret1 ** 2
    vol_cluster = pd.Series(ret_sq).rolling(10).mean().fillna(0).values.astype(np.float32)
    vol_cluster = np.sqrt(vol_cluster + 1e-9)

    # --- Volume ---
    log_vol = np.log1p(vol).astype(np.float32)
    vol_ma20 = pd.Series(vol).rolling(20).mean().values
    vol_ratio = np.zeros_like(vol)
    mask = vol_ma20 > 0
    vol_ratio[mask] = vol[mask] / vol_ma20[mask] - 1
    vol_ratio = np.nan_to_num(vol_ratio).astype(np.float32)

    # --- Candlestick structure ---
    hl_range = high - low
    pressure = np.zeros_like(close)
    nz = hl_range > 0
    pressure[nz] = (close[nz] - open_[nz]) / hl_range[nz]

    close_pos = np.zeros_like(close)
    close_pos[nz] = (close[nz] - low[nz]) / hl_range[nz]

    # --- Trend ---
    ma60 = pd.Series(close).rolling(60).mean().values
    trend = np.zeros_like(close)
    m60 = ma60 > 0
    trend[m60] = close[m60] / ma60[m60] - 1
    trend = np.nan_to_num(trend).astype(np.float32)

    # --- RSI(14) ---
    diff = np.zeros_like(close)
    diff[1:] = close[1:] - close[:-1]
    gains = np.where(diff > 0, diff, 0).astype(np.float32)
    losses = np.where(diff < 0, -diff, 0).astype(np.float32)
    avg_gain = pd.Series(gains).rolling(14).mean().fillna(0).values.astype(np.float32)
    avg_loss = pd.Series(losses).rolling(14).mean().fillna(0).values.astype(np.float32)
    rs = (avg_gain + 1e-9) / (avg_loss + 1e-9)
    rsi = ((100 - 100 / (1 + rs)) - 50) / 50  # normalized to [-1, 1]

    features = [
        ("RET1", robust_norm(ret1)),
        ("RET5", robust_norm(ret5)),
        ("RET20", robust_norm(ret20)),
        ("OVERNIGHT", robust_norm(overnight)),
        ("ATR_RATIO", robust_norm(atr_ratio)),
        ("VOL_CLUSTER", robust_norm(vol_cluster)),
        ("LOG_VOL", robust_norm(log_vol)),
        ("VOL_RATIO", robust_norm(vol_ratio)),
        ("PRESSURE", np.clip(pressure, -1, 1).astype(np.float32)),
        ("CLOSE_POS", np.clip(close_pos, 0, 1).astype(np.float32)),
        ("TREND", robust_norm(trend)),
        ("RSI", np.clip(rsi, -1, 1).astype(np.float32)),
    ]

    # --- Optional: open interest ---
    if "oi" in df.columns:
        oi = df["oi"].values.astype(np.float32)
        oi_chg = np.zeros_like(oi)
        oi_chg[1:] = (oi[1:] - oi[:-1]) / (oi[:-1] + 1e-6)
        features.append(("OI_CHG", robust_norm(oi_chg)))

    # --- Optional: basis (futures - spot) ---
    if "spot" in df.columns:
        spot = df["spot"].values.astype(np.float32)
        basis = (close - spot) / (spot + 1e-6)
        features.append(("BASIS", robust_norm(basis)))

    return features
