import os
import numpy as np
import pandas as pd
import torch

from .config import DEVICE, DATA_CACHE_DIR, TRAIN_RATIO
from .factors import compute_taiex_features


def _fetch_yfinance(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Download OHLCV from Yahoo Finance."""
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    df = ticker.history(start=start, end=end, auto_adjust=False)
    if df.empty:
        raise ValueError(f"No data returned for {symbol}")
    df = df.rename(columns={
        "Open": "open", "High": "high", "Low": "low",
        "Close": "close", "Volume": "volume",
    })
    df = df[["open", "high", "low", "close", "volume"]].copy()
    df.index.name = "date"
    return df


def _fetch_taifex_csv(path: str) -> pd.DataFrame:
    """
    Load a TAIFEX daily CSV that was manually downloaded.
    Expected columns: 日期, 開盤價, 最高價, 最低價, 收盤價, 成交量
    (or English equivalents).
    """
    df = pd.read_csv(path)
    col_map = {
        "日期": "date", "開盤價": "open", "最高價": "high",
        "最低價": "low", "收盤價": "close", "成交量": "volume",
    }
    df = df.rename(columns=col_map)
    for c in ["open", "high", "low", "close", "volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(
                df[c].astype(str).str.replace(",", ""), errors="coerce"
            )
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


class TaiexDataEngine:
    """
    Loads TAIEX futures (or ^TWII proxy) data, computes features, and
    prepares tensors for the AlphaGPT training loop.
    """

    def __init__(self):
        self.dates = None
        self.feat_data = None           # [N_features, T]
        self.feature_names = None
        self.target_oto_ret = None      # open-to-open return
        self.raw_open = None
        self.raw_close = None
        self.split_idx = 0

    def load(
        self,
        source: str = "yfinance",
        symbol: str = "^TWII",
        start: str = "2010-01-01",
        end: str = "2026-12-01",
        csv_path: str | None = None,
        spot_symbol: str | None = None,
    ):
        os.makedirs(DATA_CACHE_DIR, exist_ok=True)
        cache_path = os.path.join(DATA_CACHE_DIR, f"{symbol.replace('^', '')}.parquet")

        if os.path.exists(cache_path):
            print(f"Loading cached data from {cache_path}")
            df = pd.read_parquet(cache_path)
        elif source == "csv" and csv_path:
            df = _fetch_taifex_csv(csv_path)
            df.to_parquet(cache_path)
        else:
            print(f"Fetching {symbol} from Yahoo Finance...")
            df = _fetch_yfinance(symbol, start, end)
            df.to_parquet(cache_path)

        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").ffill().bfill()

        # Optional spot index for basis calculation
        if spot_symbol and source == "yfinance":
            spot_cache = os.path.join(DATA_CACHE_DIR, f"{spot_symbol.replace('^', '')}_spot.parquet")
            if os.path.exists(spot_cache):
                spot_df = pd.read_parquet(spot_cache)
            else:
                spot_df = _fetch_yfinance(spot_symbol, start, end)
                spot_df.to_parquet(spot_cache)
            df["spot"] = spot_df["close"].reindex(df.index).ffill().bfill()

        self.dates = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.to_datetime(df.get("date", df.index))

        # Compute features
        features = compute_taiex_features(df)
        self.feature_names = [name for name, _ in features]

        self.feat_data = torch.stack([
            torch.from_numpy(arr).to(DEVICE) for _, arr in features
        ])  # [N_features, T]

        # Open-to-open target return
        open_t = torch.from_numpy(df["open"].values.astype(np.float32)).to(DEVICE)
        close_t = torch.from_numpy(df["close"].values.astype(np.float32)).to(DEVICE)
        open_t1 = torch.roll(open_t, -1)
        open_t2 = torch.roll(open_t, -2)
        self.target_oto_ret = (open_t2 - open_t1) / (open_t1 + 1e-6)
        self.target_oto_ret[-2:] = 0.0

        self.raw_open = open_t
        self.raw_close = close_t

        self.split_idx = int(len(df) * TRAIN_RATIO)
        n_feat = self.feat_data.shape[0]
        print(f"TAIEX Data Ready: {len(df)} bars, {n_feat} features ({', '.join(self.feature_names)})")
        print(f"Train: 0..{self.split_idx-1}  |  Test: {self.split_idx}..{len(df)-1}")
        return self
