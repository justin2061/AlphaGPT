import torch
import numpy as np

from .config import COST_RATE, DEVICE


def futures_backtest_batch(factors, target_ret, split_idx):
    """
    Evaluate a batch of factor signals on the training window.

    Parameters
    ----------
    factors : Tensor [B, T]
    target_ret : Tensor [T]   (open-to-open return)
    split_idx : int            (use only [:split_idx] for in-sample)

    Returns
    -------
    rewards : Tensor [B]
    """
    B = factors.shape[0]
    target = target_ret[:split_idx]
    rewards = torch.zeros(B, device=DEVICE)

    for i in range(B):
        f = factors[i, :split_idx]

        if torch.isnan(f).all() or (f == 0).all() or f.numel() < 60:
            rewards[i] = -2.0
            continue

        sig = torch.tanh(f)
        pos = torch.sign(sig)

        turnover = torch.abs(pos - torch.roll(pos, 1))
        turnover[0] = 0.0

        pnl = pos * target - turnover * COST_RATE

        if pnl.numel() < 20:
            rewards[i] = -2.0
            continue

        mu = pnl.mean()
        std = pnl.std() + 1e-6

        # Sortino: penalize downside risk more
        downside = pnl[pnl < 0]
        if downside.numel() > 5:
            down_std = downside.std() + 1e-6
            sortino = mu / down_std * 15.87  # annualize (√252)
        else:
            sortino = mu / std * 15.87

        # Max drawdown penalty
        cum = pnl.cumsum(0)
        running_max = torch.cummax(cum, 0)[0]
        dd = (running_max - cum).max()
        if dd > 0.15:
            sortino -= dd * 3.0

        if mu < 0:
            sortino = -2.0
        if turnover.mean() > 0.5:
            sortino -= 1.0
        if (pos == 0).all():
            sortino = -2.0

        rewards[i] = sortino

    return torch.clamp(rewards, -3, 5)


def oos_evaluate(factor_all, target_oto_ret, raw_open, raw_close, dates, split_idx):
    """
    Out-of-sample evaluation with detailed statistics.

    Returns
    -------
    dict with keys: ann_ret, vol, sharpe, max_dd, calmar, equity, test_dates
    """
    test_factor = factor_all[split_idx:].cpu().numpy()
    test_ret = target_oto_ret[split_idx:].cpu().numpy()
    test_dates_arr = dates[split_idx:]

    signal = np.tanh(test_factor)
    position = np.sign(signal)

    turnover = np.abs(position - np.roll(position, 1))
    turnover[0] = 0

    daily_ret = position * test_ret - turnover * COST_RATE
    equity = (1 + daily_ret).cumprod()

    n = len(equity)
    total_ret = equity[-1] - 1
    ann_ret = equity[-1] ** (252 / max(n, 1)) - 1
    vol = np.std(daily_ret) * np.sqrt(252)
    sharpe = (ann_ret - 0.02) / (vol + 1e-6)

    dd = 1 - equity / np.maximum.accumulate(equity)
    max_dd = np.max(dd) if len(dd) > 0 else 0
    calmar = ann_ret / (max_dd + 1e-6)

    long_pct = (position > 0).mean()
    short_pct = (position < 0).mean()
    flat_pct = (position == 0).mean()
    avg_turnover = turnover.mean()

    return {
        "ann_ret": ann_ret,
        "vol": vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "calmar": calmar,
        "total_ret": total_ret,
        "long_pct": long_pct,
        "short_pct": short_pct,
        "flat_pct": flat_pct,
        "avg_turnover": avg_turnover,
        "equity": equity,
        "daily_ret": daily_ret,
        "position": position,
        "test_dates": test_dates_arr,
        "n_days": n,
    }
