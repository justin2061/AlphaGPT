#!/usr/bin/env python3
"""
TAIEX Futures AlphaGPT — Train + Out-of-Sample Backtest

Usage:
    python -m taiex.run                              # default: ^TWII via yfinance
    python -m taiex.run --csv path/to/taifex.csv     # local TAIFEX CSV
    python -m taiex.run --symbol 0050.TW             # any Yahoo Finance symbol
"""
import argparse
import numpy as np

from .data_loader import TaiexDataEngine
from .engine import TaiexMiner
from .backtest import oos_evaluate


def print_report(stats, formula_str):
    sep = "=" * 60
    print(f"\n{sep}")
    print("  TAIEX Futures — Out-of-Sample Backtest Report")
    print(sep)
    print(f"  Formula       : {formula_str}")
    print(f"  Test Period   : {stats['n_days']} trading days")
    print(f"  Ann. Return   : {stats['ann_ret']:>8.2%}")
    print(f"  Ann. Vol      : {stats['vol']:>8.2%}")
    print(f"  Sharpe Ratio  : {stats['sharpe']:>8.2f}")
    print(f"  Max Drawdown  : {stats['max_dd']:>8.2%}")
    print(f"  Calmar Ratio  : {stats['calmar']:>8.2f}")
    print(f"  Total Return  : {stats['total_ret']:>8.2%}")
    print(f"  ---")
    print(f"  Long %        : {stats['long_pct']:>8.1%}")
    print(f"  Short %       : {stats['short_pct']:>8.1%}")
    print(f"  Flat %        : {stats['flat_pct']:>8.1%}")
    print(f"  Avg Turnover  : {stats['avg_turnover']:>8.3f}")
    print(sep)


def plot_equity(stats, save_path="taiex_performance.png"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping chart.")
        return

    plt.style.use("bmh")
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1, 1]})

    dates = stats["test_dates"]
    equity = stats["equity"]
    position = stats["position"]
    daily_ret = stats["daily_ret"]

    # Equity curve
    ax = axes[0]
    ax.plot(dates, equity, label="Strategy", linewidth=1.5, color="#2563eb")
    bench = (1 + np.array(daily_ret) * 0 + np.array(
        [stats["daily_ret"][i] / (stats["position"][i] if stats["position"][i] != 0 else 1)
         if stats["position"][i] != 0 else 0 for i in range(len(daily_ret))]
    ))
    # Simple buy-and-hold benchmark
    test_ret_raw = stats["daily_ret"] / np.where(np.abs(position) > 0, position, 1)
    test_ret_raw = np.nan_to_num(test_ret_raw, 0)
    bench_equity = (1 + test_ret_raw).cumprod()
    ax.plot(dates, bench_equity, label="Buy & Hold", alpha=0.5, linewidth=1, color="#9ca3af")
    ax.set_title(
        f"TAIEX Strategy: Ann Ret {stats['ann_ret']:.1%} | "
        f"Sharpe {stats['sharpe']:.2f} | MaxDD {stats['max_dd']:.1%}",
        fontsize=13,
    )
    ax.legend()
    ax.grid(True)

    # Position
    ax = axes[1]
    ax.fill_between(dates, position, 0, where=position > 0, color="#22c55e", alpha=0.4, label="Long")
    ax.fill_between(dates, position, 0, where=position < 0, color="#ef4444", alpha=0.4, label="Short")
    ax.set_ylabel("Position")
    ax.set_ylim(-1.5, 1.5)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True)

    # Drawdown
    ax = axes[2]
    dd = 1 - equity / np.maximum.accumulate(equity)
    ax.fill_between(dates, -dd, 0, color="#ef4444", alpha=0.3)
    ax.set_ylabel("Drawdown")
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Chart saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description="TAIEX AlphaGPT Trainer")
    parser.add_argument("--source", default="yfinance", choices=["yfinance", "csv"])
    parser.add_argument("--symbol", default="^TWII")
    parser.add_argument("--csv", dest="csv_path", default=None)
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default="2026-12-01")
    parser.add_argument("--iterations", type=int, default=None)
    args = parser.parse_args()

    # Override iterations if specified
    if args.iterations:
        from . import config
        config.TRAIN_ITERATIONS = args.iterations

    engine = TaiexDataEngine()
    engine.load(
        source=args.source,
        symbol=args.symbol,
        start=args.start,
        end=args.end,
        csv_path=args.csv_path,
    )

    miner = TaiexMiner(engine)
    miner.train()
    miner.save()

    if miner.best_formula_tokens is None:
        print("No valid formula found. Try increasing iterations or adjusting parameters.")
        return

    formula_str = miner.decode()
    print(f"\nBest Formula: {formula_str}")

    factor_all = miner.solve_one(miner.best_formula_tokens)
    if factor_all is None:
        print("Could not evaluate best formula on full dataset.")
        return

    stats = oos_evaluate(
        factor_all,
        engine.target_oto_ret,
        engine.raw_open,
        engine.raw_close,
        engine.dates,
        engine.split_idx,
    )

    print_report(stats, formula_str)
    plot_equity(stats)


if __name__ == "__main__":
    main()
