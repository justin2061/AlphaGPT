import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_float32_matmul_precision("high")

# --- Training ---
BATCH_SIZE = 1024
TRAIN_ITERATIONS = 500
MAX_SEQ_LEN = 10

# --- Backtest ---
POINT_VALUE_TX = 200        # 大台每點 200 TWD
POINT_VALUE_MTX = 50        # 小台每點 50 TWD
COMMISSION_RT = 60          # 來回手續費 (TWD)
TAX_RATE = 0.00002          # 期交稅 (萬分之二)
SLIPPAGE_TICKS = 1          # 滑點 1 點
COST_RATE = 0.0003          # 歸一化後雙邊總成本 (保守估計)

# --- Data ---
DATA_CACHE_DIR = "taiex_data"
TRAIN_RATIO = 0.8
