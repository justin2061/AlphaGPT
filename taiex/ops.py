import torch


def _ts_delay(x: torch.Tensor, d: int) -> torch.Tensor:
    if d == 0:
        return x
    if x.dim() == 1:
        pad = torch.zeros(d, device=x.device)
        return torch.cat([pad, x[:-d]])
    pad = torch.zeros((x.shape[0], d), device=x.device)
    return torch.cat([pad, x[:, :-d]], dim=1)


def _ts_delta(x: torch.Tensor, d: int) -> torch.Tensor:
    return x - _ts_delay(x, d)


def _ts_zscore(x: torch.Tensor, d: int) -> torch.Tensor:
    if d <= 1:
        return torch.zeros_like(x)
    if x.dim() == 1:
        T = x.shape[0]
        pad = torch.zeros(d - 1, device=x.device)
        x_pad = torch.cat([pad, x])
        windows = x_pad.unfold(0, d, 1)
        mean = windows.mean(dim=-1)
        std = windows.std(dim=-1) + 1e-6
        return (x - mean) / std
    B, T = x.shape
    pad = torch.zeros((B, d - 1), device=x.device)
    x_pad = torch.cat([pad, x], dim=1)
    windows = x_pad.unfold(1, d, 1)
    mean = windows.mean(dim=-1)
    std = windows.std(dim=-1) + 1e-6
    return (x - mean) / std


def _ts_decay_linear(x: torch.Tensor, d: int) -> torch.Tensor:
    if d <= 1:
        return x
    if x.dim() == 1:
        T = x.shape[0]
        pad = torch.zeros(d - 1, device=x.device)
        x_pad = torch.cat([pad, x])
        windows = x_pad.unfold(0, d, 1)
        w = torch.arange(1, d + 1, device=x.device, dtype=x.dtype)
        w = w / w.sum()
        return (windows * w).sum(dim=-1)
    B, T = x.shape
    pad = torch.zeros((B, d - 1), device=x.device)
    x_pad = torch.cat([pad, x], dim=1)
    windows = x_pad.unfold(1, d, 1)
    w = torch.arange(1, d + 1, device=x.device, dtype=x.dtype)
    w = w / w.sum()
    return (windows * w).sum(dim=-1)


def _ts_max(x: torch.Tensor, d: int) -> torch.Tensor:
    if d <= 1:
        return x
    if x.dim() == 1:
        pad = torch.full((d - 1,), float("-inf"), device=x.device)
        x_pad = torch.cat([pad, x])
        windows = x_pad.unfold(0, d, 1)
        return windows.max(dim=-1)[0]
    B, T = x.shape
    pad = torch.full((B, d - 1), float("-inf"), device=x.device)
    x_pad = torch.cat([pad, x], dim=1)
    windows = x_pad.unfold(1, d, 1)
    return windows.max(dim=-1)[0]


def _ts_min(x: torch.Tensor, d: int) -> torch.Tensor:
    if d <= 1:
        return x
    if x.dim() == 1:
        pad = torch.full((d - 1,), float("inf"), device=x.device)
        x_pad = torch.cat([pad, x])
        windows = x_pad.unfold(0, d, 1)
        return windows.min(dim=-1)[0]
    B, T = x.shape
    pad = torch.full((B, d - 1), float("inf"), device=x.device)
    x_pad = torch.cat([pad, x], dim=1)
    windows = x_pad.unfold(1, d, 1)
    return windows.min(dim=-1)[0]


def _op_gate(cond: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    mask = (cond > 0).float()
    return mask * x + (1.0 - mask) * y


OPS_CONFIG = [
    # Arithmetic
    ("ADD", lambda x, y: x + y, 2),
    ("SUB", lambda x, y: x - y, 2),
    ("MUL", lambda x, y: x * y, 2),
    ("DIV", lambda x, y: x / (y + 1e-6 * torch.sign(y)), 2),
    # Unary
    ("NEG", lambda x: -x, 1),
    ("ABS", lambda x: torch.abs(x), 1),
    ("SIGN", lambda x: torch.sign(x), 1),
    # Time-series
    ("DELTA1", lambda x: _ts_delta(x, 1), 1),
    ("DELTA5", lambda x: _ts_delta(x, 5), 1),
    ("MA10", lambda x: _ts_decay_linear(x, 10), 1),
    ("MA20", lambda x: _ts_decay_linear(x, 20), 1),
    ("STD20", lambda x: _ts_zscore(x, 20), 1),
    ("MAX10", lambda x: _ts_max(x, 10), 1),
    ("MIN10", lambda x: _ts_min(x, 10), 1),
    ("DELAY1", lambda x: _ts_delay(x, 1), 1),
    # Conditional
    ("GATE", _op_gate, 3),
]
