import torch
from .ops import OPS_CONFIG


class StackVM:
    """
    Stack-based virtual machine that executes formula token sequences.

    Token layout:
      0 .. n_features-1          → push feature[i] onto stack
      n_features .. vocab_size-1 → execute operator from OPS_CONFIG
    """

    def __init__(self, n_features: int):
        self.n_features = n_features
        self.op_func = {i + n_features: cfg[1] for i, cfg in enumerate(OPS_CONFIG)}
        self.op_arity = {i + n_features: cfg[2] for i, cfg in enumerate(OPS_CONFIG)}

    def execute(self, tokens, feat_data):
        """
        Parameters
        ----------
        tokens : list[int]
            Formula token sequence.
        feat_data : Tensor [N_features, T]
            Feature matrix (single instrument, time series).

        Returns
        -------
        Tensor [T] or None if the formula is invalid.
        """
        stack = []
        try:
            for t in reversed(tokens):
                if t < self.n_features:
                    stack.append(feat_data[t])
                elif t in self.op_func:
                    arity = self.op_arity[t]
                    if len(stack) < arity:
                        return None
                    args = [stack.pop() for _ in range(arity)]
                    res = self.op_func[t](*args)
                    if torch.isnan(res).any():
                        res = torch.nan_to_num(res)
                    stack.append(res)
                else:
                    return None
            if len(stack) >= 1:
                final = stack[-1]
                if final.std() < 1e-4:
                    return None
                return final
        except Exception:
            return None
        return None
