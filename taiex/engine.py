import torch
import torch.nn as nn
from torch.distributions import Categorical
from tqdm import tqdm
import json
import os

from .config import DEVICE, BATCH_SIZE, TRAIN_ITERATIONS, MAX_SEQ_LEN
from .ops import OPS_CONFIG
from .data_loader import TaiexDataEngine
from .model import AlphaGPT
from .vm import StackVM
from .backtest import futures_backtest_batch


class TaiexMiner:
    """REINFORCE-based formula miner for TAIEX futures."""

    def __init__(self, engine: TaiexDataEngine):
        self.engine = engine
        n_features = engine.feat_data.shape[0]
        self.n_features = n_features

        self.model = AlphaGPT(n_features=n_features).to(DEVICE)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=3e-4, weight_decay=1e-5)
        self.vm = StackVM(n_features=n_features)

        self.vocab_size = self.model.vocab_size
        self.op_arity = {i + n_features: cfg[2] for i, cfg in enumerate(OPS_CONFIG)}

        self.best_sortino = -10.0
        self.best_formula_tokens = None
        self.history = {"step": [], "avg_reward": [], "best": [], "valid_rate": []}

    def _build_feature_names(self):
        return self.engine.feature_names + [cfg[0] for cfg in OPS_CONFIG]

    def _action_mask(self, open_slots, step):
        """Strict mask ensuring generated token sequences form valid expression trees."""
        B = open_slots.shape[0]
        mask = torch.full((B, self.vocab_size), float("-inf"), device=DEVICE)
        remaining = MAX_SEQ_LEN - step

        done = open_slots == 0
        mask[done, 0] = 0.0

        active = ~done
        mask[active, :self.n_features] = 0.0

        can_op = active & (open_slots < remaining)
        if can_op.any():
            mask[can_op, self.n_features:] = 0.0

        return mask

    def solve_one(self, tokens):
        return self.vm.execute(tokens, self.engine.feat_data)

    def solve_batch(self, token_seqs):
        B = token_seqs.shape[0]
        T = self.engine.feat_data.shape[1]
        results = torch.zeros((B, T), device=DEVICE)
        valid_mask = torch.zeros(B, dtype=torch.bool, device=DEVICE)

        for i in range(B):
            res = self.solve_one(token_seqs[i].cpu().tolist())
            if res is not None:
                results[i] = res
                valid_mask[i] = True
        return results, valid_mask

    def train(self):
        print(f"Training: {TRAIN_ITERATIONS} iters, batch={BATCH_SIZE}, seq_len={MAX_SEQ_LEN}")
        print(f"Vocab: {self.n_features} features + {len(OPS_CONFIG)} ops = {self.vocab_size}")
        pbar = tqdm(range(TRAIN_ITERATIONS))

        arity_tens = torch.zeros(self.vocab_size, dtype=torch.long, device=DEVICE)
        for k, v in self.op_arity.items():
            arity_tens[k] = v

        for _ in pbar:
            B = BATCH_SIZE
            open_slots = torch.ones(B, dtype=torch.long, device=DEVICE)
            log_probs, tokens = [], []
            curr_inp = torch.zeros((B, 1), dtype=torch.long, device=DEVICE)

            for step in range(MAX_SEQ_LEN):
                logits, _ = self.model(curr_inp)
                mask = self._action_mask(open_slots, step)
                dist = Categorical(logits=logits + mask)
                action = dist.sample()

                log_probs.append(dist.log_prob(action))
                tokens.append(action)
                curr_inp = torch.cat([curr_inp, action.unsqueeze(1)], dim=1)

                is_op = action >= self.n_features
                delta = torch.full((B,), -1, device=DEVICE)
                op_delta = arity_tens[action] - 1
                delta = torch.where(is_op, op_delta, delta)
                delta[open_slots == 0] = 0
                open_slots += delta

            seqs = torch.stack(tokens, dim=1)

            with torch.no_grad():
                f_vals, valid_mask = self.solve_batch(seqs)
                valid_idx = torch.where(valid_mask)[0]
                rewards = torch.full((B,), -1.0, device=DEVICE)

                if len(valid_idx) > 0:
                    bt_scores = futures_backtest_batch(
                        f_vals[valid_idx],
                        self.engine.target_oto_ret,
                        self.engine.split_idx,
                    )
                    rewards[valid_idx] = bt_scores

                    best_sub = torch.argmax(bt_scores)
                    current_best = bt_scores[best_sub].item()
                    if current_best > self.best_sortino:
                        self.best_sortino = current_best
                        self.best_formula_tokens = seqs[valid_idx[best_sub]].cpu().tolist()

            adv = rewards - rewards.mean()
            loss = -(torch.stack(log_probs, 1).sum(1) * adv).mean()

            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

            valid_rate = len(valid_idx) / B if B > 0 else 0
            self.history["step"].append(len(self.history["step"]))
            self.history["avg_reward"].append(rewards.mean().item())
            self.history["best"].append(self.best_sortino)
            self.history["valid_rate"].append(valid_rate)

            pbar.set_postfix({
                "Valid": f"{valid_rate:.0%}",
                "AvgRew": f"{rewards.mean():.2f}",
                "Best": f"{self.best_sortino:.2f}",
            })

    def decode(self, tokens=None):
        """Decode token sequence into a human-readable formula string."""
        if tokens is None:
            tokens = self.best_formula_tokens
        if tokens is None:
            return "N/A"
        names = self._build_feature_names()
        stream = list(tokens)

        def _parse():
            if not stream:
                return ""
            t = stream.pop(0)
            if t < self.n_features:
                return names[t]
            args = [_parse() for _ in range(self.op_arity.get(t + self.n_features - self.n_features, 1))]
            op_idx = t - self.n_features
            if op_idx < len(OPS_CONFIG):
                return f"{OPS_CONFIG[op_idx][0]}({','.join(args)})"
            return "?"

        # Tokens are reversed-Polish; decode accordingly
        stream_rev = list(reversed(tokens))
        stack = []
        for t in tokens:
            if t < self.n_features:
                stack.append(names[t])
            else:
                op_idx = t - self.n_features
                if op_idx < len(OPS_CONFIG):
                    arity = OPS_CONFIG[op_idx][2]
                    if len(stack) >= arity:
                        args = [stack.pop() for _ in range(arity)]
                        stack.append(f"{OPS_CONFIG[op_idx][0]}({', '.join(args)})")
                    else:
                        stack.append("?")
        return stack[-1] if stack else "N/A"

    def save(self, path="best_taiex_strategy.json"):
        result = {
            "formula": self.best_formula_tokens,
            "sortino": self.best_sortino,
            "decoded": self.decode(),
            "features": self.engine.feature_names,
        }
        with open(path, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"Saved to {path}")

        with open("taiex_training_history.json", "w") as f:
            json.dump(self.history, f)
