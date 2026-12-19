import torch
import torch.nn as nn

from .ops import OPS_CONFIG
from .config import MAX_SEQ_LEN


class AlphaGPT(nn.Module):
    """
    Transformer that generates trading formula token sequences.
    Adapted from times.py for the TAIEX factor set.
    """

    def __init__(self, n_features: int, d_model: int = 64, n_head: int = 4, n_layer: int = 2):
        super().__init__()
        self.n_features = n_features
        self.ops_list = [cfg[0] for cfg in OPS_CONFIG]
        self.vocab_size = n_features + len(OPS_CONFIG)

        self.token_emb = nn.Embedding(self.vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, MAX_SEQ_LEN + 1, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=128,
            batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=n_layer)

        self.ln_f = nn.LayerNorm(d_model)
        self.head_actor = nn.Linear(d_model, self.vocab_size)
        self.head_critic = nn.Linear(d_model, 1)

    def forward(self, idx):
        B, T = idx.size()
        x = self.token_emb(idx) + self.pos_emb[:, :T, :]
        mask = nn.Transformer.generate_square_subsequent_mask(T).to(idx.device)
        x = self.blocks(x, mask=mask, is_causal=True)
        x = self.ln_f(x)
        last = x[:, -1, :]
        return self.head_actor(last), self.head_critic(last)
