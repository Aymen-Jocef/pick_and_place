"""Two chunking policies: observation (79) -> next k actions (k x 26), both on normalised data."""
import torch
import torch.nn as nn

from x2pp.env.sim import ACT_DIM, OBS, OBS_DIM


class MLPChunk(nn.Module):
    def __init__(self, chunk, width=768, depth=3):
        super().__init__()
        self.chunk = chunk
        self.inp = nn.Sequential(nn.Linear(OBS_DIM, width), nn.LayerNorm(width), nn.GELU())
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
                                    for _ in range(depth))
        self.out = nn.Linear(width, chunk * ACT_DIM)

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h).view(-1, self.chunk, ACT_DIM)


class ACTLite(nn.Module):
    """One token per observation group, transformer encoder, and a decoder with k learned queries (ACT without the CVAE:
    the scripted expert is close to deterministic, so there is no style variable to infer)."""

    def __init__(self, chunk, d=192, heads=6, enc=3, dec=3):
        super().__init__()
        self.chunk, self.sizes = chunk, [n for _, n in OBS]
        self.emb = nn.ModuleList(nn.Sequential(nn.Linear(n, d), nn.GELU(), nn.Linear(d, d)) for n in self.sizes)
        self.pos = nn.Parameter(torch.randn(1, len(self.sizes), d) * 0.02)
        self.query = nn.Parameter(torch.randn(1, chunk, d) * 0.02)
        kw = dict(d_model=d, nhead=heads, dim_feedforward=3 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(**kw), enc, enable_nested_tensor=False)
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(**kw), dec)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ACT_DIM))

    def forward(self, x):
        t = torch.stack([e(p) for e, p in zip(self.emb, x.split(self.sizes, -1))], 1) + self.pos
        return self.out(self.dec(self.query.expand(x.shape[0], -1, -1), self.enc(t)))


def make(kind, chunk, cfg):
    return MLPChunk(chunk, **cfg["mlp"]) if kind == "mlp" else ACTLite(chunk, **cfg["act"])
