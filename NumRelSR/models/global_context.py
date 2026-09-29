import torch
from torch import nn
import torch.nn.functional as F


class GlobalCrossAttentionFiLM3D(nn.Module):
    def __init__(
        self,
        feat_channels: int,
        ctx_in_channels: int = 25,
        attn_dim: int = 64,
        num_heads: int = 4,
        query_tokens: int = 1,
        dtype: torch.dtype = torch.double,
    ):
        super().__init__()
        if attn_dim % num_heads != 0:
            raise ValueError(f"attn_dim={attn_dim} must be divisible by num_heads={num_heads}")
        if query_tokens not in (1, 8):
            raise ValueError("query_tokens must be 1 (GAP) or 8 (2x2x2 pooled tokens)")

        self.dtype = dtype
        self.feat_channels = int(feat_channels)
        self.ctx_in_channels = int(ctx_in_channels)
        self.attn_dim = int(attn_dim)
        self.num_heads = int(num_heads)
        self.head_dim = int(attn_dim // num_heads)
        self.query_tokens = int(query_tokens)

        self.ctx_proj = nn.Conv3d(
            self.ctx_in_channels,
            self.attn_dim,
            kernel_size=1,
            bias=False,
        ).to(dtype=self.dtype)

        self.q_proj = nn.Linear(self.feat_channels, self.attn_dim, bias=False).to(dtype=self.dtype)
        self.k_proj = nn.Linear(self.attn_dim, self.attn_dim, bias=False).to(dtype=self.dtype)
        self.v_proj = nn.Linear(self.attn_dim, self.attn_dim, bias=False).to(dtype=self.dtype)

        self.film = nn.Sequential(
            nn.Linear(self.attn_dim, 2 * self.feat_channels, bias=True).to(dtype=self.dtype),
        )

    def _make_queries(self, feats: torch.Tensor) -> torch.Tensor:
        # feats: (B, C, D, H, W)
        if self.query_tokens == 1:
            q = feats.mean(dim=(2, 3, 4))  # (B, C)
            return q.unsqueeze(1)  # (B, 1, C)

        # 2x2x2 pooled tokens => 8 queries
        pooled = F.adaptive_avg_pool3d(feats, output_size=(2, 2, 2))  # (B, C, 2, 2, 2)
        q = pooled.flatten(2).transpose(1, 2)  # (B, 8, C)
        return q

    def forward(self, feats: torch.Tensor, global_ctx: torch.Tensor) -> torch.Tensor:
        """Fuse global level context into local 3D features.

        Args:
            feats: (B, C, D, H, W)
            global_ctx: (B, Cctx, Xg, Yg, Zg) typically Cctx=25

        Returns:
            Fused features with same shape as feats.
        """
        feats = feats.to(self.dtype)
        global_ctx = global_ctx.to(device=feats.device, dtype=self.dtype)

        b, c, _, _, _ = feats.shape
        if c != self.feat_channels:
            raise ValueError(f"Expected feats channels {self.feat_channels}, got {c}")
        if global_ctx.dim() != 5 or global_ctx.shape[0] != b or global_ctx.shape[1] != self.ctx_in_channels:
            raise ValueError(
                f"Expected global_ctx shape (B,{self.ctx_in_channels},Xg,Yg,Zg) with B={b}, got {tuple(global_ctx.shape)}"
            )

        # Build queries from local features
        q_tokens = self._make_queries(feats)  # (B, Nq, C)
        q = self.q_proj(q_tokens)  # (B, Nq, attn_dim)

        # Build keys/values from global memory map
        g = self.ctx_proj(global_ctx)  # (B, attn_dim, Xg, Yg, Zg)
        g_tokens = g.flatten(2).transpose(1, 2)  # (B, Ng, attn_dim)
        k = self.k_proj(g_tokens)  # (B, Ng, attn_dim)
        v = self.v_proj(g_tokens)  # (B, Ng, attn_dim)

        # Multi-head attention (manual, batch-first)
        # Reshape to heads
        n_q = q.shape[1]
        n_g = k.shape[1]
        qh = q.view(b, n_q, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, Nq, Hd)
        kh = k.view(b, n_g, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, Ng, Hd)
        vh = v.view(b, n_g, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, Ng, Hd)

        scores = torch.matmul(qh, kh.transpose(-2, -1)) * (self.head_dim ** -0.5)  # (B, H, Nq, Ng)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, vh)  # (B, H, Nq, Hd)
        ctx = ctx.transpose(1, 2).contiguous().view(b, n_q, self.attn_dim)  # (B, Nq, attn_dim)

        ctx_vec = ctx.mean(dim=1)  # (B, attn_dim)
        film_params = self.film(ctx_vec)  # (B, 2C)
        gamma, beta = film_params[:, :c], film_params[:, c:]
        gamma = gamma.view(b, c, 1, 1, 1)
        beta = beta.view(b, c, 1, 1, 1)

        return feats * (1.0 + gamma) + beta
