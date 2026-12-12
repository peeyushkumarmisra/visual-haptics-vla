# =============================================================================
# model_rt1_lite.py
# -----------------------------------------------------------------------------
# Target:
#   RT-1-lite: 6 frames + prompt -> 5 x 256 action logits.
#
# Physics / Math Implemented:
#   - Time folded into batch for the backbone: (B*6, 3, 224, 224) -> (B, 48, 256)
#   - Learned frame (6) and token (8) position embeddings, added.
#   - 4 pre-norm transformer blocks, 4 heads, D = 256.
#   - Frame-causal mask: token i may attend to token j only if frame(j) <= frame(i).
#     Written out by hand (no nn.TransformerEncoder): its fused inference path
#     does not export to ONNX reliably, and this keeps the mask explicit.
#   - Masked scores use -1e4 (not -inf): finite in FP16, exp(-1e4) = 0.
#   - Head: mean of the LAST frame's 8 tokens -> LayerNorm -> Linear -> (5, 256).
#   - Route head (training only): same pooled vector -> Linear -> (2,) blue/red.
#     Dense supervision for the prompt x stiffness decision; not exported.
#
# Inputs & Outputs:
#   In : frames (B, 6, 3, 224, 224) ImageNet-normalised RGB, prompt (B, 384)
#   Out: forward -> logits (B, 5, 256); forward_all -> (logits, route logits (B, 2))
# =============================================================================
# =============================================================================
# model_rt1_lite.py   (RT-1-lite + 1 proprioception token per frame)
# =============================================================================

import torch
from torch import nn

from rt1_physics_policy.config import STATE_DIM
from rt1_physics_policy.film_backbone import FilmBackbone
from rt1_physics_policy.token_learner import TokenLearner


def frame_causal_mask(num_frames, tokens_per_frame):
    """
    (N, N) bool, True = attention BLOCKED (key frame is later than query frame).
    """
    frame_of_token = torch.arange(num_frames).repeat_interleave(tokens_per_frame)
    return frame_of_token[None, :] > frame_of_token[:, None]


class SelfAttention(nn.Module):

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, blocked):
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.heads, dim // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (query @ key.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(blocked, -1e4)
        out = scores.softmax(dim=-1) @ value
        return self.proj(out.transpose(1, 2).reshape(batch, tokens, dim))


class TransformerBlock(nn.Module):

    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = SelfAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, blocked):
        x = x + self.dropout(self.attention(self.norm1(x), blocked))
        return x + self.dropout(self.mlp(self.norm2(x)))


class RT1Lite(nn.Module):

    def __init__(
        self,
        num_frames=6,
        tokens_per_frame=8,
        dim=256,
        depth=4,
        heads=4,
        num_bins=256,
        action_dim=5,
        embed_dim=384,
        state_dim=STATE_DIM,
        dropout=0.1,
        pretrained=True,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.tokens_per_frame = tokens_per_frame
        self.total_tokens_per_frame = tokens_per_frame + 1   # 8 visual + 1 proprio token
        self.num_bins = num_bins
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.backbone = FilmBackbone(embed_dim, pretrained)
        self.token_learner = TokenLearner(self.backbone.out_channels, tokens_per_frame, dim)
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.frame_position = nn.Parameter(torch.zeros(1, num_frames, 1, dim))
        self.token_position = nn.Parameter(torch.zeros(1, 1, self.total_tokens_per_frame, dim))
        nn.init.trunc_normal_(self.frame_position, std=0.02)
        nn.init.trunc_normal_(self.token_position, std=0.02)
        self.blocks = nn.ModuleList(TransformerBlock(dim, heads, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, action_dim * num_bins)
        self.route_head = nn.Linear(dim, 2)
        self.register_buffer(
            "blocked",
            frame_causal_mask(num_frames, self.total_tokens_per_frame),
            persistent=False,
        )

    def encode(self, frames, states, prompt_embed):
        """
        (B, T, 3, H, W), (B, T, 7), (B, E) -> transformer output (B, T*9, D).
        """
        batch, time = frames.shape[:2]
        images = frames.reshape(batch * time, *frames.shape[2:])
        prompts = prompt_embed[:, None, :].expand(batch, time, -1).reshape(batch * time, -1)
        vis_tokens = self.token_learner(self.backbone(images, prompts))
        vis_tokens = vis_tokens.reshape(batch, time, self.tokens_per_frame, -1)
        state_token = self.state_encoder(states).unsqueeze(2)                 # (B, T, 1, D)
        tokens = torch.cat([vis_tokens, state_token], dim=2)                  # (B, T, 9, D)
        tokens = tokens + self.frame_position + self.token_position
        x = tokens.reshape(batch, time * self.total_tokens_per_frame, -1)
        for block in self.blocks:
            x = block(x, self.blocked)
        return x

    def pooled(self, frames, states, prompt_embedding):
        x = self.encode(frames, states, prompt_embedding)
        return self.norm(x[:, -self.total_tokens_per_frame:]).mean(dim=1)     # (B, D)

    def forward(self, frames, states, prompt_embedding):
        """Action logits only: this is what ONNX exports and the robot runs."""
        last_frame = self.pooled(frames, states, prompt_embedding)
        return self.head(last_frame).reshape(-1, self.action_dim, self.num_bins)

    def forward_all(self, frames, states, prompt_embedding):
        """Training: (action logits (B, 5, 256), route logits (B, 2)) from the same vector."""
        last_frame = self.pooled(frames, states, prompt_embedding)
        actions = self.head(last_frame).reshape(-1, self.action_dim, self.num_bins)
        return actions, self.route_head(last_frame)

    def parameter_groups(self):
        """(pretrained backbone parameters, all new parameters) for two learning rates."""
        backbone = []
        backbone_ids = set()
        for p in self.backbone.features.parameters():
            backbone.append(p)
            backbone_ids.add(id(p))
        new = [p for p in self.parameters() if id(p) not in backbone_ids]
        return backbone, new