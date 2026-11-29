# ==================================================================================================
# token_learner.py   (3.3)
# --------------------------------------------------------------------------------------------------
# Target:
#   Compress each frame's 7x7 feature map into 8 tokens (RT-1's TokenLearner).
#
# Physics / Math Implemented:
#   - Per position p: z_p = LayerNorm(x_p)  (576 channels)
#   - S attention maps a_s(p) = softmax over the 49 positions of MLP(z_p)_s
#     (each map sums to 1: token s is a learned weighted average of positions)
#   - token_s = W_proj * sum_p a_s(p) z_p,  576 -> 256
#   RT-1 uses sigmoid maps with a spatial mean; softmax keeps the same idea with
#   weights that cannot all vanish.
#
# Inputs & Outputs:
#   In : (N, 576, 7, 7)      Out: (N, 8, 256)
# ==================================================================================================
import torch
from torch import nn

class TokenLearner(nn.Module):

    def __init__(self, in_channels=576, num_tokens=8, token_dim=256, hidden_dim=64):
        super().__init__()
        self.norm = nn.LayerNorm(in_channels)
        self.attention = nn.Sequential(
            nn.Linear(in_channels, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, num_tokens)
        )
        self.project = nn.Linear(in_channels, token_dim)

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        positions = self.norm(feature_map.flatten(2).transpose(1,2))
        weights = self.attention(positions).softmax(dim=1)
        tokens = weights.transpose(1,2) @ positions
        return self.project(tokens)