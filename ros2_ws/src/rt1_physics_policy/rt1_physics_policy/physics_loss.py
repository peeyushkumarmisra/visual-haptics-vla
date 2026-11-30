# =============================================================================
# physics_loss.py   (3.6, rule A: slip-justified grip)
# -----------------------------------------------------------------------------
# Target:
#   Penalise predicting a squeeze above the light-carry force on a soft, light
#   block: force the physics does not justify (no slip, so no need for more grip).
#
# Physics / Math Implemented:
#   - Argmax has no gradient, so use the expected force over the grip logits:
#       E[F_next] = sum_k softmax(z)_k * c_k     (c_k = bin centres, N)
#   - L_grip = mean_i  cap_active_i * relu(E[F_next]_i - 3 N)
#   - cap_active = soft AND light (ground truth, training only). The expert never
#     exceeds 3 N on these blocks, so L_grip only removes probability the policy
#     puts on bins the expert never used: it cannot fight the imitation target.
#   - Computed in FP32 outside autocast (softmax of FP16 logits loses precision).
#
# Inputs & Outputs:
#   In : grip logits (B, 256), centres (256,), cap_active (B,)
#   Out: scalar loss [N]
# =============================================================================

import torch

from rt1_physics_policy.config import SOFT_CARRY_FORCE_N


def expected_value(logits, centres):
    return logits.float().softmax(dim=-1) @ centres.float()


def overgrip_penalty(grip_logits, grip_centres, cap_active, cap_n=SOFT_CARRY_FORCE_N):
    excess = torch.relu(expected_value(grip_logits, grip_centres) - cap_n)
    return (cap_active.float() * excess).mean()