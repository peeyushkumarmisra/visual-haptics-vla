# =============================================================================
# physics_loss.py   (3.6)
# -----------------------------------------------------------------------------
# Target:
#   Penalise predicting MORE squeeze while the block is already visibly
#   compressed beyond eps_max.
#
# Physics / Math Implemented:
#   - Argmax has no gradient, so use the expected force over the grip logits:
#       E[F_next] = sum_k softmax(z)_k * c_k     (c_k = bin centres, N)
#   - L_crush = mean_i  1[eps_i >= eps_max] * relu(E[F_next]_i - F_now_i)
#   - eps_vis is logged data per sample (an input), never predicted.
#   - Computed in FP32 outside autocast (softmax of FP16 logits loses precision).
#
# Inputs & Outputs:
#   In : grip logits (B, 256), centres (256,), F_now (B,), eps (B,), eps_max
#   Out: scalar loss [N]
# =============================================================================

import torch

def expected_value(logits, centres):
    return logits.float().softmax(dim=1) @ centres.float()

def crush_penalty(grip_logits, grip_centres, force_now, eps, eps_max):
    increase = torch.relu(expected_value(grip_logits, grip_centres) - force_now.float())
    active = (eps.float() >= eps_max).float()
    return (active * increase).mean()
