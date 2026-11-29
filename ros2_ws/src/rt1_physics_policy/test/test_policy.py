# =============================================================================
# test_policy.py   (CPU only, no downloads: pretrained=False everywhere)
# -----------------------------------------------------------------------------
# One test per roadmap check: 3.1 round trip, 3.2 FiLM identity, 3.3 shape,
# 3.4 shape + frame causality + size, 3.6 physics loss, 4.3 guardrail truth table.
# Run:  cd /workspace/ros2_ws/src/rt1_physics_policy && python3 -m pytest test -q
# =============================================================================

import torch
import pytest
import numpy as np
from rt1_physics_policy.model_rt1_lite import RT1Lite
from rt1_physics_policy.film_backbone import FilmBackbone
from rt1_physics_policy.physics_loss import crush_penalty
from rt1_physics_policy.token_learner import TokenLearner
from rt1_physics_policy.action_tokenizer import ActionTokenizer
from rt1_physics_policy.dataset import preprocess_frames, window_indices
from rt1_physics_policy.physics_guardrail import GuardrailConfig, ProbeState, guard_grip_force



# --- 3.1 -------------------------------------------------------------------------------
def test_tokenizer_round_trip_and_clamp():
    tokenizer   = ActionTokenizer(
        [-0.1, -0.05, -0.2, -0.3, -1.0], 
        [0.1, 0.07, 0.2, 0.3, 7.0]
    )
    actions     = np.random.default_rng(0).uniform(
        tokenizer.low, 
        tokenizer.high, 
        size=(10000, 5)
    )
    error       = np.abs(tokenizer.decode(tokenizer.encode(actions)) - actions)
    assert np.all(error <= tokenizer.width / 2 + 1e-12)
    assert np.all(tokenizer.encode(tokenizer.low - 1.0) == 0)
    assert np.all(tokenizer.encode(tokenizer.high) == 255)
    assert np.all(tokenizer.encode(tokenizer.high + 1.0) == 255)

def test_window_padding():
    assert window_indices(0) == [0, 0, 0, 0, 0, 0]
    assert window_indices(2) == [0, 0, 0, 0, 1, 2]
    assert window_indices(9) == [4, 5, 6, 7, 8, 9]

def test_preprocess_shape():
    frames = np.zeros((6, 224, 224, 3), dtype=np.uint8)
    assert preprocess_frames(frames).shape == (6, 3, 224, 224)

# --- 3.2 / 3.3 -----------------------------------------------------------------------
def test_film_is_identity_at_init():
    backbone        = FilmBackbone(pretrained=False).eval()
    images, prompt  = torch.randn(2, 3, 224, 224), torch.randn(2, 384)
    with torch.no_grad():
        out         = backbone(images, prompt)
        plain       = backbone.features(images)
    assert out.shape == (2, 576, 7, 7)
    assert torch.equal(out, plain)


def test_token_learner_shape():
    assert TokenLearner()(torch.randn(3, 576, 7, 7)).shape == (3, 8, 256)

def test_model_shape_causality_and_size():
    model               = RT1Lite(pretrained=False).eval()
    frames              = torch.randn(2, 6, 3, 224, 224)
    prompt              = torch.randn(2, 384)
    with torch.no_grad():
        assert model(frames, prompt).shape == (2, 5, 256)
        before          = model.encode(frames, prompt)
        changed         = frames.clone()
        changed[:, 5]   = torch.randn_like(changed[:, 5])
        after           = model.encode(changed, prompt)
    assert torch.allclose(before[:, :40], after[:, :40], atol=1e-5)    # frames 1-5 untouched
    assert not torch.allclose(before[:, 40:], after[:, 40:])           # frame 6 did change
    millions            = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"parameters: {millions:.2f} M")
    assert 3.0 < millions < 7.0

def test_crush_penalty():
    centres                 = torch.linspace(-1.0, 7.0, 256)
    squeeze_more            = torch.full((2, 256), -20.0)
    squeeze_more[:, 200]    = 20.0                                         # E[F] ~ 5.3 N
    force_now               = torch.tensor([2.0, 2.0])
    below                   = crush_penalty(
        squeeze_more, 
        centres, 
        force_now, 
        torch.tensor([0.1, 0.1]), 
        0.3
    )
    assert below.item() == 0.0                                          # eps < eps_max
    opening = torch.full((2, 256), -20.0)
    opening[:, 0] = 20.0                                                # E[F] ~ -1 N
    assert crush_penalty(
        opening, 
        centres, 
        force_now, 
        torch.tensor([0.5, 0.5]), 
        0.3
    ).item() == 0.0
    logits  = squeeze_more.clone().requires_grad_(True)
    loss    = crush_penalty(
        logits, 
        centres, 
        force_now, 
        torch.tensor([0.5, 0.5]), 
        0.3
    )
    loss.backward()
    assert loss.item() > 3.0 and logits.grad.abs().sum().item() > 0.0

CONFIG          = GuardrailConfig(eps_max=0.3)
OK              = ProbeState(valid=True, latched=True, eps_vis=0.1, dy_rel_px=0.0, age_s=0.02)
CRUSHED         = ProbeState(True, True, 0.4, 0.0, 0.02)
SLIPPING        = ProbeState(True, True, 0.1, 8.0, 0.02)
BOTH            = ProbeState(True, True, 0.4, 8.0, 0.02)
STALE           = ProbeState(True, True, 0.1, 0.0, 0.5)
INVALID         = ProbeState(False, True, 0.1, 0.0, 0.02)
UNLATCHED_SLIP  = ProbeState(True, False, 0.0, 8.0, 0.02)


@pytest.mark.parametrize("requested, applied, probe, latched_in, expected, rule, latched_out", 
[
    (-1.0,  2.0, CRUSHED        , False, -1.0, ""     , False),     # opening always passes
    ( 2.0,  2.0, CRUSHED        , False,  2.0, ""     , False),     # holding always passes
    ( 3.0,  2.0, OK             , False,  3.0, ""     , False),     # normal closing passes
    ( 3.0,  2.0, CRUSHED        , False,  2.0, "CRUSH", False),     # no extra squeeze on a crushed block
    ( 2.0,  2.0, SLIPPING       , False,  4.5, "SLIP" , True) ,     # slipping -> regrasp force, latched
    ( 2.0,  4.5, OK             , True ,  4.5, "SLIP" , True) ,     # slip reading cleared: floor HOLDS
    (-1.0,  4.5, OK             , True , -1.0, ""     , False),     # opening clears the latch
    ( 6.0,  2.0, SLIPPING       , False,  6.0, ""     , True) ,     # already asking for more than regrasp
    ( 2.0,  2.0, BOTH           , False,  2.0, ""     , True) ,     # crush wins over slip: no increase
    (-1.0,  2.0, SLIPPING       , False, -1.0, ""     , False),     # release in the bin is never blocked
    ( 3.0,  2.0, STALE          , False,  2.0, "STALE", False),     # stale data: no closing
    ( 3.0,  2.0, INVALID        , False,  2.0, "STALE", False),     # invalid data: no closing
    ( 2.0, -1.0, STALE          , False,  0.3, "STALE", False),     # ...except up to contact force
    ( 0.3, -1.0, INVALID        , False,  0.3, ""     , False),     # contact itself always allowed
    ( 2.0,  2.0, UNLATCHED_SLIP , False,  2.0, ""     , False),     # dy_rel means nothing before the W0 latch
    ( 9.0,  2.0, OK             , False,  7.0, "CAP"  , False),     # never above the gripper's max
])
def test_guardrail_truth_table(requested, applied, probe, latched_in, expected, rule, latched_out):
    result = guard_grip_force(requested, applied, probe, CONFIG, latched_in)
    assert result == (pytest.approx(expected), rule, latched_out)