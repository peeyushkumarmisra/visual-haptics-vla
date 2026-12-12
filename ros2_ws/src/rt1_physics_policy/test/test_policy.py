# =============================================================================
# test_policy.py   (CPU only, no downloads: pretrained=False everywhere)
# -----------------------------------------------------------------------------
# One test per roadmap check: 3.1 round trip, 3.2 FiLM identity, 3.3 shape,
# 3.4 shape + frame causality + size + route head, 3.5 route labels, 3.6 rule-A loss,
# 4.3 guardrail truth table.
# Run:  cd /workspace/ros2_ws/src/rt1_physics_policy && python3 -m pytest test -q
# =============================================================================

import numpy as np
import pytest
import torch
from rt1_physics_policy.embed_prompts import load_embeddings
from rt1_physics_policy.action_tokenizer import ActionTokenizer
from rt1_physics_policy.dataset import preprocess_frames, route_labels, window_indices
from rt1_physics_policy.film_backbone import FilmBackbone
from rt1_physics_policy.model_rt1_lite import RT1Lite
from rt1_physics_policy.physics_guardrail import GuardrailConfig, GuardState, ProbeState, guard_grip_force
from rt1_physics_policy.physics_loss import overgrip_penalty
from rt1_physics_policy.token_learner import TokenLearner


# --- 3.1 -------------------------------------------------------------------------------
def test_tokenizer_round_trip_and_clamp():
    tokenizer = ActionTokenizer([-0.1, -0.05, -0.2, -0.3, -1.0], [0.1, 0.07, 0.2, 0.3, 7.0])
    actions = np.random.default_rng(0).uniform(tokenizer.low, tokenizer.high, size=(10000, 5))
    error = np.abs(tokenizer.decode(tokenizer.encode(actions)) - actions)
    assert np.all(error <= tokenizer.width / 2 + 1e-12)
    assert np.all(tokenizer.encode(tokenizer.low - 1.0) == 0)
    assert np.all(tokenizer.encode(tokenizer.high) == 255)
    assert np.all(tokenizer.encode(tokenizer.high + 1.0) == 255)


def test_window_padding():
    assert window_indices(0) == [0, 0, 0, 0, 0, 0]
    assert window_indices(2) == [0, 0, 0, 0, 1, 2]
    assert window_indices(9) == [4, 5, 6, 7, 8, 9]


def test_route_labels():
    #            HOME HOME LIFT LIFT ROUTE ROUTE ROUTE(onset) ROUTE RELEASE
    fsm = np.array([1, 1, 4, 4, 5, 5, 5, 5, 6])
    labels = route_labels(fsm, onset=6, label=1, length=8)
    assert labels.tolist() == [-1, -1, 1, 1, 1, 1, 1, -1]
    assert np.all(route_labels(fsm, onset=None, label=1, length=8) == -1)

def test_whitened_prompts_are_equidistant(tmp_path):
    rng = np.random.default_rng(0)
    base = rng.normal(size=384)
    raw = np.stack([base + 0.1 * rng.normal(size=384) for _ in range(4)])   # cosine ~0.99
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    ids = np.array(["a", "b", "c", "d"])
    np.savez(tmp_path / "e.npz", ids=ids, texts=ids, embeddings=raw.astype(np.float32))
    e = load_embeddings(tmp_path / "e.npz")
    for i, j in [("a", "b"), ("a", "c"), ("c", "d")]:
        assert float(e[i] @ e[j]) == pytest.approx(-1 / 3, abs=1e-4)

def test_preprocess_shape():
    frames = np.zeros((6, 224, 224, 3), dtype=np.uint8)
    assert preprocess_frames(frames).shape == (6, 3, 224, 224)


# --- 3.2 / 3.3 -----------------------------------------------------------------------
def test_film_is_identity_at_init():
    backbone = FilmBackbone(pretrained=False).eval()
    images, prompt = torch.randn(2, 3, 224, 224), torch.randn(2, 384)
    with torch.no_grad():
        out = backbone(images, prompt)
        plain = backbone.features(images)
    assert out.shape == (2, 576, 7, 7)
    assert torch.equal(out, plain)


def test_token_learner_shape():
    assert TokenLearner()(torch.randn(3, 576, 7, 7)).shape == (3, 8, 256)


# --- 3.4 -------------------------------------------------------------------------------
def test_model_shape_causality_and_size():
    model = RT1Lite(pretrained=False).eval()
    frames = torch.randn(2, 6, 3, 224, 224)
    states = torch.randn(2, 6, 7)
    prompt = torch.randn(2, 384)
    with torch.no_grad():
        assert model(frames, states, prompt).shape == (2, 5, 256)
        actions, route = model.forward_all(frames, states, prompt)
        assert torch.equal(actions, model(frames, states, prompt)) and route.shape == (2, 2)
        before = model.encode(frames, states, prompt)
        changed = frames.clone()
        changed[:, 5] = torch.randn_like(changed[:, 5])
        after = model.encode(changed, states, prompt)
    assert torch.allclose(before[:, :45], after[:, :45], atol=1e-5)    # frames 1-5 untouched (5 x 9)
    assert not torch.allclose(before[:, 45:], after[:, 45:])            # frame 6 did change
    millions = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"parameters: {millions:.2f} M")
    assert 3.0 < millions < 7.0


# --- 3.6 -------------------------------------------------------------------------------
def test_overgrip_penalty():
    centres = torch.linspace(-1.0, 7.0, 256)
    at_six = torch.full((2, 256), -20.0)
    at_six[:, 223] = 20.0                                               # E[F] ~ 6 N
    soft_light, other = torch.tensor([1.0, 1.0]), torch.tensor([0.0, 0.0])
    assert overgrip_penalty(at_six, centres, other).item() == 0.0       # heavy or stiff: allowed
    at_three = torch.full((2, 256), -20.0)
    at_three[:, 120] = 20.0                                             # E[F] ~ 2.8 N
    assert overgrip_penalty(at_three, centres, soft_light).item() == 0.0  # within the light carry
    logits = at_six.clone().requires_grad_(True)
    loss = overgrip_penalty(logits, centres, soft_light)
    loss.backward()
    assert 2.5 < loss.item() < 3.5 and logits.grad.abs().sum().item() > 0.0


# --- 4.3 -------------------------------------------------------------------------------
CONFIG = GuardrailConfig()
OK = ProbeState(valid=True, latched=True, eps_vis=0.03, dy_rel_px=0.0, age_s=0.02)
SOFT = ProbeState(True, True, 0.15, 0.0, 0.02)          # soft block, compressed
SLIPPING = ProbeState(True, True, 0.15, 10.0, 0.02)
OPENING_SLIP = ProbeState(True, True, -0.45, 25.0, 0.02)  # fingers wider than W0 while opening
STIFF_AT_6N = ProbeState(True, True, 0.11, 0.0, 0.02)   # stiff blocks reach 0.118 at 6 N
STALE = ProbeState(True, True, 0.03, 0.0, 0.5)
INVALID = ProbeState(False, True, 0.03, 0.0, 0.02)
UNLATCHED_SLIP = ProbeState(True, False, 0.0, 8.0, 0.02)
S = GuardState


@pytest.mark.parametrize("requested, applied, probe, state_in, in_carry, expected, rule, state_out", [
    (-1.0, 2.0, SOFT, S(), False, -1.0, "", S(True, False, False, 0)),            # opening always passes
    (2.0, 2.0, SOFT, S(), False, 2.0, "", S(True, False, False, 0)),              # holding passes; soft seen at 2 N
    (6.0, 2.0, OK, S(), False, 6.0, "", S()),                                     # stiff: carry force allowed
    (6.0, 2.0, SOFT, S(), False, 3.0, "OVERGRIP", S(True, False, False, 0)),      # soft, no slip: light carry max
    (3.0, 2.0, SOFT, S(), False, 3.0, "", S(True, False, False, 0)),              # the expert's soft/light carry
    (6.0, 3.0, SOFT, S(True), False, 3.0, "OVERGRIP", S(True, False, False, 4)),  # soft memory persists
    (2.0, 2.0, SLIPPING, S(True), False, 4.5, "SLIP", S(True, True, True, 0)),    # slip -> regrasp, latched
    (6.0, 4.5, SOFT, S(True, True), False, 6.0, "", S(True, True, False, 4)),     # slip justified more force
    (2.0, 4.5, OK, S(True, True, True), False, 4.5, "SLIP", S(True, True, True, 4)),   # floor HOLDS
    (-1.0, 4.5, OK, S(True, True, True), False, -1.0, "", S(True, True, False, 4)),    # open clears latch only
    (6.0, 6.0, STIFF_AT_6N, S(), False, 6.0, "", S(False, False, False, 4)),      # 6 N compression is not "soft"
    (-1.0, 2.0, SLIPPING, S(), False, -1.0, "", S(True, True, False, 0)),         # release passes AND records slip_seen
    (3.0, 2.0, STALE, S(), False, 2.0, "STALE", S()),                             # stale data: no closing
    (3.0, 2.0, INVALID, S(), False, 2.0, "STALE", S()),                           # invalid data at pad: no closing
    (2.0, -1.0, STALE, S(), False, 0.3, "STALE", S()),                            # ...except up to contact
    (0.3, -1.0, INVALID, S(), False, 0.3, "", S()),                               # contact itself allowed
    (2.0, 2.0, UNLATCHED_SLIP, S(), False, 2.0, "", S()),                         # nothing measured before W0
    (9.0, 2.0, OK, S(), False, 7.0, "CAP", S()),                                  # never above the gripper's max
    # --- Regression tests for Phase 4 bugs ---
    (0.3, 0.3, OPENING_SLIP, S(True), False, 0.3, "", S(True, False, False, 0)),  # opening wider than W0 != slip
    (0.3, 0.3, STIFF_AT_6N, S(False, False, False, 4), False, 0.3, "", S(False, False, False, 3)),  # strain lag != soft
    (6.0, 2.0, INVALID, S(), True, 6.0, "", S()),                                 # lifted out of cam_side: carry allowed
    (6.0, 2.0, INVALID, S(True), True, 3.0, "OVERGRIP", S(True)),                 # out of cam_side still enforces OVERGRIP
    (6.0, 2.0, STALE, S(), True, 2.0, "STALE", S()),                              # dead metrics topic still STALE in carry
])
def test_guardrail_truth_table(requested, applied, probe, state_in, in_carry, expected, rule, state_out):
    assert guard_grip_force(requested, applied, probe, CONFIG, state_in, in_carry=in_carry) == (
        pytest.approx(expected), rule, state_out)