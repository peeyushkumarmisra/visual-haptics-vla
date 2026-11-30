# =============================================================================
# physics_guardrail.py   (4.3)
# -----------------------------------------------------------------------------
# Target:
#   Pure function that filters the policy's grip-force command with the visual
#   probe, every 20 ms, independent of the network.
#
# Physics / Math Implemented (forces absolute, > 0 squeeze, < 0 open):
#   - OPEN/HOLD always allowed: requested <= applied passes unchanged.
#   - CAP:      requested is limited to max_force_n.
#   - STALE:    probe invalid or older than metrics_max_age_s -> may close up to
#               contact_force_n (the probing force itself cannot crush) but no further.
#   - SLIP:     gripped and dy_rel > slip_threshold_px -> raise to at least
#               regrasp_force_n. LATCHED until the policy opens (a memoryless rule
#               chatters between 2 and 4.5 N at 50 Hz).
#   - OVERGRIP (rule A, slip-justified grip): block judged soft (eps >= soft_eps
#               while the applied force is <= the 2 N probe force) and NO slip seen
#               this episode -> force capped at soft_carry_force_n (3 N).
#               Softness is judged only at probe force: stiff blocks reach eps 0.118
#               at 6 N, soft blocks start at ~0.088 at 2 N.
#   - An eps threshold ("crush") is not used: soft blocks hit a hard stop at
#     eps ~0.286 and the expert legitimately carries there (physics_stats, 30 Nov).
#
# Inputs & Outputs:
#   In : requested_n (policy), applied_n (last published), ProbeState, GuardrailConfig,
#        GuardState (returned by the previous call; GuardState() at episode start)
#   Out: (safe_n, rule, GuardState), rule in {"", "CAP", "STALE", "SLIP", "OVERGRIP"}
# =============================================================================

from dataclasses import dataclass

from rt1_physics_policy.config import (REGRASP_FORCE_N, SLIP_THRESHOLD_PX, SOFT_CARRY_FORCE_N,
                                       SOFT_EPS, SOFT_PROBE_MAX_FORCE_N)


@dataclass(frozen=True)
class GuardrailConfig:
    slip_threshold_px: float = SLIP_THRESHOLD_PX
    contact_force_n: float = 0.3
    regrasp_force_n: float = REGRASP_FORCE_N
    soft_eps: float = SOFT_EPS
    soft_probe_max_force_n: float = SOFT_PROBE_MAX_FORCE_N
    soft_carry_force_n: float = SOFT_CARRY_FORCE_N
    max_force_n: float = 7.0
    metrics_max_age_s: float = 0.1


@dataclass(frozen=True)
class ProbeState:
    valid: bool
    latched: bool
    eps_vis: float
    dy_rel_px: float
    age_s: float


@dataclass(frozen=True)
class GuardState:
    soft_seen: bool = False       # episode memory: block measured soft at probe force
    slip_seen: bool = False       # episode memory: a slip happened (justifies more force)
    slip_latched: bool = False    # current grip: hold >= regrasp force until the policy opens


def guard_grip_force(requested_n, applied_n, probe, config, state=GuardState()):
    rule = ""
    if requested_n > config.max_force_n:
        requested_n, rule = config.max_force_n, "CAP"
    fresh = probe.valid and probe.age_s <= config.metrics_max_age_s
    measured = fresh and probe.latched
    holding = requested_n >= config.contact_force_n
    soft_now = (measured and 0.0 < applied_n <= config.soft_probe_max_force_n + 1e-9
                and probe.eps_vis >= config.soft_eps)
    slipping = measured and holding and probe.dy_rel_px > config.slip_threshold_px
    state = GuardState(soft_seen=state.soft_seen or soft_now,
                       slip_seen=state.slip_seen or slipping,
                       slip_latched=holding and (state.slip_latched or slipping))
    # --- 1. SLIP: ask for more grip ---
    if state.slip_latched and requested_n < config.regrasp_force_n:
        requested_n, rule = config.regrasp_force_n, "SLIP"
    # --- 2. OVERGRIP: soft block without slip evidence needs no more than the light carry ---
    if state.soft_seen and not state.slip_seen and requested_n > config.soft_carry_force_n:
        requested_n, rule = config.soft_carry_force_n, "OVERGRIP"
    # --- 3. Opening or holding is always safe ---
    if requested_n <= applied_n:
        return requested_n, rule, state
    # --- 4. Closing further needs a fresh measurement ---
    if not fresh:
        allowed = max(applied_n, min(requested_n, config.contact_force_n))
        return allowed, ("STALE" if allowed < requested_n else rule), state
    return requested_n, rule, state