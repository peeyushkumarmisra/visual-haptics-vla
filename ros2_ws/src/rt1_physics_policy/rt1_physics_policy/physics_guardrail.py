# =============================================================================
# physics_guardrail.py   (4.3)
# -----------------------------------------------------------------------------
# Target:
#   Pure function that filters the policy's grip-force command with the visual
#   probe, every 20 ms, independent of the network.
#
# Physics / Math Implemented (forces absolute, > 0 squeeze, < 0 open):
#   - OPEN/HOLD always allowed: requested <= applied passes unchanged.
#   - CAP:   requested is limited to max_force_n.
#   - STALE: probe invalid or older than metrics_max_age_s -> may close up to
#            contact_force_n (the probing force itself cannot crush) but no further.
#   - CRUSH: eps_vis >= eps_max -> no increase beyond the applied force.
#   - SLIP:  gripped (requested >= contact) and dy_rel > slip_threshold_px ->
#            raise to at least regrasp_force_n. LATCHED until the policy opens:
#            a memoryless rule would drop the force as soon as the slip reading
#            clears, the block would slip again, and the force would chatter
#            between the two levels at 50 Hz.
#   - CRUSH WINS over SLIP: a block that is both crushed and slipping keeps
#     its current force.
#
# Inputs & Outputs:
#   In : requested_n (policy), applied_n (last published), ProbeState, GuardrailConfig,
#        slip_latched (returned by the previous call; False at episode start)
#   Out: (safe_n, rule, slip_latched), rule in {"", "CAP", "STALE", "CRUSH", "SLIP"}
# =============================================================================

from dataclasses import dataclass


@dataclass(frozen=True)
class GuardrailConfig:
    eps_max             : float
    slip_threshold_px   : float = 6.0
    contact_force_n     : float = 0.3
    regrasp_force_n     : float = 4.5
    max_force_n         : float = 7.0
    metrics_max_age_s   : float = 0.1


@dataclass(frozen=True)
class ProbeState:
    valid               : bool
    latched             : bool
    eps_vis             : float
    dy_rel_px           : float
    age_s               : float


def guard_grip_force(requested_n, applied_n, probe, config, slip_latched=False):
    rule        = ""
    if requested_n > config.max_force_n:
        requested_n, rule   = config.max_force_n, "CAP"
    fresh       = probe.valid and probe.age_s <= config.metrics_max_age_s
    measured    = fresh and probe.latched
    crushing    = measured and probe.eps_vis >= config.eps_max
    holding     = requested_n >= config.contact_force_n
    slipping    = measured and holding and probe.dy_rel_px > config.slip_threshold_px
    slip_latched= holding and (slip_latched or slipping)      # cleared when the policy opens
    # --- 1. SLIP: ask for more grip (only if that cannot crush) ---
    if slip_latched and not crushing and requested_n < config.regrasp_force_n:
        requested_n, rule   = config.regrasp_force_n, "SLIP"
    # --- 2. Opening or holding is always safe ---
    if requested_n <= applied_n:
        return requested_n, rule, slip_latched
    # --- 3. Closing further needs a fresh, uncrushed measurement ---
    if not fresh:
        allowed = max(applied_n, min(requested_n, config.contact_force_n))
        return allowed, ("STALE" if allowed < requested_n else rule), slip_latched
    if crushing:
        return applied_n, "CRUSH", slip_latched
    return requested_n, rule, slip_latched
    