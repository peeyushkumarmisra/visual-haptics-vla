# ==================================================================================================
# action_tokenizer.py   (3.1)
# --------------------------------------------------------------------------------------------------
# Target:
#   Map each continuous action dimension to one of 256 uniform bins and back.
#
# Physics / Math Implemented:
#   - width_d = (high_d - low_d) / 256
#   - encode: clamp to [low, high], k = floor((a - low) / width), k in [0, 255]
#   - decode: bin centre  a = low + (k + 0.5) * width
#   - Round-trip error <= width / 2 for every in-range value.
#
# Inputs & Outputs:
#   In : action_limits.json from the G3 audit (joint dims) + GRIP_FORCE_RANGE_N
#   Out: tokenizer.json in each run folder (the live node loads the SAME limits)
# =================================================================================================

import json
import numpy as np
from pathlib import Path
from rt1_physics_policy.config import ACTION_NAME, GRIP_FORCE_RANGE, NUM_BINS

class ActionTokenizer:

    def __init__(self, low, high, num_bins = NUM_BINS):
        self.low  = np.asarray(low,  dtype = np.float64)
        self.high = np.asarray(high, dtype = np.float64)
        if self.low.shape != self.high.shape or np.any(self.high <= self.low):
            raise ValueError (f"bad limit: low {self.low}, high {self.high}")
        self.num_bins = int(num_bins)
        self.width = (self.high - self.low) / self.num_bins

    # --------------------- CONSTRUCTION / PERSISTENCE ------------------------------------------
    @classmethod
    def from_limits_file(cls, path, grip_force_range = GRIP_FORCE_RANGE, num_bins = NUM_BINS):
        limits      = json.loads(Path(path).read_text())
        join_names  = ACTION_NAME[:4]
        low         = []
        high        = []
        for name in join_names:
            low.append(limits[name]['min'])
            high.append(limits[name]['max'])
        low.append(grip_force_range[0])
        high.append(grip_force_range[1])
        return cls(low, high, num_bins)

    def to_dict(self):
        return {
            "names"     : list(ACTION_NAME),
            "low"       : self.low.tolist(),
            "high"      : self.high.tolist(),
            "num_bins"  : self.num_bins
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            data["low"],
            data["high"],
            data["num_bins"]
        )

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    # ------------------- ENCODE / DECODE -----------------------------------------------------
    def encode(self, actions):
        """
        (..., D) float -> (..., D) int64 bin indices. Out-of-range values clamp to the end bins.
        """
        actions = np.asarray(actions, dtype=np.float64)
        if not np.all(np.isfinite(actions)):
            raise ValueError("non-finite action")
        clipped = np.clip(actions, self.low, self.high)
        indices = np.floor((clipped - self.low) / self.width). astype(np.int64)
        return np.clip(indices, 0, self.num_bins - 1)

    def decode(self, tokens):
        """
        (..., D) int -> (..., D) float bin centres.
        """
        return self.low + (np.asarray(tokens, dtype=np.float64) + 0.5) * self.width

    def bin_centres(self, dim):
        """
        (num_bins,) centres of one dimension (used by the physics loss).
        """
        return self.low[dim] + (np.arange(self.num_bins) + 0.5) * self.width[dim]

    def clip_fraction(self, actions):
        """
        Fraction of values per dimension that fall outside [low, high].
        """
        actions = np.asarray(actions, dtype=np.float64)
        return np.mean((actions < self.low) | (actions > self.high), axis=0)
