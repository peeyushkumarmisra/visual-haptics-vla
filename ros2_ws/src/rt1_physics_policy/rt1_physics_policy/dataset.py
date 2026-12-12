# =============================================================================
# dataset.py   (3.5)
# -----------------------------------------------------------------------------
# Target:
#   Turn logged expert episodes into (6-frame window, prompt, action tokens) samples.
#
# Physics / Math Implemented:
#   - Window ending at step t: frames t-5 .. t; indices < 0 repeat frame 0
#     (episode start padding, same rule the live node uses).
#   - Target at t: [q(t+1) - q(t) (4 joints, rad), F_cmd(t+1) (N, absolute)].
#   - Routing onset = first ROUTE_BIN step with |dq1| > 0.002 rad (the decision step).
#   - Route label (auxiliary): target bin (blue 0 / red 1) on MICRO_LIFT and
#     ROUTE_BIN steps up to and including the onset, else -1 (ignored). Only on
#     those steps is the bin decided by prompt x stiffness and not yet visible
#     from the arm's own motion: ~13 windows per episode instead of 1.
#   - Over-grip cap (rule A, ground truth): soft AND light block -> any F > 3 N is
#     unjustified. The expert never exceeds it, so the loss never fights the data.
#   - Usable episode = result.json success AND no meta flags (same rule as the G3 audit).
#   - Train/val split BY EPISODE, stratified per (prompt, stiffness, mass) cell.
#   - Augmentation: one brightness factor per window + Gaussian sensor noise.
#     No flips (blue/red bins swap sides) and no crops (the probe's pixel
#     calibration and the 224x112 tile layout depend on exact geometry).
#
# Inputs & Outputs:
#   In : <split_dir>/episode_*/{frames/*.png, steps.npz, meta.json, result.json}
#   Out: dict(frames (6,3,224,224) f32, prompt (384) f32, tokens (5) i64, target (5) f32,
#             route_label () i64, cap_active () f32, episode (), step ())
# =============================================================================

import cv2
import json
import random
import collections
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset

from rt1_physics_policy.config import (FSM_HOME, FSM_MICRO_LIFT, FSM_ROUTE_BIN, IMAGE_SIZE,
                                       IMAGENET_MEAN, IMAGENET_STD, NUMS_FRAMES, ROUTE_LABELS,
                                       ROUTE_ONSET_THRESHOLD_RAD, STATE_SCALE)

_MEAN = np.array(IMAGENET_MEAN, dtype=np.float32) * 255.0
_STD = np.array(IMAGENET_STD, dtype=np.float32) * 255.0
_STATE_SCALE = np.array(STATE_SCALE, dtype=np.float32)
_STATE_NOISE_STD = np.array([0.005, 0.005, 0.005, 0.005, 0.0003, 0.0003, 0.05], dtype=np.float32)


def preprocess_frames(frames_rgb):
    """(T, H, W, 3) RGB uint8 or float in [0, 255] -> (T, 3, H, W) float32, ImageNet-normalised.
    The ONLY preprocessing path: used by training, export and the live node."""
    x = (np.asarray(frames_rgb, dtype=np.float32) - _MEAN) / _STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def preprocess_state(states):
    """(T, 7) raw [joint_pos(4), gripper_pos(2), grip_force_cmd(1)] -> (T, 7) float32 in ~[-1, 1].
    The ONLY state preprocessing path: used by training, export and the live node."""
    return np.ascontiguousarray(np.asarray(states, dtype=np.float32) / _STATE_SCALE)


def window_indices(t, num_frames=NUMS_FRAMES):
    """[t-5, ..., t] with negative indices clamped to 0."""
    return [max(t - k, 0) for k in range(num_frames - 1, -1, -1)]


def routing_onset(fsm_state, dq1, valid):
    """Index of the first ROUTE_BIN step whose base-joint delta exceeds the threshold, or None."""
    moving = (fsm_state[:len(dq1)] == FSM_ROUTE_BIN) & valid & (np.abs(dq1) > ROUTE_ONSET_THRESHOLD_RAD)
    hits = np.flatnonzero(moving)
    return int(hits[0]) if hits.size else None


def route_labels(fsm_state, onset, label, length):
    """(length,) int64: label on MICRO_LIFT/ROUTE_BIN steps <= onset, -1 elsewhere."""
    labels = np.full(length, -1, dtype=np.int64)
    if onset is not None:
        decided = np.isin(fsm_state[:onset + 1], (FSM_MICRO_LIFT, FSM_ROUTE_BIN))
        labels[:onset + 1][decided] = label
    return labels


# --- 1. EPISODE LOADING ---------------------------------------------------------
def load_usable_episodes(split_dir):
    episodes = []
    for episode_dir in sorted(Path(split_dir).glob("episode_*")):
        meta_path, result_path = episode_dir / "meta.json", episode_dir / "result.json"
        if not (meta_path.exists() and result_path.exists()):
            continue
        meta, result = json.loads(meta_path.read_text()), json.loads(result_path.read_text())
        if not result["success"] or meta["flags"]:
            continue
        info = meta["episode"]
        steps = np.load(episode_dir / "steps.npz")
        force = steps["grip_force_cmd"].astype(np.float64)
        targets = np.concatenate([steps["action"][:-1, :4], force[1:, None]], axis=1)
        states = np.concatenate([
            steps["joint_pos"].astype(np.float32),
            steps["gripper_pos"].astype(np.float32),
            force.astype(np.float32)[:, None],
        ], axis=1)
        fsm_state = steps["fsm_state"].astype(np.int64)
        # Drop stationary FSM_HOME rows so the policy never learns to freeze at HOME.
        # Keep the last HOME row if the async logger already moved on the first post-HOME row.
        home = fsm_state[:-1] == FSM_HOME
        first_active = int(np.argmax(~home)) if np.any(~home) else len(home)
        if first_active > 0 and np.max(np.abs(targets[first_active - 1, :4])) > 0.005:
            home[first_active - 1] = False
        valid = (steps["action_valid"][:-1]
                 & np.all(np.isfinite(targets), axis=1)
                 & np.all(np.isfinite(states[:-1]), axis=1)
                 & (~home))
        eps = steps["eps_vis"].astype(np.float64)
        eps = np.where(steps["probe_valid"] & np.isfinite(eps), eps, 0.0)
        onset = routing_onset(fsm_state, targets[:, 0], valid)
        episodes.append({
            "name": episode_dir.name, "dir": episode_dir, "num_steps": int(meta["num_steps"]),
            "prompt_id": info["prompt_id"], "stiffness_class": info["stiffness_class"],
            "mass_class": info["mass_class"], "target_bin": info["target_bin"],
            "targets": targets, "states": states, "valid": valid, "eps": eps, "force": force,
            "dy_rel": np.nan_to_num(steps["dy_rel"].astype(np.float64)),
            "probe_valid": steps["probe_valid"].astype(bool), "fsm_state": fsm_state,
            "onset": onset,
            "route": route_labels(fsm_state, onset, ROUTE_LABELS[info["target_bin"]], len(targets)),
            "cap_active": info["stiffness_class"] == "soft" and info["mass_class"] == "light",
        })
    if not episodes:
        raise SystemExit(f"No usable episodes in {split_dir}")
    return episodes


def split_by_episode(episodes, val_fraction=0.1, seed=0):
    """Stratified per (prompt, stiffness, mass) cell; at least one val episode per cell."""
    cells = collections.defaultdict(list)
    for episode in episodes:
        cells[(episode["prompt_id"], episode["stiffness_class"], episode["mass_class"])].append(episode)
    rng = random.Random(seed)
    train, val = [], []
    for key in sorted(cells):
        members = sorted(cells[key], key=lambda e: e["name"])
        rng.shuffle(members)
        num_val = max(1, round(val_fraction * len(members)))
        val += members[:num_val]
        train += members[num_val:]
    return train, val


# --- 2. DATASET -------------------------------------------------------------------
class EpisodeWindowDataset(Dataset):

    def __init__(self, episodes, tokenizer, embeddings, augment=False, num_frames=NUMS_FRAMES):
        self.episodes = episodes
        self.embeddings = embeddings
        self.augment = augment
        self.num_frames = num_frames
        self.tokens = [tokenizer.encode(np.where(e["valid"][:, None], e["targets"], 0.0))
                       for e in episodes]
        self.samples = [(e_index, t) for e_index, e in enumerate(episodes)
                        for t in np.flatnonzero(e["valid"])]
        missing = {e["prompt_id"] for e in episodes} - set(embeddings)
        if missing:
            raise SystemExit(f"No embedding for prompts {missing}: run embed_prompts first")

    def __len__(self):
        return len(self.samples)

    def read_frame(self, episode, step):
        path = episode["dir"] / "frames" / f"{step:03d}.png"
        frame_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame_bgr is None or frame_bgr.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
            raise RuntimeError(f"bad frame {path}")
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)   # PNGs are stored BGR by OpenCV

    def __getitem__(self, index):
        e_index, t = self.samples[index]
        episode = self.episodes[e_index]
        idx = window_indices(t, self.num_frames)
        frames = np.stack([self.read_frame(episode, i) for i in idx]).astype(np.float32)
        states = episode["states"][idx].copy()              # (T, 7)
        if self.augment:
            frames = frames * np.random.uniform(0.8, 1.2)
            frames = frames + np.random.normal(0.0, 3.0, frames.shape)
            frames = np.clip(frames, 0.0, 255.0)
            states = states + np.random.normal(0.0, _STATE_NOISE_STD, states.shape).astype(np.float32)
        return {
            "frames": torch.from_numpy(preprocess_frames(frames)),
            "states": torch.from_numpy(preprocess_state(states)),
            "prompt": torch.from_numpy(self.embeddings[episode["prompt_id"]]),
            "tokens": torch.from_numpy(self.tokens[e_index][t]),
            "target": torch.from_numpy(episode["targets"][t].astype(np.float32)),
            "route_label": torch.tensor(episode["route"][t]),
            "cap_active": torch.tensor(float(episode["cap_active"])),
            "episode": torch.tensor(e_index),
            "step": torch.tensor(t),
        }