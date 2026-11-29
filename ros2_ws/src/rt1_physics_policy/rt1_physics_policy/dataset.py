# ==================================================================================================
# dataset.py   (3.5)
# --------------------------------------------------------------------------------------------------
# Target:
#   Turn logged expert episodes into (6-frame window, prompt, action tokens) samples.
#
# Physics / Math Implemented:
#   - Window ending at step t: frames t-5 .. t; indices < 0 repeat frame 0
#     (episode start padding, same rule the live node uses).
#   - Target at t: [q(t+1) - q(t) (4 joints, rad), F_cmd(t+1) (N, absolute)].
#   - Physics inputs at t: eps_vis(t) (0 if the probe was invalid or NaN), F_cmd(t).
#   - Usable episode = result.json success AND no meta flags (same rule as the G3 audit).
#   - Train/val split BY EPISODE, stratified per (prompt, stiffness, mass) cell:
#     a window never shares an episode with a validation window.
#   - Augmentation: one brightness factor per window + Gaussian sensor noise.
#     No flips (blue/red bins swap sides) and no crops (the probe's pixel
#     calibration and the 224x112 tile layout depend on exact geometry).
#
# Inputs & Outputs:
#   In : <split_dir>/episode_*/{frames/*.png, steps.npz, meta.json, result.json}
#   Out: dict(frames (6,3,224,224) f32, prompt (384) f32, tokens (5) i64,
#             target (5) f32, eps (), force_now (), fsm_state (), episode (), step ())
# =================================================================================================

import cv2
import json
import torch
import random
import collections
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset
from rt1_physics_policy.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, NUMS_FRAMES

_MEAN = np.array(IMAGENET_MEAN, dtype=np.float32) * 255.0
_STD = np.array(IMAGENET_STD, dtype=np.float32) * 255.0

def preprocess_frames(frames_rgb):
    """
    (T, H, W, 3) RGB uint8 or float in [0, 255] -> (T, 3, H, W) float32, ImageNet-normalised.
    The ONLY preprocessing path: used by training, export and the live node.
    """
    x = (np.asarray(frames_rgb, dtype=np.float32) - _MEAN) / _STD
    return np.ascontiguousarray(x.transpose(0,3,1,2))

def window_indices(t, num_frames=NUMS_FRAMES):
    """[t-5, ..., t] with negative indices clamped to 0."""
    return [max(t - k, 0) for k in range(num_frames - 1, -1, -1)]

# EPISODE LOADING
def load_usable_episodes(split_dir):
    episodes = []
    for episode_dir in sorted(Path(split_dir).glob("episode_*")):
        meta_path, result_path = episode_dir / "meta.json", episode_dir / "result.json"
        if not (meta_path.exists() and result_path.exists()):
            continue
        meta, results = json.loads(meta_path.read_text()), json.loads(result_path.read_text())
        if not results["success"] or meta["flags"]:
            continue
        steps       = np.load(episode_dir / "steps.npz")
        num_steps   = int(meta["num_steps"])
        force       = steps["grip_force_cmd"].astype(np.float64)
        targets     = np.concatenate([steps["action"][:-1, :4], force[1:, None]], axis=1)
        valid       = steps["action_valid"][:-1] & np.all(np.isfinite(targets), axis=1)
        eps         = steps["eps_vls"].astype(np.float64)
        eps         = np.where(steps["probe_valid"] & np.isfinite(eps), eps, 0.0)
        episodes.append({
            "name"              : episode_dir.name,
            "dir"               : episode_dir,
            "num_steps"         : num_steps,
            "prompt_id"         : meta["episode"]["prompt_id"],
            "stiffness_class"   : meta["episode"]["stiffness_class"],
            "mass_class"        : meta["episode"]["mass_class"],
            "targets"           : targets, 
            "valid"             : valid,
            "eps"               : eps,
            "force"             : force,
            "fsm_state"         : steps["fsm_state"].astype(np.int64) 
        })
    if not episodes:
        raise SystemExit(f"No Usable episodes in {split_dir}")
    return episodes

def split_by_episode(episode, val_fraction=0.1, seed=0):
    """
    Stratified per (prompt, stiffness, mass) cell; at least one val episode per cell.
    """
    cells = collections.defaultdict(list)
    for ep in episode:
        cells[(episode["prompt_id"], ep["stiffness_class"], ep["mass_class"])].append(ep)
    rng             = random.Random(seed)
    train, val      = [], []
    for k in sorted(cells):
        members     = sorted(cells[k], k=lambda e:e["name"])
        rng.shuffle(members)
        num_val     = max(1, round(val_fraction * len(members)))
        val        += members[:num_val]
        train      += members[num_val:]
    return train, val

# --- 2. DATASET -------------------------------------------------------------------
class EpisodeWindowDataset(Dataset):

    def __int__(self, episodes, tokenizer, embeddings, augment=False, num_frames=NUMS_FRAMES):
        self.episodes           = episodes
        self.embeddings         = embeddings
        self.augment            = augment 
        self.num_frames         = num_frames
        self.tokens             = []
        for ep in episodes:
            valid_mask          = ep["valid"][:, None]
            masked_targets      = np.where(valid_mask, ep['targets'], 0.0)
            encoded_tokens      = tokenizer.encode(masked_targets)
            self.tokens.append(encoded_tokens)
        self.samples            = []
        for ep_index, ep in enumerate(episodes):
            valid_timestamps    = np.flatnonzero(ep['valid'])
            for t in valid_timestamps:
                self.samples.append((ep_index, t))
        all_prompt_ids          = set()
        for ep in episodes:
            all_prompt_ids.add(ep['prompt_id'])
        existing_embed_ids      = set(embeddings)
        missing                 = all_prompt_ids - existing_embed_ids
        if missing:
            raise SystemExit(f"No embedding for prompts {missing}: run embed_prompts first")

    def __len__(self):
        return len(self.samples)

    def read_frame(self, episode, step):
        path = episode['dir'] / 'frames' / f"{step:03d}.png"
        frame_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame_bgr is None or frame_bgr.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
            raise RuntimeError(f'bad frame {path}')
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    def __getitem__(self, index):
        ep_index, t = self.samples[index]
        ep          = self.episodes[ep_index]
        indices     = window_indices(t, self.num_frames)
        frame_list  = []
        for i in indices:
            frame   = self.read_frame(ep, i)
            frame_list.append(frame)
        frames      = np.stack(frame_list).astype(np.float32)
        if self.augment:
            frames  = frames * np.random.uniform(0.8, 1.2)
            frames  = frames + np.random.normal(0.0, 3.0, frames.shape)
            frames  = np.clip(frames, 0.0, 255.0)
        return {
            "frames"    : torch.from_numpy(preprocess_frames(frames)                        ),
            "prompt"    : torch.from_numpy(self.embeddings [ep["prompt_id"]]                ),
            "tokens"    : torch.from_numpy(self.tokens  [ep_index]   [t]                    ),
            "target"    : torch.from_numpy(ep           ["targets"]  [t].astype(np.float32) ),
            "eps"       : torch.tensor(ep   ["eps"]         [t],   dtype=torch.float32                    ),
            "force_now" : torch.tensor(ep   ["force"]       [t],   dtype=torch.float32                  ),
            "fsm_state" : torch.tensor(ep   ["fsm_state"]   [t]),
            "episode"   : torch.tensor(ep_index),
            "step"      : torch.tensor(t),
        }
