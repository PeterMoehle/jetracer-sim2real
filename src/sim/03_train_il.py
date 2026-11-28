import sys
from collections import deque
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import cv2
import gymnasium as gym
import numpy as np
import pygame
import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from sim._common import BEV, CAM, TRACK_LEN, get_bev, launch_sim, load_cal, project, warp_bev

# --- 1. Configuration & Hyperparameters ---
VIS = 256
STACK_SIZE = 4
THROTTLE_MAX = 0.35

DATA_DIR = Path("data/waveshare_bev_demos")
MODEL_DIR = Path("models")
BC_CHECKPOINT = MODEL_DIR / "jetracer_rl_fast_best.zip"#"jetracer_bc_ppo.zip"

BATCH_SIZE = 128
EPOCHS = 50
LR = 3e-4
WEIGHT_DECAY = 1e-4
RECOVERY_WEIGHT = 3.0
VAL_SPLIT = 0.15
LOSS_WEIGHTS = (1.0, 0.25)

K_SHIFT_STEER = 0.032
K_YAW_STEER = 0.028

EVAL_EPISODES = 3
EVAL_MAX_STEPS = 8000
TARGET_EVAL_LAPS = 2.0

MODEL_DIR.mkdir(parents=True, exist_ok=True)
_, H_MAT, ROI_POLY = get_bev(load_cal())


# --- 2. PilotNet Strided Conv Extractor ---
class PilotNetBEVExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        self.conv = nn.Sequential(
            nn.Conv2d(observation_space.shape[0], 24, 5, stride=2), nn.ELU(),
            nn.Conv2d(24, 36, 5, stride=2), nn.ELU(),
            nn.Conv2d(36, 48, 5, stride=2), nn.ELU(),
            nn.Conv2d(48, 64, 3, stride=1), nn.ELU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ELU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            flat_dim = self.conv(torch.zeros(1, *observation_space.shape)).shape[1]
        self.head = nn.Sequential(nn.Linear(flat_dim, features_dim), nn.ELU())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(observations))


# --- 3. Dataset with Sim2Real Lighting, Glare, Shadow & AE Augmentations ---
class BEVSequenceDataset(Dataset):
    def __init__(self, episodes: list[dict], stack_size: int = 4, augment: bool = False):
        self.stack_size, self.augment = stack_size, augment
        self.samples: list[tuple[np.ndarray, np.ndarray, bool]] = []

        # Precompute coordinate grid once for fast shadow/gradient/glare masks
        yy, xx = np.mgrid[0:BEV, 0:BEV].astype(np.float32)
        self.xx = xx
        self.yy = yy

        for ep in episodes:
            bev, acts, rec = ep["bev"], ep["acts"], ep["recovery"]
            if len(acts) == 0:
                continue
            padded = np.concatenate([np.repeat(bev[0:1], stack_size - 1, axis=0), bev], axis=0)
            for t in range(len(acts)):
                self.samples.append((padded[t : t + stack_size], acts[t], bool(rec[t])))

        self.weights = np.array([RECOVERY_WEIGHT if r else 1.0 for _, _, r in self.samples], dtype=np.float64)

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_motion_blur(self, img: np.ndarray, ksize: int, angle_deg: float) -> np.ndarray:
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        kernel[ksize // 2, :] = 1.0
        rot = cv2.getRotationMatrix2D((ksize / 2.0 - 0.5, ksize / 2.0 - 0.5), angle_deg, 1.0)
        kernel = cv2.warpAffine(kernel, rot, (ksize, ksize))
        s = kernel.sum()
        if s > 1e-6:
            kernel /= s
        return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REPLICATE)

    def __getitem__(self, idx: int):
        stack, act, _ = self.samples[idx]
        obs, action = stack.astype(np.float32), act.copy()

        if self.augment:
            # 1. Horizontal mirror
            if np.random.rand() < 0.5:
                obs = obs[:, :, ::-1].copy()
                action[0] = -action[0]

            # 2. Geometric shift & yaw perturbation (PilotNet recovery warp)
            if np.random.rand() < 0.70:
                dx, dyaw = float(np.random.uniform(-8.0, 8.0)), float(np.random.uniform(-9.0, 9.0))
                M = cv2.getRotationMatrix2D((BEV / 2.0, float(BEV - 1)), dyaw, 1.0)
                M[0, 2] += dx
                for i in range(self.stack_size):
                    obs[i] = cv2.warpAffine(obs[i], M, (BEV, BEV), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                action[0] = np.clip(action[0] + K_SHIFT_STEER * dx - K_YAW_STEER * dyaw, -1.0, 1.0)

            # 3. Global gamma, contrast & exposure shift
            obs = 255.0 * ((np.clip(obs, 0.0, 255.0) / 255.0) ** float(np.random.uniform(0.65, 1.50)))
            obs = obs * float(np.random.uniform(0.70, 1.30)) + float(np.random.uniform(-25.0, 25.0))

            # 4. Smooth directional illumination gradient
            if np.random.rand() < 0.70:
                angle = float(np.random.uniform(0, 2 * np.pi))
                proj = ((self.xx - BEV / 2) * np.cos(angle) + (self.yy - BEV / 2) * np.sin(angle)) / (BEV / 2)
                obs *= np.clip(1.0 + float(np.random.uniform(0.25, 0.55)) * proj, 0.40, 1.60)[None, :, :]

            # 5. Hard-edged cast shadows (straight half-planes / polygons from barriers & furniture)
            if np.random.rand() < 0.55:
                shadow_mask = np.ones((BEV, BEV), dtype=np.float32)
                shadow_gain = float(np.random.uniform(0.30, 0.65))
                if np.random.rand() < 0.65:
                    # Sharp straight cast shadow edge across the track
                    theta = float(np.random.uniform(0, 2 * np.pi))
                    offset = float(np.random.uniform(-0.45 * BEV, 0.45 * BEV))
                    signed_dist = (self.xx - BEV / 2) * np.cos(theta) + (self.yy - BEV / 2) * np.sin(theta) - offset
                    edge_width = float(np.random.uniform(0.5, 2.5))  # Sharp to slightly penumbra-softened edge
                    alpha = np.clip(0.5 + 0.5 * (signed_dist / edge_width), 0.0, 1.0)
                    shadow_mask = 1.0 - alpha * (1.0 - shadow_gain)
                else:
                    # Cast polygonal shadow patch
                    pts = np.random.randint(-10, BEV + 10, size=(4, 2)).astype(np.int32)
                    poly = np.zeros((BEV, BEV), dtype=np.float32)
                    cv2.fillPoly(poly, [pts], 1.0)
                    if np.random.rand() < 0.5:
                        poly = cv2.GaussianBlur(poly, (3, 3), 0)
                    shadow_mask = 1.0 - poly * (1.0 - shadow_gain)
                obs *= shadow_mask[None, :, :]

            # 6. Specular glare & sensor blowout highlights (saturates to 255, erasing underlying lane lines)
            if np.random.rand() < 0.50:
                n_blobs = np.random.randint(1, 3)
                for _ in range(n_blobs):
                    cx, cy = np.random.uniform(8, BEV - 8, size=2)
                    sx = float(np.random.uniform(10.0, 26.0))
                    sy = float(np.random.uniform(8.0, 22.0))
                    blob = np.exp(-(((self.xx - cx) ** 2) / (2.0 * sx ** 2) + ((self.yy - cy) ** 2) / (2.0 * sy ** 2)))
                    if np.random.rand() < 0.60:
                        # Hard specular blowout: saturates floor + lane markings to pure white (255)
                        obs += float(np.random.uniform(130.0, 230.0)) * blob[None, :, :]
                    else:
                        # Localized dark reflection / vignette spot
                        obs -= float(np.random.uniform(40.0, 85.0)) * blob[None, :, :]

            # 7. Random sensor/debris cutouts
            if np.random.rand() < 0.35:
                for _ in range(np.random.randint(1, 3)):
                    hc, wc = np.random.randint(5, 13, size=2)
                    y0, x0 = np.random.randint(0, BEV - hc), np.random.randint(0, BEV - wc)
                    obs[:, y0 : y0 + hc, x0 : x0 + wc] = np.random.uniform(0, 255)

            # 8. Camera motion blur (directional shutter drag) or defocus blur
            if np.random.rand() < 0.45:
                if np.random.rand() < 0.65:
                    k = int(np.random.choice([3, 5, 7]))
                    angle_deg = float(np.random.uniform(0.0, 180.0))
                    for i in range(self.stack_size):
                        obs[i] = self._apply_motion_blur(obs[i], k, angle_deg)
                else:
                    k = int(np.random.choice([3, 5]))
                    for i in range(self.stack_size):
                        obs[i] = cv2.GaussianBlur(obs[i], (k, k), 0)

            # 9. Per-frame Camera Auto-Exposure (AE) flicker across the 4-frame stack
            if np.random.rand() < 0.65:
                # Independent frame-to-frame gain/offset jitter + occasional mid-stack AE step
                frame_gains = np.random.uniform(0.88, 1.12, size=(self.stack_size, 1, 1)).astype(np.float32)
                frame_biases = np.random.uniform(-10.0, 10.0, size=(self.stack_size, 1, 1)).astype(np.float32)
                if np.random.rand() < 0.35:
                    step_idx = np.random.randint(1, self.stack_size)
                    step_gain = float(np.random.uniform(0.75, 1.30))
                    frame_gains[step_idx:] *= step_gain
                obs = obs * frame_gains + frame_biases

            # 10. Sensor read noise
            if np.random.rand() < 0.60:
                obs += np.random.normal(0.0, 6.0, size=obs.shape).astype(np.float32)

            obs = np.clip(obs, 0.0, 255.0)

        return torch.from_numpy(obs), torch.from_numpy(action)


# --- 4. Behavioral Cloning Training ---
def train_bc() -> PPO:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = sorted(DATA_DIR.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz episodes found in {DATA_DIR}")

    episodes = []
    for f in files:
        with np.load(f) as d:
            if len(d["acts"]) >= 10:
                rec = d["recovery"].astype(np.uint8) if "recovery" in d else np.zeros(len(d["acts"]), dtype=np.uint8)
                episodes.append({"bev": d["bev"], "acts": d["acts"].astype(np.float32), "recovery": rec})

    perm = np.random.default_rng(42).permutation(len(episodes))
    n_val = max(1, int(len(episodes) * VAL_SPLIT))
    train_ds = BEVSequenceDataset([episodes[i] for i in perm[n_val:]], STACK_SIZE, augment=True)
    val_ds = BEVSequenceDataset([episodes[i] for i in perm[:n_val]], STACK_SIZE, augment=False)
    print(f"Device: {device} | Episodes: {len(episodes)-n_val} train / {n_val} val | Frames: {len(train_ds)} train / {len(val_ds)} val", flush=True)

    sampler = WeightedRandomSampler(torch.from_numpy(train_ds.weights), len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, BATCH_SIZE, sampler=sampler, num_workers=2, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, BATCH_SIZE, shuffle=False, num_workers=2)

    dummy_env = gym.Env()
    dummy_env.observation_space = spaces.Box(0, 255, shape=(STACK_SIZE, BEV, BEV), dtype=np.uint8)
    dummy_env.action_space = spaces.Box(np.array([-1.0, 0.0], np.float32), np.array([1.0, THROTTLE_MAX], np.float32))

    model = PPO(
        "CnnPolicy", dummy_env, device=device,
        policy_kwargs={
            "features_extractor_class": PilotNetBEVExtractor,
            "features_extractor_kwargs": {"features_dim": 256},
            "net_arch": dict(pi=[128, 64], vf=[128, 64]),
            "activation_fn": nn.ELU,
            "normalize_images": True,
        },
    )
    policy = model.policy
    optimizer = torch.optim.AdamW(policy.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    loss_w = torch.tensor(LOSS_WEIGHTS, device=device)

    best_val, best_state = float("inf"), None
    for epoch in range(1, EPOCHS + 1):
        policy.train()
        tr_loss, n_tr = 0.0, 0
        for obs_b, act_b in train_loader:
            obs_b, act_b = obs_b.to(device), act_b.to(device)
            optimizer.zero_grad()
            loss = ((policy._predict(obs_b, deterministic=True) - act_b) ** 2 * loss_w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item() * len(obs_b)
            n_tr += len(obs_b)
        scheduler.step()

        policy.eval()
        va_loss, mae_sum, n_va = 0.0, 0.0, 0
        with torch.no_grad():
            for obs_b, act_b in val_loader:
                obs_b, act_b = obs_b.to(device), act_b.to(device)
                pred = policy._predict(obs_b, deterministic=True)
                va_loss += ((pred - act_b) ** 2 * loss_w).mean().item() * len(obs_b)
                mae_sum += torch.abs(pred[:, 0] - act_b[:, 0]).sum().item()
                n_va += len(obs_b)

        val_loss = va_loss / max(n_va, 1)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in policy.state_dict().items()}
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{EPOCHS} | train={tr_loss/max(n_tr,1):.5f} | val={val_loss:.5f} | steer_MAE={mae_sum/max(n_va,1):.4f}", flush=True)

    if best_state:
        policy.load_state_dict(best_state)
    with torch.no_grad():
        policy.log_std.copy_(torch.tensor([-1.2, -2.0], device=device))

    model.save(str(BC_CHECKPOINT))
    print(f"Saved best BC checkpoint (val={best_val:.5f}) -> {BC_CHECKPOINT}", flush=True)
    return model


if __name__ == "__main__":
    train_bc()