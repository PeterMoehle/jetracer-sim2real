import time, uuid
from pathlib import Path
import cv2, numpy as np, pygame
from sim._common import CAM, TRACK_LEN, arc, get_bev, launch_sim, load_cal, path, project, seg, seglen, warp_bev

# --- 1. Configuration & Hyperparameters ---
VIS = 320
DATA_DIR = Path("data/waveshare_bev_demos")

THROTTLE_MAX, THROTTLE_EXPERT_CAP = 0.50, 0.14
LOOKAHEAD, TARGET_SPEED, WHEELBASE = 0.35, 0.30, 0.25
MAX_WHEEL_ANGLE, STEER_SIGN = np.deg2rad(16.0), 1.0

EPISODES, LAPS_PER_EPISODE, MAX_STEPS = 20, 1, 2400
MAX_SIM_CTE, STOP_GEOM, MIN_TARGET_FORWARD, RESET_MAX_GEOM = 4.0, 0.30, -0.04, 0.14

NOISE_PROB, NOISE_STD = 0.10, 0.50
NOISE_MIN_ABS, NOISE_MAX_ABS = 0.15, 0.65
NOISE_BURST_STEPS = (8, 16)
NOISE_WARMUP_STEPS, NOISE_COOLDOWN_STEPS = 15, 12
NOISE_ONLY_IF_CTE_BELOW, RECOVERY_STEPS = 0.95, 25

SPAWN_OFFSET_STEER, SPAWN_OFFSET_STEPS = 0.75, (8, 15)
SPEED_RANGE, TRIM_BIAS_RANGE = (0.22, 0.38), (-0.08, 0.08)

DATA_DIR.mkdir(parents=True, exist_ok=True)
_, H_MAT, ROI_POLY = get_bev(load_cal())

def expert_action(info: dict, target_speed: float):
    pos = np.asarray(info["pos"], dtype=float)[[0, 2]]
    s, geom = project(pos)
    q = (s + LOOKAHEAD) % TRACK_LEN
    i = int(np.clip(np.searchsorted(arc, q, side="right") - 1, 0, len(path) - 1))
    dx, dz = (path[i] + seg[i] * (q - arc[i]) / seglen[i]) - pos
    yaw = np.deg2rad(float(info["car"][2]))
    forward, right = dx * np.sin(yaw) + dz * np.cos(yaw), dx * np.cos(yaw) - dz * np.sin(yaw)
    steer = np.clip(STEER_SIGN * np.arctan2(2.0 * WHEELBASE * right, dx * dx + dz * dz + 1e-9) / MAX_WHEEL_ANGLE, -1.0, 1.0)
    throttle = np.clip(0.30 * (target_speed - float(info.get("speed", 0.0))), 0.0, THROTTLE_EXPERT_CAP)
    return np.array([steer, throttle], dtype=np.float32), s, geom, float(forward)

env, unity = launch_sim(max_cte=MAX_SIM_CTE, throttle_min=0.0, throttle_max=THROTTLE_MAX)
pygame.init()
screen = pygame.display.set_mode((VIS * 2, VIS))
rng = np.random.default_rng(42)

def run_episode(ep_no: int, laps: int = LAPS_PER_EPISODE, noisy: bool = True) -> bool:
    obs, info = env.reset()
    for _ in range(2):
        obs, _, term, trunc, info = env.step(np.zeros(2, dtype=np.float32))
    if noisy:
        init_steer = float(rng.choice([-SPAWN_OFFSET_STEER, SPAWN_OFFSET_STEER]))
        for _ in range(int(rng.integers(*SPAWN_OFFSET_STEPS))):
            obs, _, term, trunc, info = env.step(np.array([init_steer, 0.22], dtype=np.float32))
            if term or trunc:
                break

    s_prev, g = project(np.asarray(info["pos"])[[0, 2]])
    if term or trunc or g > RESET_MAX_GEOM:
        raise RuntimeError(f"Invalid reset: cte={info.get('cte')}, geom={g:.3f}")

    s_init, progress = s_prev, 0.0
    since_noise, noise_left, cooldown, noise_bias = 100_000, 0, 0, 0.0
    ep_speed = float(rng.uniform(*SPEED_RANGE)) if noisy else TARGET_SPEED
    trim_bias = float(rng.uniform(*TRIM_BIAS_RANGE)) if noisy else 0.0
    buf = {k: [] for k in ("bev", "acts", "executed", "cte", "recovery")}
    ok, reason = False, "max_steps"

    for step in range(MAX_STEPS):
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                raise KeyboardInterrupt

        cte = float(info.get("cte", np.nan))
        cmd, _, geom, fwd = expert_action(info, ep_speed)
        if not np.isfinite(cte) or geom > STOP_GEOM or fwd < MIN_TARGET_FORWARD:
            reason = f"safety_stop(geom={geom:.3f},fwd={fwd:.3f})"
            break

        if (
            noisy and step > NOISE_WARMUP_STEPS and cooldown == 0 and noise_left == 0
            and abs(cte) < NOISE_ONLY_IF_CTE_BELOW and rng.random() < NOISE_PROB
        ):
            raw_n = rng.normal(0, NOISE_STD)
            noise_bias = float(np.clip(np.copysign(max(abs(raw_n), NOISE_MIN_ABS), raw_n or 1.0), -NOISE_MAX_ABS, NOISE_MAX_ABS))
            noise_left = int(rng.integers(NOISE_BURST_STEPS[0], NOISE_BURST_STEPS[1] + 1))
            cooldown = NOISE_COOLDOWN_STEPS

        dist = noise_bias if noise_left > 0 else 0.0
        executed = np.array([np.clip(cmd[0] + trim_bias + dist, -1.0, 1.0), cmd[1]], dtype=np.float32)
        bev = warp_bev(raw := obs, H_MAT)
        is_rec = bool(noisy and (noise_left > 0 or since_noise < RECOVERY_STEPS))

        for k, v in zip(buf, (bev, cmd, executed, cte, is_rec)):
            buf[k].append(v)

        left = cv2.resize(raw, (VIS, VIS))
        color = (255, 60, 60) if dist else ((255, 180, 0) if is_rec else (0, 255, 0))
        cv2.polylines(left, [(ROI_POLY * (VIS / CAM)).astype(np.int32)], True, color, 2)
        cv2.putText(left, f"EP:{ep_no:02d} Lap:{progress/TRACK_LEN:.0%} CTE:{cte:+.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        right = cv2.cvtColor(cv2.resize(bev, (VIS, VIS), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2RGB)
        screen.blit(pygame.surfarray.make_surface(np.transpose(np.hstack([left, right]), (1, 0, 2))), (0, 0))
        pygame.display.flip()

        obs, _, term, trunc, info = env.step(executed)
        noise_left, since_noise = (noise_left - 1, 0) if noise_left > 0 else (0, since_noise + 1)
        cooldown = max(0, cooldown - 1)

        s_now, _ = project(np.asarray(info["pos"])[[0, 2]])
        progress += float((s_now - s_prev + TRACK_LEN / 2) % TRACK_LEN - TRACK_LEN / 2)
        s_prev = s_now

        if progress / TRACK_LEN >= laps - 0.015 and abs((s_now - s_init + TRACK_LEN / 2) % TRACK_LEN - TRACK_LEN / 2) < 0.10 and abs(float(info.get("cte", 99))) < 1.0 and not term and not trunc and info.get("hit", "none") == "none":
            ok, reason = True, "completed_lap"
            break
        if term or trunc or info.get("hit", "none") != "none":
            reason = "sim_terminated"
            break

    if buf["acts"]:
        tag = "success" if ok else "debug"
        np.savez_compressed(
            DATA_DIR / f"{tag}_bev_{time.strftime('%Y%m%d_%H%M%S')}_{ep_no:03d}_{uuid.uuid4().hex[:6]}.npz",
            bev=np.asarray(buf["bev"], dtype=np.uint8), acts=np.asarray(buf["acts"], dtype=np.float32),
            executed=np.asarray(buf["executed"], dtype=np.float32), cte=np.asarray(buf["cte"], dtype=np.float32),
            recovery=np.asarray(buf["recovery"], dtype=np.uint8), completed_lap=np.array(ok), laps=np.array(progress / TRACK_LEN),
        )
    print(dict(ep=ep_no, ok=ok, reason=reason, steps=len(buf["acts"]), laps=round(progress / TRACK_LEN, 3), rec=sum(buf["recovery"])), flush=True)
    return ok

try:
    assert run_episode(0, laps=1, noisy=False), "Clean probe failed!"
    done = sum(run_episode(ep, laps=LAPS_PER_EPISODE, noisy=True) for ep in range(1, EPISODES + 1))
    print(f"Done! Completed laps: {done}/{EPISODES}", flush=True)
finally:
    pygame.quit(); env.close(); unity.terminate()
    