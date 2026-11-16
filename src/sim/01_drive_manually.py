import json, cv2, numpy as np, pygame
from _common import BEV, CAL_FILE, CAM, get_bev, launch_sim, load_cal, warp_bev

VIS = 320
cal = load_cal()
k_curve = cal.get("k_curve", 0.008)  # Single curve parameter

SRC_NORM, H_MAT, ROI_POLY = get_bev(cal)
H_INV = np.linalg.inv(H_MAT)
env, unity = launch_sim()
obs, info = env.reset()

def get_line_pts(steer: float, k_curve: float, h_inv: np.ndarray):
    s = np.linspace(0.0, BEV - 1.0, 25, dtype=np.float32)
    bev_pts = np.stack([(BEV * 0.5) + k_curve * steer * (s ** 2), (BEV - 1.0) - s], axis=1)
    cam_pts = cv2.perspectiveTransform(bev_pts.reshape(-1, 1, 2), h_inv).reshape(-1, 2)
    return (cam_pts * (VIS / CAM)).astype(np.int32), (bev_pts * (VIS / BEV)).astype(np.int32)

pygame.init()
screen = pygame.display.set_mode((VIS * 2, VIS))
controls = {
    pygame.K_UP: ("top_y", -0.004, 0.0, 0.98), pygame.K_DOWN: ("top_y", 0.004, 0.0, 0.98),
    pygame.K_LEFT: ("top_half_w", -0.004, 0.01, 0.85), pygame.K_RIGHT: ("top_half_w", 0.004, 0.01, 0.85),
    pygame.K_i: ("bot_y", -0.004, 0.02, 1.0), pygame.K_k: ("bot_y", 0.004, 0.02, 1.0),
    pygame.K_j: ("bot_half_w", -0.004, 0.01, 0.85), pygame.K_l: ("bot_half_w", 0.004, 0.01, 0.85),
}

try:
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                raise SystemExit
            if e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                obs, info = env.reset()
            if e.type == pygame.KEYDOWN and e.key == pygame.K_p:
                save_data = {"src_norm": np.round(SRC_NORM, 4).tolist(), "params": {**cal, "k_curve": round(k_curve, 5)}}
                CAL_FILE.write_text(json.dumps(save_data, indent=2))
                print("Saved:", CAL_FILE)

        keys = pygame.key.get_pressed()
        if any(keys[k] for k in controls):
            for k, (param, delta, lo, hi) in controls.items():
                if keys[k]:
                    cal[param] = float(np.clip(cal[param] + delta, lo, hi))
            SRC_NORM, H_MAT, ROI_POLY = get_bev(cal)
            H_INV = np.linalg.inv(H_MAT)

        # Tune curve strength live with [ and ]
        if keys[pygame.K_LEFTBRACKET]:  k_curve = max(0.0, k_curve - 0.0002)
        if keys[pygame.K_RIGHTBRACKET]: k_curve += 0.0002

        steer = (-0.85 * keys[pygame.K_a]) + (0.85 * keys[pygame.K_d])
        throttle = (0.40 * keys[pygame.K_w]) - (0.40 * keys[pygame.K_s])
        obs, _, term, trunc, info = env.step(np.array([steer, throttle], dtype=np.float32))
        if term or trunc:
            obs, info = env.reset()

        left = cv2.resize(obs, (VIS, VIS))
        cv2.polylines(left, [(ROI_POLY * (VIS / CAM)).astype(np.int32)], True, (255, 255, 0), 2)
        cv2.putText(left, f"CTE: {info.get('cte', 0.0):+.2f}  K: {k_curve:.4f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        right = cv2.cvtColor(cv2.resize(warp_bev(obs, H_MAT), (VIS, VIS), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2RGB)
        for x in (VIS // 4, VIS // 2, 3 * VIS // 4):
            cv2.line(right, (x, 0), (x, VIS), (60, 120, 60), 1)

        # Always draw full-length predicted path on both views
        left_pts, right_pts = get_line_pts(steer, k_curve, H_INV)
        cv2.polylines(left, [left_pts], False, (0, 200, 255), 2, lineType=cv2.LINE_AA)
        cv2.polylines(right, [right_pts], False, (0, 200, 255), 2, lineType=cv2.LINE_AA)

        screen.blit(pygame.surfarray.make_surface(np.transpose(np.hstack([left, right]), (1, 0, 2))), (0, 0))
        pygame.display.flip()
finally:
    pygame.quit(); env.close(); unity.terminate()