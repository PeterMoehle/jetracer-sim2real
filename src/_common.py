import atexit, json, subprocess, time
from pathlib import Path
import cv2, gymnasium as gym, gym_donkeycar, numpy as np  # noqa: F401

CAM, BEV = 128, 96
CAL_FILE = Path("bev_calibration.json")
DEFAULT_CAL = {"top_y": 0.51, "top_half_w": 0.13, "bot_y": 0.95, "bot_half_w": 0.44, "k_curve": 0.008,}
_DST_PTS = np.float32([[0, 0], [BEV - 1, 0], [BEV - 1, BEV - 1], [0, BEV - 1]])

def load_cal() -> dict[str, float]:
    cal = DEFAULT_CAL.copy()
    if CAL_FILE.exists():
        saved = json.loads(CAL_FILE.read_text())
        if "params" in saved:
            cal.update({k: float(v) for k, v in saved["params"].items() if k in cal})
        elif "src_norm" in saved:
            pts = np.asarray(saved["src_norm"], dtype=np.float32)
            cal.update({
                "top_y": float(pts[0, 1]),
                "top_half_w": float((pts[1, 0] - pts[0, 0]) / 2.0),
                "bot_y": float(pts[2, 1]),
                "bot_half_w": float((pts[2, 0] - pts[3, 0]) / 2.0),
            })
    return cal

def get_bev(cal: dict[str, float]):
    src = np.float32([
        [0.5 - cal["top_half_w"], cal["top_y"]], [0.5 + cal["top_half_w"], cal["top_y"]],
        [0.5 + cal["bot_half_w"], cal["bot_y"]], [0.5 - cal["bot_half_w"], cal["bot_y"]],
    ])
    pts = src * (CAM - 1)
    return src, cv2.getPerspectiveTransform(pts, _DST_PTS), pts.astype(np.int32).reshape((-1, 1, 2))

def warp_bev(rgb: np.ndarray, h_mat: np.ndarray) -> np.ndarray:
    return cv2.warpPerspective(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), h_mat, (BEV, BEV))

UNITY_NODES = np.array([
    [-0.001, -7.700], [0.0, -7.700], [0.304, -7.698], [1.129, -7.667],
    [2.392, -7.639], [4.109, -7.603], [6.046, -7.356], [8.130, -6.525],
    [10.109, -4.902], [11.588, -2.702], [12.258, 0.060], [11.676, 3.172],
    [9.681, 5.860], [6.708, 7.538], [3.284, 8.069], [-0.251, 8.096],
    [-3.933, 8.078], [-7.570, 7.268], [-10.712, 5.014], [-12.377, 1.487],
    [-11.966, -2.385], [-9.627, -5.734], [-5.907, -7.308], [-1.957, -7.584],
], dtype=np.float64)

path = UNITY_NODES[np.r_[True, np.linalg.norm(np.diff(UNITY_NODES, axis=0), axis=1) > 0.05]] / 8.0
seg = np.roll(path, -1, axis=0) - path
seglen = np.linalg.norm(seg, axis=1)
arc = np.r_[0.0, np.cumsum(seglen)]
TRACK_LEN = float(arc[-1])

def project(pos: np.ndarray) -> tuple[float, float]:
    t = np.clip(np.sum((pos - path) * seg, axis=1) / seglen**2, 0.0, 1.0)
    proj = path + t[:, None] * seg
    i = int(np.argmin(np.sum((pos - proj) ** 2, axis=1)))
    return float(arc[i] + t[i] * seglen[i]), float(np.linalg.norm(pos - proj[i]))

def _port_listening(port: int) -> bool:
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            for line in Path(table).read_text().splitlines()[1:]:
                f = line.split()
                if len(f) > 3 and f[3] == "0A" and int(f[1].rsplit(":", 1)[-1], 16) == port:
                    return True
        except FileNotFoundError:
            pass
    return False

def launch_sim(port: int = 9091, max_cte: float | None = None, throttle_min: float = -0.6, throttle_max: float = 0.6):
    subprocess.run(["pkill", "-9", "-f", "donkey_sim"], stderr=subprocess.DEVNULL)
    while _port_listening(port):
        time.sleep(0.2)

    exe = Path.home() / ".cache/donkey_simulator/DonkeySimLinux/donkey_sim.x86_64"
    unity = subprocess.Popen([str(exe), "--port", str(port), "-screen-fullscreen", "0", "-screen-width", "320", "-screen-height", "240"])
    atexit.register(unity.terminate)

    while not _port_listening(port):
        time.sleep(0.2)
    time.sleep(1.5)

    conf = {
        "host": "127.0.0.1", "port": port, "frame_skip": 1,
        "cam_resolution": (CAM, CAM, 3),
        "cam_config": {"img_w": CAM, "img_h": CAM, "img_d": 3, "img_enc": "JPG"},
        "throttle_min": throttle_min, "throttle_max": throttle_max,
    }
    if max_cte is not None:
        conf["max_cte"] = max_cte

    return gym.make("donkey-waveshare-v0", conf=conf, disable_env_checker=True), unity
