"""Made-up clips for the check tests: a body seen from the front, one hand that rises (or not)."""
import numpy as np

from scorer.points import Clip

W, H, FPS = 640, 480, 25.0
SHOULDER_Y = 0.5
U = 0.2 * W                       # shoulder width in pixels (shoulders at x = 0.4 and 0.6)


def y_at(h: float) -> float:
    """Image y (fraction) of a wrist h shoulder widths above the shoulder line."""
    return SHOULDER_Y - h * U / H


def clip(n=50, rise=(15, 35), hand_seen=(10, 40), body=True, rest_h=-1.5, up_h=0.0) -> Clip:
    xy = np.full((n, 75, 2), np.nan, dtype=np.float32)
    if body:
        xy[:, 0:33] = 0.5
        xy[:, 11] = (0.6, SHOULDER_Y)          # left shoulder (the person's left is on the image right)
        xy[:, 12] = (0.4, SHOULDER_Y)
        xy[:, 15] = (0.62, y_at(rest_h))       # left wrist stays down
        xy[:, 16] = (0.38, y_at(rest_h))
        if rise:
            xy[rise[0]:rise[1], 16] = (0.45, y_at(up_h))
    if hand_seen:
        a, b = hand_seen
        xy[a:b, 54:75] = xy[a:b, 16][:, None, :] if body else 0.5
    t_ms = np.arange(n) * 1000.0 / FPS
    return Clip(xy, np.ones((n, 33), np.float32), t_ms, FPS, W, H)
