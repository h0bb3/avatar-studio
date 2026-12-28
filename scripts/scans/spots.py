"""Freckles and sun spots, drawn in millimetres on the resting head.

The scans hold too few freckled people to learn a clean layer from: hairs, scars and the rim of the lips came along.
The sizes, the uneven edges and where they gather follow what the freckled scans show.
"""
import cv2
import numpy as np
from learn_skin import zones


def draw(size, count, radius, peak, density, seed):
    """`count` spots of `radius` mm (median, spread in log) and `peak` strength, gathered where `density(P)` is high."""
    rng = np.random.default_rng(seed)
    Z, P, ok = zones()
    n = P.shape[0]
    f = size // n
    # Texels are not equally large on the skin
    dx = np.linalg.norm(np.gradient(P, axis=1), axis=-1); dy = np.linalg.norm(np.gradient(P, axis=0), axis=-1)
    sane = Z['skin'] & ~Z['lips'] & (dx < .003) & (dy < .003)
    w = (density(P) * dx * dy * sane).ravel()
    P2 = cv2.resize(P, (size, size), interpolation=cv2.INTER_LINEAR)
    good = cv2.resize(cv2.erode(sane.astype(np.uint8), np.ones((3, 3))), (size, size), interpolation=cv2.INTER_NEAREST) > 0
    noise = sum(cv2.resize(rng.standard_normal((size // k, size // k)).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC) * a for k, a in ((3, .16), (8, .22)))
    out = np.zeros((size, size), np.float32)
    for t in rng.choice(w.size, count, p=w / w.sum()):
        y, x = divmod(int(t), n)
        r = 1e-3 * radius[0] * np.exp(rng.normal(0, radius[1]))
        cx, cy = int((x + rng.random()) * f), int((y + rng.random()) * f)
        m = int(np.ceil(2.2 * r / max(min(dx[y, x], dy[y, x]), 1e-4) * f)) + 2
        s = np.s_[max(cy - m, 0):cy + m + 1, max(cx - m, 0):cx + m + 1]
        d = np.linalg.norm(P2[s] - P2[min(cy, size - 1), min(cx, size - 1)], axis=-1) / r
        a = peak * np.exp(rng.normal(-.35, .45))
        out[s] = np.maximum(out[s], a * np.clip(1.5 - d * (1 + noise[s]) * 1.1, 0, 1) ** 1.2 * good[s])
    return cv2.GaussianBlur(out, (0, 0), .6 * size / 1024)


def bump(P, cx, cy, rx, ry):
    return np.exp(-((np.abs(P[..., 0]) - cx) / rx) ** 2 - ((P[..., 1] - cy) / ry) ** 2) * (P[..., 2] > .02)


def freckles(size=1024):
    where = lambda P: .10 + 1.0 * bump(P, .034, .272, .020, .014) + .9 * bump(P, 0, .280, .012, .016) + .45 * bump(P, .015, .345, .040, .022) + .2 * bump(P, 0, .21, .03, .02)
    return draw(size, 2600, (.55, .38), .32, where, 41)


def sun_spots(size=1024):
    where = lambda P: .08 + 1.0 * bump(P, .058, .300, .020, .030) + .5 * bump(P, .040, .265, .022, .020) + .45 * bump(P, .02, .355, .045, .020)
    return draw(size, 120, (1.7, .45), .26, where, 43)


if __name__ == '__main__':
    from PIL import Image
    import ava
    f = ava.ROOT / 'public/assets/skin/spots.webp'
    x = np.asarray(Image.open(f).convert('RGB')).copy()
    for q, s in enumerate((freckles, sun_spots)):
        v = s(x.shape[0]); print(s.__name__, 'share of skin', round(float((v > .05).mean()), 4)); x[..., q] = np.clip(v, 0, 1) * 255 + .5
    Image.fromarray(x).save(f, quality=90, method=6)
