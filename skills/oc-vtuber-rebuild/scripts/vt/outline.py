"""complete predicted outlines of locks over the picture: every lock as a whole, also what lies below the others"""
import colorsys
import numpy as np
import cv2


def contour(p, k=None, least=30):
    """closed outline(s) of a part in canonical px"""
    r = p.get('res', 8)
    m = (np.pad(np.asarray(p['img'])[..., 3], 2) > .5).astype(np.uint8)
    c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [(q[:, 0] - 2 + .5) / r + [p['ox'], p['oy']] for q in c if cv2.contourArea(q) > least * r]


def overlay(oc, parts, names, pic, box, k, fade=.55):
    """picture (texels) faded, with the full outline of every named part: solid where the part can be seen, thin where it is predicted"""
    from .picture import over
    n, (x0, y0, x1, y1) = oc.texels, box
    W, H = int((x1 - x0) * k), int((y1 - y0) * k)
    M = np.array([[k / n, 0, -x0 * k], [0, k / n, -y0 * k]], np.float32)
    a = cv2.warpAffine(over(pic, np.ones(3, np.float32)).astype(np.float32), M, (W, H), flags=cv2.INTER_AREA, borderValue=(1, 1, 1))
    a = 1 - (1 - a) * (1 - fade)
    o = a.copy()
    lines = np.zeros((H, W, 4), np.float32)
    for i, q in enumerate(names):
        p = parts.get(q)
        if p is None:
            continue
        col = np.array(colorsys.hsv_to_rgb((i * .381966) % 1, .95, .8), np.float32)
        pts = [np.round((c - [x0, y0]) * k * 16).astype(np.int32) for c in contour(p)]
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, pts, 255, cv2.LINE_AA, 4)
        o = o * (1 - .16 * (m / 255.)[..., None]) + col * (.16 * (m / 255.))[..., None]
        e = np.zeros((H, W), np.uint8)
        cv2.polylines(e, pts, True, 255, max(2, int(round(k * .32))), cv2.LINE_AA, 4)
        w = (e / 255.)[..., None]
        lines[..., :3] = lines[..., :3] * (1 - w) + col * w
        lines[..., 3:] = np.maximum(lines[..., 3:], w)
    o = o * (1 - lines[..., 3:]) + lines[..., :3] * lines[..., 3:]
    o = (o.clip(0, 1) * 255).astype(np.uint8).copy()
    for i, q in enumerate(names):
        p = parts.get(q)
        if p is None or p.get('tip') is None:
            continue
        x, y = [int(v) for v in (np.asarray(p['tip'][:2], float) - [x0, y0]) * k]
        x, y = min(max(x - 4 * len(q), 2), W - 9 * len(q)), min(max(y + 4, 12), H - 4)
        cv2.putText(o, q, (x, y), 0, .45, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(o, q, (x, y), 0, .45, (0, 0, 0), 1, cv2.LINE_AA)
    return o
