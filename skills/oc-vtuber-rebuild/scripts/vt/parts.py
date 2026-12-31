"""Parts on disk: work/parts/<Name>.png (straight alpha, oc.texels texels per canonical px), work/parts.json with their places, and
work/hidden/<Name>.png: white where the paint was predicted because something covers it in the picture.
The PNG files are the source of truth: they can be opened and corrected in any image editor."""
import json, os, time
import numpy as np
from .picture import imread, imwrite


def folder(oc):
    return oc.data('parts', 'x')[:-1]


def save(oc, parts, only=None):
    f, new = oc.data('parts.json'), {}
    for n, p in parts.items():
        if only and n not in only:
            continue
        imwrite(os.path.join(folder(oc), n + '.png'), p['img'])
        g = oc.data('hidden', n + '.png')
        if p.get('hid') is not None and np.asarray(p['hid']).max() > .5:
            imwrite(g, np.repeat(np.asarray(p['hid'], np.float32)[..., None], 3, 2))
        elif os.path.exists(g):
            os.remove(g)
        new[n] = {k: (np.asarray(v, float).round(4).tolist() if isinstance(v, (np.ndarray, list, tuple)) else v) for k, v in p.items() if k not in ('img', 'hid') and v is not None}
    lock, t = f + '.lock', time.time()                            # several areas may be cut at the same time
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            break
        except FileExistsError:
            if time.time() - t > 20:
                break
            time.sleep(.05)
    try:
        J = json.load(open(f, encoding='utf8')) if os.path.exists(f) else {}
        J.update(new)
        with open(f, 'w', encoding='utf8') as h:
            json.dump(J, h, indent=0)
    finally:
        os.path.exists(lock) and os.remove(lock)


def load(oc, names=None):
    f = oc.data('parts.json')
    J, o = json.load(open(f, encoding='utf8')), {}
    for n in (names or oc.parts):
        g = os.path.join(folder(oc), n + '.png')
        if n in J and os.path.exists(g):
            a = imread(g)
            if a[..., 3].max() > .02:
                o[n] = {**J[n], 'img': a, 'res': J[n].get('res', oc.texels)}
                if J[n].get('V'):
                    o[n]['V'] = [int(v) for v in J[n]['V']]
    return o


def crop(img, x0, y0, k, pad=2):
    """picture area (canonical origin x0, y0, k texels per px) -> smallest whole-px crop with a margin"""
    a = img[..., 3] > .004
    if not a.any():
        return None
    y, x = np.nonzero(a.any(1))[0], np.nonzero(a.any(0))[0]
    X0, Y0 = max(0, x[0] // k - pad), max(0, y[0] // k - pad)
    X1, Y1 = min(img.shape[1] // k, x[-1] // k + 1 + pad), min(img.shape[0] // k, y[-1] // k + 1 + pad)
    return dict(ox=float(x0 + X0), oy=float(y0 + Y0), img=img[Y0 * k:Y1 * k, X0 * k:X1 * k], res=k)


def paste(oc, parts, box, k, names=None, bg=None):
    """parts laid over each other at rest without a rig: quick look"""
    x0, y0, x1, y1 = box
    H, W = int((y1 - y0) * k), int((x1 - x0) * k)
    o = np.zeros((H, W, 4), np.float32) if bg is None else np.concatenate([np.ones((H, W, 3), np.float32) * np.asarray(bg, np.float32), np.ones((H, W, 1), np.float32)], 2)
    for n in names or oc.parts:
        if n not in parts:
            continue
        p = parts[n]
        a, X, Y = np.asarray(p['img'], np.float32), int(round((p['ox'] - x0) * k)), int(round((p['oy'] - y0) * k))
        a = a / 255 if a.max() > 1.5 else a
        r = p.get('res', k)
        if r != k:
            import cv2
            q = np.concatenate([a[..., :3] * a[..., 3:], a[..., 3:]], 2)
            q = cv2.resize(q, None, fx=k / r, fy=k / r, interpolation=cv2.INTER_AREA)
            a = np.concatenate([q[..., :3] / np.maximum(q[..., 3:], 1e-4), q[..., 3:]], 2)
        ys, xs, ye, xe = max(0, Y), max(0, X), min(H, Y + a.shape[0]), min(W, X + a.shape[1])
        if ye <= ys or xe <= xs:
            continue
        a = a[ys - Y:ye - Y, xs - X:xe - X]
        d, al = o[ys:ye, xs:xe], a[..., 3:]
        c = d[..., :3] * d[..., 3:] * (1 - al) + a[..., :3] * al
        na = d[..., 3:] * (1 - al) + al
        o[ys:ye, xs:xe] = np.concatenate([c / np.maximum(na, 1e-5), na], 2)
    return o
