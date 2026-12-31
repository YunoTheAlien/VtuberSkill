"""How a mouth moves while a person talks through the model, read from a clip frame by frame.

A talking mouth is not a row of random syllables. What makes it look alive sits in the timing: openings come in groups with the breath, every
opening has its own height, the mouth opens faster than it closes, the corners go with the mood of the sentence and not with the syllable, and
between two groups the mouth rests in a small smile. A clip of a streamer has all of that already, so it is measured once and played back or
used as statistics:

    oc.py talk CLIP --at "86,1050,525,45;120.4,980,530,44" --to 168 -o talk.json

"--at" gives time (s), the middle of the mouth (px) and half its width in the frame; one is enough for a stretch without cuts, a further one
starts the search anew after a cut or a lost mouth. The head is followed by optical flow, the mouth itself keeps the window in place.

The page of a character plays it when the file is named in its oc.json: "viewer": {"talk": "talk.json"} (speech() turns widths and heights into the
mouth controls of that character).

Columns of the result, one row per frame: open (height of the opening / widest closed mouth), wide (width / width at rest), lift (corners above
the middle of the upper lip / width at rest), ok (0: hidden or lost).
"""
import json
import numpy as np
import cv2

WIN, HGT = 160, 160                                                 # rectified window: 4 half widths wide


def window(M, f, unit, zoom=1.):
    """picture round the mouth, level with the head; M: middle x, y, scale, angle"""
    x, y, s, a = M
    k = s * 4 * unit * zoom / WIN
    c, n = np.cos(a) * k, np.sin(a) * k
    A = np.array([[c, -n, x - c * WIN / 2 + n * HGT * .45], [n, c, y - n * WIN / 2 - c * HGT * .45]], np.float32)
    return cv2.warpAffine(f, A, (WIN, HGT), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE), A


def read(w, zoom=1.):
    """mouth in a rectified window: (open, width, lift, middle x, middle y) in window px, or None; zoom: the window shows that much more"""
    lab = cv2.cvtColor(w.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    mid = lab[int(HGT * .15):int(HGT * .85), int(WIN * .2):int(WIN * .8)].reshape(-1, 3)
    light = mid[mid[:, 0] > np.percentile(mid[:, 0], 55)]
    skin = np.median(light, 0)
    if skin[0] < 60:
        return None
    d = (lab - skin) * [1., 1.2, 1.2]
    d = np.sqrt((d ** 2).sum(-1))
    m = (d > 17).astype(np.uint8)
    n, lb, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8)
    best, sc = [], 0
    for i in range(1, n):
        x, y, ww, h, a = st[i]
        if a < 10 / zoom or x <= 0 or y <= 0 or x + ww >= WIN or y + h >= HGT or ww < 9 / zoom:
            continue
        r = np.hypot((ce[i][0] - WIN / 2) / 34, (ce[i][1] - HGT * .45) / 26)
        q = np.exp(-r * r) * np.sqrt(ww) * (1 + .02 * a ** .5)
        if q > sc:
            sc, best = q, [i]
    if not best or sc < .6:
        return None
    i = best[0]
    x, y, ww, h, a = st[i]
    # teeth and gaps split a mouth into upper and lower line: pieces over one another belong together
    pick = lb == i
    for j in range(1, n):
        xj, yj, wj, hj, aj = st[j]
        over = min(x + ww, xj + wj) - max(x, xj)
        if j != i and aj > 6 and over > .6 * min(ww, wj) and -3 < max(y, yj) - min(y + h, yj + hj) < 14 and wj > 6 and xj > 0 and xj + wj < WIN and yj > 0 and yj + hj < HGT:
            pick |= lb == j
    yy, xx = np.nonzero(pick)
    P = np.stack([xx, yy], 1).astype(float)
    l, r = P[xx <= xx.min() + 1].mean(0), P[xx >= xx.max() - 1].mean(0)
    if xx.max() - xx.min() > 1.3 * (yy.max() - yy.min()) or np.hypot(*(r - l)) > 24 / zoom:       # level on its own corners: a tilted head changes nothing
        a = float(np.clip(np.arctan2(r[1] - l[1], r[0] - l[0]), -.8, .8))
    else:
        a = 0.
    mid = P.mean(0)
    c, n_ = np.cos(a), np.sin(a)
    q = (P - mid) @ np.array([[c, -n_], [n_, c]])
    X = np.round(q[:, 0]).astype(int)
    x0, x1 = X.min(), X.max() + 1
    c = np.full((x1 - x0, 2), np.nan)
    for i in range(x0, x1):
        k = X == i
        if k.any():
            c[i - x0] = q[k, 1].min(), q[k, 1].max() + 1
    W = x1 - x0
    core = c[int(W * .3):max(int(W * .7), int(W * .3) + 1)]
    H = np.nanmedian(core[:, 1] - core[:, 0])
    e = max(1, int(W * .1))
    lift = np.nanmedian(core[:, 0]) - np.nanmean([np.nanmean(c[:e]), np.nanmean(c[-e:])])
    return H * zoom, W * zoom, lift * zoom, (xx.min() + xx.max()) / 2, float(np.median(yy)), a


def track(clip, at, to, sheet=None):
    """at: [(time, x, y, half width[, angle]), ...]"""
    c = cv2.VideoCapture(clip)
    fps, W0, H0 = c.get(5), int(c.get(3)), int(c.get(4))
    at = sorted(at)
    c.set(1, int(at[0][0] * fps))
    i, rows, show, M, last, pts, unit, q = int(at[0][0] * fps), [], [], None, None, None, at[0][3], 0
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(3, 20, .03))
    lost = 0
    while i / fps < to:
        ok, f = c.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if q < len(at) and i / fps >= at[q][0] - 1e-6:
            M = [at[q][1], at[q][2], at[q][3] / unit, float(at[q][4]) if len(at[q]) > 4 else 0.]
            pts = None
            while q < len(at) and i / fps >= at[q][0] - 1e-6:
                q += 1
        elif pts is not None and len(pts) > 5:
            p2, st, _ = cv2.calcOpticalFlowPyrLK(last, g, pts, None, **lk)
            k = st[:, 0] > 0
            if k.sum() > 5:
                A, inl = cv2.estimateAffinePartial2D(pts[k], p2[k], ransacReprojThreshold=2.)
                if A is not None and inl.sum() > 5:
                    x, y = A[:, :2] @ M[:2] + A[:, 2]
                    s, a = np.hypot(A[0, 0], A[1, 0]), np.arctan2(A[1, 0], A[0, 0])
                    if .9 < s < 1.1 and abs(a) < .15:
                        M = [float(x), float(y), float(np.clip(M[2] * s, .3, 4)), float(M[3] + a)]
        w, A = window(M, f, unit)
        r = read(w)
        if r is None:                                               # look further round the last place
            for z in (1.5, 2.2):
                w2, A2 = window(M, f, unit, z)
                r = read(w2, z)
                if r is not None:
                    p = A2 @ [r[3], r[4], 1]
                    M[0], M[1] = float(p[0]), float(p[1])
                    w, A = window(M, f, unit)
                    r = read(w)
                    break
        if r is not None:
            p = A @ [WIN / 2 + .35 * (r[3] - WIN / 2), HGT * .45 + .35 * (r[4] - HGT * .45), 1]
            M[0], M[1] = float(p[0]), float(p[1])
            M[3] += .12 * float(np.clip(r[5], -.3, .3)) if r[1] > 1.5 * r[0] else 0.
            lost = 0
        else:
            lost += 1
        rows.append([i / fps, *(r[:3] if r is not None else (np.nan,) * 3), M[2], M[0], M[1], M[3]])
        if sheet:
            show.append((i / fps, w, r))
        # points on the head: eyes, brows, hair round the face, not the mouth
        R = unit * M[2]
        mask = np.zeros_like(g)
        cv2.ellipse(mask, (int(M[0] + 2.2 * R * np.sin(M[3])), int(M[1] - 2.2 * R)), (int(3.2 * R), int(2.6 * R)), np.degrees(M[3]), 0, 360, 255, -1)
        cv2.circle(mask, (int(M[0]), int(M[1])), int(1.3 * R), 0, -1)
        pts = cv2.goodFeaturesToTrack(g, 160, .01, max(3, R * .08), mask=mask)
        last = g
        i += 1
    return dict(fps=fps, rows=np.array(rows, float), show=show)


def tidy(T):
    """rows -> open, wide, lift on the size of the face, holes shorter than .15 s closed, single wild frames taken out"""
    from scipy.signal import medfilt
    r, fps = T['rows'], T['fps']
    ok = np.isfinite(r[:, 1])
    t = np.arange(len(r))
    o = {}
    for k, n in ((1, 'open'), (2, 'wide'), (3, 'lift')):
        v = np.interp(t, t[ok], r[ok, k])
        o[n] = medfilt(v, 3)
    line = np.percentile(o['open'], 8)                              # thickness of the closed line
    rest = np.median(o['wide'][o['open'] < line * 1.6])
    gap = np.convolve(~ok, np.ones(max(3, int(.15 * fps))), 'same')
    return dict(fps=fps, t=r[:, 0], open=np.clip(o['open'] - line, 0, None) / rest, wide=o['wide'] / rest, lift=o['lift'] / rest, ok=(gap < .6 * .15 * fps), line=float(line), rest=float(rest))


def speech(oc, q, rest=.55, fps=30):
    """measured mouth (tidy) -> {"fps", "n", "o", "f"}: controls Open and Form of this character. Silences and gaps longer than `rest` s are shortened to it"""
    from scipy.ndimage import gaussian_filter1d as soft
    from . import mouth
    from .template import load
    G = np.asarray(mouth.lips(oc, load()))
    w0, at = G[0, 0, -1, 0] - G[0, 0, 0, 0], mouth.STATES.index
    W = np.array([[1.] * 3] + [[(G[at(f'{f},{o}')][0, -1, 0] - G[at(f'{f},{o}')][0, 0, 0]) / w0 for f in (-1, 0, 1)] for o in ('.5', '1')])
    W[0] = [(G[at(f'{f},0')][0, -1, 0] - G[at(f'{f},0')][0, 0, 0]) / w0 if f else 1. for f in (-1, 0, 1)]
    h = [float((G[at(f'0,{o}')][1] - G[at(f'0,{o}')][0])[:, 1].max() / w0) for o in ('.5', '1')]
    t0, a, w, ok = [np.asarray(q[k], float) for k in ('t', 'open', 'wide', 'ok')]
    t = np.arange(t0[0], t0[-1], 1 / fps)
    a, w, ok = [np.interp(t, t0, v) for v in (a, w, ok)]
    o = np.interp(a, [0, .03, .07, h[0], h[1]], [0, 0, .12, .5, 1.])
    f = np.array([np.interp(b, [np.interp(v, [0, .5, 1], W[:, j]) for j in range(3)], [-1, 0, 1]) for v, b in zip(o, w)])
    o, f = soft(np.where(ok > .5, o, 0), .8), soft(f, 2.5)
    still = np.convolve((o > .06).astype(float), np.ones(3), 'same') == 0
    run, keep = 0, np.ones(len(o), bool)
    for i, s in enumerate(still):
        run = run + 1 if s else 0
        keep[i] = run <= rest * fps
    o, f = o[keep], f[keep]
    f = soft(f, 1.)                                                 # where a silence was shortened the corners go on smoothly
    return dict(fps=fps, n=len(o), o=[round(float(v), 3) for v in o.clip(0, 1)], f=[round(float(v), 3) for v in f.clip(-1, 1)])


def contact(T, path, cols=16, every=None, k=1.):
    """sheet of windows with what was read"""
    S = T['show']
    every = every or max(1, len(S) // 320)
    o = []
    for t, w, r in S[::every]:
        w = w.copy()
        if r is not None:
            H, Wd, l, mx, my, a = [float(v) for v in r]
            b = cv2.boxPoints(((mx, my), (Wd, H), np.degrees(a)))
            cv2.polylines(w, [np.round(b).astype(np.int32)], True, (0, 160, 0), 1)
        cv2.putText(w, '%.2f' % t, (2, 11), 0, .38, (200, 0, 0) if r is not None else (0, 0, 255), 1)
        o.append(w)
    o += [np.zeros_like(o[0])] * (-len(o) % cols)
    cv2.imwrite(path, np.vstack([np.hstack(o[i:i + cols]) for i in range(0, len(o), cols)]))
