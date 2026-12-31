"""From parts on disk to a moving model: layers, rig, drawing order, pictures for looking at them."""
import os
import numpy as np
import cv2
import torch
from .config import base, side
from .render import Layers, D
from .rig import Rig, Order, picture, rest_pose
from . import parts as store, template, views
from .picture import imwrite, over
from .face import eye_mesh, lash_mesh


def model(oc, res=2, names=None, rig=True, verbose=True, turns=True):
    """layers + rig with the template motion; work/rig.npz (fitted numbers) goes on top when it exists"""
    torch.set_grad_enabled(False)
    P = store.load(oc, names)
    if not P:
        raise SystemExit(f'no parts in {store.folder(oc)}: run "cut" first')
    gone = {n for n in P if any(all(o <= 0 for _, o in c) for _, c in oc[n]['fade'])}      # rows that only help the cutter and are never shown
    for n in [q for q in P if q in gone and not any(oc[m]['mask'] == base(q) for m in P if m not in gone)]:
        del P[n]
    if oc.casts:
        from .plain import casts
        P = casts(oc, P)
    P = {n: eye_mesh(p) if oc[n]['role'] == 'white' and not p.get('V') else p for n, p in P.items()}
    if not oc.by_role('lashshut'):                                  # one lash for all lid positions
        for n in [q for q in oc.by_role('lash') if q in P and not P[q].get('V')]:
            w = next((q for q in oc.by_role('white') if side(q) == side(n) and q in P), None)
            if w:
                P[n] = lash_mesh(oc, n, P[n], P[w])
    if oc.c.get('turns') and turns:
        views.prepare(oc)
        views.home(oc, P)
    L = Layers(P, oc, res=res)
    R = Rig(L)
    mouth = None
    if 'mouth' in oc.c:
        from .mouth import mouth_box
        mouth = mouth_box(oc)
    template.apply(R, template.load(oc.at(oc.c['template']) if oc.c.get('template') else None), P, mouth=mouth, verbose=verbose)
    if oc.c.get('turns') and turns:
        views.solve(oc, R, P, verbose)
    f = oc.data('rig.npz')
    if rig and os.path.exists(f):
        R.load(f, verbose=verbose)
    from .tune import tune
    tune(oc, R, P)
    return P, L, R, Order(L)


def shot(L, R, O_, box, k=1., bg=.75, act=None, /, **pose):
    """one picture (H, W, 3) of area `box`; controls by name, e.g. AngleX=15"""
    m = max([len(np.atleast_1d(v)) for q, v in pose.items() if q != 'lat'] + [1])
    t = rest_pose(m, [q['n'] for q in L.oc.extra] + [q['n'] + s for q in L.oc.extra for s in 'LR'], **pose)
    x0, y0, x1, y1 = box
    S = int(round((y1 - y0) * k)), int(round((x1 - x0) * k))
    lv = max(0, int(np.floor(np.log2(max(L.res / k, 1)) + .01)))
    tex = L.tex(levels=lv + 1)
    b = torch.tensor(np.broadcast_to(np.asarray(bg, np.float32), (3,)).copy(), device=D)[None, :, None, None].expand(1, 3, *S)
    out = []
    for i in range(m):
        q = {a: v[i:i + 1] for a, v in t.items()}
        r = picture(L, R, O_, q, S, k=k, off=(-x0 * k, -y0 * k), bg=b, level=lv, tex=tex, act=act)
        out.append(r[0][0].permute(1, 2, 0).cpu().numpy())
    return out[0] if m == 1 else out


def label(im, text):
    a = (np.asarray(im).clip(0, 1) * 255).astype(np.uint8).copy()
    (w, h), d = cv2.getTextSize(text, 0, .5, 1)
    cv2.rectangle(a, (0, 0), (w + 12, h + d + 7), (255, 255, 255), -1)
    cv2.putText(a, text, (6, h + 4), 0, .5, (0, 0, 0), 1, cv2.LINE_AA)
    return a


def sheet(ims, cols):
    """pictures of different size on one sheet"""
    h, w = max(i.shape[0] for i in ims), max(i.shape[1] for i in ims)
    o = []
    for i in ims:
        i = i if i.dtype == np.uint8 else (i.clip(0, 1) * 255).astype(np.uint8)
        z = np.full((h, w, 3), 60, np.uint8)
        z[:i.shape[0], :i.shape[1]] = i[..., :3]
        o.append(z)
    while len(o) % cols:
        o.append(np.full((h, w, 3), 60, np.uint8))
    return np.concatenate([np.concatenate(o[i:i + cols], 1) for i in range(0, len(o), cols)], 0)


def part_sheet(oc, P, names=None, cell=(250, 190), cols=7, bg=(.45, .75, .55)):
    """every layer alone on green: missing pieces, foreign colours and frayed edges show here"""
    o = []
    for n in names or [n for n in oc.parts if n in P]:
        a = np.asarray(P[n]['img'], np.float32)
        a = a / 255 if a.max() > 1.5 else a
        m = over(a, np.array(bg, np.float32))
        f = min((cell[0] - 8) / m.shape[1], (cell[1] - 26) / m.shape[0], 3.)
        m = cv2.resize(m, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
        z = np.full((cell[1], cell[0], 3), .25, np.float32)
        z[22:22 + m.shape[0], 4:4 + m.shape[1]] = m
        o.append(label(z, n))
    return sheet(o, cols)


# ---------------------------------------------------------------------------------------------------- comparison with a picture
def compare(a, b, k=1., worst=4, size=46, blur=.6, at=(0, 0)):
    """model picture a against reference b (H, W, 3, same framing, k px per canonical px) -> numbers and one sheet:
    a, b, difference, and close-ups of the worst areas. Thin lines that sit half a px off count little: each pixel is compared with
    the best match in the direct neighbourhood."""
    f = lambda q: cv2.GaussianBlur(np.asarray(q, np.float32), (0, 0), blur * k)
    A, B = f(a), f(b)
    r = max(1, int(round(.5 * k)))
    d = np.full(A.shape[:2], 9., np.float32)
    for y in range(-r, r + 1, max(1, r // 2)):
        for x in range(-r, r + 1, max(1, r // 2)):
            d = np.minimum(d, np.abs(A - np.roll(B, (y, x), (0, 1))).max(2))
    s = int(size * k)
    m = cv2.boxFilter(d, -1, (s, s))
    spots, q = [], m.copy()
    q[:s // 2], q[-s // 2:], q[:, :s // 2], q[:, -s // 2:] = 0, 0, 0, 0
    for _ in range(worst):
        y, x = np.unravel_index(q.argmax(), q.shape)
        if q[y, x] < .004:
            break
        spots.append((x / k, y / k, float(q[y, x])))
        cv2.circle(q, (int(x), int(y)), int(s * .8), 0, -1)
    crops = []
    for x, y, v in spots:
        x0, y0 = int(np.clip(x * k - s // 2, 0, a.shape[1] - s)), int(np.clip(y * k - s // 2, 0, a.shape[0] - s))
        c = [cv2.resize(np.asarray(i, np.float32)[y0:y0 + s, x0:x0 + s], (230, 230), interpolation=cv2.INTER_CUBIC) for i in (a, b)]
        crops.append(np.concatenate([label(c[0], f'model {x + at[0]:.0f},{y + at[1]:.0f}'), label(c[1], 'reference')], 0))
    return dict(mean=float(d.mean()), over=float((d > .1).mean()), spots=spots), d, crops


def compare_sheet(a, b, k=1., **kw):
    v, d, crops = compare(a, b, k, **kw)
    h = a.shape[0]
    row = np.concatenate([label(a, 'model'), label(b, 'reference'), label(np.repeat((d * 4).clip(0, 1)[..., None], 3, 2), 'difference x4')], 1)
    if crops:
        c = np.concatenate(crops, 1)
        f = row.shape[1] / c.shape[1]
        c = cv2.resize(c, (row.shape[1], int(c.shape[0] * f)), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR) if f < 1.2 else np.pad(c, ((0, 0), (0, row.shape[1] - c.shape[1]), (0, 0)))
        row = np.concatenate([row, c], 0)
    return v, row
