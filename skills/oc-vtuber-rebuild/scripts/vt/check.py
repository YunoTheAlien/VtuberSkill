"""Checks that look at the moving model, not at numbers of the fit.

exposed(): where does a pose show paint that the drawing never showed? Paint predicted by the cutter is a guess, and the round root of a lock is
never meant to be seen: hair whose roots come into sight looks like loose pieces instead of a hairstyle. Red: predicted paint, yellow: root."""
import numpy as np
import cv2
import torch
from . import build
from .render import D
from .rig import picture, rest_pose

POSES = [('rest', {})] + [(f'turn {x}', dict(AngleX=x, BodyX=x / 30)) for x in (-30, -20, -10, 10, 20, 30)] + \
        [(f'nod {y}', dict(AngleY=y)) for y in (-20, 17)] + [(f'tilt {z}', dict(AngleZ=z)) for z in (-15, 15)]


def sway_poses(oc, v=1.):
    """every hair channel at both ends"""
    o = [(f'{c} {s * v:g}', {c: s * v}) for c in ('HairFront', 'HairSide') for s in (-1, 1)]
    return o + [(f'{q["n"]} {s * v:g}', {q['n']: s * v} if not q.get('sides') else {q['n'] + 'L': s * v, q['n'] + 'R': s * v}) for q in oc.extra for s in (-1, 1)]


def atlas(L, P, root=8.):
    """three planes over the atlas: predicted paint, root cap, number of the part"""
    A = np.zeros((3, L.AH, L.AW), np.float32)
    for i, (n, (x, y), (w, h)) in enumerate(zip(L.names, L.posi, L.szi)):
        p = P[n]
        A[2, y:y + h, x:x + w] = (i + 1) / 255
        hid = p.get('hidden')
        if hid is not None and not p.get('finished'):
            A[0, y:y + h, x:x + w] = cv2.resize(hid.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        if p.get('root') is not None and hid is not None:           # only a root that the drawing hides
            r = L.res
            c = (np.asarray(p['root'], float)[:2] - [p['ox'], p['oy']]) * r
            m = np.zeros((h, w), np.uint8)
            cv2.circle(m, (int(c[0]), int(c[1])), int(root * r), 1, -1)
            q = cv2.resize(hid.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > .5
            A[1, y:y + h, x:x + w] = m * q
    return torch.tensor(A, device=D)


def exposed(oc, P, L, R, O, poses, box, k=1.5, most=6, least=6.):
    """-> list of (name of the pose, picture with the places marked, [(part, px of predicted paint, px of root)])"""
    from .locks import hidden
    for n, p in P.items():
        if 'hidden' not in p:
            m = hidden(oc, n, p['img'].shape[:2])
            p['hidden'] = m if m.any() else None
    x0, y0, x1, y1 = box
    S = int(round((y1 - y0) * k)), int(round((x1 - x0) * k))
    lv = max(0, int(np.floor(np.log2(max(L.res / k, 1)) + .01)))
    M = atlas(L, P)
    # the number must not mix with that of a neighbour: three separate pictures
    tex = L.tex(col=M, levels=lv + 1)
    out = []
    for name, pose in poses:
        t = rest_pose(1, [q['n'] for q in oc.extra] + [q['n'] + s for q in oc.extra for s in 'LR'], **pose)
        a = picture(L, R, O, t, S, k=k, off=(-x0 * k, -y0 * k), bg=0., level=lv, tex=tex)[0][0].cpu().numpy()
        im = build.shot(L, R, O, box, k, .75, **pose)
        pre, root, num = a[0] > .5, a[1] > .5, np.round(a[2] * 255).astype(int) - 1
        l = []
        for i in np.unique(num[(pre | root) & (num >= 0) & (num < L.N)]):
            m = num == i
            l.append((L.names[i], float((pre & m).sum() / k / k), float((root & m).sum() / k / k)))
        l = sorted([q for q in l if q[1] + 3 * q[2] > least], key=lambda q: -(q[1] + 3 * q[2]))
        im = np.where(pre[..., None], im * .35 + np.array([.65, 0, 0]), im)
        im = np.where(root[..., None], im * .25 + np.array([.75, .75, 0]), im)
        out.append((name, im.astype(np.float32), l[:most]))
    return out


def sheet(res, cols=4):
    o = []
    for n, im, l in res:
        a = build.label(im, n)
        for j, (p, x, y) in enumerate(l):
            cv2.putText(a, f'{p} {x:.0f}' + (f' root {y:.0f}' if y >= 1 else ''), (6, 34 + 14 * j), 0, .38, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(a, f'{p} {x:.0f}' + (f' root {y:.0f}' if y >= 1 else ''), (6, 34 + 14 * j), 0, .38, (160, 0, 0), 1, cv2.LINE_AA)
        o.append(a)
    return build.sheet(o, cols)


def turn(oc, L, R, O, box, step=.5, spike=1.6):
    """walk through the whole turn in small steps. A swap of artwork or a part that is switched on or off shows as a change that is much larger
    than that of the steps beside it; the colour of the hair must not jump either. Also names parts whose opacity changes on the way:
    hair in this list vanishes for somebody who watches"""
    from . import build
    import torch
    from .rig import rest_pose
    hair = np.array([oc[n]['role'] in ('fringe', 'bang', 'crown', 'sidelock', 'flick', 'backhair', 'nape', 'hang', 'pigtail') for n in L.names])
    ok = True
    for g in (-1, 1):
        X = np.arange(0, 30 + 1e-6, step)
        I = [np.asarray(build.shot(L, R, O, box, 1., (.18, .19, .17), AngleX=g * float(a), BodyX=g * float(a) / 30), np.float32)[..., :3] for a in X]
        H = [np.asarray(build.shot(L, R, O, box, 1., (0, 0, 0), hair, AngleX=g * float(a), BodyX=g * float(a) / 30), np.float32)[..., :3] for a in X]
        s = 255. if max(q.max() for q in I) > 1.5 else 1.
        d = np.array([np.abs(p - q).mean() for p, q in zip(I, I[1:])])
        r = d / np.array([np.median(d[max(0, i - 3):i + 4]) for i in range(len(d))])
        c = np.array([q[q.max(2) > .3 * s].mean(0) / s * 255 for q in H])
        j = np.abs(np.diff(c, axis=0)).max(1)
        w = r > spike
        ok &= not w.any()
        print(f'turn to {"the right" if g > 0 else "the left"}: largest change against its neighbours x{r.max():.2f} at {X[r.argmax()]:.1f}'
              + (' <- swap or switch at ' + ', '.join(f'{x:.1f}' for x in X[:-1][w]) if w.any() else '')
              + f'; hair colour at most {j.max():.1f} of 255 per step (at {X[j.argmax()]:.1f}), {np.round(c[0]).astype(int).tolist()} in front, {np.round(c[-1]).astype(int).tolist()} at the end')
    f = [n for n in oc.parts if n in L.ix and hair[L.ix[n]] and any(q[0] in ('turn', 'aturn', 'far') for q in oc[n]['fade'])]
    print('hair that fades with the turn:', ', '.join(f) or 'none')
    return ok
