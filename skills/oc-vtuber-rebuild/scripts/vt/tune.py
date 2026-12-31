"""Corrections a character file may make to the template motion, "tune" in oc.json: a list of rows [names, what, value].
names: a part, "Name.*", a list of these, or "@role". what:
  depth      added depth in units (forward positive), or [front value, value per unit away from the axis]
  sway       factor for all sway of the part
  follow     name of another part: takes over its turn and nod motion at the same places (a lock drawn on a hood)
  turn, nod  [x, y] extra offset in units at turn +30 / nod +10 (mirrored for the other direction and for '.r')
These are hand corrections for what stills cannot tell; numbers measured from clips belong in work/rig.npz."""
import numpy as np
import torch
from .config import base, side
from .render import D
from .rig import KX, NK, rest_pose


def names(oc, q):
    o = []
    for n in q if isinstance(q, list) else [q]:
        if n.startswith('@'):
            o += oc.by_role(n[1:])
        elif n.endswith('.*'):
            o += [m for m in oc.parts if base(m) == n[:-2]]
        else:
            o.append(n)
    return o


def seated(oc, R):
    """"seat": [y0, y1] on a row: above y0 the part moves with the foot of the neck at a turn, below y1 its own way. The neck is a pole and only shifts,
    the chest below it turns by its depth; without this the two part at the ends of the collar line and leave small ledges"""
    S, on = R.slices(), next((n for n in oc.by_role('neck', 'choker') if n in R.L.ix), None)
    rows = [n for n in S if oc[n]['seat'] and n != on]
    if not rows or on is None:
        return
    ks = [k for k in KX if k]
    pose = rest_pose(len(ks) + 1, [q['n'] for q in oc.extra] + [q['n'] + s for q in oc.extra for s in 'LR'], AngleX=[0.] + [float(k) for k in ks], BodyX=[0.] + [k / 30 for k in ks])
    i = R.L.ix[on]
    m = slice(int(R.L.vo[i]), int(R.L.vo[i + 1]))
    for _ in range(3):
        V = R(pose)[..., :2]
        for n in rows:
            y0, y1 = oc[n]['seat']
            a = R.fv[S[n][0]]
            p, q = V[0, a], V[0, m]
            w = 1 / (torch.cdist(p, q) + .02 * oc.unit) ** 3
            w = w / w.sum(1, keepdim=True)
            f = ((y1 - p[:, 1]) / (y1 - y0)).clamp(0, 1)
            f = f * f * (3 - 2 * f)
            d = torch.einsum('ab,kbc->akc', w, V[1:, m] - V[:1, m]) - (V[1:, a] - V[:1, a]).transpose(0, 1)
            R.Rk[S[n][0]] += f[:, None, None] * d


def deep(R, sl, d, least=.62):
    """a soft body inside the mouth (tongue): moves as one piece, d px behind the surface. It is about as long as wide, so seen from the side it keeps
    'least' of its width instead of closing to a line, and both its ends stay round"""
    R.z[sl] = R.z[sl].mean() - d
    for q in (R.Rk, R.Ry, R.J):
        q[sl] = q[sl].mean(0, keepdim=True).expand_as(q[sl]).clone()
    c = torch.cos(R.yaw(torch.tensor([float(k) for k in KX if k], device=D), R.yk))
    s = (c ** 2 + (least * torch.sin(torch.arccos(c))) ** 2) ** .5
    x = (R.L.rest[R.fv] + R.d0)[sl][:, 0] - R.cx
    x = x - x.mean()
    R.Rk[sl, :, 0] += x[:, None] * (s - c)[None]
    R.J[sl, :, 0], R.J[sl, :, 1] = (s / c - 1)[None], 0.


def tune(oc, R, parts):
    seated(oc, R)
    for n, (sl, w, h) in R.slices().items():
        if oc[n]['inside']:
            deep(R, sl, oc[n]['inside'] * oc.unit)
    rows = oc.c.get('tune', [])
    if not rows:
        return
    S, u = R.slices(), oc.unit
    kx = torch.tensor([k for k in KX if k], device=D) / 30
    for q, what, v in rows:
        for n in names(oc, q):
            if n not in S:
                continue
            sl = S[n][0]
            x = R.L.rest[R.fv][sl] + R.d0[sl]
            if what == 'depth':
                a, b = (v if isinstance(v, list) else (v, 0.))
                R.z[sl] += (a + b * (x[:, 0] - R.cx).abs() / u) * u
            elif what == 'sway':
                R.S[sl] *= float(v)
            elif what == 'turn':
                f = -1. if side(n) == 'r' else 1.
                R.Rk[sl] += torch.stack([kx * v[0] * u, kx.abs() * v[1] * u if len(v) < 3 else kx * f * v[1] * u], -1)[None]
            elif what == 'nod':
                R.Ry[sl, NK:] += torch.tensor(v, device=D, dtype=torch.float32) * u
                R.Ry[sl, :NK] += torch.tensor(v, device=D, dtype=torch.float32) * u
            elif what == 'follow':
                m = S[names(oc, v)[0]][0]
                y = R.L.rest[R.fv][m] + R.d0[m]
                w = 1 / (torch.cdist(x, y) + .02 * u) ** 3
                w = w / w.sum(1, keepdim=True)
                R.z[sl] = w @ R.z[m]
                R.Rk[sl] = torch.einsum('ab,bcd->acd', w, R.Rk[m])
                R.Ry[sl] = torch.einsum('ab,bcd->acd', w, R.Ry[m])
            else:
                raise ValueError(f'tune: unknown "{what}"')
