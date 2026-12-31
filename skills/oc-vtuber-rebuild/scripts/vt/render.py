"""Layered triangle renderer (PyTorch): true triangles like WebGL, every part its own paint, blended back to front per pixel.
Differentiable in paint and vertex places. Set VT_DEVICE=cpu to run without a graphics card."""
import math, os
import numpy as np
import torch
import torch.nn.functional as F
from .config import base, side

D = os.environ.get('VT_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
PAD = 6


def pack(sizes, W):
    """places of w x h boxes in an atlas of width W"""
    o = sorted(range(len(sizes)), key=lambda i: (-sizes[i][1], -sizes[i][0]))
    pos, x, y, row = [None] * len(sizes), PAD, PAD, 0
    for i in o:
        w, h = [int(math.ceil(v / 4) * 4) for v in sizes[i]]
        if x + w + PAD > W:
            x, y, row = PAD, y + row + 2 * PAD, 0
        x, y = int(math.ceil(x / 4) * 4), int(math.ceil(y / 4) * 4)
        pos[i] = (x, y)
        x, row = x + w + 2 * PAD, max(row, h)
    return pos, (int(math.ceil((y + row + 2 * PAD) / 4) * 4), W)


class Layers:
    """atlas, meshes and drawing attributes of all parts.
    parts: name -> dict(ox, oy: place in canonical px, img: float RGBA (straight alpha, 0..1), res: texels per px,
           optional V: (columns, rows), rest: vertex places, z: vertex depths)"""

    def __init__(s, parts, oc, res=2, W=4096):
        s.oc, s.res = oc, res
        s.names = [n for n in oc.parts if n in parts]
        s.ix = {n: i for i, n in enumerate(s.names)}
        s.N = len(s.names)
        P = [parts[n] for n in s.names]
        img = [s._at(p['img'], p.get('res', oc.texels), res) for p in P]
        size = [(p['img'].shape[1] / p.get('res', oc.texels), p['img'].shape[0] / p.get('res', oc.texels)) for p in P]
        s.szi = [(a.shape[1], a.shape[0]) for a in img]
        W = max(W, max(w for w, _ in s.szi) + 4 * PAD)
        s.posi, (s.AH, s.AW) = pack(s.szi, W)
        s.sz = torch.tensor(s.szi, device=D).float()
        s.pos = torch.tensor(s.posi, device=D).float()
        s.o = torch.tensor([(p['ox'], p['oy']) for p in P], device=D).float()
        A = np.zeros((s.AH, s.AW, 4), np.float32)
        s.own = np.full((s.AH, s.AW), -1, np.int16)
        for i, (a, (x, y), (w, h)) in enumerate(zip(img, s.posi, s.szi)):
            A[y:y + h, x:x + w] = a
            s.own[y:y + h, x:x + w] = i
        s.col = torch.tensor(A[..., :3], device=D).permute(2, 0, 1).contiguous()
        s.alp = torch.tensor(A[..., 3:], device=D).permute(2, 0, 1).contiguous()
        V = [tuple(p['V']) if p.get('V') else oc.mesh(n, *q) for n, p, q in zip(s.names, P, size)]
        s.vw, s.vh = [v[0] for v in V], [v[1] for v in V]
        s.vo = np.concatenate([[0], np.cumsum([a * b for a, b in V])]).astype(int)
        s.Nv = int(s.vo[-1])
        st, vp, rest = [], [], []
        s.rv = [oc.rows(n, b, p['oy'], q[1]) for n, (a, b), p, q in zip(s.names, V, P, size)]      # height of the mesh rows, 0..1
        for i, ((a, b), p, q) in enumerate(zip(V, P, size)):
            u, v = np.meshgrid(np.linspace(0, 1, a), s.rv[i])
            g = np.stack([u.ravel(), v.ravel()], 1)
            st.append(g)
            vp += [i] * (a * b)
            rest.append(np.asarray(p['rest'], np.float64).reshape(-1, 2) if p.get('rest') is not None else g * np.array(q) + [p['ox'], p['oy']])
        s.st = torch.tensor(np.concatenate(st), device=D).float()
        s.vp = torch.tensor(vp, device=D)
        s.rest = torch.tensor(np.concatenate(rest), device=D).float()
        s.z0 = {n: np.asarray(p['z'], np.float64).ravel() for n, p in zip(s.names, P) if p.get('z') is not None}
        at = [oc[n] for n in s.names]
        s.cull = torch.tensor([float(a['cull']) for a in at], device=D)
        s.flip = torch.tensor([bool(a['flip']) for a in at], device=D)
        s.clip = torch.full((s.N,), -1, dtype=torch.long, device=D)
        for i, (n, a) in enumerate(zip(s.names, at)):
            m = a['mask'] and next((q for q in (f"{a['mask']}.{side(n)}", a['mask']) if q in s.ix), None)
            if m:
                s.clip[i] = s.ix[m]
        s.over = [(i, side(n), a['turnover']) for i, (n, a) in enumerate(zip(s.names, at)) if a['turnover']]
        s.setup()

    @staticmethod
    def _at(a, have, want):
        """paint resampled (colour weighted by alpha) from `have` to `want` texels per px"""
        a = np.asarray(a, np.float32)
        a = a / 255 if a.max() > 1.5 else a
        if have == want:
            return a
        k = int(round(have / want))
        if k * want != have:
            raise ValueError(f'texels {have} is not a multiple of {want}')
        h, w = int(math.ceil(a.shape[0] / k) * k), int(math.ceil(a.shape[1] / k) * k)
        a = np.pad(a, ((0, h - a.shape[0]), (0, w - a.shape[1]), (0, 0)), mode='edge')
        p = np.concatenate([a[..., :3] * a[..., 3:], a[..., 3:]], 2).reshape(h // k, k, w // k, k, 4).mean((1, 3))
        q = a.reshape(h // k, k, w // k, k, 4).mean((1, 3))
        return np.concatenate([np.where(p[..., 3:] > 1e-3, p[..., :3] / np.maximum(p[..., 3:], 1e-3), q[..., :3]), p[..., 3:]], 2)

    def setup(s, alp=None):
        """triangles of every part; triangles without paint are left out; diagonals alternate so neither side is favoured"""
        A = (s.alp if alp is None else alp).detach()[0]
        O = F.max_pool2d(A[None, None], 9, 1, 4)[0, 0]
        t, p = [], []
        for i in range(s.N):
            w, h = s.vw[i], s.vh[i]
            g = np.arange(s.vo[i], s.vo[i + 1]).reshape(h, w)
            a, b, c, d = g[:-1, :-1], g[:-1, 1:], g[1:, :-1], g[1:, 1:]
            (x0, y0), (W, H) = s.posi[i], s.szi[i]
            S_ = O[y0:y0 + H, x0:x0 + W].cpu().numpy()
            ys, xs = (s.rv[i] * H).round().astype(int), np.linspace(0, W, w).round().astype(int)
            q = np.array([[S_[max(0, ys[r] - 2):ys[r + 1] + 2, max(0, xs[k] - 2):xs[k + 1] + 2].max(initial=0) > .004 for k in range(w - 1)] for r in range(h - 1)])
            r, k = np.nonzero(q)
            A_, B_, C_, D_ = a[r, k], b[r, k], c[r, k], d[r, k]
            f = ((r + k) % 2 == 0)[:, None]
            t += [np.where(f, np.stack([A_, B_, C_], 1), np.stack([A_, B_, D_], 1)), np.where(f, np.stack([B_, D_, C_], 1), np.stack([A_, D_, C_], 1))]
            p += [i] * (2 * len(r))
        s.tri = torch.tensor(np.concatenate(t), device=D).long()
        s.tp = torch.tensor(p, device=D)
        s.uvv = s.st * s.sz[s.vp] + s.pos[s.vp]
        r = s.rest[s.tri]
        q0 = (r[:, 1, 0] - r[:, 0, 0]) * (r[:, 2, 1] - r[:, 0, 1]) - (r[:, 1, 1] - r[:, 0, 1]) * (r[:, 2, 0] - r[:, 0, 0])
        s.sg0, s.ar0, s.my = torch.sign(q0), q0.abs().clamp(min=1e-3), r[..., 1].mean(1)

    def tex(s, col=None, alp=None, levels=1):
        """premultiplied atlas and its halved copies"""
        col, alp = s.col if col is None else col, s.alp if alp is None else alp
        t = [torch.cat([col * alp, alp], 0)[None]]
        for _ in range(1, levels):
            t.append(F.avg_pool2d(t[-1], 2))
        return t


def render(L, tex, P, H, W, act=None, z=None, bg=None, level=0, want=False, op=None, k=1., turn=None):
    """P (B, Nv, 2) vertex places in output px -> picture (B, 3, H, W) over bg, coverage (B, 1, H, W).
    z: drawing order (B, N); op: opacity (B, N); act: parts to draw (B, N); k: output px per canonical px; turn: head angle (B,).
    want=True adds (pixel, part, weight) of every visible texel, want='full' also its vertices and barycentric weights."""
    B, N, Nt = P.shape[0], L.N, len(L.tri)
    z = torch.arange(N, device=D) if z is None else z
    z = z.expand(B, N) if z.dim() == 1 else z
    k2 = (k * k if torch.is_tensor(k) else torch.full((B,), float(k) ** 2, device=D))[:, None]
    with torch.no_grad():
        Q = P[:, L.tri]
        lo, hi = Q.amin(2), Q.amax(2)
        a = torch.ceil(lo - .5).long().clamp(min=0)
        b = torch.minimum(torch.floor(hi - .5).long(), torch.tensor([W - 1, H - 1], device=D))
        n = (b - a + 1).clamp(min=0)
        m = n[..., 0] * n[..., 1]
        ar = (Q[:, :, 1, 0] - Q[:, :, 0, 0]) * (Q[:, :, 2, 1] - Q[:, :, 0, 1]) - (Q[:, :, 1, 1] - Q[:, :, 0, 1]) * (Q[:, :, 2, 0] - Q[:, :, 0, 0])
        m = torch.where(ar.abs() < 1e-4, 0, m)
        # paint squeezed to a sliver at the far outline, or turned over, is left out
        m = torch.where(torch.where(L.flip[L.tp][None], ar * L.sg0[None], ar.abs()) / L.ar0[None] < L.cull[L.tp][None] * k2, 0, m)
        if turn is not None:
            for i, sd, (x0, y0) in L.over:
                on = (turn < -x0) if sd == 'l' else (turn > x0)
                m = torch.where((L.tp == i)[None] & on[:, None] & ((ar * L.sg0[None] > 0) | (L.my > y0)[None]), 0, m)
        if act is not None:
            m = torch.where(act[:, L.tp], m, 0)
        if op is not None:
            m = torch.where(op[:, L.tp] > .004, m, 0)
        fr, ti = torch.nonzero(m, as_tuple=True)
        m, a, n, q, ar = m[fr, ti], a[fr, ti], n[fr, ti], Q[fr, ti], ar[fr, ti]
        off, cs, keep, bl = torch.cumsum(m, 0) - m, torch.cumsum(m, 0), [], [0]
        while bl[-1] < len(m):                                   # inside test in blocks to keep memory small
            bl.append(max(bl[-1] + 1, int(torch.searchsorted(cs, (cs[bl[-1] - 1] if bl[-1] else 0) + 12_000_000))))
        for s0, e0 in zip(bl[:-1], bl[1:]):
            e = torch.repeat_interleave(torch.arange(s0, min(e0, len(m)), device=D), m[s0:e0])
            j = torch.arange(len(e), device=D) - (off[e] - off[s0])
            wd = n[e, 0]
            jy = torch.div(j, wd, rounding_mode='floor')
            x, y = a[e, 0] + j - jy * wd, a[e, 1] + jy
            px, py, v, sg = x.float() + .5, y.float() + .5, q[e], torch.sign(ar[e])
            c0 = ((v[:, 1, 0] - v[:, 0, 0]) * (py - v[:, 0, 1]) - (v[:, 1, 1] - v[:, 0, 1]) * (px - v[:, 0, 0])) * sg
            c1 = ((v[:, 2, 0] - v[:, 1, 0]) * (py - v[:, 1, 1]) - (v[:, 2, 1] - v[:, 1, 1]) * (px - v[:, 1, 0])) * sg
            c2 = ((v[:, 0, 0] - v[:, 2, 0]) * (py - v[:, 2, 1]) - (v[:, 0, 1] - v[:, 2, 1]) * (px - v[:, 2, 0])) * sg
            i = (c0 >= 0) & (c1 > 0) & (c2 > 0)
            keep.append((e[i], x[i], y[i]))
        e, x, y = [torch.cat([v[i] for v in keep]) if keep else torch.zeros(0, dtype=torch.long, device=D) for i in range(3)]
        f, t = fr[e], ti[e]
        pc = L.tp[t]
    V = L.tri[t]
    v0, v1, v2 = P[f, V[:, 0]], P[f, V[:, 1]], P[f, V[:, 2]]
    d1, d2, dp = v1 - v0, v2 - v0, torch.stack([x.float() + .5, y.float() + .5], -1) - v0
    de = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    de = torch.where(de.abs() < 1e-3, torch.where(de < 0, -1e-3, 1e-3), de)
    b1, b2 = (dp[:, 0] * d2[:, 1] - dp[:, 1] * d2[:, 0]) / de, (d1[:, 0] * dp[:, 1] - d1[:, 1] * dp[:, 0]) / de
    u0, u1, u2 = L.uvv[V[:, 0]], L.uvv[V[:, 1]], L.uvv[V[:, 2]]
    U, T = u0 + (u1 - u0) * b1[:, None] + (u2 - u0) * b2[:, None], tex[level]
    c = F.grid_sample(T, (U / 2 ** level / torch.tensor([T.shape[3], T.shape[2]], device=D) * 2 - 1)[None, None], mode='bilinear', padding_mode='zeros', align_corners=False)[0, :, 0].T
    cut = bool((L.clip >= 0).any())
    with torch.no_grad():
        kp = c[:, 3] > .002
        if cut:
            ms = torch.zeros(N, dtype=torch.bool, device=D)
            ms[L.clip[L.clip >= 0]] = True
            kp |= ms[pc]
        pix = (f * H + y) * W + x
        key = pix * N + (N - 1 - z[f, pc])
        i = torch.nonzero(kp)[:, 0]
        i = i[torch.argsort(key[i])]
    c, pc, pix, f, M = c[i], pc[i], pix[i], f[i], len(i)
    VB = (V[i], torch.stack([1 - b1[i] - b2[i], b1[i], b2[i]], 1)) if want == 'full' else ()
    if cut:                                                      # depth first: white is cut by the face, iris by the cut white
        lv, q_ = torch.zeros(N, dtype=torch.long, device=D), L.clip.clone()
        for _ in range(3):
            lv += (q_ >= 0).long()
            q_ = torch.where(q_ >= 0, L.clip[q_.clamp(min=0)], -1)
        with torch.no_grad():
            im_ = torch.nonzero(ms[pc])[:, 0]
            tb = torch.sort(pix[im_] * N + pc[im_])
        for d_ in range(1, int(lv.max()) + 1):
            with torch.no_grad():
                u = torch.nonzero(lv[pc] == d_)[:, 0]
                wk = pix[u] * N + L.clip[pc][u]
                at = torch.searchsorted(tb.values, wk).clamp(max=max(0, len(im_) - 1))
                hit = (tb.values[at] == wk) if len(im_) else torch.zeros_like(wk, dtype=torch.bool)
                src = im_[tb.indices[at]] if len(im_) else torch.zeros_like(wk)
            g = torch.ones(M, device=D)
            g = g.index_copy(0, u, torch.where(hit, c[src, 3], torch.zeros_like(c[src, 3])) if len(im_) else torch.zeros(len(u), device=D))
            c = c * g[:, None]
    if op is not None:
        c = c * op[f, pc][:, None]
    al = c[:, 3].clamp(0, 1 - 1e-5)
    la = torch.log1p(-al).double()
    cs = torch.cumsum(la, 0)
    pv = torch.cat([torch.zeros_like(cs[:1]), cs[:-1]], 0) if M else cs
    with torch.no_grad():
        first = torch.ones(M, dtype=torch.bool, device=D)
        first[1:] = pix[1:] != pix[:-1]
        seg, fi = torch.cumsum(first, 0) - 1, torch.nonzero(first)[:, 0]
    tr = torch.exp(pv - pv[fi][seg]).float()
    out = torch.zeros(B * H * W, 4, device=D).index_add(0, pix, tr[:, None] * c).reshape(B, H, W, 4).permute(0, 3, 1, 2)
    cov = out[:, 3:]
    im = out[:, :3] + (1 - cov) * (1. if bg is None else bg)
    return (im, cov, (pix, pc, tr * al) + VB) if want else (im, cov)


def blur(x, s):
    """Gaussian blur of (B, C, H, W)"""
    if s <= 0:
        return x
    k = int(2.6 * s + .5) * 2 + 1
    t = torch.arange(k, device=x.device) - k // 2
    w = torch.exp(-t ** 2 / (2 * s * s)).float()
    w /= w.sum()
    c = x.shape[1]
    x = F.conv2d(x, w.view(1, 1, 1, -1).repeat(c, 1, 1, 1), padding=(0, k // 2), groups=c)
    return F.conv2d(x, w.view(1, 1, -1, 1).repeat(c, 1, 1, 1), padding=(k // 2, 0), groups=c)
