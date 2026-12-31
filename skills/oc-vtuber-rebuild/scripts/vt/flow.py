"""Every lock of hair as one flowing shape: thin root, one belly, long taper to a point.

The cutter joins two kinds of outline: edges that the drawing shows and predicted ones below other hair. At the joints that leaves dents, blunt
ends and steps, and they come into sight as soon as the lock swings or the head turns. Here both edges of a lock are fitted again over its whole
length, along its stroke. The width may only grow from the root to one belly and shrink from there to the tip, both edges are smooth, drawn edges
count much more than predicted ones. Then the lock is painted into the new shape: paint of the drawing stays where it is, the hidden root lies in
the shade of the hair above it (no highlight there), and the outline is drawn once from root to tip."""
import numpy as np
import cv2
import scipy.ndimage as nd
from scipy.optimize import lsq_linear

STEP = 2.                                                           # px between two places along the lock


def edges(m, t, u, k, n):
    """lower and upper edge of a mask at every place along the stroke (px), nan where there is none"""
    lo, hi = np.full(n, np.nan), np.full(n, np.nan)
    i, v = (t[m] / STEP).astype(int), u[m] / k
    o = np.lexsort((v, i))
    i, v = i[o], v[o]
    e, c = np.unique(i, return_index=True)
    for g, a, b in zip(e, c, np.append(c[1:], len(i))):
        if 0 <= g < n and b - a > .5 * k * k:
            lo[g], hi[g] = v[a + int(.01 * (b - a))] - .5 / k, v[b - 1 - int(.01 * (b - a))] + .5 / k
    return lo, hi


def fit(lo, hi, own, need, cut, taper=.45, hold=.04):
    """smooth middle and one-bellied width for the two edges. own: (2, n) places where the edge is drawn; need: (2, n) the least extent (what the
    picture shows must stay covered), nan: none; cut: wave length (px) below which bends are dents"""
    n = len(lo)
    x = np.arange(n)
    D = np.zeros((n - 2, n))
    D[x[:-2], x[:-2]], D[x[:-2], x[1:-1]], D[x[:-2], x[2:]] = 1, -2, 1
    lam = (cut / (2 * np.pi * STEP)) ** 2
    W = np.where(own, 1., hold)
    w0 = nd.gaussian_filter1d(hi - lo, max(2., .06 * n), mode='nearest')
    p = int(np.clip(np.argmax(w0[:int(.92 * n)]), 2, n - 3))
    # width = sums of steps that are never negative: from the root up to the belly, from the tip up to the belly
    A = np.zeros((n, n))
    for i in range(n):
        if i <= p:
            A[i, :i + 1] = 1
        else:
            A[i, i:] = 1
    A[p] = 0
    A[p, :p + 1] = 1                                                # the belly belongs to the rising side; the other side may not be wider
    Z, I = np.zeros((n, n)), np.eye(n)
    far = (n - 1 - x) / max(taper * (n - 1), 1)                     # way from the tip, 1 where the taper begins
    big = np.quantile((hi - lo)[own.all(0)], .95) if own.all(0).sum() > 4 else np.quantile(hi - lo, .8)
    most = big * np.clip(far, 0, 1) ** .8
    root = big * (.35 + .65 * np.clip(x / max(.28 * n, 1), 0, 1) ** .8)
    act = np.zeros((2, n), bool)
    top, thin = np.zeros(n, bool), np.zeros(n, bool)
    low = np.r_[np.zeros(n), np.full(n, -np.inf)]
    for _ in range(6):
        R = [np.c_[W[0][:, None] * A * -.5, W[0][:, None] * I], np.c_[W[1][:, None] * A * .5, W[1][:, None] * I]]
        r = [W[0] * lo, W[1] * hi]
        R += [np.c_[lam * D @ A * .5, 0 * D], np.c_[0 * D, lam * D]]
        r += [np.zeros(n - 2), np.zeros(n - 2)]
        q = np.zeros(n)
        q[-1] = 30
        R += [np.c_[q[None] @ A, Z[:1]]]
        r += [np.zeros(1)]
        for j, g in ((0, -.5), (1, .5)):
            if act[j].any():
                R.append(np.c_[A[act[j]] * g, I[act[j]]] * 1.5)
                r.append(need[j][act[j]] * 1.5)
        if top.any():
            R.append(np.c_[A[top], Z[top]] * .35)
            r.append(most[top] * .35)
        if thin.any():
            R.append(np.c_[A[thin], Z[thin]] * .12)
            r.append(root[thin] * .12)
        s = lsq_linear(np.concatenate(R), np.concatenate(r), (low, np.full(2 * n, np.inf)), method='trf', lsmr_tol='auto', max_iter=60).x
        w, c = A @ s[:n], s[n:]
        a, b = c - w / 2, c + w / 2
        act_ = act | np.array([np.nan_to_num(a - need[0], nan=-1) > .2, np.nan_to_num(need[1] - b, nan=-1) > .2])
        top_, thin_ = top | (w > most + .3), thin | ((w > root + .3) & ~own.any(0))
        if (act_ == act).all() and (top_ == top).all() and (thin_ == thin).all():
            break
        act, top, thin = act_, top_, thin_
    return a, b


def flow(img, a, seen, hid, cover, su, k, ink, line=1.5, wave=None, shade=.34, note=None):
    """img, a: paint and alpha of a finished lock, seen / hid: drawn and predicted texels, cover: parts in front of it, su: strand_coords() of its
    stroke. -> paint, alpha, predicted texels"""
    s, u, over, num, length = su
    if len(length) != 1:
        return img, a, hid
    ln = length[0]
    M = a > .5
    q, z = nd.label(M)
    if not z:
        return img, a, hid
    M = q == 1 + np.argmax(nd.sum(M, q, np.arange(1, z + 1)))
    t = (over + ln) / k                                             # px from the first point of the stroke
    t0 = max(float(t[M].min()), -14.)
    t = t - t0
    n = int(np.floor((ln / k - t0) / STEP)) + 1                     # the last point of the stroke is the tip
    if n < 12:
        return img, a, hid
    near = np.abs(u) < 60 * k
    lo, hi = edges(M & near & (t >= 0), t, u, k, n)
    ok = np.isfinite(lo)
    if ok.sum() < 8:
        return img, a, hid
    x = np.arange(n)
    lo, hi = np.interp(x, x[ok], lo[ok]), np.interp(x, x[ok], hi[ok])
    T, U = np.clip(t / STEP - .5, 0, n - 1), u / k
    I = np.clip((t / STEP).astype(int), 0, n - 1)
    use = near & (t >= 0) & (t < n * STEP)
    own = []
    for e, g in ((lo, -1), (hi, 1)):                                # is this edge drawn, or does something lie over it?
        d = (U - e[I]) * g
        o, i = use & (d > .3) & (d < 2.6), use & (d < -.3) & (d > -2.6)
        f = lambda z, m: np.bincount(I[z & m], minlength=n) / np.maximum(np.bincount(I[z], minlength=n), 1)
        own.append(nd.binary_opening(np.pad((f(o, cover) < .4) & (f(i, hid) < .4) & ok, 3, mode='edge'), np.ones(4))[3:-3])
    own = np.array(own)
    vis = seen & ~cover & use & M
    a_, b_ = edges(vis, t, u, k, n)
    need = np.array([np.where(own[0], np.nan, a_ - 1.8), np.where(own[1], np.nan, b_ + 1.8)])
    end = np.clip((n - 1 - x) / 6, 0, 1)
    need = np.where(end[None] < 1, np.nan, need)
    L = n * STEP
    A, B = fit(lo, hi, own, need, wave or np.clip(.4 * L, 34, 110))
    calm_ = lambda v: nd.gaussian_filter1d(np.r_[2 * v[0] - v[12:0:-1], v, 2 * v[-1] - v[-2:-14:-1]], 2.2)[12:-12]
    A, B = calm_(A), calm_(B)
    w, c = np.maximum(B - A, 0), (A + B) / 2                        # the root begins thin and round
    z = np.clip((x + .5) * STEP / np.clip(1.6 * np.median(w[:8]), 8, 26), 0, 1)
    w = w * np.sqrt(1 - (1 - z) ** 2)
    A, B = c - w / 2, c + w / 2
    at = lambda v: np.interp(T, x, v).astype(np.float32)
    lA, hB = at(A), at(B)
    slope = lambda v: at(1 / np.hypot(1, np.gradient(v, STEP)))
    dl, dh = (U - lA) * slope(A), (hB - U) * slope(B)
    d = np.minimum(dl, dh)
    d = np.where(use, np.minimum(d, np.minimum(n * STEP - t, t - .4)), -9.)
    new = np.clip(d * k + .5, 0, 1).astype(np.float32)
    # paint: the old one, taken at the same place; beside its old edges (their line would lie inside the new shape) from further inside
    wid = hi - lo
    ins = np.minimum(2.3, .3 * wid)
    q = np.clip(U, at(lo + ins), at(hi - ins))
    dq = (q - U) * k                                                # texels to go across
    e = 2.
    gy, gx = np.gradient(cv2.GaussianBlur(u.astype(np.float32), (0, 0), e))
    g = np.maximum(np.hypot(gx, gy), .5)
    yy, xx = np.mgrid[0:u.shape[0], 0:u.shape[1]].astype(np.float32)
    pre = np.dstack([img * a[..., None], a]).astype(np.float32)
    p = cv2.remap(pre, xx + (dq * gx / g).astype(np.float32), yy + (dq * gy / g).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inner = p[..., 3] > .9
    p = p[..., :3] / np.maximum(p[..., 3:], 1e-3)
    # table along the lock: what runs with the strand stays, what crosses it (joints, ends of neighbours) goes
    na = 24
    nu = np.clip((U - lA) / np.maximum(hB - lA, .5), 0, .9999)
    j = (nu * na).astype(int)
    on = use & (d > 0)
    lum = p @ np.array([.3, .59, .11], np.float32)
    s_ = cv2.GaussianBlur(s.astype(np.float32), (0, 0), 2.)
    sy, sx = np.gradient(s_)
    l_ = cv2.GaussianBlur(lum, (0, 0), .25 * k)
    ly, lx = np.gradient(l_)
    e1, e2 = (lx * sx + ly * sy) ** 2, (lx * gx / g + ly * gy / g) ** 2
    e1, e2 = cv2.GaussianBlur(e1, (0, 0), .6 * k), cv2.GaussianBlur(e2, (0, 0), .6 * k)
    cross = np.clip((e1 / np.maximum(e1 + e2, 1e-9) - .5) / .2, 0, 1) * np.clip((np.sqrt(e1) - .004) / .006, 0, 1) * np.clip(np.minimum(dl, dh) - 1.5, 0, 1)
    cross = np.where(on, cross, 0).astype(np.float32)
    pale = cross * np.clip(cv2.GaussianBlur((hid & on).astype(np.float32), (0, 0), 4 * k) * 3, 0, 1)      # pale line at a joint: only beside predicted paint
    good = on & inner & ~hid & seen & (U - at(lo) > 2) & (at(hi) - U > 2) & (cross < .3)
    if good.sum() < 200:
        good = on & inner
    calm = np.quantile(lum[good], .62)                              # light of the lock without its highlights
    def table(w, m):
        c = np.bincount(I[m] * na + j[m], minlength=n * na).reshape(n, na).astype(np.float32)
        v = np.stack([np.bincount(I[m] * na + j[m], w[m][:, z], n * na).reshape(n, na) for z in range(3)], -1).astype(np.float32)
        o, sm = np.zeros((n, na, 3), np.float32), np.zeros((n, na), np.float32)
        for sa, sb in ((40, 4), (16, 1.6), (6, .8)):                # wide first, then narrower where there is enough paint
            c_, v_ = cv2.GaussianBlur(c, (0, 0), sigmaX=sb, sigmaY=sa / STEP), cv2.GaussianBlur(v, (0, 0), sigmaX=sb, sigmaY=sa / STEP).reshape(n, na, 3)
            f = np.clip(c_ / (.02 * k * k), 0, 1) if sm.any() else (c_ > 1e-6) * 1.
            o, sm = o * (1 - f[..., None]) + v_ / np.maximum(c_, 1e-6)[..., None] * f[..., None], np.maximum(sm, f)
        return o
    soft = p * np.minimum(1, calm * 1.06 / np.maximum(lum, 1e-3))[..., None]
    tab = table(soft, good)
    f = cv2.remap(tab, (nu * na - .5).astype(np.float32), T.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # how much is new: predicted area and the stripe beside an edge that moved
    first = np.nonzero(np.bincount(I[vis], minlength=n) > .8 * k * k)[0]
    first = float(first[0]) * STEP if len(first) else 0.
    f = f * (1 - shade * np.clip((first + 5 - t) / 22, 0, 1))[..., None]
    w = cv2.GaussianBlur((hid & on).astype(np.float32), (0, 0), 1.4 * k)
    w = np.clip(w * 2.2 - .15, 0, 1)
    for old, neu, g in ((lo, A, -1), (hi, B, 1)):
        dd = (U - at(old)) * g
        z = np.clip((np.abs(at(neu) - at(old)) - .5) / .7, 0, 1) * np.clip((dd + 3.6) / 1.2, 0, 1)
        w = np.maximum(w, z)
    # a line across the lock is the end of a neighbour or of a lash, never a strand: the light along the strand goes on through it
    band = np.clip(cv2.GaussianBlur(cv2.dilate(cross * (lum < cv2.GaussianBlur(lum, (0, 0), 3 * k) + .01), np.ones((k + 1, k + 1), np.uint8)), (0, 0), .4 * k) * 1.6, 0, 1)
    f2 = cv2.remap(table(p, on & inner & (cross < .3) & (U - at(lo) > 2) & (at(hi) - U > 2)), (nu * na - .5).astype(np.float32), T.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    p = p * (1 - band[..., None]) + np.maximum(f2, p) * band[..., None]
    band = np.clip(cv2.GaussianBlur(cv2.dilate(pale, np.ones((2 * k + 1, 2 * k + 1), np.uint8)), (0, 0), .6 * k) * 1.6, 0, 1)
    p = p * (1 - band[..., None]) + f2 * band[..., None]
    out = p * (1 - w[..., None]) + f * w[..., None]
    # one line round the lock: as strong as the drawn one where there is a drawn one, softer towards the hidden root
    way = np.clip(t / L, 0, 1)
    body = np.clip((hB - lA) / 9, .45, 1)
    lw = line * body
    for old, neu, o, dd in ((lo, A, own[0], dl), (hi, B, own[1], dh)):
        g = -1 if old is lo else 1
        r = use & seen & ((U - at(old)) * g > -1.6) & ((U - at(old)) * g < -.2)
        l = 1 - np.clip((img @ np.array([.3, .59, .11], np.float32) - .1) / max(calm - .1, .05), 0, 1)
        c = np.bincount(I[r], minlength=n)
        v = np.bincount(I[r], l[r], n) / np.maximum(c, 1)
        have = o & (c > 3)
        plain = .95 * np.clip((x / n - .04) / .3, .25, 1)
        st = np.where(have, np.clip(v * 1.5, 0, 1), plain)
        st = nd.gaussian_filter1d(st, 4, mode='nearest')
        ln_ = np.clip((lw - dd) * k / 1.8 + .5, 0, 1) * at(st) * (dd > -1)
        same = np.clip(1.4 - np.abs(at(neu) - at(old)) / .6, 0, 1) * at(nd.gaussian_filter1d(have * 1., 2)) * np.clip((3. - dd) / .8, 0, 1) * (seen & ~hid)
        same = cv2.GaussianBlur(same.astype(np.float32), (0, 0), .5 * k) * (a > .97)
        out = out * (1 - ln_[..., None]) + ink * ln_[..., None]
        out = out * (1 - same[..., None]) + img * same[..., None]
    if first > 10:                                                  # a hidden root grows out of the hair behind it: no end, no line there
        z = np.clip((t - 2) / min(.7 * first, 34), 0, 1)
        new = new * (z * z * (3 - 2 * z)).astype(np.float32)
    if note is not None:
        note.update(moved=[round(float(np.where(own[0], np.abs(A - lo), 0).max()), 1), round(float(np.where(own[1], np.abs(B - hi), 0).max()), 1)],
                    open=int((vis & (new < .5) & (d < -1.)).sum() / k / k), length=round(L), width=round(float((B - A).max()), 1))
    return out.clip(0, 1).astype(np.float32), new, (new > .5) & ~(seen & M)
