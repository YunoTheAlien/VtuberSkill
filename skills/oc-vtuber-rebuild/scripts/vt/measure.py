"""Proportions, read from pictures. No height, head size or head shape is taken from another character.

read()     a finished front picture -> axis, unit and heights of this figure, with a note on how each was found
picture()  the same drawn on the figure, to be checked with one look
compare()  the model beside, over and against any reference: a drawing, a frame of a training video, another model. Both are brought to the same
           size and tilt by the middle of the eyes and the chin, places are given in shares of eye line to chin, so different heads can be compared"""
import os
import cv2
import numpy as np


def solid(m, H):
    """the figure with small holes filled: eye whites on a white ground count as background otherwise"""
    n, lab, st, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
    small = st[:, cv2.CC_STAT_AREA] < .003 * H * H
    small[0] = False
    return m | small[lab]


def eyes(rgb, m, cx, top, H, high=900):
    """both eyes: two spots that mirror each other, hold dark and light close together, and have plain skin of one colour below and between them. No
    colour is expected, so skin, fur and eyes may be of any. -> [(score, height, distance from the axis, half height, skin colour)], the best of each
    height first"""
    s = min(1., high / H)
    A = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb
    M = cv2.resize(m.astype(np.float32), (A.shape[1], A.shape[0]), interpolation=cv2.INTER_AREA) > .5
    c, t0, h = cx * s, top * s, H * s
    g = (A @ np.array([.3, .59, .11])).astype(np.float32)
    f = cv2.warpAffine(g, np.float32([[-1, 0, 2 * c - 1], [0, 1, 0]]), (g.shape[1], g.shape[0]), borderValue=1.)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    found = []
    for r in np.unique(np.round(h * np.array([.008, .012, .017, .024, .034, .046])).astype(int)):
        if r < 3:
            continue
        w = (2 * r + 1, 2 * r + 1)
        q = lambda z: cv2.blur(z, w)
        mg, mf = q(g), q(f)
        vg, vf = q(g * g) - mg * mg, q(f * f) - mf * mf
        ncc = (q(g * f) - mg * mf) / np.sqrt(np.maximum(vg * vf, 1e-6))
        e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, w)
        wide = cv2.dilate(g, e) - cv2.erode(g, e)
        xx, yy, xy = q(gx * gx), q(gy * gy), q(gx * gy)
        rund = 2 * np.sqrt(np.maximum(xx * yy - xy * xy, 0)) / np.maximum(xx + yy, 1e-6)      # an eye has edges in all directions, a seam or a neck line in one
        mine = cv2.erode(M.astype(np.uint8), e) > 0
        y = np.arange(max(int(t0 + .02 * h), r), min(int(t0 + .62 * h), len(g) - 3 * r - 2))
        for d in np.arange(1.1 * r, 4.2 * r, max(1, r // 5)):
            x = int(round(c - d))
            if x - r < 0 or c + d + r >= g.shape[1]:
                continue
            v = np.minimum(wide[y, x], wide[y, int(round(c + d))]) * ncc[y, x].clip(0, 1) * np.sqrt(np.minimum(vg[y, x], vf[y, x]).clip(0)) * 4
            v = v * np.minimum(rund[y, x], rund[y, int(round(c + d))]) * mine[y, x] * mine[y, int(round(c + d))] * (wide[y, x] > .5)
            top_ = (v > .1) & (v >= np.roll(v, 1)) & (v >= np.roll(v, -1))
            found += [(float(v[i]), int(y[i]), float(d), int(r)) for i in np.nonzero(top_)[0]]
    l = []
    for v, y, d, r in sorted(found, reverse=True)[:1500]:
        b = [slice(int(y + 1.35 * r), int(y + 2.4 * r) + 1), slice(max(0, int(c - d - .5 * r)), int(c + d + .5 * r) + 1)]
        z, k = A[tuple(b)].reshape(-1, 3), M[tuple(b)].reshape(-1)
        if len(z) < 20 or k.mean() < .95:
            continue
        skin = np.median(z, 0)
        plain = (np.abs(z - skin).max(1) < .1).mean()               # cheeks and all between them
        n = A[y - r:y + r + 1, max(0, int(c - d - r)):int(c + d + r) + 1]
        less = (np.abs(n - skin).max(-1) > .2).mean(0)              # the eyes are not skin
        k = len(less)
        e = .5 * (less[:int(2 * r) + 1].mean() + less[k - int(2 * r) - 1:].mean())
        s_ = v * plain ** 3 * min(e / .5, 1.) * (1.1 - .5 * (y - t0) / h)
        if plain > .6:
            l.append((float(s_), (y + .5) / s, d / s, r / s, skin))
    o = []
    for q in sorted(l, key=lambda q: -q[0]):
        if all(abs(q[1] - p[1]) > .7 * max(q[3], p[3]) for p in o):
            o.append(q)
    return o[:12]


def face(rgb, m, cx, eye, d, r, skin, H):
    """the area of skin around the mouth, up to the drawn lines -> chin, half width of the face; None if unclear"""
    y0, y1, x0, x1 = int(eye + 1.3 * r), int(eye + 2.4 * r) + 1, int(cx - d), int(cx + d) + 1
    near = (np.abs(cv2.GaussianBlur(rgb, (0, 0), max(H / 2500, .4)) - skin).max(-1) < .13) & m
    _, lab = cv2.connectedComponents(near.astype(np.uint8), connectivity=4)
    z = lab[y0:y1, x0:x1]
    if not (z > 0).any():
        return None
    a = lab == np.bincount(z[z > 0]).argmax()
    lo, w = int(eye), []
    for y in range(lo, min(int(eye + 7 * d), len(a))):              # reach of the skin to both sides, by height
        x = np.nonzero(a[y])[0]
        w.append((cx - x.min(), x.max() + 1 - cx) if len(x) else (0, 0))
    w = np.array(w, float)
    both, k = w.min(1), int(1.3 * r)
    if len(w) < 2 * r or not (both[k:] > 0).any():
        return None
    half = np.quantile(w[k:k + max(3, int(1.2 * d))].max(1), .9)
    end = len(w)
    for j in range(k, len(w)):
        if w[j].max() < .05 * half or (both[j] <= 0 and w[j].max() < .5 * half):      # the last skin before the line of the chin
            end = j
            break
        q = both[j:j + int(.3 * d) + 2]
        if both[j] < .6 * half and len(q) > 3 and np.ptp(q) < .04 * half + 1:         # no line there: a neck goes on with an even width
            end = j
            break
    return lo + end, half


def read(a, m, cx):
    """a: picture with values 0..1, m: figure. -> dict(eye, chin, unit, head, neck, shoulder, waist, hip, knee, foot), {name: how it was found}"""
    y, x = np.nonzero(m)
    top, foot = float(y.min()), float(y.max())
    H = foot - top
    whole = solid(m, H)
    rgb = np.where(whole[..., None], a[..., :3], 1.).astype(np.float32)
    how, best = {}, None
    for s, eye, d, r, skin in eyes(rgb, whole, cx, top, H):         # the right pair of spots has a face below it: skin that ends in a chin
        f = face(rgb, whole, cx, eye, d, r, skin, H)
        if f:
            chin, unit = f[0], 1.07 * f[1]                          # measured on the cheeks; at eye level, below the hair, the face is a little wider
            if .55 * unit < chin - eye < 1.75 * unit and d < .85 * unit and r < .5 * unit and (best is None or s > best[0]):
                best = s, eye, chin, unit
    if best:
        _, eye, chin, unit = best
        how.update(eye='eyes', chin='skin', unit='skin that can be seen (more when hair covers the cheeks)')
    else:
        eye, chin, unit = top + .095 * H, top + .15 * H, .054 * H
        how.update(eye='guess', chin='guess', unit='guess')
    L = foot - chin                                                 # the body is measured from the chin down: a big head does not move the hips
    o = dict(head=eye - .2 * unit, neck=chin, eye=eye, chin=chin, shoulder=chin + .065 * L, waist=chin + .265 * L, hip=chin + .43 * L, knee=chin + .7 * L, foot=foot)
    c = m[:, max(0, int(cx) - 1):int(cx) + 2].any(1)
    gap = np.nonzero(~c[int(chin + .3 * L):int(foot) + 1])[0]       # between the legs: the highest place without paint on the axis
    if len(gap):
        g = chin + .3 * L + gap[0]
        run = len(gap) / max(foot - g, 1)
        if .33 * L < g - chin < .49 * L and run > .5:               # lower down it is the hem of a skirt
            o['hip'] = g - .05 * L
            how['hip'] = 'gap between the legs'
    for n in o:
        how.setdefault(n, 'from eye and chin' if n in ('head', 'neck') else 'sole' if n == 'foot' else 'share of the body')
    return {k: round(float(v), 1) for k, v in o.items()}, round(float(unit), 1), how


def picture(a, marks, unit, cx, how, out, high=1500):
    """the figure with all heights, the axis and the width of the face"""
    from .picture import imwrite, over
    b = over(a, (1., 1., 1.)) if a.shape[2] == 4 else a[..., :3]
    m = marks
    x0, x1 = max(0, int(cx - 5.5 * unit)), min(b.shape[1], int(cx + 5.5 * unit))
    f = lambda z, k: (cv2.resize(np.ascontiguousarray(z.astype(np.float32)), None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA).clip(0, 1) * 255).astype(np.uint8).copy()

    def lines(z, k, ox, oy, names):
        w = z.shape[1]
        cv2.line(z, (int((cx - ox) * k), 0), (int((cx - ox) * k), z.shape[0]), (60, 120, 255), 1, cv2.LINE_AA)
        last = -99
        for n in sorted(names, key=lambda n: m[n]):
            y = int((m[n] - oy) * k)
            c = (225, 60, 40) if how.get(n) in ('guess', 'share of the body') else (20, 150, 60)
            cv2.line(z, (0, y), (w, y), c, 1, cv2.LINE_AA)
            last = max(y - 4, last + 15)
            (tw, th), d = cv2.getTextSize(f'{n} {m[n]:g}', 0, .45, 1)
            cv2.rectangle(z, (2, last - th - 2), (tw + 7, last + 3), (255, 255, 255), -1)
            cv2.putText(z, f'{n} {m[n]:g}', (4, last), 0, .45, c, 1, cv2.LINE_AA)
        for s in (-1, 1):
            x = int((cx + s * unit - ox) * k)
            cv2.line(z, (x, int((m['eye'] - .4 * unit - oy) * k)), (x, int((m['chin'] - oy) * k)), (200, 0, 200), 1, cv2.LINE_AA)
        return z
    k = high / b.shape[0]
    whole = lines(f(b[:, x0:x1], k), k, x0, 0, list(m))
    y0, y1 = max(0, int(m['eye'] - 1.9 * unit)), min(len(b), int(m['chin'] + .9 * unit))
    h0, h1 = max(0, int(cx - 1.9 * unit)), min(b.shape[1], int(cx + 1.9 * unit))
    k = min(high / (y1 - y0), 1000 / (h1 - h0))
    head = lines(f(b[y0:y1, h0:h1], k), k, h0, y0, ['eye', 'chin'])
    z = np.full((max(len(whole), len(head)), whole.shape[1] + head.shape[1] + 10, 3), 90, np.uint8)
    z[:len(whole), :whole.shape[1]], z[:len(head), -head.shape[1]:] = whole, head
    imwrite(out, z)


# ---------------------------------------------------------------------------------------------------- model against a reference
def frames(clip, out, at=None, to=None, n=30):
    """a sheet of n frames with their times between `at` and `to`; at = "3.2;7.85": these frames in full size, files <out>-3.20.png"""
    from . import build
    from .picture import imwrite
    v = cv2.VideoCapture(clip)
    fps, count = v.get(cv2.CAP_PROP_FPS), v.get(cv2.CAP_PROP_FRAME_COUNT)
    if not v.isOpened() or not fps or count < 1:
        raise SystemExit(f'{clip}: no video that can be read')
    end = (count - 1) / fps
    one = at is not None and (';' in at or to is None)
    T = [float(q) for q in at.split(';') if q.strip()] if one else np.linspace(float(at or 0), min(to or end, end), n)
    o, stem = [], os.path.splitext(out)[0]
    for t in T:
        v.set(cv2.CAP_PROP_POS_MSEC, 1000 * t)
        ok, a = v.read()
        if not ok:
            print(f'no frame at {t:.2f} s')
            continue
        a = cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
        if one:
            imwrite(f'{stem}-{t:.2f}.png', a.astype(np.float32) / 255)
            print(f'{stem}-{t:.2f}.png {a.shape[1]} x {a.shape[0]}')
        else:
            k = 320 / a.shape[1]
            o.append(build.label(cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32) / 255, f'{t:.2f}'))
    v.release()
    if o:
        imwrite(out, build.sheet(o, 6))
        print(f'{len(o)} of {count:.0f} frames, clip {end:.1f} s; look at {out}. Closer in time: --at 12 --to 15; full size: --at "12.4;13.05"')


def spots(text):
    """"eye=x,y;chin=x,y;nose=x,y" -> {name: (x, y)}"""
    o = {}
    for q in filter(None, (text or '').split(';')):
        n, _, v = q.partition('=')
        o[n.strip()] = np.array([float(c) for c in v.split(',')])
    return o


def places(P, oc):
    """{place: (part, x, y)} read from the paint of the parts in the neutral drawing"""
    from .template import paint_box
    o = {}
    for n, k in dict(eyeL='White.l', eyeR='White.r', nose='Nose', mouth='Mouth').items():
        if k in P:
            q = paint_box(P[k])
            o[n] = k, (q[0] + q[2]) / 2, (q[1] + q[3]) / 2
    if 'Face' in P:
        p = P['Face']
        r, e, c = p.get('res') or 4, oc.marks['eye'], oc.marks['chin']
        a = np.asarray(p['img'])[..., 3]
        o['chin'] = 'Face', oc.cx, c
        for n, v in (('cheek', .45), ('jaw', .8)):                  # edge of the face at two heights between eye and chin
            y = e + v * (c - e)
            i = int((y - p['oy']) * r)
            x = np.nonzero(a[i] > .5 * a.max())[0] if 0 <= i < len(a) else []
            if len(x):
                o[n + 'L'], o[n + 'R'] = ('Face', p['ox'] + x[0] / r, y), ('Face', p['ox'] + (x[-1] + 1) / r, y)
    return o


def own(P, L, R, oc, pose):
    """the same places in the model at this pose, or at m poses (lists): each one is carried by the points of its part around it"""
    from .rig import rest_pose
    extra = [q['n'] for q in oc.extra] + [q['n'] + s for q in oc.extra for s in 'LR']
    m = max([np.size(v) for v in pose.values()] + [1])
    v0, v1, o = R(rest_pose(1, extra))[0].detach().cpu().numpy().astype(float), [], places(P, oc)
    for i in range(0, m, 16):
        q = {n: np.broadcast_to(np.asarray(v, np.float32), (m,))[i:i + 16].copy() for n, v in pose.items()}
        v1.append(R(rest_pose(min(16, m - i), extra, **q)).detach().cpu().numpy())
    v1 = np.concatenate(v1).astype(float)
    for n, (k, x, y) in o.items():
        j = slice(int(L.vo[L.ix[k]]), int(L.vo[L.ix[k] + 1]))
        d = np.hypot(*(v0[j] - [x, y]).T)
        i = np.argsort(d)[:28]                                      # enough that they never lie on one line
        w = 1 / (d[i] + .15 * d[i].max() + 1e-6)
        c = np.linalg.pinv(np.column_stack([v0[j][i] - [x, y], np.full(len(i), d[i].max() + 1)]) * w[:, None], rcond=1e-5)[2] * w * (d[i].max() + 1)
        o[n] = np.tensordot(v1[:, j][:, i], c, (1, 0))
    if 'eyeL' in o and 'eyeR' in o:
        o['eye'] = (o['eyeL'] + o['eyeR']) / 2
    return o if m > 1 else {n: v[0] for n, v in o.items()}


def upright(o):
    """places from the middle of the eyes, sideways and down, in shares of eye line to chin: size, place and tilt of the head are taken out"""
    c = lambda v: v[..., 0] + 1j * v[..., 1]
    o = {n: np.asarray(v, float) for n, v in o.items()}
    s = c(o['chin'] - o['eye'])
    return {n: np.stack([(1j * q).real, (1j * q).imag], -1) for n, v in o.items() for q in [c(v - o['eye']) / s]}


def find_pose(P, L, R, oc, b, nod):
    """turn and nod at which nose, mouth and the middle of the face lie as in the reference (b: upright places) -> (AngleX, AngleY, what is left over).
    nod: cost of a nod; heads carry nose and mouth at different heights, without a frame at rest that looks like a nod"""
    def cost(x, y):
        X, Y = (q.ravel() for q in np.meshgrid(x, y))
        a, e, n = upright(own(P, L, R, oc, dict(AngleX=X, AngleY=Y))), 0, 0
        for k in ('nose', 'mouth'):
            if k in a and k in b:
                d = a[k] - b[k]
                e, n = e + d[..., 0] ** 2 + .35 * d[..., 1] ** 2, n + 1
        for k in ('cheek', 'jaw'):                                  # only their middle: faces differ in width
            if all(k + s in q for s in 'LR' for q in (a, b)):
                d = (a[k + 'L'] + a[k + 'R'] - b[k + 'L'] - b[k + 'R'])[..., 0] / 2
                e, n = e + .5 * d ** 2, n + 1
        if not n:
            raise SystemExit('to find the pose, --at needs nose or mouth, better both')
        i = int(np.argmin(e + 1e-6 * X ** 2 + (1e-6 + nod) * Y ** 2))
        return float(X[i]), float(Y[i]), float(np.sqrt(e[i] / n))
    x, y, _ = cost(np.arange(-30, 31, 6), np.arange(-30, 31, 6))
    return cost(np.arange(max(x - 5, -30), min(x + 5, 30) + 1), np.arange(max(y - 6, -30), min(y + 6, 30) + 1, 2))


REACH = dict(AngleX=30, AngleY=30, AngleZ=30, HairFront=1, HairSide=1)       # all other controls run from -1 or 0 to 1


def compare(P, oc, L, R, O, file, at, pose, out, k=None, rest=None):
    """file: picture of the reference; at: places in it, at least eye (middle between both eyes) and chin; pose: controls of the model;
    rest: the same places in a frame where the reference looks straight ahead. With it the shape of its head is taken out and only the movement is compared"""
    from . import build
    from .picture import imread, imwrite, over
    a, r = over(imread(file), (.75, .75, .75)), spots(at)
    if 'eye' not in r and {'eyeL', 'eyeR'} <= set(r):
        r['eye'] = (r['eyeL'] + r['eyeR']) / 2
    if 'eye' not in r or 'chin' not in r:
        raise SystemExit('compare needs --at "eye=x,y;chin=x,y" (px of the reference picture; eye: middle between both eyes). More places give more numbers: eyeL eyeR nose mouth cheekL cheekR jawL jawR neck')
    f = upright(r)
    if rest:
        q, m = spots(rest), upright(own(P, L, R, oc, {}))
        if 'eye' not in q and {'eyeL', 'eyeR'} <= set(q):
            q['eye'] = (q['eyeL'] + q['eyeR']) / 2
        q = upright(q)
        w = next(((m[k + 'R'] - m[k + 'L'])[0] / (q[k + 'R'] - q[k + 'L'])[0] for k in ('cheek', 'jaw', 'eye') if all(k + s in z for s in 'LR' for z in (m, q))), 1.)
        f = {n: m[n] + (v - q[n]) * [w, 1.] if n in q and n in m else v for n, v in f.items()}      # sideways paths go with the width of a head, not with its height
    if pose is None:
        x, y, e = find_pose(P, L, R, oc, f, 0 if rest else 2e-5)
        pose = dict(AngleX=x, AngleY=y)
        print(f'pose found: AngleX={x:g}, AngleY={y:g}, left over {e:.3f}.' + ('' if rest else ' The nod is a guess, because heads carry nose and mouth at different heights: give --rest with the places of a frame that looks straight ahead'))
        if abs(x) == 30:
            print('the reference is turned further than this model goes')
    for n, v in pose.items():
        if abs(v) > REACH.get(n, 1):
            raise SystemExit(f'--pose {n}={v:g}: this control ends at {REACH.get(n, 1)}')
    o = own(P, L, R, oc, pose)
    e, c = o['eye'], o['chin']
    one = float(np.linalg.norm(c - e))
    b = [e[0] - 2.6 * one, e[1] - 2.2 * one, e[0] + 2.6 * one, c[1] + 1.6 * one]
    k = k or 520 / (b[3] - b[1])
    im = build.shot(L, R, O, b, k, .75, **pose)
    im = np.asarray(im, np.float32)
    im = im / 255 if im.max() > 1.5 else im
    v, w = r['chin'] - r['eye'], (c - e) * k                        # turned and scaled so that eye and chin lie on those of the model
    z = complex(*w) / complex(*v)
    A = np.array([[z.real, -z.imag], [z.imag, z.real]])
    t = (e - b[:2]) * k - A @ r['eye']
    q = cv2.warpAffine(a.astype(np.float32), np.float32(np.column_stack([A, t])), (im.shape[1], im.shape[0]), flags=cv2.INTER_AREA if abs(z) < 1 else cv2.INTER_CUBIC, borderValue=(.75, .75, .75)).clip(0, 1)
    g = lambda z: np.abs(cv2.Laplacian(cv2.GaussianBlur(cv2.cvtColor(z, cv2.COLOR_RGB2GRAY), (0, 0), 1.2), cv2.CV_32F)) * 9
    line = np.ones_like(im)
    line[..., 1:] -= g(q).clip(0, 1)[..., None] * [.75, .75]         # lines of the reference red, of the model blue
    line[..., :2] -= g(im).clip(0, 1)[..., None] * [.85, .55]
    imwrite(out, np.vstack([np.hstack([build.label(q, 'reference'), build.label(im, 'model')]), np.hstack([build.label(.5 * q + .5 * im, 'half and half'), build.label(line.clip(0, 1), 'lines: reference red, model blue')])]))
    g = upright(o)
    print('places in shares of eye line to chin, sideways and down from the middle of the eyes; ' + ('the shape of the reference head is taken out, differences are differences of movement' if rest else 'different heads differ, the question is whether the parts move alike'))
    print(f'{"":8s}{"reference":>16s}{"model":>16s}{"difference":>16s}')
    for n in r:
        if n in o and n not in ('eye', 'chin'):
            p, s = f[n], g[n]
            print(f'{n:8s}{p[0]:8.2f}{p[1]:8.2f}{s[0]:8.2f}{s[1]:8.2f}{s[0] - p[0]:8.2f}{s[1] - p[1]:8.2f}')
    print(f'tilt of the line eye to chin: reference {np.degrees(np.arctan2(-v[0], v[1])):.1f}, model {np.degrees(np.arctan2(-(c - e)[0], (c - e)[1])):.1f} degrees')
