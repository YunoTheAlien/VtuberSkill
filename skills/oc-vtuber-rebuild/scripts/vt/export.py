"""Model for the browser: model.json (structure), blob.bin (numbers), color.webp + alpha.webp (paint), test.json (poses to check
the JavaScript rig against), and the finished single-file page."""
import base64, gzip, io, json, math, os
import numpy as np
import torch
from PIL import Image
from scipy import ndimage as nd
from .config import base, side, read, ASSETS
from .rig import Rig, Order, KL, KX, EK, GRID, VOW, VS, NE, rest_pose, WITHIN, EDGE
from .render import D
from .sway import settings, Pendulums


def fill(a, far=14):
    """colour continued into the transparent margin so filtering never pulls in a foreign tone"""
    m = a[..., 3] > .04
    if m.all() or not m.any():
        return a[..., :3]
    d, (iy, ix) = nd.distance_transform_edt(~m, return_indices=True)
    c, mean, w = a[..., :3][iy, ix], a[..., :3][m].mean(0), np.clip((d - far) / 6, 0, 1)[..., None]
    return c * (1 - w) + mean * w


def pack(sz, W, pad):
    pos, x, y, row = [None] * len(sz), pad, pad, 0
    for i in sorted(range(len(sz)), key=lambda i: (-sz[i][1], -sz[i][0])):
        w, h = sz[i]
        if x + w + pad > W:
            x, y, row = pad, y + row + pad * 2, 0
        pos[i] = (x, y)
        x, row = x + w + pad * 2, max(row, h)
    return pos, y + row + pad


def export_model(L, R, parts, out, pad=8):
    os.makedirs(out, exist_ok=True)
    oc, blob, off, info, sc = L.oc, [], 0, {}, {}
    np_ = lambda t: t.detach().cpu().numpy()

    def put(name, a):
        nonlocal off
        a = np.ascontiguousarray(a)
        b = a.tobytes()
        info[name] = dict(t={'float32': 'f4', 'int16': 'i2', 'uint16': 'u2', 'uint32': 'u4', 'int8': 'i1', 'uint8': 'u1'}[a.dtype.name], o=off, n=int(a.size))
        k = -len(b) % 4
        blob.append(b + b'\0' * k)
        off += len(b) + k

    def q16(name, a, per=False):
        """whole numbers of 16 bit with one scale (or one per channel in axis 1)"""
        a = np_(a)
        m = np.maximum(np.abs(a).max((0, 2)) if per else np.abs(a).max(initial=0), 1e-6)
        s = m / 32000
        sc[name] = [float(v) for v in s] if per else float(s)
        put(name, np.round(a / (s[None, :, None] if per else s)).astype(np.int16))
    # paint: every picture once, a right part that is an exact mirror uses the left one turned over
    tex, ti, flip = [], {}, {}
    for n in L.names:
        a, l = np.asarray(parts[n]['img'], np.float32), base(n) + '.l'
        a = a / 255 if a.max() > 1.5 else a
        flip[n] = 0
        if side(n) == 'r' and l in ti:
            b = tex[ti[l]]
            if b.shape == a.shape and np.abs(b[:, ::-1] - a).max() < .02:
                ti[n], flip[n] = ti[l], 1
                continue
        ti[n] = len(tex)
        tex.append(a)
    sz = [(a.shape[1], a.shape[0]) for a in tex]
    W = max(4096, int(math.ceil((max(w for w, _ in sz) + 2 * pad) / 4) * 4))
    pos, H = pack(sz, W, pad)
    while H > 8192 and W < 8192:
        W = min(8192, W + 1024)
        pos, H = pack(sz, W, pad)
    H = int(math.ceil(H / 4) * 4)
    col, alp = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)
    for a, (x, y), (w, h) in zip(tex, pos, sz):
        c = np.pad(fill(a), ((pad, pad), (pad, pad), (0, 0)), mode='edge')
        col[y - pad:y + h + pad, x - pad:x + w + pad] = c[:H - y + pad]
        alp[y:y + h, x:x + w] = a[..., 3]
    im = lambda a: Image.fromarray((a.clip(0, 1) * 255 + .5).astype(np.uint8))
    im(col).save(f'{out}/color.webp', lossless=True, quality=100, method=4)
    im(alp).convert('RGB').save(f'{out}/alpha.webp', lossless=True, quality=100, method=4)
    # layers
    rows, tp, uv = [], np_(L.tp), np.zeros((L.Nv, 2), np.float32)
    for i, n in enumerate(L.names):
        a, b, k, s, at = int(L.vo[i]), int(L.vo[i + 1]), ti[n], side(n), oc[n]
        st = np_(L.st[a:b]).copy()
        if flip[n]:
            st[:, 0] = 1 - st[:, 0]
        uv[a:b] = (np.array(pos[k]) + st * np.array(sz[k])) / np.array([W, H])
        t = np.nonzero(tp == i)[0]
        d = dict(n=n, role=at['role'], v0=a, v1=b, w=int(L.vw[i]), h=int(L.vh[i]), t0=int(t[0]) if len(t) else 0, t1=int(t[-1]) + 1 if len(t) else 0,
                 cull=round(float(L.cull[i]), 4), flip=int(L.flip[i]), mask=int(L.clip[i]), tex=k, mir=flip[n])
        if at['turnover']:
            d['over'], d['side'] = at['turnover'], s
        name = dict(far='X' if s == 'r' else 'x', eye='e' + (s or 'l'), crease='c' + (s or 'l'), turn='X', aturn='ax', bturn='bx', open='open', pout='pout', smile='sm', wide='wd', nod='Y')
        if at['fade']:
            d['op'] = [[name.get(c, c), p] for c, p in at['fade']]
        rows.append(d)
    # numbers of the rig
    Xm = R.Ex * R.emask[..., None]
    use = torch.nonzero(Xm.abs().amax((1, 2)) > 1e-4)[:, 0]
    exix = np.full(R.Nf, -1, np.int16)
    exix[np_(use)] = np.arange(len(use))
    uj = torch.nonzero(R.J.abs().amax((1, 2)) > 1e-4)[:, 0]
    jix = np.full(R.Nf, -1, np.int16)
    jix[np_(uj)] = np.arange(len(uj))
    big = L.Nv > 65535
    for k, a in dict(rest=np_(L.rest).astype(np.float32), uv=uv, d0=np_(R.d0).astype(np.float32), z=np_(R.z).astype(np.float32), src=np_(R.src).astype(np.uint16), sg=np.where(np_(R.right) & (np_(R.sg) > 0), 2, np_(R.sg)).astype(np.int8),
                     head=np_(R.head).astype(np.float32), w3=np_(R.pw @ R.prof).astype(np.float32), tri=np_(L.tri).astype(np.uint32 if big else np.uint16), exix=exix, jix=jix).items():
        put(k, a)
    q16('Rk', R.Rk), q16('Ry', R.Ry), q16('S', R.S * R.smask[..., None], True), q16('Sk', R.Sk), q16('Ex', Xm[use] if len(use) else Xm[:1]), q16('J', R.J[uj] if len(uj) else R.J[:1])
    wr = [[int(L.vo[i]) + r * L.vw[i], int(L.vw[i])] for i, n in enumerate(L.names) if oc[n]['wrap'] for r in range(L.vh[i])]
    line = None
    if R.fl is not None:
        h, w = R.fr.shape
        line = dict(tie=R.tie, face=int(R.fr[0, 0]), line=int(R.fl[0, 0]), h=h, w=w, c=int(R.fl.shape[1]), fp=[int(v) for v in np_(R.fp).ravel()], q=list(R.fq),
                    fe=None if R.fe is None else [round(float(v), 4) for v in np_(R.fe).ravel()], edge=list(EDGE),
                    within=[] if R.fi is None else [[int(R.L.vo[i]), int(R.L.vo[i + 1]), int(R.L.vw[i])] for i, n in enumerate(R.nm) if R.oc[n]['role'] in WITHIN])
    hang = [[int(L.vo[i]), int(L.vo[i + 1]), float(R.dpiv[int(L.vo[i]), 0]), float(R.dpiv[int(L.vo[i]), 1]), float(R.dg[int(L.vo[i])])] for i, n in enumerate(L.names) if oc[n]['hang']]
    O, f = Order(L), lambda t: [float(v) for v in np_(t).ravel()]
    M = dict(nv=int(L.Nv), nf=int(R.Nf), ns=R.ns, kl=KL, ne=NE, cx=R.cx, ny=R.ny, hy=R.hy, atlas=[W, H], parts=rows,
             sway=[dict(n=k, even=int(k in oc.even), loc=int(k in oc.local)) for k in R.sw], scale=sc, shows={k: float(v['default']) for k, v in oc.shows.items()}, rounds=int(R.rounds), stiff=int(R.stiff), by=float(R.by), ek=f(EK), grid=[list(g) for g in GRID], vow={k: list(v) for k, v in VOW.items()}, vs=VS,
             hang=hang, rows=wr, line=line, yk=f(R.yk), bk=f(R.bk), pit=f(R.pit), rh=f(R.rh), rb=f(R.rb),
             THx=f(R.TH[:, 0]), THy=f(R.TH[:, 1]), TBx=f(R.TB[:, 0]), TBy=f(R.TB[:, 1]), order=dict(th=f(O.th), lists=[[int(v) for v in o] for o in O.lists]), pend=settings(oc, R), blob=info)
    M['idle'] = idle(R, oc)
    json.dump(M, open(f'{out}/model.json', 'w'), separators=(',', ':'))
    open(f'{out}/blob.bin', 'wb').write(b''.join(blob))
    print(f'atlas {W} x {H}, {len(rows)} layers, {len(tex)} own paints, {L.Nv} vertices, {len(L.tri)} triangles;',
          ' '.join(f'{k} {os.path.getsize(f"{out}/{k}") / 1e6:.2f} MB' for k in ('model.json', 'blob.bin', 'color.webp', 'alpha.webp')))
    return O


def idle(R, oc):
    """controls that move and fade nothing on this character (brows on a drawing without brows): the page shows no slider for them"""
    V = read(os.path.join(ASSETS, 'viewer', 'viewer.json'))['range']
    V = {**V, **oc.c.get('viewer', {}).get('range', {}), **{k: [0, 1] for k in oc.shows}}
    for q in oc.extra:
        V.update({k: [-1, 1] for k in ([q['n']] if not q.get('sides') else [q['n'] + 'L', q['n'] + 'R'])})
    more, o = [q['n'] for q in oc.extra] + list(V), []
    for k, v in V.items():
        t = rest_pose(6, extra=more, Open=[0, 0, 0, .5, .5, .5], EyeL=[1, 1, 1, .6, .6, .6], EyeR=[1, 1, 1, .6, .6, .6])
        t[k] = t[k].clone()
        t[k][[1, 4]], t[k][[2, 5]] = float(v[0]), float(v[1])
        p, a = R(t), torch.as_tensor(R.opac(t))
        d = max(float((q[i] - q[j]).abs().max()) * s for q, s in ((p, 1.), (a, 20.)) for i, j in ((0, 1), (0, 2), (3, 4), (3, 5)))
        if d < .05:
            o.append(k)
    return o


def test_poses(L, R, O, out, n=24, seed=1):
    """random poses with vertex places, opacities and drawing order: the browser rig must give the same"""
    g = np.random.default_rng(seed)
    T, U = [], lambda a, b: float(g.uniform(a, b))
    for i in range(n):
        t = dict(AngleX=U(-30, 30), AngleY=U(-22, 14), AngleZ=U(-20, 20), BodyX=U(-1, 1), BodyY=U(-1, 1), BodyZ=U(-.5, .5), HairFront=U(-1, 1), HairSide=U(-1, 1), Twin=U(-1, 1), Breath=U(0, 1), Arm=U(-1, 1), ArmL=U(-1, 1), ArmR=U(-1, 1),
                 BallX=U(-1, 1), BallY=U(-1, 1), BrowY=U(-1, 1), EyeL=max(0., U(-.1, 1)), EyeR=max(0., U(-.1, 1)), Smile=U(0, 1) if i % 2 else 0., Wide=U(0, 1) if i % 3 == 0 else 0., Form=U(-1, 1), Open=U(0, 1) if i % 4 else 0.,
                 A=0., I=0., U=U(0, .5) if i % 5 == 0 else 0., E=0., O=0., Pout=0., Secret=U(0, 1) if i % 7 == 0 else 0., Puff=0., Skirt=U(-1, 1), Dangle=U(-.3, .3), HX=U(-3, 3), HY=U(-3, 3), lat=[U(-1, 1) for _ in range(2 * KL)])
        for q in L.oc.shows:
            t[q] = U(0, 1)
        for q in L.oc.extra:
            t[q['n']] = U(-1, 1)
            if i % 2:
                t[q['n'] + 'L'], t[q['n'] + 'R'] = U(-1, 1), U(-1, 1)
        if i == 0:
            t.update(AngleX=0., AngleY=0., AngleZ=0.)
        q = {k: torch.tensor([v], device=D).float() for k, v in t.items() if k != 'lat'}
        q['lat'] = torch.tensor(t['lat'], device=D).float().reshape(1, 2, KL)
        p, o, z = R(q)[0], R.opac(q)[0], O(q)[0]
        T.append(dict(t=t, p=[round(float(v), 3) for v in p.cpu().numpy().ravel()], op=[round(float(v), 4) for v in o], order=torch.argsort(z).tolist()))
    json.dump(T, open(f'{out}/test.json', 'w'))
    # the swing of 4 seconds of quick random motion, step by step
    sets, s = settings(L.oc, R), np.arange(240) / 60
    V = {c: a * sum(np.sin(2 * np.pi * U(.2, 1.6) * s + U(0, 6)) for _ in range(3)) / 2 for c, a in dict(AngleX=30, AngleY=20, AngleZ=20, BodyX=1, BodyZ=1).items()}
    P = Pendulums(sets)
    W = [P.step({c: float(v[i]) for c, v in V.items()}, 1 / 60) for i in range(240)]
    json.dump(dict(u={c: v.tolist() for c, v in V.items()}, o={c: [w[c] for w in W] for c in (W[0] if sets else {})}), open(f'{out}/swing.json', 'w'))


def merge(a, b):
    """viewer defaults with the character's own settings on top"""
    o = dict(a)
    for k, v in b.items():
        o[k] = {**a[k], **v} if isinstance(v, dict) and isinstance(a.get(k), dict) and k not in ('views',) else v
    return o


def cut_clip(f, start, length, crop=None, size=480, fps=30):
    """a short piece of a clip as small WebM (VP9 plays in every browser and in editor previews; many of those have no H.264). None without an encoder"""
    import shutil, subprocess, tempfile
    exe = shutil.which('ffmpeg')
    if not exe:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            return None
    v = ([f'crop={crop[2] - crop[0]}:{crop[3] - crop[1]}:{crop[0]}:{crop[1]}'] if crop else []) + [f'fps={fps}', f'scale=-2:{size}:flags=lanczos']
    with tempfile.TemporaryDirectory() as d:
        o = os.path.join(d, 'c.webm')
        r = subprocess.run([exe, '-v', 'error', '-ss', str(start), '-i', f, '-t', str(length), '-an', '-vf', ','.join(v), '-c:v', 'libvpx-vp9', '-crf', '41', '-b:v', '0', '-g', str(fps),
                            '-row-mt', '1', '-deadline', 'good', '-cpu-used', '4', '-pix_fmt', 'yuv420p', '-y', o], capture_output=True, text=True)
        if r.returncode or not os.path.exists(o):
            print('clip not taken into the page:', r.stderr.strip()[-300:])
            return None
        return open(o, 'rb').read()


def build_page(oc, model, out, clips=None):
    """one self-contained page"""
    V = os.path.join(ASSETS, 'viewer')
    C = merge(read(f'{V}/viewer.json'), oc.c.get('viewer', {}))
    C['title'], C['name'], clip = oc.title, oc.name, None
    # "perform": {"file": tracks measured from a clip of the user, "clip": the clip itself, seen from oc.json, "start": s, "crop": [x0, y0, x1, y1]} drives
    # "Camera test"; "talk": file drives "Talk". Nothing of another character is bundled: without them "Talk" plays invented syllables and "Camera test" is left out
    if isinstance(C.get('talk'), str):                          # measured from a clip of the user (oc.py talk), or finished tracks
        q = read(oc.at(C['talk']))
        from .talk import speech
        C['talk'] = q if 'o' in q else speech(oc, q)
    q = C['perform'] = {'file': C['perform']} if isinstance(C.get('perform'), str) else C.get('perform')
    if q and q.get('file'):
        q = C['perform'] = {**read(oc.at(q['file'])), **{a: b for a, b in q.items() if a != 'file'}}
    if q:
        if q.get('clip'):                                       # the piece goes into the page itself: a link to a file breaks as soon as the page or the clip moves, and editor previews do not follow links
            f, n = oc.at(q.pop('clip')), oc.data('clip.webm')
            key = json.dumps([os.path.basename(f), q.get('start', 0), q['n'], q['fps'], q.get('crop')])
            if not (os.path.exists(n) and os.path.exists(n + '.txt') and open(n + '.txt', encoding='utf8').read() == key):
                b = cut_clip(f, q.get('start', 0), q['n'] / q['fps'] + .2, q.pop('crop', None)) if os.path.exists(f) else print('clip not found:', f)
                if b:
                    open(n, 'wb').write(b)
                    open(n + '.txt', 'w', encoding='utf8').write(key)
            q.pop('crop', None)
            if os.path.exists(n):
                clip, q['start'], q['video'] = open(n, 'rb').read(), 0, 'inside'
    if 'views' not in C:
        x0, y0, u, m = oc.cx, oc.hy, oc.unit, oc.marks
        C['views'] = dict(closeup=[x0 - 3.6 * u, y0 - 2.8 * u, 7.2 * u, 7.5 * u], full=[x0 - .3 * (m['foot'] - y0) - u, y0 - 2.8 * u, .6 * (m['foot'] - y0) + 2 * u, m['foot'] - y0 + 3.4 * u])
    own = {q['n'] for q in oc.extra}
    C['waves'] = [w for w in C.get('waves', []) if w['out'].rstrip('LR') in own or w['out'] in own]
    C['twitch'] = [w for w in C.get('twitch', []) if w['out'].rstrip('LR') in own or w['out'] in own]
    for q in oc.extra:
        for k in ([q['n']] if not q.get('sides') else [q['n'] + 'L', q['n'] + 'R']):
            C['range'].setdefault(k, [-1, 1, q.get('label', q['n']) + {'L': ' left', 'R': ' right'}.get(k[len(q['n']):], '')])
            if not any(k in ids for _, ids in C['sliders']):
                C['sliders'] = C['sliders'] + [['Body', []]] if not any(g == 'Body' for g, _ in C['sliders']) else C['sliders']
                next(ids for g, ids in C['sliders'] if g == 'Body').append(k)
    for k, v in oc.shows.items():
        C['range'].setdefault(k, [0, 1, v['label']])
    if oc.shows and not any(k in ids for _, ids in C['sliders'] for k in oc.shows):
        C['sliders'] = C['sliders'] + [['Extras', list(oc.shows)]]
    off = set(read(f'{model}/model.json').get('idle', []))
    C['sliders'] = [[g, [k for k in ids if k not in off]] for g, ids in C['sliders'] if any(k not in off for k in ids)]
    known = set(C['range']) | {'Pout', 'Secret', 'Puff'}
    C['moods'] = {k: v for k, v in C['moods'].items() if v is not None and set(v) <= known}
    b64 = lambda b: base64.b64encode(b).decode()
    gz = lambda b: b64(gzip.compress(b, 9))
    rd = lambda f: open(f, 'rb').read()
    tag = lambda i, t: f'<script id="{i}" type="text/plain">{t}</script>'
    data = [f'<script id="cfg" type="application/json">{json.dumps(C, ensure_ascii=True)}</script>', tag('model', gz(rd(f'{model}/model.json'))), tag('blob', gz(rd(f'{model}/blob.bin'))),
            tag('color', b64(rd(f'{model}/color.webp'))), tag('alpha', b64(rd(f'{model}/alpha.webp')))]
    if clip:
        data.append(tag('performclip', b64(clip)))
    if clips and os.path.exists(clips):
        for c in read(clips):
            b = rd(os.path.join(os.path.dirname(clips), c.pop('file')))
            data.append(f"<script type=\"text/plain\" data-clip='{json.dumps(c)}'>{gz(b)}</script>")
    p = open(f'{V}/page.html', encoding='utf8').read()
    js = '\n'.join(open(f'{V}/{f}', encoding='utf8').read() for f in ('rig.js', 'gl.js', 'app.js'))
    for k, v in dict(TITLE=C['title'], NAME=C['name'], ACCENT=C['accent'], CLIPNOTE=C.get('clipnote', ''), DATA='\n'.join(data), SCRIPT=js).items():
        p = p.replace(f'%{k}%', v)
    open(out, 'w', encoding='utf8', newline='\n').write(p)
    print(out, f'{len(p) / 1e6:.2f} MB')
