"""The files around a .moc3 that VTube Studio reads (textures, model3, physics3, cdi3, expressions, idle motion, vtube.json, icon), and the
finished folder opened again with the official runtime: numbers against the rig and pictures of what VTube Studio will show."""
import json, math, os, shutil, zipfile
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image
from .config import read, ASSETS
from .live2d import Exporter, LETTER, HAIR
from .moc3 import Core, core_file, DOUBLE
from .render import D, render
from . import sway


def dump(f, o):
    os.makedirs(os.path.dirname(f), exist_ok=True)
    with open(f, 'w', encoding='utf8', newline='\n') as h:
        json.dump(o, h, indent=1, ensure_ascii=False)


# ---------------------------------------------------------------------------------------------------- physics
INPUT = dict(AngleX='AngleX', AngleY='AngleY', AngleZ='AngleZ', BodyX='BodyAngleX', BodyZ='BodyAngleZ')


def target(E, c):
    """output channel of a pendulum ('HairFrontL', 'h0R', 'Tail', 'Skirt') -> parameter, own value at 1"""
    if c == 'Skirt':
        return ('Skirt', 1.) if 'Skirt' in E.params else None
    if c == 'Dangle':
        return ('Dangle', .6) if 'Dangle' in E.params else None
    sw = E.R.sw
    for half, q in (('', c), (c[-1], c[:-1])):
        i = sw.index(q) if q in sw else len(sw) + int(q[1:]) if q[:1] == 'h' and q[1:].isdigit() else None
        if i in E.ch:
            n, k = E.ch[i][-1]
            return n + (LETTER[half.lower()] if half and E.two(i) else ''), k
    return None


def physics(E):
    P, out, names = [], [], []
    for q in sway.settings(E.oc, E.R):
        o = [(target(E, c), l, k) for c, l, k in q['outputs']]
        o = [(t, l, k) for t, l, k in o if t and t[0] in E.params]
        if not o:
            continue
        i = f'PhysicsSetting{len(P) + 1}'
        names.append(dict(Id=i, Name=q['name']))
        y, V = 0., [dict(Position=dict(X=0, Y=0), Mobility=1, Delay=1, Acceleration=1, Radius=0)]
        for r, mob, delay, acc in q['chain']:
            y += r
            V.append(dict(Position=dict(X=0, Y=round(y, 3)), Mobility=round(mob, 3), Delay=round(delay, 3), Acceleration=round(acc, 3), Radius=r))
        P.append(dict(Id=i, Input=[dict(Source=dict(Target='Parameter', Id='Param' + INPUT[c]), Weight=w, Type=t, Reflect=bool(f)) for c, t, w, f in q['inputs']],
                      Output=[dict(Destination=dict(Target='Parameter', Id='Param' + t[0]), VertexIndex=l, Scale=round(k / t[1], 4), Weight=100, Type='Angle', Reflect=False) for t, l, k in o],
                      Vertices=V, Normalization={a: dict(Minimum=-10, Default=0, Maximum=10) for a in ('Position', 'Angle')}))
    return dict(Version=3, Meta=dict(PhysicsSettingCount=len(P), TotalInputCount=sum(len(q['Input']) for q in P), TotalOutputCount=sum(len(q['Output']) for q in P), VertexCount=sum(len(q['Vertices']) for q in P),
                                     EffectiveForces=dict(Gravity=dict(X=0, Y=-1), Wind=dict(X=0, Y=0)), PhysicsDictionary=names), PhysicsSettings=P)


# ---------------------------------------------------------------------------------------------------- names, moods, idle motion
def display(E):
    g = list(dict.fromkeys(q[4] for q in E.params.values()))
    return dict(Version=3, Parameters=[dict(Id='Param' + n, GroupId='Group' + q[4], Name=q[5]) for n, q in E.params.items()], ParameterGroups=[dict(Id='Group' + q, GroupId='', Name=q) for q in g],
                Parts=[dict(Id=q, Name=q[4:]) for q in E.M.t['part']['id']], CombinedParameters=[['ParamAngleX', 'ParamAngleY'], ['ParamEyeBallX', 'ParamEyeBallY']])


def moods(E):
    """expressions of assets/live2d/moods.json and of the character ("moods" in oc.json; null removes one) -> [(name, key, file content)]"""
    J = {q['name']: q for q in read(os.path.join(ASSETS, 'live2d', 'moods.json'))['moods']}
    for k, v in E.oc.c.get('moods', {}).items():
        if v is None:
            J.pop(k, None)
        else:
            J[k] = {**J.get(k, {}), **v, 'name': k}
    o = []
    for q in J.values():
        if q.get('needs') and q['needs'] not in E.params:
            continue
        p = [dict(Id='Param' + n, Value=v[0] if isinstance(v, list) else v, Blend=v[1] if isinstance(v, list) else 'Add') for n, v in q['values'].items() if n in E.params]
        if p:
            o.append((q['name'], q.get('key', ''), {'Type': 'Live2D Expression', 'FadeInTime': q.get('in', .2), 'FadeOutTime': q.get('out', .25), 'Parameters': p}))
    return o


def curve(p):
    """[(time, value), ...] -> segments: smooth curves with level tangents at every point"""
    s = [round(p[0][0], 3), round(p[0][1], 3)]
    for (a, u), (b, v) in zip(p, p[1:]):
        d = (b - a) / 3
        s += [1, round(a + d, 3), round(u, 3), round(b - d, 3), round(v, 3), round(b, 3), round(v, 3)]
    return s


def idle(E, long=12.):
    """what moves by itself: a tail that sways, ears that twitch now and then"""
    C = {}
    if 'Tail' in E.params:
        C['Tail'] = [(0, 0), (1.7, .55), (4.2, -.5), (6.6, .7), (9.3, -.45), (long, 0)]
        if 'TailTip' in E.params:                                   # the tip comes after the rest of the tail
            C['TailTip'] = [(0, -.35), (.8, -.1), (2.6, .6), (5.1, -.6), (7.5, .7), (10.2, -.55), (long, -.35)]
    if 'EarL' in E.params:
        C['EarL'] = [(0, 0), (2.9, 0), (3., -.8), (3.14, .25), (3.32, 0), (8.4, 0), (8.5, -.6), (8.66, 0), (8.76, -.5), (8.95, 0), (long, 0)]
        C['EarR'] = [(0, 0), (5.9, 0), (6., .8), (6.15, -.2), (6.35, 0), (8.45, 0), (8.55, .5), (8.75, 0), (long, 0)]
    if not C:
        return None
    return dict(Version=3, Meta=dict(Duration=long, Fps=30., Loop=True, AreBeziersRestricted=True, CurveCount=len(C), TotalSegmentCount=sum(len(v) - 1 for v in C.values()),
                                     TotalPointCount=sum(3 * len(v) - 2 for v in C.values()), UserDataCount=0, TotalUserDataSize=0),
                Curves=[dict(Target='Parameter', Id='Param' + n, Segments=curve(v)) for n, v in C.items()])


# name, input of VTube Studio, from, to, parameter, from, to, smoothing. A webcam reads an open eye as .3 to .5, not as 1, and speech as a third of the
# full opening: ranges end there and are held at both ends (CLAMP), else eyes stay half shut and the mouth jumps between closed and wide open.
# "tracking" in oc.json replaces the five numbers of a row by name with those of the person who wears the model (oc.py fit)
ROWS = [
    ('Head turn', 'FaceAngleX', -30, 30, 'AngleX', -30, 30, 15), ('Head nod', 'FaceAngleY', -20, 20, 'AngleY', -30, 30, 15), ('Head tilt', 'FaceAngleZ', -30, 30, 'AngleZ', -30, 30, 30),
    ('Body turn', 'FaceAngleX', -30, 30, 'BodyAngleX', -10, 10, 20), ('Body stretch', 'FaceAngleY', -30, 30, 'BodyAngleY', -10, 10, 20), ('Body lean', 'FaceAngleZ', -30, 30, 'BodyAngleZ', -10, 10, 20),
    ('Eye open left', 'EyeOpenLeft', .12, .45, 'EyeLOpen', 0, 1, 20), ('Eye open right', 'EyeOpenRight', .12, .45, 'EyeROpen', 0, 1, 20),
    ('Eye smile left', 'MouthSmile', .6, 1, 'EyeLSmile', 0, 1, 20), ('Eye smile right', 'MouthSmile', .6, 1, 'EyeRSmile', 0, 1, 20),
    ('Gaze left/right', 'EyeRightX', -1, 1, 'EyeBallX', 1, -1, 15), ('Gaze up/down', 'EyeRightY', -1, 1, 'EyeBallY', -1, 1, 15),
    ('Brow height left', 'BrowLeftY', 0, 1, 'BrowLY', -1, 1, 10), ('Brow height right', 'BrowRightY', 0, 1, 'BrowRY', -1, 1, 10),
    ('Mouth smile', 'MouthSmile', 0, 1, 'MouthForm', -1, 1, 15), ('Mouth open', 'MouthOpen', .03, .8, 'MouthOpenY', 0, 1, 15), ('Mouth left/right', 'MouthX', -1, 1, 'MouthX', -1, 1, 20),
    ('Mouth U (voice)', 'VoiceU', 0, 1, 'MouthU', 0, 1, 0), ('Mouth O (voice)', 'VoiceO', 0, 1, 'MouthO', 0, 1, 0),
    ('Tongue out', 'TongueOut', 0, 1, 'TongueOut', 0, 1, 10), ('Cheek puff', 'CheekPuff', 0, 1, 'Puff', 0, 1, 15), ('Blush when smiling', 'MouthSmile', .6, 1, 'Cheek', 0, .6, 45)]
CLAMP = ('Eye open', 'Eye smile', 'Mouth open', 'Blush')


def fit_page(oc, out):
    """the calibration page (assets/fit): measures how the camera of a person reads this face, lets the person adjust by eye, and checks what the loaded model
    makes of it. A local file that asks VTube Studio for numbers after the person allowed it"""
    with open(os.path.join(ASSETS, 'fit', 'fit.html'), encoding='utf8') as f:
        t = f.read()
    for a, b in dict(ACCENT=oc.c.get('accent', '#b9d66b'), MAP=json.dumps({q[0]: ['Param' + q[4], q[1]] for q in ROWS}), CLAMP=json.dumps(CLAMP)).items():
        t = t.replace(f'%{a}%', b)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w', encoding='utf8', newline='\n') as f:
        f.write(t)


def own_rows(d):
    """rows of a tracking.json, checked: it comes from a browser, only known names and plain numbers are taken"""
    o, known = {}, {q[0] for q in ROWS}
    for n, v in d.items():
        if n not in known:
            raise ValueError(f'tracking: unknown row "{n}", known are {sorted(known)}')
        v = [float(q) for q in v]
        if len(v) != 5 or not np.isfinite(v).all() or abs(v[1] - v[0]) < 1e-3 or not 0 <= v[4] <= 100:
            raise ValueError(f'tracking: "{n}" needs [in from, in to, out from, out to, smoothing 0 to 100], got {v}')
        o[n] = v
    return o


def tracking(oc):
    """ranges of the person who wears the model: "tracking" in oc.json, over it tracking.json beside it (oc.py fit)"""
    f = oc.at('tracking.json')
    return own_rows({**oc.c.get('tracking', {}), **(read(f)['rows'] if os.path.exists(f) else {})})


def fit(oc, file, folder=None):
    """takes over a measured tracking.json; folder: also writes it into the .vtube.json of a finished model folder"""
    d = read(file)
    o = own_rows(d['rows'])
    dump(oc.at('tracking.json'), {**{k: d.get(k) for k in ('made', 'model')}, 'rows': o, **{k: d[k] for k in ('base', 'adjust', 'raw', 'notes', 'check', 'words') if k in d}})
    for n, v in o.items():
        print(f'{n:20s} {v[0]:7.3f} {v[1]:7.3f} -> {v[2]:g} {v[3]:g}, smoothing {v[4]:g}')
    s = ', '.join(f'{k} {v:+d}' for k, v in (d.get('adjust') or {}).items() if v)
    print('changed by eye:', s or 'nothing')
    for t in d.get('notes') or []:
        print('camera:', str(t)[:300])
    for q in d.get('check') or []:
        if not q.get('ok'):
            print(f'model, {str(q.get("line"))[:40]}: {str(q.get("text"))[:300]} -> {str(q.get("fix"))[:300]}')
    if d.get('words'):
        print('the person says:', str(d['words'])[:1500])
    if folder:
        f = next(os.path.join(folder, q) for q in sorted(os.listdir(folder)) if q.endswith('.vtube.json'))
        with open(f, encoding='utf-8-sig') as h:
            m = json.load(h)
        for p in m['ParameterSettings']:
            if p['Name'] in o:
                p['InputRangeLower'], p['InputRangeUpper'], p['OutputRangeLower'], p['OutputRangeUpper'], p['Smoothing'] = [*o[p['Name']][:4], int(o[p['Name']][4])]
                p['ClampInput'] = p['ClampOutput'] = p['Name'].startswith(CLAMP)
        dump(f, m)
        print('written into', f)


def vtube(E, name, model, keys, motion):
    row = lambda n, i, a, b, o, c, d, s, breath=False: dict(Name=n, Input=i, InputRangeLower=float(a), InputRangeUpper=float(b), OutputRangeLower=float(c), OutputRangeUpper=float(d), ClampInput=n.startswith(CLAMP), ClampOutput=n.startswith(CLAMP),
                                                            UseBlinking=False, UseBreathing=breath, OutputLive2D='Param' + o, Smoothing=int(s))
    own = tracking(E.oc)
    R = [row(*q[:2], *own.get(q[0], (q[2], q[3], q[5], q[6], q[7]))[:2], q[4], *own.get(q[0], (q[2], q[3], q[5], q[6], q[7]))[2:]) for q in ROWS if q[4] in E.params] + [row('Breath', '', 0, 1, 'Breath', 0, 1, 0, True)]
    H = [dict(Name=n, Action=a, File=f, Position=dict(X=0., Y=0., Z=0., Rotation=0.), Triggers=dict(Trigger1=k, Trigger2='', ScreenButton=-1), IsGlobal=True, IsActive=True, StopsOnLastFrame=False, DeactivateAfterKeyUp=False,
              DeactivateAfterSeconds=False, DeactivateAfterSecondsAmount=10., FadeSecondsAmount=.25, OnScreenHotkeyColor=dict(r=1., g=1., b=1., a=1.)) for n, a, f, k in keys]
    return dict(Version=1, Name=name, FileReferences=dict(Icon='icon.jpg', Model=model, IdleAnimation=motion or ''), SavedModelPosition=dict(Position=dict(x=0., y=0., z=0.), Rotation=dict(x=0., y=0., z=0., w=1.), Scale=dict(x=1., y=1., z=1.)),
                ModelPositionMovement=dict(Use=True, X=6, Y=5, Z=6, SmoothingX=10, SmoothingY=10, SmoothingZ=10), PhysicsSettings=dict(Use=True, PhysicsStrength=50, WindStrength=0, DraggingPhysicsStrength=40), ParameterSettings=R, Hotkeys=H,
                HotkeySettings=dict(UseOnScreenHotkeys=False, UseKeyboardHotkeys=True, SendOnScreenHotkeysToPC=True, OnScreenHotkeyAlpha=75))


def write(E, out):
    """all files of the model; `out` is the folder that goes into Live2DModels. -> path of the zip beside it"""
    n = E.oc.name
    os.makedirs(out, exist_ok=True)
    size = E.M.write(os.path.join(out, n + '.moc3'))
    t = []
    for i, a in enumerate(E.T):
        t.append(f'{n}.{E.page}/texture_{i:02d}.png')
        os.makedirs(os.path.dirname(os.path.join(out, t[-1])), exist_ok=True)
        Image.fromarray(a).save(os.path.join(out, t[-1]), compress_level=6)
    dump(f'{out}/{n}.physics3.json', physics(E))
    dump(f'{out}/{n}.cdi3.json', display(E))
    ref, keys = [], []
    for m, k, j in moods(E):
        f = f'{m}.exp3.json'
        dump(f'{out}/{f}', j)
        ref.append(dict(Name=m, File=f))
        keys.append((m, 'ToggleExpression', f, k))
    keys.append(('All expressions off', 'RemoveAllExpressions', '', 'F1'))
    j = idle(E)
    if j:
        dump(f'{out}/Idle.motion3.json', j)
    model = dict(Version=3, FileReferences=dict(Moc=n + '.moc3', Textures=t, Physics=n + '.physics3.json', DisplayInfo=n + '.cdi3.json', Expressions=ref, **(dict(Motions=dict(Idle=[dict(File='Idle.motion3.json')])) if j else {})),
                 Groups=[dict(Target='Parameter', Name='EyeBlink', Ids=['ParamEyeLOpen', 'ParamEyeROpen']), dict(Target='Parameter', Name='LipSync', Ids=['ParamMouthOpenY'])])
    dump(f'{out}/{n}.model3.json', model)
    dump(f'{out}/{n}.vtube.json', vtube(E, E.oc.c.get('title', n), n + '.model3.json', keys, 'Idle.motion3.json' if j else ''))
    print(f'{n}.moc3 {size / 1e6:.1f} MB, textures', ', '.join(f'{os.path.getsize(os.path.join(out, q)) / 1e6:.1f} MB' for q in t), f'; {len(ref)} expressions, {len(physics(E)["PhysicsSettings"])} pendulums')


def icon(E, F, out, size=256):
    u, m = E.oc.unit, E.oc.marks
    c = np.array([E.oc.cx, m['eye'] - .15 * u]) + E.shift
    h = 1.75 * u
    a = F.picture((c[0] - h, c[1] - h, c[0] + h, c[1] + h), 2 * size / (2 * h), bg=(.36, .38, .46))
    Image.fromarray((a.clip(0, 1) * 255 + .5).astype(np.uint8)).resize((size, size), Image.LANCZOS).save(f'{out}/icon.jpg', quality=92)


def pack(out):
    """zip whose only entry is the model folder"""
    f, top = out + '.zip', os.path.basename(out)
    with zipfile.ZipFile(f, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for d, _, l in os.walk(out):
            for q in sorted(l):
                p = os.path.join(d, q)
                z.write(p, os.path.join(top, os.path.relpath(p, out)))
    return f


# ---------------------------------------------------------------------------------------------------- the finished folder, opened again
class Folder:
    """a model folder as VTube Studio opens it: everything is read from the files. shrink: textures are looked at in 1/shrink size"""

    def __init__(s, d, shrink=2):
        f = next(os.path.join(d, q) for q in sorted(os.listdir(d)) if q.endswith('.model3.json'))
        r = read(f)['FileReferences']
        s.dir, s.core = d, Core(os.path.join(d, r['Moc']))
        c, T = s.core, []
        for q in r['Textures']:
            a = Image.open(os.path.join(d, q)).convert('RGBA')
            a = np.asarray(a, np.float32) / 255
            a[..., :3] *= a[..., 3:]
            W = a.shape[0]
            T.append(torch.tensor(a.reshape(W // shrink, shrink, W // shrink, shrink, 4).mean((1, 3)) if shrink > 1 else a).permute(2, 0, 1))
        s.tex = [torch.cat(T, 1)[None].to(D)]
        w = T[0].shape[2]
        n = np.concatenate([[0], np.cumsum(c.points)]).astype(int)
        tri = [t + n[i] for i, t in enumerate(c.tri)]
        s.n = n
        i = lambda a, **k: torch.tensor(np.asarray(a), device=D, **k)
        nt = [len(t) for t in tri]
        one = np.repeat(np.arange(c.n), nt)
        s.L = SimpleNamespace(N=c.n, tri=i(np.concatenate(tri)).long(), tp=i(one), flip=i([not f & DOUBLE for f in c.flags]), cull=torch.zeros(c.n, device=D), clip=i([m[0] if m else -1 for m in c.masks]).long(), over=[],
                              sg0=torch.full((len(one),), -1., device=D), ar0=torch.ones(len(one), device=D), my=torch.zeros(len(one), device=D),
                              uvv=i(np.concatenate([u * w + [0, w * t] for u, t in zip(c.uv, c.texture)]), dtype=torch.float32))

    def picture(s, box, k=1., bg=.75, act=None, **v):
        """what is seen in `box` (canvas px) at parameter values v"""
        P, o, z = s.core.pose(**v)
        P = (torch.tensor(np.concatenate(P), device=D, dtype=torch.float32) - torch.tensor(box[:2], device=D, dtype=torch.float32)) * k + torch.tensor([.0137, .0093], device=D)
        H, W = int(round((box[3] - box[1]) * k)), int(round((box[2] - box[0]) * k))
        b = torch.tensor(np.broadcast_to(np.asarray(bg, np.float32), (3,)).copy(), device=D)[None, :, None, None].expand(1, 3, H, W)
        a = None if act is None else torch.tensor([[q in act for q in s.core.mesh]], device=D)
        im = render(s.L, s.tex, P[None], H, W, z=torch.tensor(z, device=D).long()[None], op=torch.tensor(o, device=D)[None], bg=b, k=k, act=a)[0]
        return im[0].permute(1, 2, 0).cpu().numpy()


def random_values(E, g, still=False):
    """a random pose inside all ranges; swing parameters smaller, brow angles (not in the rig) left out"""
    v = {}
    for n, lo, hi, d, grp, _ in E.params.values():
        if n.endswith('Angle') or n == 'MouthX' or grp == 'Moods':
            continue
        a = g.uniform(lo, hi)
        if grp == 'Swing':
            a *= .6
        if n.endswith('Smile') and g.uniform() < .6 or n in ('MouthU', 'MouthO') and g.uniform() < .7:
            a = 0.
        if n.endswith('Open') and g.uniform() < .4:
            a = 1.
        v[n] = float(a)
    return v


def check(E, F, n=40, seed=3, worst=12):
    """places, opacity and drawing order of the file against the rig at random poses -> worst layers"""
    g, c = np.random.default_rng(seed), F.core
    V = [dict(), *[random_values(E, g) for _ in range(n)]]
    W = {k: np.array([q.get(k, E.params[k][3]) for q in V]) for k in E.params}
    P, o, z = E.own(**W)
    L, R = E.L, E.R.L
    e, eo, inv = np.zeros((len(V), c.n)), np.zeros((len(V), c.n)), []
    for i, v in enumerate(V):
        Q, b, r = c.pose(**v)
        for m, name in enumerate(E.names):
            j = R.ix[name]
            u = E.use[name] - int(L.vo[L.ix[name]]) + int(R.vo[j])
            d = np.linalg.norm(Q[m] - E.shift - P[i, u], axis=1)
            e[i, m] = d.max() if o[i, j] > .02 else 0
            eo[i, m] = abs(b[m] - o[i, j])
        see = np.nonzero(o[i] > .02)[0]
        a, h = np.array([r[E.no[R.names[k]]] for k in see]), z[i][see]
        q = np.argsort(h)
        inv.append(int((np.diff(a[q]) < 0).sum()))
    print(f'file against rig, rest: {e[0].max():.2f} px, opacity {eo[0].max():.3f}; {n} random poses: median of the worst vertex per layer {np.median(e[1:][e[1:] > 0]):.2f} px, 95% {np.quantile(e[1:][e[1:] > 0], .95):.2f}, most {e.max():.2f}; '
          f'opacity most {eo.max():.2f}; neighbours in wrong order {max(inv)}')
    k = np.argsort(-e.max(0))[:worst]
    print('  largest:', ', '.join(f'{E.names[m]} {e[:, m].max():.1f}' for m in k), '| opacity:', ', '.join(f'{E.names[m]} {eo[:, m].max():.2f}' for m in np.argsort(-eo.max(0))[:6]))
    return e, eo, V


def beside(E, F, L, R, O, file, k=None):
    """file (left) and rig (right) at the same values, face close up: numbers hide a mouth that sits wrong on a turned face"""
    from . import build
    from .picture import imwrite
    oc, u, o = E.oc, E.u, []
    a = [dict(AngleX=x, **m) for x, m in ((-14, {}), (14, {}), (-20, dict(MouthOpenY=.6)), (20, dict(MouthOpenY=.6)), (-29, {}), (29, {}), (-20, dict(EyeLOpen=0, EyeROpen=0, MouthForm=1)), (20, dict(EyeLOpen=0, EyeROpen=0, MouthForm=1)),
                                          (-26, dict(MouthOpenY=1, AngleY=-15)), (26, dict(MouthOpenY=1, AngleY=15)), (-10, dict(EyeBallX=-1, EyeBallY=1, MouthU=1)), (10, dict(EyeBallX=1, EyeBallY=-1, MouthO=1)))]
    b = np.array([oc.cx - 1.6 * u, oc.marks['eye'] - .7 * u, oc.cx + 1.6 * u, oc.marks['chin'] + .5 * u])
    k = k or 200 / u
    for v in a:
        v = {n: q for n, q in {**v, 'BodyAngleX': v['AngleX'] / 3}.items() if n in E.params}
        t, r = E.controls('l', **v), E.controls('r', **v)
        c = {n: float(q[0]) for n, q in {**t, 'EyeR': r['EyeR']}.items() if q.ndim == 1}
        o += [build.label(F.picture(b + np.tile(E.shift, 2), k, **v), 'file ' + ' '.join(f'{n} {q:g}' for n, q in v.items() if n != 'BodyAngleX')), build.label(build.shot(L, R, O, b.tolist(), k, .75, **c), 'rig')]
    imwrite(file, build.sheet(o, 4))
    print('look at', file)


def make(oc, P, L, R, O, out=None):
    """everything: build, write, open again, compare, icon, zip"""
    out = out or oc.at(os.path.join('Live2D', oc.name))
    E = Exporter(oc, P, L, R, O)
    E.build()
    write(E, out)
    F = None
    if core_file():
        F = Folder(out)
        check(E, F)
        icon(E, F, out)
        beside(E, F, L, R, O, os.path.join(os.path.dirname(os.path.abspath(out)), f'{oc.name} file beside rig.png'))
    else:
        print('no Cubism Core on this computer: the file was not tested and has no icon')
    return E, F, out, pack(out)
