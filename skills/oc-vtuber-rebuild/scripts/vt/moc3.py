"""Live2D model files (.moc3): a writer, and the official Cubism Core as reader, to check what was written.

The file is a head of 64 bytes, a table of 160 offsets and then plain arrays in a fixed order (TABLE), each on a 64 byte border. An object
(mesh, warp, rotation) has keyforms on a grid of parameter keys; the runtime mixes the 2^n corners of the grid cell linearly.

    m = Moc(w, h, origin, ppu)                             canvas in px, y down
    m.param('ParamAngleX', -30, 30, 0)
    axes = [('ParamAngleX', [-30, 0, 30]), ('ParamAngleY', [-30, 0, 30])]
    r = m.rotation('HeadRoll', -1, axes, angle, origin)    arrays of shape (3, 3) and (3, 3, 2): one number per grid point
    w = m.warp('Eye', r, axes, cols, rows, points)         (3, 3, (rows + 1) * (cols + 1), 2)
    m.mesh('Lash', w, axes, points, uv, tri, ...)          (3, 3, vertices, 2)
    m.write('x.moc3')

Children of a warp have places from 0 to 1 in its lattice, children of a rotation are px / ppu from its origin, everything else px / ppu
from the canvas origin. `local()` and `Moc.world()` do that arithmetic.

The Core is part of every VTube Studio installation. It belongs to Live2D Inc.: it is only loaded from there, never copied into a model or a skill."""
import ctypes as C
import os, struct
import numpy as np

# name of the array: type (r = room for the runtime, s = name of 64 bytes, i, f, h, b), one line per counter of the file
TABLE = [
    ('part', 'run:r id:s band:i begin:i count:i visible:i enable:i parent:i'),
    ('deformer', 'run:r id:s band:i visible:i enable:i part:i parent:i kind:i index:i'),
    ('warp', 'band:i begin:i count:i points:i rows:i cols:i'),
    ('rotation', 'band:i begin:i count:i base:f'),
    ('mesh', 'run:r run1:r run2:r run3:r id:s band:i begin:i count:i visible:i enable:i part:i parent:i texture:i flags:b points:i uv:i tri:i indices:i mask:i masks:i'),
    ('param', 'run:r id:s max:f min:f default:f repeat:i decimals:i bind:i binds:i'),
    ('partkey', 'order:f'),
    ('warpkey', 'opacity:f pos:i'),
    ('rotationkey', 'opacity:f angle:f x:f y:f scale:f flipx:i flipy:i'),
    ('meshkey', 'opacity:f order:f pos:i'),
    ('pos', 'xy:f'),
    ('axis', 'bind:i'),
    ('band', 'begin:i count:i'),
    ('bind', 'begin:i count:i'),
    ('key', 'value:f'),
    ('uv', 'xy:f'),
    ('tri', 'index:h'),
    ('mask', 'mesh:i'),
    ('group', 'begin:i count:i total:i max:i min:i'),
    ('object', 'kind:i index:i group:i'),
    ('glue', 'run:r id:s band:i begin:i count:i a:i b:i info:i infos:i'),
    ('glueinfo', 'weight:f index:h'),
    ('gluekey', 'power:f'),
]
TYPE = dict(i='<i4', f='<f4', h='<i2', b='u1')
DOUBLE, INVERT = 4, 8                                               # flags of a mesh: both sides are drawn; its masks cut away instead of keep


def local(p, box):
    """px -> 0..1 inside a warp whose lattice covers box = (x0, y0, x1, y1) at rest"""
    b = np.asarray(box, np.float64)
    return (np.asarray(p, np.float64) - b[:2]) / (b[2:] - b[:2])


def lattice(box, cols, rows):
    """places of the lattice points in px, row by row"""
    x0, y0, x1, y1 = box
    return np.stack(np.meshgrid(np.linspace(x0, x1, cols + 1), np.linspace(y0, y1, rows + 1)), -1).reshape(-1, 2)


class Moc:
    def __init__(s, w, h, origin, ppu, version=3):
        s.canvas, s.version = (float(ppu), float(origin[0]), float(origin[1]), float(w), float(h)), version
        s.origin, s.ppu = np.asarray(origin, np.float64), float(ppu)
        s.t = {g: {c.split(':')[0]: [] for c in cols.split()} for g, cols in TABLE}
        s.params, s.binds, s.bands, s.n = {}, {}, {}, dict(pos=0, uv=0, tri=0)
        s.ids = {}

    # ---- pieces
    def world(s, p):
        return (np.asarray(p, np.float64) - s.origin) / s.ppu

    def _row(s, g, **k):
        t = s.t[g]
        for c in t:
            if not c.startswith('run'):
                t[c].append(k[c])
        return len(t[next(c for c in t if not c.startswith('run'))]) - 1

    def _data(s, g, a, dt):
        i = s.n[g]
        a = np.ascontiguousarray(a, dt).ravel()
        s.t[g][{'pos': 'xy', 'uv': 'xy', 'tri': 'index'}[g]].append(a)
        s.n[g] += a.size
        return i

    def _name(s, n):
        if len(n.encode()) > 63 or n in s.ids:
            raise ValueError(f'{n}: names have at most 63 bytes and are used once')
        s.ids[n] = 1

    def param(s, n, lo, hi, default=0., decimals=2):
        s._name(n)
        s.params[n] = len(s.params)
        s.binds[n] = []
        s._row('param', id=n, max=hi, min=lo, default=default, repeat=0, decimals=decimals, bind=0, binds=0)

    def _band(s, axes):
        """grid of an object; the array axes run slow to fast, the file wants the fastest first"""
        q = []
        for n, k in reversed(axes):
            k = tuple(round(float(v), 5) for v in k)
            if any(b <= a for a, b in zip(k, k[1:])):
                raise ValueError(f'{n}: keys must grow {k}')
            if k not in s.binds[n]:
                s.binds[n].append(k)
            q.append((n, k))
        return s.bands.setdefault(tuple(q), len(s.bands))

    def _grid(s, axes):
        return tuple(len(k) for _, k in axes)

    def part(s, n, parent=-1):
        s._name(n)
        i = s._row('part', id=n, band=s._band([]), begin=len(s.t['partkey']['order']), count=1, visible=1, enable=1, parent=parent)
        s._row('partkey', order=500.)
        return i

    def _deformer(s, n, parent, band, kind, index, part):
        s._name(n)
        return s._row('deformer', id=n, band=band, visible=1, enable=1, part=part, parent=parent, kind=kind, index=index)

    def warp(s, n, parent, axes, cols, rows, points, opacity=None, part=0):
        """points: grid + ((rows + 1) * (cols + 1), 2) in the space of the parent -> index for `parent` of others"""
        g, b, m = s._grid(axes), s._band(axes), (rows + 1) * (cols + 1)
        k = int(np.prod(g))
        points = np.asarray(points, np.float64).reshape(k, m, 2)
        o = np.ones(k) if opacity is None else np.broadcast_to(opacity, g).ravel()
        i = s._row('warp', band=b, begin=len(s.t['warpkey']['pos']), count=k, points=m, rows=rows, cols=cols)
        for a, p in zip(o, points):
            s._row('warpkey', opacity=float(a), pos=s._data('pos', p, '<f4'))
        return s._deformer(n, parent, b, 0, i, part)

    def rotation(s, n, parent, axes, angle, origin, scale=1., opacity=None, part=0):
        """angle in degrees, positive turns clockwise on the screen; origin in the space of the parent"""
        g, b = s._grid(axes), s._band(axes)
        k = int(np.prod(g))
        a, o = np.broadcast_to(angle, g).ravel(), np.asarray(origin, np.float64).reshape(k, 2)
        c, w = np.broadcast_to(scale, g).ravel(), np.ones(k) if opacity is None else np.broadcast_to(opacity, g).ravel()
        i = s._row('rotation', band=b, begin=len(s.t['rotationkey']['angle']), count=k, base=0.)
        for q in range(k):
            s._row('rotationkey', opacity=float(w[q]), angle=float(a[q]), x=float(o[q, 0]), y=float(o[q, 1]), scale=float(c[q]), flipx=0, flipy=0)
        return s._deformer(n, parent, b, 1, i, part)

    def mesh(s, n, parent, axes, points, uv, tri, texture=0, opacity=1., order=500., masks=(), flags=DOUBLE, part=0):
        """points: grid + (vertices, 2) in the space of the parent; uv 0..1 from the upper left corner; masks: indices of other meshes.
        A mesh without DOUBLE is seen from its front only: triangles that run clockwise on the screen here (the runtime turns the direction round
        while loading and then draws what runs counterclockwise)"""
        s._name(n)
        g, b, uv = s._grid(axes), s._band(axes), np.asarray(uv, np.float64)
        k = int(np.prod(g))
        points = np.asarray(points, np.float64).reshape(k, len(uv), 2)
        o, d = np.broadcast_to(opacity, g).ravel(), np.broadcast_to(order, g).ravel()
        tri = np.asarray(tri).ravel()
        if len(uv) > 32767:
            raise ValueError(f'{n}: too many vertices')
        m = len(s.t['mask']['mesh'])
        s.t['mask']['mesh'] += [int(q) for q in masks]
        i = s._row('mesh', id=n, band=b, begin=len(s.t['meshkey']['pos']), count=k, visible=1, enable=1, part=part, parent=parent, texture=texture, flags=flags, points=len(uv),
                   uv=s._data('uv', uv, '<f4'), tri=s._data('tri', tri, '<i2'), indices=len(tri), mask=m if len(masks) else 0, masks=len(masks))
        for a, r, p in zip(o, d, points):
            s._row('meshkey', opacity=float(a), order=float(r), pos=s._data('pos', p, '<f4'))
        return i

    # ---- file
    def bytes(s):
        t = {g: {c: list(v) for c, v in a.items()} for g, a in s.t.items()}
        at = {}
        for n in s.params:                                          # all key lists of one parameter lie next to each other
            t['param']['bind'][s.params[n]] = len(at)
            t['param']['binds'][s.params[n]] = len(s.binds[n])
            for k in s.binds[n]:
                at[n, k] = len(at)
                t['bind']['begin'].append(len(t['key']['value']))
                t['bind']['count'].append(len(k))
                t['key']['value'] += k
        for q in s.bands:
            t['band']['begin'].append(len(t['axis']['bind']))
            t['band']['count'].append(len(q))
            t['axis']['bind'] += [at[v] for v in q]
        n = len(t['mesh']['id'])
        o = np.asarray(t['meshkey']['order'] or [0.])
        lo, hi = int(np.floor(o.min())), int(np.ceil(o.max()))
        for c, v in dict(begin=0, count=n, total=n, max=hi, min=lo).items():
            t['group'][c] = [v]
        t['object'] = dict(kind=[0] * n, index=list(range(n)), group=[-1] * n)
        out, off, count = bytearray(), [], []
        for g, cols in TABLE:
            c = [q for q in t[g] if not q.startswith('run')][0]
            count.append(s.n[g] if g in s.n else len(t[g][c]))
        out += np.asarray(count + [0] * (32 - len(count)), '<i4').tobytes()
        off.append(0)
        off.append(len(out))
        out += struct.pack('<5f', *s.canvas) + b'\0' * 44
        pad = lambda: out.extend(b'\0' * (-(len(out)) % 64))
        for k, (g, cols) in enumerate(TABLE):
            for q in cols.split():
                c, y = q.split(':')
                if y != 's':
                    pad()
                off.append(len(out))
                if y == 'r':
                    out += b'\0' * (8 * count[k])
                elif y == 's':
                    for v in t[g][c]:
                        out += v.encode().ljust(64, b'\0')
                elif g in s.n:
                    for a in t[g][c]:
                        out += a.tobytes()
                else:
                    out += np.asarray(t[g][c], TYPE[y]).tobytes()
        if s.version >= 2:                                          # from 3.3 on: warps mix the four corners of a cell instead of two triangles
            pad()
            off.append(len(out))
            out += np.ones(len(t['warp']['band']), '<i4').tobytes()
        pad()
        head = (b'MOC3' + bytes([s.version, 0])).ljust(64, b'\0')
        base = 1984
        return head + np.asarray([v + base for v in off] + [0] * (160 - len(off)), '<u4').tobytes() + b'\0' * (base - 64 - 640) + bytes(out)

    def write(s, f):
        b = s.bytes()
        with open(f, 'wb') as h:
            h.write(b)
        return len(b)


# ---------------------------------------------------------------------------------------------------- the official runtime
def core_file():
    """Live2DCubismCore.dll of a VTube Studio installation, or the file named by CUBISM_CORE; None when there is none"""
    f = os.environ.get('CUBISM_CORE')
    if f:
        return f if os.path.exists(f) else None
    tail = 'steamapps/common/VTube Studio/VTube Studio_Data/Plugins/x86_64/Live2DCubismCore.dll'
    roots = []
    try:
        import winreg
        for h, k, v in ((winreg.HKEY_CURRENT_USER, r'Software\Valve\Steam', 'SteamPath'), (winreg.HKEY_LOCAL_MACHINE, r'SOFTWARE\WOW6432Node\Valve\Steam', 'InstallPath')):
            try:
                roots.append(winreg.QueryValueEx(winreg.OpenKey(h, k), v)[0])
            except OSError:
                pass
    except ImportError:
        pass
    for r in list(roots):
        g = os.path.join(r, 'steamapps', 'libraryfolders.vdf')
        if os.path.exists(g):
            with open(g, encoding='utf8', errors='replace') as h:
                roots += [l.split('"')[3].replace('\\\\', '/') for l in h if '"path"' in l]
    return next((os.path.join(r, tail) for r in roots if os.path.exists(os.path.join(r, tail))), None)


class Core:
    """a .moc3 file loaded by the official runtime, exactly as VTube Studio does"""

    def __init__(s, moc, dll=None):
        dll = dll or core_file()
        if not dll:
            raise SystemExit('no Cubism Core found: install VTube Studio (free) or set CUBISM_CORE to the path of Live2DCubismCore.dll')
        d = s.d = C.CDLL(dll)
        b = moc if isinstance(moc, (bytes, bytearray)) else open(moc, 'rb').read()
        P, U, I = C.c_void_p, C.c_uint32, C.c_int

        def fn(n, r, *a):
            f = getattr(d, 'csm' + n)
            f.restype, f.argtypes = r, a
            return f
        s.version = fn('GetVersion', U)()

        def room(n, al):
            m = C.create_string_buffer(n + al)
            return m, (C.addressof(m) + al - 1) // al * al
        s._a, p = room(len(b), 64)
        C.memmove(p, bytes(b), len(b))
        if not fn('HasMocConsistency', I, P, U)(p, len(b)):
            raise ValueError('the Cubism Core says that this .moc3 file is damaged')
        moc_ = fn('ReviveMocInPlace', P, P, U)(p, len(b))
        n = fn('GetSizeofModel', U, P)(moc_)
        s._b, q = room(n, 16)
        s.m = m = fn('InitializeModelInPlace', P, P, P, U)(moc_, q, n)
        if not m:
            raise ValueError('the Cubism Core cannot start this model')
        get = lambda n, r: fn('Get' + n, r, P)(m)
        arr = lambda p, *n: np.ctypeslib.as_array(p, shape=n) if n[0] else np.zeros(n)
        F, J, S = C.POINTER(C.c_float), C.POINTER(I), C.POINTER(C.c_char_p)
        k = get('ParameterCount', I)
        v = get('ParameterIds', S)
        s.names = [v[i].decode() for i in range(k)]
        s.value, s.lo, s.hi, s.default = [arr(get('Parameter' + q, F), k) for q in ('Values', 'MinimumValues', 'MaximumValues', 'DefaultValues')]
        s.ix = {q: i for i, q in enumerate(s.names)}
        k = s.n = get('DrawableCount', I)
        v = get('DrawableIds', S)
        s.mesh = [v[i].decode() for i in range(k)]
        s.points = arr(get('DrawableVertexCounts', J), k)
        s.p = get('DrawableVertexPositions', C.POINTER(F))
        s._op, s._ro, s._do = get('DrawableOpacities', F), get('DrawableRenderOrders', J), get('DrawableDrawOrders', J)
        s.flags = arr(get('DrawableConstantFlags', C.POINTER(C.c_ubyte)), k)
        s._dy = get('DrawableDynamicFlags', C.POINTER(C.c_ubyte))
        s.texture = arr(get('DrawableTextureIndices', J), k)
        ni, ii = get('DrawableIndexCounts', J), get('DrawableIndices', C.POINTER(C.POINTER(C.c_ushort)))
        s.tri = [arr(ii[i], ni[i]).reshape(-1, 3).astype(int) for i in range(k)]
        uv = get('DrawableVertexUvs', C.POINTER(F))
        s.uv = [arr(uv[i], s.points[i], 2) * [1, -1] + [0, 1] for i in range(k)]
        nm, mm = get('DrawableMaskCounts', J), get('DrawableMasks', C.POINTER(J))
        s.masks = [[mm[i][j] for j in range(nm[i])] for i in range(k)]
        w, o, u = (C.c_float * 2)(), (C.c_float * 2)(), C.c_float()
        fn('ReadCanvasInfo', None, P, P, P, P)(m, w, o, C.byref(u))
        s.size, s.origin, s.ppu = tuple(w), np.array(o), u.value
        s._up = fn('UpdateModel', None, P)

    def pose(s, **v):
        """values by name (with or without "Param"), everything else at rest -> list of places in px (y down), opacities, drawing order"""
        s.value[:] = s.default
        for n, a in v.items():
            s.value[s.ix[n if n in s.ix else 'Param' + n]] = a
        s._up(s.m)
        P = [np.ctypeslib.as_array(s.p[i], shape=(s.points[i], 2)) * [s.ppu, -s.ppu] + s.origin for i in range(s.n)]
        return P, np.ctypeslib.as_array(s._op, shape=(s.n,)).copy(), np.ctypeslib.as_array(s._ro, shape=(s.n,)).copy()
