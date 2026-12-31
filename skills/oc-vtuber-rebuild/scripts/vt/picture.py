"""Pictures: reading, enlarging, cutting the background away, numbered grids for looking at places."""
import glob, os
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from .config import SKILL
from .render import D

_net = {}


def imread(f):
    """RGBA float 0..1, any path"""
    a = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(f)
    a = a.astype(np.float32) / (65535 if a.dtype == np.uint16 else 255)
    a = np.repeat(a[..., None], 3, 2) if a.ndim == 2 else a
    a = np.concatenate([a[..., :3][..., ::-1], a[..., 3:] if a.shape[2] == 4 else np.ones_like(a[..., :1])], 2)
    return a


def imwrite(f, a):
    os.makedirs(os.path.dirname(os.path.abspath(f)), exist_ok=True)
    a = np.asarray(a)
    a = (a.clip(0, 1) * 255 + .5).astype(np.uint8) if a.dtype != np.uint8 else a
    if a.ndim == 3:
        a = np.concatenate([a[..., :3][..., ::-1], a[..., 3:]], 2)
    ok, b = cv2.imencode(os.path.splitext(f)[1], a, [cv2.IMWRITE_PNG_COMPRESSION, 4])
    b.tofile(f)


def find_model(name='RealESRGAN*x4*'):
    """an enlarging model on this computer: VT_UPSCALER, <project>/.tools/models, ComfyUI's upscale_models"""
    if os.environ.get('VT_UPSCALER'):
        return os.environ['VT_UPSCALER']
    places = []
    for here in (os.getcwd(), SKILL):                             # folders above the working folder and above this skill
        while True:
            places += [os.path.join(here, '.tools', 'models'), os.path.join(here, 'models', 'upscale_models')]
            if os.path.dirname(here) == here:
                break
            here = os.path.dirname(here)
    places += glob.glob('?:/*/*/ComfyUI/models/upscale_models') + glob.glob('?:/ComfyUI/models/upscale_models')
    for p in places:
        for e in ('safetensors', 'pth'):
            q = sorted(glob.glob(os.path.join(p, f'{name}.{e}')), key=lambda v: 'anime' not in v.lower())
            if q:
                return q[0]
    return None


def enlarge(a, k=4, model=None, tile=384, pad=16):
    """RGB(A) float picture -> k times larger. Line art keeps sharp lines with a Real-ESRGAN type model; without one Lanczos is used."""
    a = np.asarray(a, np.float32)
    rgb, al = a[..., :3], a[..., 3] if a.shape[2] == 4 else None
    f = model or find_model()
    if f is not None and f not in _net:
        try:
            import spandrel, safetensors                             # noqa: F401
        except ImportError:
            print('enlarging model found, but the packages spandrel and safetensors are missing (references/separation.md)')
            f = None
    if f is None:
        print('no enlarging model used (references/separation.md): plain Lanczos, lines stay softer')
        o = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_LANCZOS4).clip(0, 1)
    else:
        if f not in _net:
            from spandrel import ModelLoader
            from safetensors.torch import load_file
            sd = load_file(f) if f.endswith('safetensors') else torch.load(f, map_location='cpu', weights_only=True)
            m = ModelLoader().load_from_state_dict(sd.get('params_ema', sd.get('params', sd)))
            m = m.model.to(D).eval()
            _net[f] = m.half() if D == 'cuda' else m
        m = _net[f]
        dt = next(m.parameters()).dtype
        t = F.pad(torch.tensor(rgb).permute(2, 0, 1)[None], (pad,) * 4, mode='replicate')
        H, W = rgb.shape[:2]
        o = np.zeros((H * 4, W * 4, 3), np.float32)
        with torch.no_grad():
            for y in range(0, H, tile):
                for x in range(0, W, tile):
                    h, w = min(tile, H - y), min(tile, W - x)
                    q = m(t[:, :, y:y + h + 2 * pad, x:x + w + 2 * pad].to(D, dt)).float().clamp(0, 1)[0, :, pad * 4:(pad + h) * 4, pad * 4:(pad + w) * 4]
                    o[y * 4:(y + h) * 4, x * 4:(x + w) * 4] = q.permute(1, 2, 0).cpu().numpy()
        if k != 4:
            o = cv2.resize(o, (W * k, H * k), interpolation=cv2.INTER_AREA if k < 4 else cv2.INTER_CUBIC).clip(0, 1)
        # the model must not shift colours: its low frequencies are replaced by those of the source
        lo = lambda q: cv2.GaussianBlur(q, (0, 0), 3 * k)
        o = (o + lo(cv2.resize(rgb, (W * k, H * k), interpolation=cv2.INTER_CUBIC)) - lo(o)).clip(0, 1)
    if al is None:
        return o
    return np.concatenate([o, cv2.resize(al, (o.shape[1], o.shape[0]), interpolation=cv2.INTER_CUBIC).clip(0, 1)[..., None]], 2)


def cutout(a, tol=.035, soft=.10, haze=.14, k=1, holes=(), above=0.):
    """picture on a plain background -> straight alpha. The background is what is reachable from the border; colours at the edge
    are freed of the background colour. Holes inside the figure (between arm and body) count when they show the same plain colour.
    holes: points (px of this picture) in gaps that must be free although their colour is not quite that of the background.
    above: down to this height (share of the picture) only the given points count as holes: eye whites and teeth have the colour of a white ground.
    haze: faint specks and halos up to this difference are removed when they are thin (3 px). k: texels per px of the picture."""
    from scipy import ndimage as nd
    a = np.asarray(a, np.float32)
    if a.shape[2] == 4 and a[..., 3].min() < .5:
        return a
    rgb = a[..., :3]
    H, W = rgb.shape[:2]
    b = np.concatenate([rgb[:3].reshape(-1, 3), rgb[-3:].reshape(-1, 3), rgb[:, :3].reshape(-1, 3), rgb[:, -3:].reshape(-1, 3)])
    bg = np.median(b, 0)
    d = np.abs(rgb - bg).max(2)
    near = (d < tol).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(near, connectivity=4)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    big = st[:, cv2.CC_STAT_AREA] > .00025 * H * W
    out = np.isin(lab, edge) & (near > 0)
    for i in np.nonzero(big)[0]:
        if i and i not in edge:                                    # a large hole of the pure background colour
            m = lab == i
            if st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT] / 2 < above * H:
                continue
            if np.abs(rgb[m] - bg).max(1).mean() < tol * .35:
                out |= m
    if len(holes):
        n, lab = cv2.connectedComponents(((d < .2) & ~out).astype(np.uint8), connectivity=4)
        for x, y in holes:
            q = lab[int(np.clip(y, 0, H - 1)), int(np.clip(x, 0, W - 1))]
            if q:
                out |= lab == q
            elif not out[int(np.clip(y, 0, H - 1)), int(np.clip(x, 0, W - 1))]:
                print(f'no background colour at hole {x / k:.0f},{y / k:.0f}')
    # thin faint stuff that touches the background, then crumbs far from the figure
    f = (~out & (d < haze)).astype(np.uint8)
    n, lab = cv2.connectedComponents(f, connectivity=8)
    t = nd.maximum(cv2.distanceTransform(f, cv2.DIST_L2, 5), lab, np.arange(n))
    touch = np.zeros(n, bool)
    touch[np.unique(lab[cv2.dilate(out.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0])] = True
    drop = touch & (t < 3 * k)
    drop[0] = False
    out |= drop[lab]
    n, lab, st, _ = cv2.connectedComponentsWithStats((~out).astype(np.uint8), connectivity=8)
    small = st[:, cv2.CC_STAT_AREA] < max(60 * k * k, .0004 * st[1:, cv2.CC_STAT_AREA].max() if n > 1 else 0)
    small[0] = False
    out |= small[lab]
    r = 1.6 * k
    dist = cv2.distanceTransform((~out).astype(np.uint8), cv2.DIST_L2, 5)
    al = np.where(out, 0., np.where(dist < r, np.clip(d / max(soft, 1e-3), 0, 1), 1.)).astype(np.float32)
    # an edge drawn dark on light: cover = darkness compared with the line just inside
    ins = dist >= r
    if ins.any():
        _, (iy, ix) = nd.distance_transform_edt(~ins, return_indices=True)
        c = rgb[iy, ix]
        v = c - bg
        full = np.clip(((rgb - bg) * v).sum(-1) / np.maximum((v * v).sum(-1), 1e-3), 0, 1)
        al = np.where((dist < r) & ~out, np.where(np.abs(v).max(-1) > .3, full, al), al)
        col = np.where((al < .97)[..., None], c, rgb)
    else:
        col = rgb
    return np.concatenate([col, al[..., None].astype(np.float32)], 2)


def punch(a, holes, tol=.16):
    """gaps of a picture whose background is free already, but where a piece of the old background was left between two parts: the plain area
    around every point becomes free, its edge is freed of the background colour"""
    a = np.asarray(a, np.float32).copy()
    H, W = a.shape[:2]
    for x, y in holes:
        x, y = int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1))
        if a[y, x, 3] < .5:
            continue
        bg = np.median(a[max(0, y - 2):y + 3, max(0, x - 2):x + 3, :3].reshape(-1, 3), 0)
        d = np.abs(a[..., :3] - bg).max(2)
        lab = cv2.connectedComponents(((d < tol) & (a[..., 3] > .5)).astype(np.uint8), connectivity=4)[1]
        m = lab == lab[y, x]
        if lab[y, x] == 0 or m.sum() > .02 * H * W:
            print(f'hole at {x},{y}: no plain area there')
            continue
        z = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
        rim, dark = (z > 0) & (z <= 6), (z > 6) & (z < 12)
        c = np.median(a[..., :3][dark], 0) if dark.any() else np.zeros(3)
        v = c - bg
        f = np.clip(((a[..., :3] - bg) * v).sum(-1) / max(float((v * v).sum()), 1e-3), 0, 1)
        a[..., 3] = np.where(m, 0, np.where(rim, np.minimum(a[..., 3], f), a[..., 3]))
        a[..., :3] = np.where((rim & (f < .97))[..., None] | m[..., None], c, a[..., :3])
    return a


def over(a, bg=1.):
    a = np.asarray(a)
    return a[..., :3] * a[..., 3:] + np.asarray(bg) * (1 - a[..., 3:])


def grid(a, box, k=1., step=20, scale=1., text=True, bg=(.75, .75, .75), color=(0., .35, 1.)):
    """area `box` (canonical px) of a picture that has `scale` px per canonical px, shown k px per canonical px with numbered lines"""
    x0, y0, x1, y1 = box
    a = np.asarray(a, np.float32)
    X0, Y0, X1, Y1 = [int(round(v * scale)) for v in box]
    p = np.zeros((Y1 - Y0, X1 - X0, a.shape[2]), np.float32)
    ys, xs = max(0, Y0), max(0, X0)
    q = a[ys:max(ys, Y1), xs:max(xs, X1)]
    p[ys - Y0:ys - Y0 + q.shape[0], xs - X0:xs - X0 + q.shape[1]] = q
    p = over(p, np.array(bg)) if p.shape[2] == 4 else p
    p = cv2.resize(p, (int((x1 - x0) * k), int((y1 - y0) * k)), interpolation=cv2.INTER_AREA if k < scale else cv2.INTER_CUBIC)
    p = (p.clip(0, 1) * 255 + .5).astype(np.uint8).copy()
    c8 = tuple(int(v * 255) for v in color)
    if step:
        for axis, (lo, hi) in enumerate(((x0, x1), (y0, y1))):
            for v in range(int(np.ceil(lo / step) * step), int(hi) + 1, step):
                u = int((v - lo) * k)
                q = p[:, u:u + 1] if axis == 0 else p[u:u + 1]
                q[:] = (q * .6 + np.array(c8) * .4).astype(np.uint8)
                if text:
                    at = (u + 2, 11) if axis == 0 else (2, u - 2)
                    cv2.putText(p, str(v), at, 0, .4, (255, 255, 255), 3, cv2.LINE_AA)
                    cv2.putText(p, str(v), at, 0, .4, c8, 1, cv2.LINE_AA)
    return p
