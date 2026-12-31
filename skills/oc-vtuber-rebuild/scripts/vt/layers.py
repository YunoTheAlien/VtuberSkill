"""Paint for what other parts cover, taken from the layers of a decomposition model (see references/layer-model.md).

oc.json: "layers": {"neutral": {"dir": "art/layers/neutral", "x": 245, "y": 0, "size": 400}, "045": {...}}
A folder holds one RGBA picture per layer ("head", "neck", "neckwear", "back hair", ...). All of them have the same frame: a square of
`size` canonical px whose upper left corner is x, y in the picture they were made from. Without this entry, or for a layer that is not
there, everything works as before: hidden areas are continued from the visible paint.

below() makes a second picture for one layer: the original wherever the parts of this layer are seen, the paint of the layer model where
something covers them, nothing where the original shows that nothing of them is there. Its colours take over the tone of the original.
The parts are then cut from that picture with the same strokes. So a face is cut without hair on it: whole jaw line, whole brow, and the shadow
of the hair becomes one closed layer that is still there when the hair swings away."""
import os
import numpy as np
import cv2

LAYER = dict(face='head', hairshade='head', white='head', iris='head', shine='head', lash='head', lashlow='head', crease='head', brow='head', mark='head',
             mouth='head', lipshade='head', nose='head', noseline='head', animalear='head', neck='neck', choker='neckwear')
NEW = ('face', 'hairshade', 'crease', 'brow', 'mark', 'animalear', 'neck', 'choker')       # the others are cut from the original: nothing covers them


def layer_of(oc, n, c):
    """name of the layer a part belongs to"""
    if c.get('trace') or c.get('on') or c.get('draw') or c.get('drawn') or c.get('from'):
        return None
    return c.get('layer', LAYER.get(oc[n]['role']))


def picture(C, q):
    """a layer on the grid of the cutter C, straight colours, or None"""
    from .picture import imread
    t = C.oc.c.get('layers', {}).get(C.view or 'neutral')
    f = t and C.oc.at(os.path.join(t['dir'], q + '.png'))
    if not f or not os.path.exists(f):
        return None
    a, k = imread(f).astype(np.float32), C.k
    r = a.shape[0] / float(t['size'])                               # texels of the layer per canonical px
    p = np.dstack([a[..., :3] * a[..., 3:], a[..., 3:]])
    M = np.float32([[r / k, 0, (.5 / k + C.o[0] - t['x']) * r - .5], [0, r / k, (.5 / k + C.o[1] - t['y']) * r - .5]])
    p = cv2.warpAffine(p, M, (C.W, C.H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)).clip(0, 1)
    return np.dstack([(p[..., :3] / np.maximum(p[..., 3:], 1e-3)).clip(0, 1), p[..., 3]])


def below(C, q, margin=1.4):
    """a cutter for the parts of layer q alone, or None when there is no such layer or no such part. C: labelled cutter of the whole picture"""
    from .cut import Cutter, grow, disc
    from .finish import soft
    oc, k = C.oc, C.k
    names = [n for n, c in C.spec.items() if layer_of(oc, n, c) == q]
    marked = [n for n in C.seeds if n not in C.spec and layer_of(oc, n, {}) == q]      # features of a side picture that are not cut there
    if not any(oc[n]['role'] in NEW or C.spec[n].get('layer') for n in names):
        return None
    L = picture(C, q)
    if L is None or not (L[..., 3] > .5).any():
        return None
    ids = [C.rank[n] + 1 for n in names + marked]
    mine = np.isin(C.lab, ids)
    thin = mine & ~grow(L[..., 3] > .5, k)                          # threads of a neighbour's line that the flood took
    mine &= ~thin | (cv2.morphologyEx(thin.astype(np.uint8), cv2.MORPH_OPEN, disc(int(1.2 * k))) > 0)
    cover = (C.lab > min(ids)) & ~np.isin(C.lab, ids)
    d = cv2.distanceTransform((~cover).astype(np.uint8), cv2.DIST_L2, 5) / k
    w = np.clip((d - margin) / .5, 0, 1) * mine                     # beside a covering part the original has its line and its soft edge
    al = C.a[..., 3]
    m = (w > .9) & (L[..., 3] > .95) & (C.line < .3) & (al > .95)
    rgb = L[..., :3]
    if m.sum() > 200:
        e = C.a[..., :3] - rgb
        rgb = (rgb + soft(np.where(m[..., None], e, 0), m, (4 * k, 14 * k), np.median(e[m], 0)).clip(-.12, .12)).clip(0, 1)
    la = L[..., 3] * cv2.GaussianBlur(grow(mine | cover, .4 * k).astype(np.float32), (0, 0), .25 * k)     # where the original shows something else there is nothing of it
    orig, w = w > .9, w[..., None]
    p = np.dstack([C.a[..., :3] * al[..., None], al]) * w + np.dstack([rgb * la[..., None], la]) * (1 - w)
    a = np.dstack([(p[..., :3] / np.maximum(p[..., 3:], 1e-3)).clip(0, 1), p[..., 3]])
    from .cut import nearest
    e = a[..., 3] > .9                                              # colour of soft edges from inside
    a = np.dstack([np.where(e[..., None], a[..., :3], nearest(a[..., :3], e)), a[..., 3]])
    G = Cutter(oc, a, C.view, None, False, order=C.names, origin=C.o)
    G.spec = {n: dict(c) for n, c in C.spec.items() if n in names}
    for n, c in G.spec.items():
        if oc[n]['role'] == 'face':                                 # the layer has the whole outline of the face
            c.update(reach=0)
            for v in ('shape', 'outline'):
                c.pop(v, None)
        elif oc[n]['role'] == 'choker':
            c.update(reach=0)
        elif oc[n]['role'] == 'animalear':                          # only below the other pieces of the ear, so that no seam opens between them
            c.update(reach=min(float(c.get('reach', 5)), 5))
    G.above, G.layer, G.orig = cover, q, orig                       # orig: here the paint is that of the original
    G.label()
    f = next((n for n in names if oc[n]['role'] == 'face'), None)
    if f:                                                           # the face without features: its outline below lash wings
        F = picture(C, 'face')
        i = G.lab == G.rank[f] + 1
        if F is not None and (F[..., 3] > .5).sum() > .7 * i.sum():
            G.skin = i | ((F[..., 3] > .5) & (G.lab > 0))
        else:
            G.skin = cv2.morphologyEx(np.pad(i.astype(np.uint8), 12 * k), cv2.MORPH_CLOSE, disc(10 * k))[12 * k:-12 * k, 12 * k:-12 * k] > 0
        q, m = cv2.morphologyEx(G.skin.astype(np.uint8), cv2.MORPH_OPEN, disc(4 * k)), 24                    # without the points of lash wings
        z = np.pad(cv2.resize(q, (C.W // k, C.H // k), interpolation=cv2.INTER_AREA), m)                    # and the notches beside them
        z = cv2.morphologyEx(z, cv2.MORPH_CLOSE, disc(20))[m:-m, m:-m]
        G.skin = (q > 0) | (cv2.resize(cv2.GaussianBlur(z.astype(np.float32), (0, 0), .8), (C.W, C.H), interpolation=cv2.INTER_LINEAR) > .55)
        if C.view:
            features(G, f)
    return G


FEATURE = ('white', 'iris', 'shine', 'lash', 'lashlow', 'crease', 'brow', 'mark', 'mouth', 'lipshade', 'nose', 'noseline')


def features(G, face, margin=1.6):
    """eyes, mouth and nose of a side picture are not cut there: the parts of the neutral picture, carried over, say where they are, so that the
    face is plain skin below them"""
    from . import parts as store
    from .cut import grow, resolve, rest_opacity
    from .views import way
    oc, k = G.oc, G.k
    names = [n for n in oc.parts if oc[n]['role'] in FEATURE and n not in G.spec and (n, G.view) not in oc.twins and n not in oc.twins.values() and G.rank[n] > G.rank[face]]
    if not os.path.exists(oc.data('parts.json')):
        return
    for n, p in store.load(oc, names).items():
        v, r = (resolve(oc, n) or {}).get('view'), p['res']
        if v not in (None, G.view):
            continue
        m = np.zeros((G.H, G.W), np.uint8)
        if v:                                                       # drawn for this picture
            W = lambda x: x
        elif rest_opacity(oc, n, G.turn) < .05 and oc[n]['role'] not in ('nose', 'noseline'):
            continue
        else:
            W = way(oc, G.view, n)
        if W is None:
            continue
        if p.get('rest') is not None:
            q = np.asarray(p['rest'], float).reshape(-1, 2)
            cv2.fillConvexPoly(m, cv2.convexHull(np.round((W(q) - G.o) * k).astype(np.int32)), 1)
        else:                                                       # outlines of the painted area, point by point
            a = cv2.resize((p['img'][..., 3] > .12).astype(np.uint8), None, fx=2 / r, fy=2 / r, interpolation=cv2.INTER_NEAREST) if r > 2 else (p['img'][..., 3] > .12).astype(np.uint8)
            g = 2 if r > 2 else r
            for c in cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
                q = W((c[:, 0] + .5) / g + [p['ox'], p['oy']])
                cv2.fillPoly(m, [np.round((q - G.o) * k * 8).astype(np.int32)], 1, cv2.LINE_8, 3)
        m = grow(m > 0, margin * k) & (G.lab > 0)
        G.lab[m] = G.rank[n] + 1


def cut(C, only, done):
    """all parts whose hidden paint comes from layers -> {name: part}"""
    from .config import base
    if not C.oc.c.get('layers', {}).get(C.view or 'neutral'):
        return {}
    o = {}
    for q in dict.fromkeys(layer_of(C.oc, n, c) for n, c in C.spec.items()):
        if q is None:
            continue
        G = below(C, q)
        if G is None:
            continue
        names = [n for n, c in G.spec.items() if (C.oc[n]['role'] in NEW or c.get('layer')) and not c.get('exact') and (not only or n in only or base(n) in only)]
        if not names:
            continue
        new = G.all(names, {**done, **o})
        for n, p in new.items():
            p['layer'] = q                                          # hidden paint made by the layer model
        o.update(new)
        if getattr(G, 'jaw', None):
            C.jaw = G.jaw
    return o
