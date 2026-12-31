"""Does the whole way work on this machine, for a character that nobody has prepared? Fills plain test shapes, starts them as a new character, gives
the parts strokes, cuts, compares, turns and builds the page. About a minute without a graphics card. Run it after changes to scripts/ too.
The shapes are input for the numbers below, not artwork: after a PASS everything the test wrote is removed again.

python selftest.py <new empty folder> [--live2d] [--keep] [--build normal|chibi|tall|round|long]
    --keep: leave the files, to look for a fault
    --live2d: also writes the model folder and opens it with the Core of an installed VTube Studio
    --build: another height and head shape; nothing in the scripts may depend on the usual one"""
import json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2

# width and height of the head, width and height of the body, each against the usual figure
BUILD = dict(normal=(1, 1, 1, 1), chibi=(1.55, 1.45, .85, .42), tall=(.85, .9, 1.05, 1.25), round=(1.25, .92, 1, 1), long=(.86, 1.25, 1, 1))
HERE = os.path.dirname(os.path.abspath(__file__))
INK, SKIN, HAIR, COAT = (28, 16, 34), (252, 222, 216), (70, 120, 190), (92, 96, 130)
AX = 200.
m = lambda p: [[2 * AX - x, *q] for x, *q in p]                      # mirror image

FACE = [[156, 120], [156, 140], [162, 156], [178, 170], [200, 178], [222, 170], [238, 156], [244, 140], [244, 120], [238, 92], [200, 80], [162, 92]]
BACK = [[147, 96], [140, 140], [142, 190], [160, 204], [200, 196], [240, 204], [258, 190], [260, 140], [253, 96], [236, 62], [200, 51], [164, 62]]
NECK = [[188, 160], [187, 206], [213, 206], [212, 160]]
BODY = [[186, 196], [150, 210], [136, 300], [140, 420], [260, 420], [264, 300], [250, 210], [214, 196]]
LEG = [[146, 412], [150, 560], [152, 700], [146, 718], [186, 718], [186, 700], [190, 560], [194, 412]]
LOCKB = [[200, 58], [186, 78], [184, 100], [196, 130], [208, 104], [212, 78]]
LOCKA = [[196, 56], [164, 66], [150, 92], [150, 116], [156, 132], [176, 112], [188, 84]]
SIDEL = [[156, 78], [142, 100], [138, 140], [142, 176], [150, 200], [158, 176], [160, 140], [164, 104]]
CAP = [[150, 110], [146, 84], [164, 60], [200, 48], [236, 60], [254, 84], [250, 110], [230, 84], [200, 76], [170, 84]]
EYE = [[168, 132], [174, 126], [182, 124], [189, 128], [192, 135], [186, 141], [176, 141]]
LASH = [[163, 128], [172, 122], [182, 120], [191, 125], [195, 134], [189, 128], [182, 124.5], [174, 126.5], [167, 132]]
LOW = [[172, 141, .6], [180, 142.4, 1.4], [188, 140.6, .6]]
MOUTH = [[190, 160], [195, 162], [200, 162.6], [205, 162], [210, 160]]

SX, SY, BX, BY = 1, 1, 1, 1
CHIN, HIGH = 178., 760


def hd(p):
    """place on the head: point, list of points or list of lists"""
    if np.ndim(p[0]) == 0:
        return [AX + (p[0] - AX) * SX, CHIN + (p[1] - 178) * SY, *p[2:]]
    return [hd(q) for q in p]


def bd(p):
    """place on the body"""
    if np.ndim(p[0]) == 0:
        return [AX + (p[0] - AX) * BX, CHIN + (p[1] - 178) * (BY if p[1] > 178 else 1), *p[2:]]
    return [bd(q) for q in p]


def build(name):
    """the figure with other proportions: all outlines are moved once, everything else follows"""
    global SX, SY, BX, BY, CHIN, HIGH, NECK, BODY, LEG
    SX, SY, BX, BY = BUILD[name]
    CHIN = 48 + 130 * SY
    HIGH = int(CHIN + 540 * BY + 42)
    NECK, BODY, LEG = [bd(p) for p in (NECK, BODY, LEG)]
    for n in ('FACE', 'BACK', 'LOCKB', 'LOCKA', 'SIDEL', 'CAP', 'EYE', 'LASH', 'LOW', 'MOUTH'):
        globals()[n] = hd(globals()[n])


def draw(path):
    k = 4
    a = np.full((HIGH * k, 400 * k, 3), 255, np.uint8)
    sys.path.insert(0, HERE)
    from vt.cut import smooth_curve
    px = lambda p: np.round((np.asarray(smooth_curve(np.array(p, float)[:, :2], True)) + .5) * k * 16 - 8).astype(np.int32)

    def area(p, c, line=1.8):
        cv2.fillPoly(a, [px(p)], c, cv2.LINE_AA, 4)
        if line:
            cv2.polylines(a, [px(p)], True, INK, int(line * k), cv2.LINE_AA, 4)

    dark = tuple(int(v * .72) for v in HAIR)
    area(BACK, dark), area(LEG, (60, 62, 84)), area(m(LEG), (60, 62, 84)), area(NECK, (246, 206, 200)), area(BODY, COAT), area(FACE, SKIN)
    for e, l, w in ((EYE, LASH, LOW), (m(EYE), m(LASH), m(LOW))):
        x = float(np.mean([q[0] for q in e]))
        area(e, (255, 255, 255), 0)
        y = lambda v: int(hd([0, v])[1] * k)
        r = lambda v: (int(v * SX * k), int(v * SY * k))
        cv2.ellipse(a, (int(x * k), y(132)), (r(6)[0], r(8)[1]), 0, 0, 360, (50, 140, 120), -1, cv2.LINE_AA)
        cv2.ellipse(a, (int(x * k), y(133)), (r(3)[0], r(4)[1]), 0, 0, 360, (16, 50, 48), -1, cv2.LINE_AA)
        cv2.ellipse(a, (int((x - 2.5 * SX) * k), y(128.5)), r(2), 0, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
        area(l, INK, 0)
        for p, q in zip(w[:-1], w[1:]):
            cv2.line(a, tuple(int(v * k) for v in p[:2]), tuple(int(v * k) for v in q[:2]), INK, k, cv2.LINE_AA)
    q = np.round(smooth_curve(np.array(MOUTH, float)) * k).astype(np.int32)
    cv2.polylines(a, [q], False, (150, 60, 70), int(1.6 * k), cv2.LINE_AA)
    area(SIDEL, HAIR), area(m(SIDEL), HAIR), area(CAP, HAIR), area(LOCKA, HAIR), area(m(LOCKA), HAIR), area(LOCKB, HAIR)
    a = cv2.resize(a, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, a[..., ::-1])


def full(p, by=.9):
    """the outline as it is drawn: dense points, half a line further out"""
    from vt.cut import smooth_curve
    q = np.asarray(smooth_curve(np.array(p, float), True, 3.))[:-1]
    t = np.roll(q, -1, 0) - np.roll(q, 1, 0)
    n = np.stack([t[:, 1], -t[:, 0]], 1) / np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]
    side = np.sign(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
    return np.round(q + side * by * n, 2).tolist()


def seen(back, front):
    """strokes on what can be seen of a shape below others: from the deepest point of each piece along it"""
    a = np.zeros((HIGH, 400), np.uint8)
    px = lambda p: np.round(np.array(p, float)[:, :2]).astype(np.int32)
    cv2.fillPoly(a, [px(back)], 1)
    for p in front:
        cv2.fillPoly(a, [px(p)], 0)
    n, lab, st, _ = cv2.connectedComponentsWithStats(a)
    o = []
    for i in range(1, n):
        d = cv2.distanceTransform((lab == i).astype(np.uint8), cv2.DIST_L2, 5)
        if d.max() > 3:
            y, x = np.nonzero(d > .7 * d.max())
            j = d[y, x].argmax()
            k = np.hypot(x - x[j], y - y[j]).argmax()
            o.append([[int(x[j]), int(y[j])], [int(x[k]), int(y[k])]])
    return o


def rows():
    x = float(np.mean([q[0] for q in EYE]))
    e = lambda dx, y: [x + dx * SX, hd([0, y])[1]]
    shine = [e(-4.5, 128.5), e(-2.5, 126.5), e(-.5, 128.5), e(-2.5, 130.5)]
    eyes = dict(l=dict(open=EYE, iris=[*e(0, 132), 6 * SX, 8 * SY], shine=[shine], lash=[LASH], low=[LOW], crease=[hd([[172, 116, .5], [182, 114, 1.2], [192, 119, .5]])], exact=True))
    eyes['r'] = {**{k: m(v) if k == 'open' else [m(q) for q in v] for k, v in eyes['l'].items() if k in ('open', 'lash', 'low', 'crease')},
                 'iris': [2 * AX - x, *eyes['l']['iris'][1:]], 'shine': [[[2 * AX - 2 * x + q[0], q[1]] for q in shine]], 'exact': True}      # the glint sits left in both eyes
    neck = [[AX - 13.9 * BX, NECK[1][1]], [AX - 13 * BX, CHIN - 48 * min(SY, 1.2)]]
    neck = [neck[1], neck[1], neck[0], neck[0], [2 * AX - neck[0][0], neck[0][1]], [2 * AX - neck[0][0], neck[0][1]], [2 * AX - neck[1][0], neck[1][1]], [2 * AX - neck[1][0], neck[1][1]]]
    cut = {
        'HairBack': dict(stroke=seen(BACK, [FACE, NECK, BODY, SIDEL, m(SIDEL), CAP, LOCKA, m(LOCKA)]), shape=full(BACK), fill='smooth', outline=['ink', 1.8]),
        'Neck': dict(stroke=bd([[200, 184], [200, 190]]), plain=dict(shape=neck, color='#f6cec8', line=['ink', 1.8])),
        'Chest': dict(stroke=bd([[[200, 215], [200, 400]], [[160, 230], [150, 400]], [[240, 230], [250, 400]]]), shape=full(BODY), fill='smooth', outline=['ink', 1.8]),
        'Boot.*': dict(stroke=bd([[170, 440], [168, 560], [168, 700]]), reach=16),
        'Face': dict(stroke=hd([[[200, 145], [200, 156]], [[170, 152], [186, 168], [214, 168], [230, 152]], [[166, 146], [172, 148]], [[234, 146], [228, 148]]]), shape=full(FACE), fill='smooth', outline=['ink', 1.8], plain=dict(smooth=2, line=['ink', 1.8])),
        'Nose': dict(draw=[dict(curve=hd([[200, 148, .4], [200, 149.5, 1.4], [200, 151, .4]]), color='#d98a86')]),
        'HairCap': dict(stroke=hd([[[158, 76], [170, 64]], [[242, 76], [230, 64]]]), shape=full(CAP), outline=['ink', 1.8]),
        'SideLock.*': dict(stroke=hd([[150, 120], [148, 150], [149, 196]]), shape=full(SIDEL), flow=False),
        'LockA.*': dict(stroke=hd([[186, 64], [168, 82], [156, 128]]), shape=full(LOCKA), flow=False),
        'LockB': dict(stroke=hd([[200, 62], [197, 90], [196, 126]]), shape=full(LOCKB), flow=False)}
    return eyes, dict(line=MOUTH, width=1.6), cut


def main():
    a = [v for v in sys.argv[1:] if v not in ('--live2d', '--keep')]
    kind = 'normal'
    if '--build' in a:
        i = a.index('--build')
        kind, a = (a[i + 1:i + 2] or ['?'])[0], a[:i] + a[i + 2:]
    if kind not in BUILD or len(a) != 1 or (os.path.exists(a[0]) and os.listdir(a[0])):
        raise SystemExit(__doc__)
    d = os.path.abspath(a[0])
    os.makedirs(d, exist_ok=True)
    f, pic, t0, bad = os.path.join(d, 'oc.json'), os.path.join(d, 'front.png'), time.time(), []
    build(kind)
    draw(pic)

    def run(name, *q, script='oc.py', need=()):
        t = time.time()
        r = subprocess.run([sys.executable, '-B', '-W', 'ignore', os.path.join(HERE, script), *q], capture_output=True, text=True, encoding='utf8', errors='replace', env={**os.environ, 'PYTHONIOENCODING': 'utf8'})
        ok = r.returncode == 0 and all(w in r.stdout for w in need)
        print(f'{"ok  " if ok else "FAIL"} {name} ({time.time() - t:.0f} s)', flush=True)
        if not ok:
            bad.append(name)
            print('\n'.join('     ' + l for l in (r.stdout + r.stderr).strip().splitlines()[-12:]), flush=True)
        return r.stdout

    run('start a new character', 'start', f, '--picture', pic, need=['rows, axis'])
    with open(f, encoding='utf8') as g:
        c = json.load(g)
    true = dict(head=hd([0, 122])[1], neck=CHIN - 2, eye=hd([0, 133])[1], chin=CHIN, **{k: bd([0, v])[1] for k, v in dict(shoulder=215, waist=330, hip=410, knee=560, foot=718).items()})
    got, unit = c['marks'], 44. * SX
    print(f'     read from the picture (right value): axis {c["axis"]} ({AX}), unit {c["unit"]} ({unit:.0f}), ' + ', '.join(f'{k} {got[k]:.0f} ({true[k]:.0f})' for k in ('eye', 'chin', 'shoulder', 'waist', 'hip', 'knee')))
    if abs(c['axis'] - AX) > 1 or abs(c['unit'] / unit - 1) > .2 or any(abs(got[k] - true[k]) > .15 * unit for k in ('eye', 'chin')) or abs(got['hip'] - true['hip']) > .07 * (true['foot'] - CHIN):
        bad.append('proportions read from the picture')
    c.update(axis=AX, unit=unit, marks={k: round(v, 1) for k, v in true.items()})
    c['source']['neutral']['holes'] = [bd([200, 600])]
    c['eyes'], c['mouth'], cut = rows()
    for r in c['parts']:
        if r[0] in cut:
            r[2:] = [{**(r[2] if len(r) > 2 else {}), 'cut': cut[r[0]]}]
    with open(f, 'w', encoding='utf8') as g:
        json.dump(c, g, indent=1)
    o = run('cut the drawing into parts', 'cut', f, need=['parts in'])
    n = int(o.split(' parts in')[0].split()[-1]) if ' parts in' in o else 0
    print(f'     {n} parts')
    if not n:
        raise SystemExit('FAIL: the cut is the base of all other steps')
    have = set(json.load(open(os.path.join(d, 'work', 'parts.json'), encoding='utf8')))
    lack = [q for q in ('Face', 'Neck', 'Mouth', 'LipUp', 'White.l', 'White.r', 'Iris.r', 'Shine.r', 'Lash.r', 'LockA.r', 'SideLock.l', 'HairBack', 'Boot.r') if q not in have]
    white = cv2.imread(os.path.join(d, 'work', 'parts', 'White.l.png'), -1) if 'White.l' in have else None
    if white is not None and np.median(white[white[..., 3] > 250][:, :3]) < 235:
        lack.append('clean eye white')
    if lack:
        bad.append('parts missing: ' + ', '.join(lack))
    for q, w in dict(HairBack=[v * .72 for v in HAIR], HairCap=HAIR, Chest=COAT).items():      # hidden paint must have the colour of its part
        a = cv2.imread(os.path.join(d, 'work', 'parts', q + '.png'), -1) if q in have else None
        if a is not None:
            c_ = a[a[..., 3] > 250][:, 2::-1].astype(float)
            off = (np.abs(c_ - w).max(1) > 60).mean() - (np.abs(c_ - INK).max(1) < 60).mean()
            if off > .06:
                bad.append(f'{q}: {100 * off:.0f}% of its paint has a wrong colour')
    page = os.path.join(d, 'Test 1 preview.html')
    with ThreadPoolExecutor(3) as T:                                # these three do not need each other
        o = T.submit(run, 'neutral pose against the drawing', 'rest', f, '-o', os.path.join(d, 'rest.png'), need=['share over'])
        T.submit(run, 'turn in small steps', 'turn', f, need=['PASS'])
        T.submit(run, 'build the page', 'page', f, '-o', page)
        o = o.result()
    sys.path.insert(0, HERE)
    from vt import build as rig                                     # the trunk must not shear away between shoulders and hips, whatever the size of the head
    from vt.config import OC
    from vt.rig import rest_pose
    _, L, R, _ = rig.model(OC(f), res=1, verbose=False)
    i, r = L.ix['Chest'], L.rest.cpu().numpy()
    v = slice(int(L.vo[i]), int(L.vo[i + 1]))
    wide = np.ptp(r[v, 0])
    for g in (-1, 1):
        p = R(rest_pose(1, AngleX=30. * g, BodyX=float(g)))[0, v].cpu().numpy() - r[v]
        y = r[v, 1]
        top_, low = p[y < y.min() + .25 * np.ptp(y), 0].mean(), p[y > y.max() - .25 * np.ptp(y), 0].mean()
        print(f'     trunk at full turn {30 * g:+d}: shoulders move {100 * top_ / wide:+.0f}%, hem {100 * low / wide:+.0f}% of its width')
        if abs(top_ - low) > .25 * wide:
            bad.append('trunk shears at the turn')
    from vt import measure                                          # a frame of this figure at a known pose must be found again from its places alone
    P_, L, R, _ = rig.model(OC(f), res=1, verbose=False)
    r = measure.upright(measure.own(P_, L, R, OC(f), dict(AngleX=18., AngleY=-10.)))
    x, y, e = measure.find_pose(P_, L, R, OC(f), r, 0)
    print(f'     pose of a reference: turn {x:.0f} (18), nod {y:.0f} (-10)')
    if abs(x - 18) > 2 or abs(y + 10) > 4:
        bad.append('pose of a reference')
    if 'share over' in o:
        v = float(o.split('mean ')[1].split(',')[0])
        print(f'     mean difference {v}')
        if v > .025:
            bad.append('neutral pose')
    fit = os.path.join(d, 'measured.json')                          # numbers of a camera, as the page "Camera fit" saves them
    with open(fit, 'w', encoding='utf8') as g:
        json.dump(dict(rows={'Eye open left': [.18, .4, 0, 1, 20]}, check=[dict(line='Left eye open', ok=False, text='At rest the eye is 60% open.', fix='')], words='test'), g)
    run('camera page', 'fit', f, '-o', os.path.join(d, 'Camera fit.html'))
    run('numbers of a camera', 'fit', f, '--file', fit, need=['Eye open left', 'the person says: test'])
    try:
        import playwright                                           # noqa: F401
        run('open the page in a browser', page, os.path.join(d, 'work', 'model'), os.path.join(d, 'shots'), script='check_page.py', need=['PASS'])
    except ImportError:
        how = f'python check_page.py "{page}" "{os.path.join(d, "work", "model")}" "{os.path.join(d, "shots")}"' if '--keep' in sys.argv else 'use --keep and check_page.py for it'
        print('left out: page in a browser (no Playwright in this Python): ' + how)
    if '--live2d' in sys.argv:
        run('Live2D folder', 'live2d', f, '-o', os.path.join(d, 'Live2D', 'Test'))
    print(f'{"FAIL: " + ", ".join(bad) if bad else "PASS"} in {time.time() - t0:.0f} s')
    if bad or '--keep' in sys.argv:
        print(f'files of the test: {d}')
    else:                                                           # the folder was empty at the start, so all of it is from this test
        for q in os.listdir(d):
            q = os.path.join(d, q)
            shutil.rmtree(q, ignore_errors=True) if os.path.isdir(q) else os.remove(q)
        if os.listdir(d):
            print(f'left over, can be deleted: {d}')
    sys.exit(bool(bad))


if __name__ == '__main__':
    main()
