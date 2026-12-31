"""One tool for the whole way from a finished drawing to a moving layered model.

python oc.py start  <new folder>/oc.json --picture neutral.png [--views left=a.png@-30,right=b.png@30]    a new character: rows and first guesses
python oc.py view   oc.json --box x0,y0,x1,y1 [--k 6] [--step 20] [--view NAME] -o out.png    enlarged source with numbered lines
python oc.py labels oc.json --box ... [--view NAME] -o out.png                                 which stroke owns which pixel
python oc.py cut    oc.json [--only A,B] [--box ...]                                           cut parts into work/parts
python oc.py sheet  oc.json [--only A,B] -o out.png                                            every layer alone
python oc.py rest   oc.json [--box ...] [--k 2] -o out.png                                     neutral pose against the source
python oc.py match  oc.json [--view NAME] [--box ...] [--k 3] [--keep] -o out.png             model turned like the side pictures against them
python oc.py compare oc.json --file reference.png --at "eye=x,y;chin=x,y;nose=x,y" [--rest "eye=x,y;..."] [--pose AngleX=20,AngleY=-5] -o out.png
                                                                                               model against any reference (drawing, frame of a video), sized by eye and chin
python oc.py poses  oc.json [--set head|face|body|sway] [--box ...] [--k 1] -o out.png         poses on one sheet
python oc.py exposed oc.json [--set head|sway] [--box ...] -o out.png                          where poses show predicted paint (red) or roots of locks (yellow)
python oc.py turn   oc.json [--box ...]                                                          whole turn in small steps: swaps, colour jumps, hair that fades
python oc.py page   oc.json [-o page.html] [--clips clips.json]                                export and build the preview page
python oc.py live2d oc.json -o <new folder>                                                    model folder and zip for VTube Studio, opened again with its Core
python oc.py fit    oc.json [-o "Camera fit.html"]                                             page that measures how a person's camera reads the face
python oc.py fit    oc.json --file tracking.json [-o <model folder>]                           takes the measured ranges over for the next export
python oc.py lines  oc.json [--only A,B] [--view NAME] [--box ...] [--k 6] -o out.png          complete predicted outlines over the picture
python oc.py frames clip.mp4 [--at 12 --to 20] [--k 30] -o sheet.png                            frames of a clip with their times; --at "12.4;13.05": these in full size
python oc.py talk   clip.mp4 --at "t,x,y,half;..." --to t -o talk.json                            mouth of a talking person or model, frame by frame, with a sheet to check
python oc.py ask    oc.json -o <inbox folder> [--set stills|locks|items] [--only Boot,Jacket] [--style sheet.png]
                                                                                               input pictures and prompts for artwork that is missing: whole heads,
                                                                                               locks of hair, items of the full body, each alone with its full outline
python oc.py intake oc.json -o <inbox folder> [--file "sheet {}.png"]                          finished artwork that came back: checked, registered, stored in art/
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np


def box_of(s, oc, default):
    return [float(v) for v in s.split(',')] if s else default


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd')
    p.add_argument('oc')
    p.add_argument('--box'), p.add_argument('--k', type=float), p.add_argument('--step', type=int, default=20), p.add_argument('--view')
    p.add_argument('--only'), p.add_argument('--set'), p.add_argument('--style'), p.add_argument('--clips'), p.add_argument('--bg', default='.75,.75,.75')
    p.add_argument('--pose', help='compare: controls of the model, AngleX=20,AngleY=-5; left out, turn and nod are found from the places'), p.add_argument('--rest', help='compare: the same places in a frame where the reference looks straight ahead'), p.add_argument('--picture'), p.add_argument('--views', default='')
    p.add_argument('--replace', action='store_true', help='page: write over an existing page')
    p.add_argument('--at', help='talk: time, middle of the mouth, half its width in the frame; once per cut. compare: places in the reference. frames: from (with --to), or single times'), p.add_argument('--to', type=float)
    p.add_argument('--keep', action='store_true'), p.add_argument('--file'), p.add_argument('-o', '--out')
    a = p.parse_args()
    if a.cmd == 'start':
        from vt.start import start
        return start(a.oc, a.picture, a.views)
    if a.cmd == 'talk':
        import json
        from vt import talk
        if not (a.at and a.to and a.out):
            raise SystemExit('talk needs --at "t,x,y,half", --to and -o')
        T = talk.track(a.oc, [tuple(float(v) for v in q.split(',')) for q in a.at.split(';')], a.to, sheet=True)
        q, s = talk.tidy(T), os.path.splitext(a.out)[0] + '.png'
        with open(a.out, 'w', encoding='utf8') as f:
            json.dump({k: v if isinstance(v, float) else [round(float(x), 4) for x in v] for k, v in q.items()}, f)
        talk.contact(T, s)
        return print(f'{len(q["t"])} frames, mouth read in {100 * float(np.mean(q["ok"])):.0f}%; look at {s}: a box beside the mouth means a new --at there')
    if a.cmd == 'frames':
        from vt import measure
        return measure.frames(a.oc, a.out or os.path.splitext(os.path.basename(a.oc))[0] + ' frames.png', a.at, a.to, int(a.k or 30))
    from vt.config import OC
    oc, t0 = OC(a.oc), time.time()
    u, m = oc.unit, oc.marks
    head = [oc.cx - 2 * u, m['eye'] - 1.95 * u, oc.cx + 2 * u, m['chin'] + .45 * u]
    out = a.out or oc.data('look', a.cmd + '.png')
    bg = [float(v) for v in a.bg.split(',')]
    only = a.only.split(',') if a.only else None
    if a.cmd == 'view':
        from vt.cut import source
        from vt.picture import grid, imwrite
        imwrite(out, grid(source(oc, a.view), box_of(a.box, oc, head), k=a.k or 5, step=a.step, scale=oc.texels, bg=(1, 1, 1)))
    elif a.cmd == 'labels':
        from vt.cut import cutter
        from vt.picture import imwrite
        b = box_of(a.box, oc, head)
        C = cutter(oc, a.view, b)
        C.label()
        imwrite(out, C.overlay(b, k=a.k or 5))
    elif a.cmd == 'cut':
        from vt.cut import pull
        C, P = pull(oc, only, box_of(a.box, oc, None))
        if getattr(C, 'jaw', None):
            print('face outline against the template (rows seen, width factor): left', C.jaw[-1], 'right', C.jaw[1])
        print(f'{len(P)} parts in {oc.data("parts", "x")[:-2]}')
        out = None
    elif a.cmd == 'sheet':
        from vt import parts, build
        from vt.picture import imwrite
        P = parts.load(oc)
        imwrite(out, build.part_sheet(oc, P, [n for n in oc.parts if n in P and (not only or n in only or n.split('.')[0] in only)]))
    elif a.cmd == 'rest':
        import cv2
        from vt import build
        from vt.cut import source
        from vt.picture import imwrite, over
        b, k = box_of(a.box, oc, head), a.k or 3
        P, L, R, O = build.model(oc, res=4)
        im = build.shot(L, R, O, b, k, bg)
        s = source(oc)
        n = oc.texels
        x0, y0, x1, y1 = [int(round(v * n)) for v in b]
        q = np.zeros((y1 - y0, x1 - x0, 4), np.float32)
        c = s[max(0, y0):y1, max(0, x0):x1]
        q[max(0, -y0):max(0, -y0) + c.shape[0], max(0, -x0):max(0, -x0) + c.shape[1]] = c
        ref = cv2.resize(over(q, np.array(bg, np.float32)).astype(np.float32), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_AREA)
        v, sh = build.compare_sheet(im, ref, k, at=b[:2])
        print(f'neutral pose against the source: mean {v["mean"]:.4f}, share over 0.1: {100 * v["over"]:.2f}%; worst areas (canonical px):',
              '; '.join(f'{x + b[0]:.0f},{y + b[1]:.0f} ({q:.3f})' for x, y, q in v['spots']))
        imwrite(out, sh)
    elif a.cmd == 'match':
        import torch
        from vt import build, views
        from vt.picture import imwrite
        T = views.turns(oc)
        if not a.keep:                                              # --keep: outlines measured before are used again
            C = views.measure(oc)
        _, _, R, _ = build.model(oc, res=1, turns=False, verbose=False)
        for v, m in T.items():
            if oc.yaw:                                              # even turn by degrees, no template to compare with
                break
            s, r = views.reach(oc, R, T, v)
            print(f'{v}: the face is turned like the template at slider {s * oc.span[0]:.0f} of 30 (now "span" {oc.span[0] * 30:.0f}), {r} px left there')
        P, L, R, O = build.model(oc, res=4)
        b, k, stem = box_of(a.box, oc, head), a.k or 3, os.path.splitext(out)[0]
        near = [min((m['at'] for m in T.values() if (m['at'] > 0) == g), key=abs, default=0) for g in (False, True)]      # the nearer picture also shows the body
        for v, m in T.items():
            if a.view and v != a.view:
                continue
            im = build.shot(L, R, O, b, k, bg, **{q: float(z[0]) for q, z in views.pose_of(m, m['at'] not in near).items() if q in ('AngleX', 'BodyX')})
            q, sh = build.compare_sheet(im, views.reference(oc, v, R.side[v], b, k, bg), k)
            print(f'{v}: mean {q["mean"]:.4f}, share over 0.1: {100 * q["over"]:.2f}%; worst areas (px of the picture):',
                  '; '.join('%.0f,%.0f (%.3f)' % (*(np.array([x + b[0], y + b[1]]) - views.shift_at(R.side[v], y + b[1])), z) for x, y, z in q['spots']),
                  '; moved by', np.round(R.side[v][0], 1), 'at the neck,', np.round(R.side[v][1], 1), 'at the feet')
            f = {x: views.folded(R, x) for x in (max(-30., min(30., m['at'])), m['at'] / 2)}
            print('   triangles turned over:', '; '.join(f'at {x:+.0f}: ' + (', '.join(f'{n} {c}' for n, c in q.items()) or 'none') for x, q in f.items()))
            imwrite(f'{stem}-{v}.png', sh)
            print('  ', os.path.abspath(f'{stem}-{v}.png'))
        out = None
    elif a.cmd == 'compare':
        from vt import build, measure
        if not a.file:
            raise SystemExit('compare needs --file with the picture of the reference')
        P, L, R, O = build.model(oc, res=4, verbose=False)
        pose = {n: float(v) for n, _, v in (q.partition('=') for q in a.pose.split(','))} if a.pose else None
        measure.compare(P, oc, L, R, O, a.file, a.at, pose, out, a.k, a.rest)
    elif a.cmd == 'poses':
        from vt import build
        from vt.picture import imwrite
        P, L, R, O = build.model(oc, res=2)
        body = [oc.cx - .32 * (m['foot'] - m['head']) - u, m['head'] - 2.6 * u, oc.cx + .32 * (m['foot'] - m['head']) + u, m['foot'] + .5 * u]
        face = [oc.cx - 1.15 * u, m['eye'] - .8 * u, oc.cx + 1.15 * u, m['chin'] + .25 * u]
        sets = dict(
            head=(head, 1.1, 5, [('rest', {}), *[(f'turn {x}', dict(AngleX=x, BodyX=x / 30)) for x in (-30, -20, -10, 10, 20, 30)], *[(f'nod {y}', dict(AngleY=y)) for y in (-20, -10, 10, 17)],
                             ('turn 20 nod -12', dict(AngleX=20, BodyX=.6, AngleY=-12)), ('turn -20 nod 10', dict(AngleX=-20, BodyX=-.6, AngleY=10)), ('tilt 15', dict(AngleZ=15)), ('tilt -15', dict(AngleZ=-15))]),
            face=(face, 1.9, 5, [('rest', {}), *[(f'eyes {e}', dict(EyeL=e, EyeR=e)) for e in (.75, .5, .25, .1, 0)], ('smile shut', dict(EyeL=0, EyeR=0, Smile=1, Form=1)), ('wide', dict(Wide=1)), ('look left', dict(BallX=-1.5)), ('look right', dict(BallX=1.5)),
                              ('look up', dict(BallY=-1.5)), ('look down', dict(BallY=1.5)), *[(f'open {o} form {f}', dict(Open=o, Form=f)) for o, f in ((.1, 0), (.3, 0), (.6, .5), (1, 1), (1, -1), (.5, -1))], ('form 1', dict(Form=1)), ('form -1', dict(Form=-1)),
                              ('U', dict(U=.5)), ('O', dict(O=.5)), ('pout', dict(Pout=1)), ('brow up', dict(BrowY=1.5)), ('brow down', dict(BrowY=-1.5))]),
            body=(body, .42, 6, [('rest', {}), ('turn -30', dict(AngleX=-30, BodyX=-1)), ('turn 30', dict(AngleX=30, BodyX=1)), ('lean', dict(BodyZ=1, AngleZ=8)), ('breath', dict(Breath=1)), ('arm', dict(Arm=1))]),
            sway=(head, 1.1, 5, [('rest', {}), ('front 1', dict(HairFront=1)), ('front -1', dict(HairFront=-1)), ('side 1', dict(HairSide=1)), ('side -1', dict(HairSide=-1))] + [(f'{q["n"]} {v}', {q['n']: v} if not q.get('sides') else {q['n'] + 'L': v, q['n'] + 'R': v}) for q in oc.extra for v in (1, -1)]))
        b, k, cols, L_ = sets[a.set or 'head']
        b, k = box_of(a.box, oc, b), a.k or k
        imwrite(out, build.sheet([build.label(build.shot(L, R, O, b, k, bg, **q), n) for n, q in L_], cols))
    elif a.cmd == 'exposed':
        from vt import build, check
        from vt.picture import imwrite
        P, L, R, O = build.model(oc, res=2, verbose=False)
        q = check.POSES if a.set != 'sway' else check.sway_poses(oc, 1.)
        r = check.exposed(oc, P, L, R, O, q, box_of(a.box, oc, head), a.k or 1.3)
        for n, _, l in r:
            print(f'{n:14s}', ', '.join(f'{p} {x:.0f}' + (f' (root {y:.0f})' if y >= 1 else '') for p, x, y in l) or 'nothing')
        imwrite(out, check.sheet(r))
    elif a.cmd == 'turn':
        from vt import build, check
        P, L, R, O = build.model(oc, res=1, verbose=False)
        print('PASS' if check.turn(oc, L, R, O, box_of(a.box, oc, head)) else 'LOOK AT THESE PLACES')
        out = None
    elif a.cmd == 'page':
        from vt import build, export
        out = a.out or oc.at(oc.title + '.html')
        if os.path.exists(out) and not a.replace:                   # the user compares versions: every update is a page of its own
            raise SystemExit(f'{out} exists. Give the new page its own number (title in oc.json and -o), or --replace')
        P, L, R, O = build.model(oc, res=2)
        f = oc.data('model', 'x')[:-2]
        export.test_poses(L, R, export.export_model(L, R, P, f), f)
        export.build_page(oc, f, out, a.clips)
    elif a.cmd == 'live2d':
        from vt import build, vts
        if not a.out:
            raise SystemExit('give a new folder with -o; never the folder of the installed program')
        vts.make(oc, *build.model(oc, res=2, verbose=False), a.out)
        out = a.out
    elif a.cmd == 'fit':
        from vt import vts
        out = None if a.file else a.out or oc.at('Camera fit.html')
        vts.fit(oc, a.file, a.out) if a.file else vts.fit_page(oc, out)
    elif a.cmd == 'lines':
        from vt import parts, outline, locks
        from vt.cut import source, resolve
        from vt.picture import imwrite
        P = parts.load(oc)
        l = [n for g in locks.names(oc, P) for n in g if (resolve(oc, n) or {}).get('view') == a.view] if not only else [n for n in oc.parts if n in P and (n in only or n.split('.')[0] in only)]
        imwrite(out, outline.overlay(oc, P, l, source(oc, a.view), box_of(a.box, oc, head), a.k or 5))
    elif a.cmd == 'ask':
        from vt import requests, locks
        f = a.out or oc.data('ask', 'x')[:-2]
        if a.set in (None, 'stills'):
            print(os.path.abspath(requests.write(oc, f)))
        for k in ('locks', 'items'):
            if a.set in (None, k):
                q = locks.sheets(oc, os.path.join(f, k), a.style, kind=k, only=only)
                print(os.path.abspath(q) if q else k + ': nothing to ask for')
        out = None
    elif a.cmd == 'intake':
        from vt import intake
        f, out = a.out or oc.data('ask', 'x')[:-2], None
        l = [q for q in (os.path.join(f, 'locks'), os.path.join(f, 'items'), f) if os.path.exists(os.path.join(q, 'places.json'))]
        for q in l:
            intake.sheets(oc, q, a.file)
        if os.path.exists(os.path.join(f, 'frame.json')):
            intake.stills(oc, f)
        elif not l:
            raise SystemExit(f'{f}: no places.json and no frame.json; give the folder that oc.py ask wrote')
        print('compare the pictures in', oc.at('art/locks/check'), 'and', oc.at('art/stills'))
    else:
        raise SystemExit(__doc__)
    if out:
        print(os.path.abspath(out))
    print(f'{time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
