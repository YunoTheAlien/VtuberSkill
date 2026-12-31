"""check_page.py page.html model_dir [pictures_dir] : opens the finished page in a real browser (Playwright, installed Edge or Chrome),
compares the JavaScript rig with the Python rig on random poses, presses every button, moves every slider, takes pictures.
Exit code 1 when something is off."""
import json, pathlib, sys
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

page, md = sys.argv[1:3]
out = pathlib.Path(sys.argv[3] if len(sys.argv) > 3 else pathlib.Path(page).parent)
out.mkdir(parents=True, exist_ok=True)
T, bad = json.load(open(f'{md}/test.json')), []
ARGS = ['--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--allow-file-access-from-files']
with sync_playwright() as pw:
    b = None
    for ch in ('msedge', 'chrome', None):
        try:
            b = pw.chromium.launch(channel=ch, headless=True, args=ARGS) if ch else pw.chromium.launch(headless=True, args=ARGS)
            break
        except Exception:
            continue
    p, err = b.new_page(viewport={'width': 1280, 'height': 900}), []
    p.on('pageerror', lambda e: err.append(str(e)))
    p.on('console', lambda m: err.append(m.text) if m.type == 'error' else None)
    p.goto(pathlib.Path(page).resolve().as_uri() + '?still')
    p.wait_for_function('window.ready', timeout=90000)
    r = p.evaluate("""T=>T.map(c=>{const t={...rig.zero(),...c.t};const P=rig.eval(t);let m=0,j=-1;for(let i=0;i<P.length;i++){const d=Math.abs(P[i]-c.p[i]);if(d>m){m=d;j=i>>1}}let o=0,w='';rig.op.forEach((v,i)=>{const d=Math.abs(v-c.op[i]);if(d>o){o=d;w=rig.M.parts[i].n}});return[m,rig.M.parts.find(q=>j>=q.v0&&j<q.v1)?.n,o,w,JSON.stringify([...rig.list])===JSON.stringify(c.order)]})""", T)
    print(f'browser rig against Python on {len(T)} poses: largest place error {max(v[0] for v in r):.3f} px ({max(r, key=lambda v: v[0])[1]}), opacity {max(v[2] for v in r):.4f}, drawing order same: {all(v[4] for v in r)}')
    if max(v[0] for v in r) > .1 or max(v[2] for v in r) > .01 or not all(v[4] for v in r):
        bad.append('browser rig differs from Python')
    q = json.load(open(f'{md}/swing.json')) if pathlib.Path(f'{md}/swing.json').exists() else None
    if q and q['o']:
        d = p.evaluate("q=>{const P=new Pendulums(MODEL.pend),n=q.u.AngleX.length;let m=0;for(let i=0;i<n;i++){const u={};for(const c in q.u)u[c]=q.u[c][i];const o=P.one(u,1/60);for(const c in q.o)m=Math.max(m,Math.abs(o[c]-q.o[c][i]))}return m}", q)
        print(f'swing of {len(q["o"])} channels over {len(q["u"]["AngleX"])} steps: largest difference {d:.2e}')
        if d > 1e-6:
            bad.append('swing in the browser differs from Python')
    p.evaluate('playback(false);neutral()')
    empty = []

    def pic(n):
        # share of the stage that really shows the model: read from the screenshot, not from the drawing buffer
        f = out / f'{n}.png'
        p.screenshot(path=str(f))
        a = np.asarray(Image.open(f).convert('RGB')).astype(int)[60:760, 20:940]
        if (np.abs(a - np.median(a.reshape(-1, 3), 0)).max(1 if a.ndim == 2 else 2) > 12).mean() < .02:
            empty.append(n)

    pic('front')
    p.evaluate("show('full')"), pic('full')
    p.evaluate("show('parts')"), pic('parts')
    p.evaluate("show('closeup')")
    # every button of the footer and the panels, twice (on and off)
    ids = p.evaluate("[...document.querySelectorAll('footer button')].map(b=>b.id)")
    for i in ids:
        if i == 'save':
            with p.expect_download(timeout=20000) as d:
                p.click('#save')
            d.value.path()
            continue
        for _ in range(2):
            p.click('#' + i)
            p.evaluate('frame(40)')
    p.evaluate('neutral();playback(false);show("closeup")')
    moods = p.evaluate("[...document.querySelectorAll('#moods button')].map(b=>b.textContent)")
    for m in moods:
        p.evaluate('m=>{setMood(m,true);for(let i=0;i<30;i++)frame(33)}', m)
        pic('mood ' + m.lower())
    p.evaluate('neutral();playback(false)')
    dead = p.evaluate("""()=>{const at=t=>{const P=Float32Array.from(rig.eval({...rig.zero(),...t}));return[P,Float32Array.from(rig.op)]},o=[];
        for(const i of document.querySelectorAll('#sliders input')){let m=0;for(const b of [{},{Open:.5,EyeL:.6,EyeR:.6}]){const n=at(b);for(const v of [+i.min,+i.max]){const q=at({...b,[i.id.slice(3)]:v});
        for(let j=0;j<n[0].length;j++)m=Math.max(m,Math.abs(n[0][j]-q[0][j]));for(let j=0;j<n[1].length;j++)m=Math.max(m,20*Math.abs(n[1][j]-q[1][j]))}}if(m<.05)o.push(i.id.slice(3))}return o}""")
    if dead:
        bad.append('sliders without any effect: ' + ', '.join(dead))
    for s in p.evaluate("[...document.querySelectorAll('#sliders input')].map(i=>[i.id,i.min,i.max])"):
        for v in s[1:]:
            p.evaluate("([i,v])=>{const e=document.getElementById(i);e.value=v;e.dispatchEvent(new Event('input'))}", [s[0], v])
            if p.evaluate('rig.P.some(v=>!Number.isFinite(v))'):
                bad.append(f'{s[0]} at {v} gives broken places')
        p.evaluate('neutral();playback(false)')
    for a, y, z in ((-30, 0, 0), (-15, 0, 0), (15, 0, 0), (30, 0, 0), (0, -20, 0), (0, 14, 0), (20, -15, 10), (-20, 10, -10)):
        p.evaluate("([a,y,z])=>{set('AngleX',a);set('AngleY',y);set('AngleZ',z);for(let i=0;i<60;i++)frame(33)}", [a, y, z])
        pic(f'turn {a} nod {y} tilt {z}')
    p.evaluate('neutral();playback(false)')
    left = p.evaluate("(()=>{const n=document.querySelectorAll('#layerList label input').length;const f=rig.M.parts[0].n;setLayer(f,false);const h=rig.vis[0];render();const a=rig.vis[0];soloLayer(f);render();const s=[...rig.vis].reduce((q,v)=>q+v,0);soloLayer(null);setLayer(f,true);return[n,rig.M.parts.length,a,s]})()")
    if left[0] != left[1] or left[2] != 0 or left[3] < 1:
        bad.append('layer list: hide or solo does not work')
    if empty:
        bad.append('model not visible in: ' + ', '.join(empty))
    if err:
        bad.append('page errors: ' + '; '.join(err[:5]))
    b.close()
print(f'{len(ids)} buttons pressed, {len(moods)} moods, pictures in {out}')
print('PASS' if not bad else 'FAIL: ' + ' | '.join(bad))
sys.exit(bool(bad))
