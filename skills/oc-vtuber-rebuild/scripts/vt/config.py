"""One oc.json per character. A part gets its behaviour from its role (assets/roles.json); the character file may override
any attribute of a role or of a single part. Nothing in the library looks at part names except the '.l' / '.r' side suffix.

Coordinates: px of the neutral picture ("canonical px"). '.l' is the VIEWER's left half.
"""
import ast, json, os, copy, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SKILL = os.path.normpath(os.path.join(HERE, '..', '..'))
ASSETS = os.path.join(SKILL, 'assets')

# what a part can do; roles.json fills these in per role
DEFAULT = dict(
    follow='body',      # head | neck | body | arm : what carries the part
    z='0',              # first guess of depth in units, expression of u=|x-axis|/unit, s=signed u, v=(y-head)/unit
    wrap=False,         # rows run left to right over a round surface: what turns away stays on the outline
    sway=[],            # channels that may move the part (HairFront, HairSide, Twin, Arm, BallX, ..., h0..h5 hidden tracks); Breath is always on
    swing=0.0,          # hair: degrees the outer end turns at channel value 1 (sway.py)
    cull=0.0,           # triangles squeezed below this share of their rest area are not drawn
    flip=False,         # triangles turned over are not drawn
    switch=None,        # head angle from which the far-side part lies behind the face
    far=False,          # the far-side part lies behind everything from order.first degrees on (pigtails)
    under=None,         # name of a group whose far half lies under its near half (glasses)
    always=False,       # cut from a side picture but shown at every turn: its way is one smooth bend of the whole piece
    mirror=True,        # '.r' shares the numbers of '.l', mirrored
    ride=None,          # base name of the part whose numbers are used too (shine rides on iris)
    expr=[],            # expression keys the part answers to: eye, brow, mouth, wide
    fade=[],            # opacity: [[channel, [[value, opacity], ...]], ...]; channels: turn, aturn, far (head), bturn (body, -30..30), eye, crease, open, pout,
                        # or a name with a capital letter: a control of its own (Cheek, EyeGlow, TongueOut, Jacket ...), see OC.shows
    mask=None,          # base name of the part that cuts this one
    inside=0.,          # a flat piece this many units behind the surface (tongue): at a turn it gets narrower as a whole, keeps both ends and stays away from the edge of the face
    block=False,        # part of the lower body, which moves as one stiff piece with the belt (views.lower)
    seat=None,          # [y0, y1]: above y0 this part goes with the neck at a turn, below y1 its own way (upper edge of chest or shirt)
    pole=False,         # never changes its shape: shifts and leans as one piece with what carries it (neck, choker)
    solid=0.0,          # stiffness of a rigid piece (12 or more: it only shifts, turns and scales)
    hang=None,          # [strength, px, py] hangs from a point of its box
    half=None,          # 'r': a part without side suffix that uses the right-hand values (a chain on the right arm)
    turnover=None,      # [turn, height]: from this turn on only turned-over triangles above this height are drawn
    line=None,          # base name of the part whose far outline this layer follows (face contour)
    cell=20,            # mesh cell size in canonical px at unit 100
    mesh=None,          # [columns, rows] instead of cell
    rows=None,          # [from y, to y, factor]: denser mesh rows between two heights
)
CHANNELS = ['HairFront', 'HairSide', 'Twin', 'Breath', 'Arm', 'BallX', 'BallY', 'BrowY']    # fixed places 0..7; extra channels of a character follow
EVEN = {'Breath', 'BallY', 'BrowY'}                 # both sides move the same way up/down and mirrored sideways
LOCAL = {'BallX', 'BallY', 'BrowY'}                 # act before the head turn
HIDDEN = 6                                          # hidden sway tracks per side


def formula(text, env):
    """value of an arithmetic expression from a character file: numbers, + - * / **, the names and functions of env. Anything else is refused,
    so a file from somebody else cannot run code"""
    op = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power}

    def ev(q):
        if isinstance(q, ast.Constant) and type(q.value) in (int, float):
            return float(q.value)
        if isinstance(q, ast.Name) and q.id in env and not callable(env[q.id]):
            return env[q.id]
        if isinstance(q, ast.BinOp) and type(q.op) in op:
            return op[type(q.op)](ev(q.left), ev(q.right))
        if isinstance(q, ast.UnaryOp) and isinstance(q.op, (ast.USub, ast.UAdd)):
            return -ev(q.operand) if isinstance(q.op, ast.USub) else ev(q.operand)
        if isinstance(q, ast.Call) and isinstance(q.func, ast.Name) and callable(env.get(q.func.id)) and not q.keywords:
            return env[q.func.id](*[ev(v) for v in q.args])
        raise ValueError(f'"{text}": only numbers, + - * / **, {", ".join(env)} are allowed')
    return ev(ast.parse(str(text), mode='eval').body)


def base(n):
    return n.split('.')[0]


def side(n):
    return n.partition('.')[2]


def c_at(c, v):
    return float(c['turns'][v]['at'])


def read(path):
    with open(path, encoding='utf8') as f:
        return json.load(f)


class OC:
    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.dir = os.path.dirname(self.path)
        c = self.c = read(path)
        self.name = c['name']
        self.title = c.get('title', c['name'])
        self.work = self.at(c.get('work', 'work'))
        self.cx = float(c['axis'])
        self.unit = float(c['unit'])
        m = self.marks = {k: float(v) for k, v in c['marks'].items()}
        self.hy, self.ny = m['head'], m['neck']
        # px that count as one unit on the body. Heads and bodies differ in size: with a big head on a small body the head's unit would give the body too much
        # depth and shift. It is the unit of the head for usual builds and less for a short trunk; "body": factor in oc.json sets it by hand
        self.bu = self.unit * float(c['body'] if 'body' in c else np.clip((m['hip'] - m['shoulder']) / (3.6 * self.unit), .2, 1.))
        self.neckblend = c.get('neckblend', [self.ny - .6 * self.unit, self.ny + .3 * self.unit])
        self.heights = c.get('heights') or self._heights()
        self.texels = int(c.get('texels', 4))
        self.roles = {k: {**DEFAULT, **v} for k, v in read(os.path.join(ASSETS, 'roles.json')).items() if not k.startswith('_')}
        if 'mirror' in c:                                           # "mirror": false gives every right part numbers of its own
            for v in self.roles.values():
                v['mirror'] = bool(c['mirror'])
        s = c.get('span', [30, 30])                                 # "span": [head, body]: slider 30 of this character is slider `head` of the template
        self.span = [float(q) / 30 for q in (s if isinstance(s, list) else [s, 30])]
        # "yaw": 78: degrees the head turns at slider 30, even steps; needs side pictures at about 45 and 90 degrees. A list: degrees at slider 5, 10 ... 30
        y = c.get('yaw')
        self.yaw = None if y is None else float(y if not isinstance(y, list) else y[-1])
        self.yaws = None if y is None else [float(v) for v in y] if isinstance(y, list) else [y * (i + 1) / 6 for i in range(6)]
        for v in self.roles.values():
            v['switch'] = None if v['switch'] is None else v['switch'] / self.span[0]
            v['fade'] = [[k, [[a / self.span[0], b] for a, b in p]] if k in ('turn', 'aturn', 'far') else [k, p] for k, p in v['fade']]
        for k, v in c.get('roles', {}).items():
            like = v.get('like')
            self.roles[k] = {**self.roles.get(like or k, DEFAULT), **{a: b for a, b in v.items() if a != 'like'}}
        self.extra = [q if isinstance(q, dict) else dict(n=q) for q in c.get('channels', [])]
        n = [q['n'] for q in self.extra]
        self.products = [f'{a}*{b}' for a, b in (('Tail', 'Tail'), ('TailTip', 'TailTip'), ('Tail', 'TailTip')) if a in n and b in n]      # second order of a rod
        self.stand = bool((c.get('lower') or {}).get('with')) and c.get('motion', 'stiff') == 'stiff'      # legs with joints (legs.py): they answer to lean and height of the body themselves
        self.sw = CHANNELS + n + self.products + (['BodyZ', 'BodyY'] if self.stand else [])
        self.even = EVEN | {'BodyY'} | {q['n'] for q in self.extra if q.get('even')}
        self.local = LOCAL | {q['n'] for q in self.extra if q.get('local', True)}
        self.local |= {q for q in self.products if q.split('*')[0] in self.local}
        self.parts, self.at_ = [], {}
        for row in c.get('parts', []):
            n, role, more = (list(row) + [{}])[:3]
            if role not in self.roles:
                raise ValueError(f'{n}: role "{role}" is not in assets/roles.json nor in "roles" of {path}')
            for q in ([n[:-1] + 'l', n[:-1] + 'r'] if n.endswith('.*') else [n]):
                a = {**copy.deepcopy(self.roles[role]), **more, **(more.get('sides') or {}).get(q[-1], {}), 'role': role}      # "sides": {"r": {"switch": 11}}: attributes of one side only
                a.pop('sides', None)
                if role == 'teeth' and 'low' in q.lower():          # a turned mouth does not show its lower teeth: folded at the far corner they would stay as white crumbs
                    a['fade'] = a['fade'] + [['aturn', [[12 / self.span[0], 1], [18 / self.span[0], 0]]]]
                bad = set(a) - set(DEFAULT) - {'role', 'cut', 'note'}
                if bad:
                    raise ValueError(f'{q}: unknown attributes {sorted(bad)}')
                if self.stand and a['block'] and role == 'leg':
                    a['mirror'], a['sway'] = False, a['sway'] + ['BodyZ', 'BodyY', 'h5']
                self.parts.append(q)
                self.at_[q] = a
        self.casts = []
        if c.get('casts'):
            self._casts(c['casts'])
        if not self.by_role('lashshut'):                            # without a picture of its own for the closed eye the lash stays and bends down (template.lash_keys)
            for n in self.by_role('lash'):
                self.at_[n]['fade'] = [q for q in self.at_[n]['fade'] if q[0] != 'eye']
        # controls that only show or hide parts: name -> label, value at rest. "shows": {"Jacket": {"label": "Jacket", "default": 1}} in oc.json
        self.shows = {k: dict(label=re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', k).capitalize(), default=0., **{}) for n in self.parts for k, _ in self.at_[n]['fade'] if k[0].isupper()}
        for k, v in c.get('shows', {}).items():
            if k in self.shows:
                self.shows[k].update(v)
        self.twins = {}                                             # (name, side picture) -> name of the twin
        for v, t in c.get('twins', {}).items():
            self._twins(v, t if isinstance(t, dict) else {'parts': t})

    def _casts(self, o):
        """"casts": {"on": "Face", "of": ["LockA", ...], "color": "#f5a9ae", "shift": [0, 3.5], "grow": 0.8}: every named lock throws a shadow on the
        face. The shadow is a layer right above the skin with the outline and all numbers of its lock (plain.casts makes its paint). The light comes from the
        front: the shadow of locks beside the face goes when the head turns ("fade": opacity by the size of the turn, "side": more such locks)"""
        on = o.get('on') or next(n for n in self.parts if self.at_[n]['role'] == 'face')
        i = self.parts.index(on)
        for n in [n for n in self.parts if n in o['of'] or base(n) in o['of']]:
            m = base(n) + 'Cast' + ('.' + side(n) if side(n) else '')
            i += 1
            self.parts.insert(i, m)
            self.at_[m] = {**copy.deepcopy(self.at_[n]), 'role': 'cast', 'ride': base(n), 'mask': base(on), 'switch': None, 'far': False, 'cut': None, 'like': self.at_[n]['role']}
            if self.at_[n]['role'] in ('sidelock', 'flick', 'hang', 'pigtail') or base(n) in o.get('side', []):      # one light from the front: hair beside the face throws nothing onto a cheek that has turned
                self.at_[m]['fade'] = self.at_[m]['fade'] + [['aturn', [[a, b] for a, b in o.get('fade', [[3, 1], [10, 0]])]]]
            self.casts.append(n)

    def _twins(self, v, t):
        """"twins": {"045": [names] or {"parts": [names], "at": [9, 17]}}. A part that is wide and well seen in a side picture but narrow
        in the neutral one would have to be stretched; its twin is the same part with the paint of the side picture. It moves exactly
        like the first one, comes in over it between the two slider values and then the first one goes (thin and soft paint changes at
        the same time). "new": parts cut from the side picture alone that come with them (ear, back hair), "gone": parts of the neutral or of a nearer
        picture that go. "always": names of those whose twin stands for them at every turn, so nothing changes on the way. "when": {name: [a, b]} other slider values for single
        parts: near locks change early, where both paints still lie on each other, bangs late. "cut": cut options for all twins of this picture ("flow": false keeps the drawn outline). Names as in "fields", also "@strands": every strand seen in that picture, and "-Name": not this one."""
        from .views import turns, strand_of, pick
        m_, g, l = turns(self)[v], -1 if c_at(self.c, v) < 0 else 1, []
        for n in t['parts']:
            if n == '@strands':
                l += [q for q in m_.get('strands', {}) if q in self.at_ and not strand_of(m_, q).get('hidden')]
            elif n[0] == '-':
                l = [q for q in l if q not in pick(self, [n[1:]])]
            else:
                l += pick(self, [n])
        masks = {q['mask'] for q in self.at_.values() if q['mask']}
        when = {q: w for k, w in t.get('when', {}).items() for q in pick(self, [k])}
        span = lambda n, k, d: when.get(n) or t.get(k, d)
        for n in sorted(dict.fromkeys(q for q in l if q not in self.twins.values()), key=self.parts.index):
            m = base(n) + v + n[len(base(n)):]
            q = copy.deepcopy(self.at_[n])
            soft = q['role'] in ('hairshade', 'mark', 'brow', 'crease', 'nose', 'noseline', 'lipshade')
            q['cut'] = {'view': v, 'twin': n, **t.get('cut', {})}
            by, (a, b) = ('turn', span(n, 'at', [9, 17])) if q['follow'] in ('head', 'neck') else ('bturn', span(n, 'bodyat', [12, 20]))      # clothes go with the body
            q['fade'] = q['fade'] + [[by, sorted([[g * a, 0], [g * b, 1]])]]
            end = .005 if base(n) in masks or n in masks else 0      # what cuts another part stays there, unseen
            if n in pick(self, t.get('always', [])):                # one piece for the whole range: the paint of the side picture also in the neutral pose
                q['fade'], q['always'] = q['fade'][:-1], True
                self.at_[n]['fade'] = self.at_[n]['fade'] + [[by, [[-30, end], [30, end]]]]
            else:
                self.at_[n]['fade'] = self.at_[n]['fade'] + [[by, sorted([[g * a, 1], [g * b, end]] if soft else [[g * b, 1], [g * (2 * b - a), end]])]]
            if n in m_.get('behind', []):
                f = next(i for i, q_ in enumerate(self.parts) if self.at_[q_]['role'] == 'face')
                q['switch'] = None
                self.parts.insert(f, m)                             # far side: behind the face, in the same order among themselves
            else:
                self.parts.insert(self.parts.index(n) + 1, m)
            self.at_[m] = q
            self.twins[n, v] = m
        h, b = 'turn', 'bturn'                                      # whole pieces of the side picture come and what they stand for goes at the same time
        for q, on in (('new', True), ('gone', False)):
            for n in pick(self, t.get(q, [])):
                by, (a, e) = (h, span(n, 'at', [9, 17])) if self.at_[n]['follow'] in ('head', 'neck') else (b, span(n, 'bodyat', [12, 20]))
                p = [[g * a, 0], [g * e, 1]] if on else [[g * e, 1], [g * (2 * e - a), 0]]
                self.at_[n]['fade'] = self.at_[n]['fade'] + [[by, sorted(p)]]

    def at(self, p):
        """path relative to the character file"""
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(self.dir, p))

    def data(self, *p):
        q = os.path.join(self.work, *p)
        os.makedirs(os.path.dirname(q), exist_ok=True)
        return q

    def __getitem__(self, n):
        return self.at_[n]

    def attr(self, n, k):
        return self.at_[n][k]

    def hips(self):
        """what goes with the belt as one piece: the parts of "lower": {"with": [...]}, skirt and tail"""
        o = self.c.get('lower') or {}
        q = o.get('with', [])
        on = [n for n in self.parts for m in q if n == m or (m.endswith('.*') and base(n) == m[:-2])]
        return set(on) | {n for n in self.parts if on and self[n]['role'] in ('skirt', 'animaltail')}

    def by_role(self, *roles):
        return [n for n in self.parts if self.at_[n]['role'] in roles]

    def _heights(self):
        """knots of the body profile (how much of turn, roll and shift arrives at a height): between shoulders and feet"""
        m = self.marks
        k = [m['shoulder'], m['waist'], m['hip'], m['knee'], m['foot']]
        return [k[0], k[0] + .36 * (k[1] - k[0]), k[0] + .63 * (k[1] - k[0]), k[1], .5 * (k[1] + k[2]), k[2], .5 * (k[2] + k[3]), k[3], .5 * (k[3] + k[4]), k[4]]

    def depth(self, n, x, y):
        """first guess of depth in px at rest places x, y"""
        w = self.bu if self.at_[n]['follow'] in ('body', 'arm') else self.unit
        s = (np.asarray(x, np.float64) - self.cx) / w
        v = (np.asarray(y, np.float64) - self.hy) / self.unit
        env = dict(u=np.abs(s), s=s, v=v, sqrt=lambda q: np.sqrt(np.maximum(q, 0)), abs=np.abs, max=np.maximum, min=np.minimum, clip=np.clip)
        return np.broadcast_to(np.asarray(formula(self.at_[n]['z'], env), np.float64), s.shape) * w

    def rows(self, n, b, y0, h):
        """places (0..1) of the b mesh rows of a part that begins at y0 and is h px high. "rows": [from, to, factor] in the character file: rows
        that many times denser between two heights, for nose, lips and chin of a profile"""
        q = self.at_[n].get('rows')
        if not q:
            return np.linspace(0, 1, b)
        y = np.linspace(y0, y0 + h, 2000)
        w = np.cumsum(np.where((y > q[0]) & (y < q[1]), float(q[2]), 1.))
        return np.interp(np.linspace(w[0], w[-1], b), w, np.linspace(0, 1, 2000))

    def mesh(self, n, w, h):
        """columns and rows of the mesh for a part of w x h canonical px"""
        a = self.at_[n]
        if a['mesh']:
            return tuple(int(v) for v in a['mesh'])
        c, m = a['cell'] * self.unit / 100, max(1., 20. / a['cell'])
        return int(np.clip(round(w / c) + 2, 3, 11 * m)), int(np.clip(round(h / c) + 2, 3, 13 * m))
