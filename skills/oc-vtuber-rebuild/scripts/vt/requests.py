"""Art requests: when a character exists as a few stills only, some pictures are worth asking for before anything is guessed.
write() puts input pictures and a prompt list into an inbox folder; intake.py reads what comes back.

"art" in oc.json (all optional):
  who    one sentence on the character, repeated in every prompt because prompts are pasted one at a time
  keep   side facts that generators like to swap (eye colours, a parting, one earring), by side of the PICTURE
  near   {"left": "...", "right": "..."}: the eye that comes nearer when the head turns to that side of the picture
  bare   what "bare head" removes; stays: what must stay on it
  behind what the back hair request shows; collar: the empty garment around the neck
  skip   request ids that make no sense for this character"""
import os
import numpy as np
import cv2
from .picture import imread, imwrite, over, enlarge

STYLE = 'Same line weight, same flat anime cel shading, same colours as in the attached picture. Plain pure white background, no text, no border, no extra objects. Square picture, largest size available.'
KIND = dict(                                  # what must not change, by kind of request; a prompt must not contradict its own change
    over='Edit the attached picture{first}. {who} The result is laid exactly over the attached picture afterwards, so everything that is not named below keeps its exact place, size and shape. ' + STYLE + ' Change only this: ',
    turn='Edit the attached picture{first}. {who} Same character, same canvas, same distance, same size of the head; collar and shoulders stay exactly where they are. {keep} ' + STYLE + ' Change only the direction of the head: ',
    sheet='Use the attached picture as the model for character and style. {who} ' + STYLE + ' ')
# id, kind, file name, pictures to attach, what it is for, the change
LIST = [
    ('bare', 'over', 'bare head', ['head'], 'face behind the hair: forehead, temples, cheeks, whole lashes, brows and marks',
     'remove {bare}. Show the head below it, like a mannequin without a wig: a smooth round bald head with clean skin, the full forehead, both temples, both cheeks down to the jaw line and the whole neck, '
     'with the same soft shading. {stays} stay exactly where they are and are now completely visible, also the parts that the hair covered. No ears on the sides of the head.'),
    ('shut', 'over', 'eyes closed', ['head'], 'blink: lash line and lid skin',
     'both eyes are gently closed, as in the middle of a slow blink. Each eye is one dark lash line that bows slightly downward and lies where the lower lid was, with the same pointed lashes at the outer end and one thin lid crease above it. '
     'No white, no iris and no glint can be seen; there is plain skin where the open eye was. Brows, mouth, nose, cheeks and hair do not change.'),
    ('mouths', 'sheet', 'mouths', ['head'], 'speech and moods',
     'Make a sheet of nine equal square cells, 3 columns and 3 rows, with thin white gaps. Every cell shows the same small part of this face from the front, from just under the nose to just under the chin, at the same size and place. Only the mouth differs. '
     'Row 1: closed relaxed smile; small pout with the lips pushed forward; closed wide grin. '
     'Row 2: speaking "ah", wide open and tall; speaking "ee", wide and low with the upper teeth showing; speaking "oo", small and round. '
     'Row 3: speaking "eh", half open; speaking "oh", a tall round opening; open happy laugh with upper teeth and tongue. '
     'Thin dark mouth line as in the attached picture, dark inside, soft pink tongue, one clean band of upper teeth without gaps. No labels.'),
    ('left30', 'turn', 'turn left 30', ['head', 'left'], 'side view of the head within the range of the model',
     'the head is turned by 30 degrees toward the LEFT edge of the picture. Nose, mouth and chin point to the left. {near_left} is now nearer to the viewer and wider, the other eye is further away and narrower, but both eyes stay fully inside the face outline. '
     'The nose is visible as a small pointed tip. The eyes look where the face points. Neck, collar and shoulders keep facing the front. Use the second picture to see how head and hair look from the side.'),
    ('right30', 'turn', 'turn right 30', ['head', 'right'], 'the same for the other side',
     'the head is turned by 30 degrees toward the RIGHT edge of the picture. Nose, mouth and chin point to the right. {near_right} is now nearer to the viewer and wider, the other eye is further away and narrower, but both eyes stay fully inside the face outline. '
     'The nose is visible as a small pointed tip. The eyes look where the face points. Neck, collar and shoulders keep facing the front. Use the second picture to see how head and hair look from the side.'),
    ('down', 'turn', 'look down 20', ['head'], 'lowered head',
     'the head is lowered by 20 degrees, chin toward the chest, still facing the front, not turned or tilted to a side. Eyes, nose and mouth sit lower on the face and closer together, the chin covers part of the neck, more of the top of the head can be seen, the bangs hang a little further over the eyes. '
     'The upper lids are lowered a little, the eyes look at the viewer.'),
    ('up', 'turn', 'look up 20', ['head'], 'raised head',
     'the head is raised by 20 degrees, chin up, still facing the front, not turned or tilted to a side. Eyes, nose and mouth sit higher on the face, the underside of the chin can be seen as a soft shaded area above the neck, more of the neck is visible, less of the top of the head can be seen. '
     'The eyes look at the viewer.'),
    ('collar', 'over', 'empty collar', ['head'], 'cloth behind neck and hair',
     'remove the head, the hair and the neck completely. Show {collar} as if worn by an invisible person, with its whole inside and the back edge that was hidden behind the neck and the hair. Nothing floats above it.'),
    ('behind', 'over', 'back hair', ['head', 'back'], 'hair behind the neck and between the locks',
     'show {behind} alone, as one complete shape seen from the front, as if face, neck, body, ears, bangs and side locks were erased. Its inner surface, where the head was, is fully painted in the darker shade that hair has in the shadow behind a neck. Same position, same outline and the same hair tips as in the attached picture.'),
    ('left15', 'turn', 'turn left 15', ['head', 'left'], 'half way of the turn',
     'the head is turned slightly, by 15 degrees, toward the LEFT edge of the picture. {near_left} is a little nearer to the viewer. The eyes look where the face points. Neck, collar and shoulders keep facing the front.'),
    ('right15', 'turn', 'turn right 15', ['head', 'right'], 'half way of the turn, other side',
     'the head is turned slightly, by 15 degrees, toward the RIGHT edge of the picture. {near_right} is a little nearer to the viewer. The eyes look where the face points. Neck, collar and shoulders keep facing the front.'),
    ('smile', 'over', 'eyes smiling', ['head'], 'happy closed eyes',
     'both eyes are closed in a happy smile. Each eye is one dark lash line arched upward, with the same pointed lashes at the outer end. No white, no iris and no glint can be seen. Mouth, brows, cheeks and hair do not change.'),
    ('clean', 'over', 'head clean', ['head'], 'sharper lines for all textures of the head',
     'nothing in the drawing, only the quality. Redraw it at full resolution with crisp, clean, even linework and smooth cel shading. Every lock of hair, every highlight, both eyes, all marks and the mouth keep their exact shape and place.'),
]
CLIP = ('Animate the attached picture. {who} Locked camera, plain white background, the character stays in place, identity, line art and colours do not change. The shoulders keep facing the front. Slow and even, 8 to 10 seconds: '
        'the head turns to the left, back to the front, to the right, back to the front; it looks up, back, looks down, back; then two slow blinks; then a few words are spoken with clear mouth shapes. No zoom, no cuts, no effects.')


def frame(oc, up=None):
    """square of the head picture in canonical px"""
    m, u = oc.marks, oc.unit
    s = (oc.c.get('art') or {}).get('size') or 3.8 * u
    y = (oc.c.get('art') or {}).get('top')
    y = m['eye'] - 1.95 * u if y is None else y
    return [oc.cx - s / 2, y, oc.cx + s / 2, y + s]


def write(oc, folder, size=1536, sides=None):
    """inputs/*.png, frame.json, Requests.md. sides: {'left': file or view, 'right': ..., 'back': ...}; views whose direction was read
    from the picture (see references/intake.md), not taken from a file name"""
    import json
    from .cut import source
    art = oc.c.get('art') or {}
    b = frame(oc)
    os.makedirs(os.path.join(folder, 'inputs'), exist_ok=True)
    sides = dict(art.get('sides') or {}, **(sides or {}))
    have = {}
    for k, v in dict(head=None, **sides).items():
        a = source(oc, v)
        n = oc.texels
        x0, y0, s = b[0] * n, b[1] * n, (b[2] - b[0]) * n
        M = np.array([[size / s, 0, -x0 * size / s], [0, size / s, -y0 * size / s]], np.float32)
        flat = over(a, np.ones(3, np.float32)).astype(np.float32)
        q = cv2.warpAffine(flat, M, (size, size), flags=cv2.INTER_AREA if size < s else cv2.INTER_CUBIC, borderValue=(1, 1, 1))
        imwrite(os.path.join(folder, 'inputs', k + '.png'), q)
        have[k] = f'inputs/{k}.png'
    json.dump(dict(oc=oc.name, box=b, size=size, files={f'{i + 1:02d} {q[2]}.png': q[0] for i, q in enumerate(LIST)}), open(os.path.join(folder, 'frame.json'), 'w'), indent=1)
    near = art.get('near') or {}
    fill = dict(who=art.get('who', ''), keep=art.get('keep', ''), bare=art.get('bare', 'all hair completely'), stays=art.get('stays', 'Eyes, lashes, brows, nose and mouth'),
                collar=art.get('collar', 'the collar'), behind=art.get('behind', 'the hair that hangs behind the head and the neck'),
                near_left=near.get('left', 'The eye on the right side of the picture'), near_right=near.get('right', 'The eye on the left side of the picture'))
    o = [f'# {oc.name}: pictures that would help', '',
         'Sorted by use: each one helps alone, the first five help most. Attach the named input picture, paste the prompt, save the result in this folder under the given name. Suggested service for the images: GPT. The size does not matter as long as the picture is square and the framing stays the same.', '',
         'Locks of hair have their own list: `locks/Locks.md`, with every lock alone and its complete outline.', '',
         'Check before saving: ' + (art.get('keep') or 'Left and right are not swapped.') + ' Turned heads point to the side that the name says.', '']
    for i, (id_, kind, name, att, why, text) in enumerate(LIST):
        if id_ in (art.get('skip') or []):
            continue
        at = [have[q] for q in att if q in have]
        first = ' (the first one)' if len(at) > 1 else ''
        t = text if len(at) > 1 or len(att) == 1 else text.replace(' Use the second picture to see how head and hair look from the side.', '')
        o += [f'## {i + 1:02d} {name}', '', f'1. Attach: {" and ".join("`" + q + "`" for q in at)}', f'2. Save as: `{i + 1:02d} {name}.png`', f'3. Used for: {why}', '', '```text', (KIND[kind].format(first=first, **fill) + t.format(**fill)).replace('  ', ' '), '```', '']
    o += ['## 14 clip (only if the client can make video)', '', f'1. Attach: `{have["head"]}`', '2. Save as: `14 clip.mp4`', '3. Used for: real motion of head, hair and mouth, worth more than any single still', '', '```text', CLIP.format(**fill).replace('  ', ' '), '```', '']
    f = os.path.join(folder, 'Requests.md')
    open(f, 'w', encoding='utf8', newline='\n').write('\n'.join(o))
    return f
