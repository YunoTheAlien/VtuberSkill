# Intake: from pictures to oc.json

## What to ask the user for

Ask for these at the start, in plain words. Everything is the user's own material or material they want to reference: no other character is part of this skill, because pictures and clips of one character muddle up the next one.

1. **Pictures of the character**: see "What to use".
2. **An image service.** People may need another service to generate images of hair or items for the full body; Claude can finish it off. Highly suggested: GPT for images and Claude for everything else.
   Claude writes the input pictures and the prompts (`oc.py ask`), the user runs them in the image service and saves the results in the same folder, Claude takes them back, fits them and builds on (`oc.py intake`).
   Say which pictures would help most and that the work goes on without them, with invented paint for what is hidden.
3. **Training videos.** It is best to provide training videos of what they want to replicate, in terms of overall performance, faces and other items, so that Claude can use that data to figure out the best way to get the final results.
   Referencing is fine. What makes a good clip: [clips.md](clips.md).
4. **Wishes**: expressions and their keys, what must stay as drawn, which program and camera will be used.

## What to use
1. One finished front picture, full body, arms free of the body, plain background, 900 px high or more. This is the neutral pose and the coordinate system.
2. Pictures turned about 45 degrees to both sides, the same distance and height. They are the end points of the turn.
3. Profile and back views: not needed for the first page. They hold paint that is hidden in front (tail, back hair, hood) and allow a wider turn later.
4. Clips of the character or of a model in the same style: hair motion, mouth shapes, proportions (clips.md).
5. A generator's side pictures are not consistent: hips pushed forward, accessories moved, eyes swapped. Treat them as guides and note what contradicts the front.

## Reading the direction
Write down for each picture: nose and toes point to the screen's left or right; which eye is nearer; which ear covers which. Facing LEFT = negative `at`. File names such as 045 or 315
may mean anything. Check again after every import of a new picture.

## start
`oc.py start` writes the usual rows and reads `axis`, `unit` and `marks` from the picture: eyes, chin, face width, hips and sole of this figure, whatever its height or head size. Look at `work/look/start.png`: green lines were read, red ones are
estimates. Correct what lies wrong, with close-ups of `oc.py view` (numbered grid):

| key | meaning |
|---|---|
| `axis` | x of the middle of the face: half way between the inner eye corners, over the chin tip |
| `unit` | half the width of the face at eye level; most default sizes are multiples of it |
| `marks.head` | centre of the skull, about .2 unit above the eyes; `eye`, `chin`, `neck` (joint, near the chin), `shoulder`, `waist`, `hip` (hip joints), `knee`, `foot` (sole) |
| `source.neutral.holes` | points in background gaps that are enclosed (between arm and body, between tail and leg). Gaps above the chin (a loop of hair) are only found when given here: eye whites look like a white ground |
| `span` | `[head, body]`: slider 30 of this character equals slider `head` of the measured template. `oc.py match` prints the right value |
| `body` | size of the body in units, read from shoulder and hip; 1 for a tall figure, about .35 for a chibi. Only needed when the trunk moves too much or too little |
| `mirror` | false gives every right part its own numbers; use it as soon as the character is not symmetric |
| `channels` | extra swing channels: `{"n": "Ear", "sides": true}`, `{"n": "Tail"}`, `{"n": "TailTip"}` |

The first `view` enlarges the whole picture four times and keeps it in `work/enlarged`. That takes a few minutes per picture and happens once.

## Only a front picture
1. `start` without `--views`, then steps 2 to 4, 6, 7 and 9. Step 5 has nothing to read.
2. `"span": [17, 30]`: the head turns about as far as the front paint carries. More makes the far half of the face a thin strip. When the white of a large far eye reaches the face outline at slider 30, take 14 or 15.
3. `"drag": {"x": 0.26}` when head and body are drawn without much depth; the default .5 suits characters with side pictures.
4. Depth comes from the roles. Look at wide clothes and at pigtails at both ends: a far pigtail in front of the shoulder needs another `z`, a wide top a flatter one.
5. `start` measures the axis from the mirror image and copies the pictures into the character's folder. Set every height that is red in `start.png` by eye.
6. Say in the report that everything behind the front view is inferred, and which pictures would allow a wider turn.

## Rows
`["Name.*", "role", {attributes, "cut": {...}}]`, back to front. The role (assets/roles.json) decides what carries the part, its depth, its swing and its expressions.
Attributes are explained in `scripts/vt/config.py`, cut data in `scripts/vt/cut.py`. Rows without `cut` are left out, so a model can grow step by step: face and neck first, then hair,
then clothes.

New machine or changed scripts: `python scripts/selftest.py <empty folder>` takes plain test shapes through the whole way in one to two minutes and removes them after a PASS.

Order of the build, from the skeleton to the finished model: [fast-start.md](fast-start.md).

## Asking for missing artwork
Suggested service: GPT for the images, Claude for everything else. Any other service or a person who draws works the same way, because only the files count.

`oc.py ask oc.json -o <inbox>` writes input pictures and prompts:

| `--set` | folder | what |
|---|---|---|
| `stills` | `<inbox>/Requests.md`, `inputs/` | whole heads: bare head, closed eyes, mouths, turned heads, back hair, empty collar |
| `locks` | `<inbox>/locks/Locks.md` | every lock of hair alone, with its complete predicted outline |
| `items` | `<inbox>/items/Items.md` | items of the full body that hide something or are partly hidden: jacket, sleeves, skirt, boots, tail, hood ...; `--only Boot,Jacket` asks for named parts |

The user attaches the picture, pastes the prompt, saves the result under the name that is given there (`locks 1 done.png`, `items 3 done.png`, `01 bare head.png`). Then `oc.py intake oc.json -o <inbox>` takes over what has arrived, whatever is
still missing, and prints for each piece how well it fits. Look at `art/locks/check/` and `art/stills/check/`, then cut the parts again.

What works with image services:
1. One change per prompt, "edit the whole picture, change only this". Then the result can be laid over the original.
2. A prompt must not contradict its own change, and it is pasted alone: repeat who the character is.
3. Every prompt states what must not swap sides (eye colours, parting).
4. Amounts as measures, not as adjectives.
5. Hidden layers as a chain: each picture has one layer less than the one before.
6. Finished art comes back shifted and recoloured; `oc.py intake` registers it and compares before it is stored.
