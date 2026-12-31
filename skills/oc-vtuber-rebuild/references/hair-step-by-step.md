# Hair, step by step

How the hair part of this skill was learned, and the order of work that came out of it. [hair.md](hair.md) is the short list of keys and rules; this chapter tells why they are there.
Hair took more rounds than all other parts together, because it is the part that is most hidden in a drawing and moves most in a model.

Contents: 1 What went wrong and what fixed it. 2 The order of work. 3 Numbers that worked. 4 Artwork from an image service. 5 Hair from training videos. 6 Checks.

## 1. What went wrong and what fixed it

| tried | what the user saw | why | what works |
|---|---|---|---|
| cut out only the visible pieces of each lock | gaps and stumps as soon as the head turned | a drawing shows about half to two thirds of a lock, the rest lies under its neighbours | every lock is one complete object from a hidden root to a pointed tip |
| join visible piece and predicted rest | "a weird cut into the hair like a dent", blunt ends, frayed joints | two outlines of different origin meet in the middle of the lock | fit both edges again over the whole length (`flow`): width grows from the root to one belly and shrinks to the tip, drawn edges count far more than predicted ones |
| end the lock where the drawing stops showing it | roots that hang on nothing | the root was not deep enough under the lock above it | go on under the neighbour by a fixed share of the length, in shade, without highlight |
| one picture per head angle, faded into each other | colour jumps from dark to light at one slider position, hair that vanishes | two drawings never agree in tone, and a fade needs a successor | one lock, one paint for the whole turn. The side drawing only tells where the lock lies there |
| fade far locks out | bald spots, sudden holes | nothing took their place | far locks never fade, they go behind something: face, neck, near lock |
| a flat dark block behind the face | "hair feels hollow", a hole at the back of the head | no strands, straight lower edge | back hair with strand paint and pointed ends, cap in the same colour above it |
| take paint from a side drawing or a layer model | some locks look cel shaded, hard black edges | flat bands with hard steps beside soft paint | `even`, `gentle`, `calm`: bands become gradients inside the ink lines, thin lines that fade towards the root |
| smooth everything afterwards | mushy tips, lost curls | smoothing hides the fault and the drawing | remove the cause (missing overlap, wrong matching point), keep real curls with `wave` |
| coarse mesh | kinks at the root when a lock swings | the bend happens in one or two triangles | `"cell": 7` for locks |
| bend by moving the tip sideways | locks get longer when they swing | a sideways shift is no rotation | the lock is a rod that turns about its root, plus a lag of its outer half |
| all locks with the same swing | hair moves as one helmet | real locks differ in length and place | groups with own pendulums, left and right at slightly different speed |

Three sentences sum it up:

1. Hair is not a texture with holes, it is a stack of finished objects.
2. A lock that looks right alone, on a bright, a dark and a saturated ground, looks right in motion; a lock that needs its neighbour to hide a fault will show it.
3. When something looks wrong during the turn, the place of the lock or its order is wrong, hardly ever its paint.

## 2. The order of work

1. **Read the style before cutting.** Where is the parting? Which way do the crown locks run? Which locks lie on top? Is there a cap, a fringe, side locks before the ears, flicks to the outside, back hair behind the neck? Write the list down from back to front. That list is the draw order.
2. **Decide what is one lock.** What could swing alone is one lock. A fork that moves as one stays one. Simple hair with two pigtails needs about six; a layered short cut ended at about forty (nine in front, the rest in pairs at the sides and behind). Do not cut strands that are only drawn lines.
3. **Cap first.** `HairCap` in the plain hair colour, larger than the hair line by about a tenth of the face width, no drawn line at the parting. Whatever opens later shows hair and not skin.
4. **One lock of each kind.** Give `stroke` (middle line, root to tip), `start` for the hidden beginning, `barrier` where the drawing has no line between two locks. Cut with `oc.py cut --only NAME --box ...`, look at it alone at 4x. Only when crown, bang, side lock and back hair have one good lock each, do the rest.
5. **Roots.** Each root lies deep under the lock in front of it (shares in chapter 3), is thin, rounded, darker and has no highlight.
6. **Tips.** Last point of the stroke = drawn tip. A stroke that stops earlier rounds the lock off too early. No tip ends in a cut, a square or a needle.
7. **Back hair.** A mass with strand paint and three to six pointed ends, wide enough to fill the outline of the head at the full turn. A second, darker layer behind the neck when the neck becomes visible.
8. **Neutral pose.** `oc.py rest`: with all locks in place the front must look like the drawing. Then hide the locks one by one: below each one there is finished hair, never skin or background.
9. **Shading.** Compare the locks side by side on one sheet. A lock that is drawn far bolder than its neighbours gets `gentle`, bands get `even`, dirt left by an ear or a pin gets `calm`. Good locks stay untouched.
10. **Turn.** For each side picture trace both edges of each lock (`sides`), not only its middle. The upper edge of the top lock is the drawn hair line. Hide the same share of the root as in the front view. Run `oc.py turn`: it names each slider position where something swaps, jumps or fades.
11. **Order during the turn.** Far side locks go behind the face while they are still covered. Move the switch angle until no visible pixel changes at it.
12. **Swing.** Last, on finished shapes. First the groups, then single locks through `tune`.
13. **Page.** Show it. Ask to look at the root of each lock while shaking the head and at the back of the head at the full turn.

## 3. Numbers that worked

All in units of half the face width at eye level (`unit`) unless a px is given. They are starting points, not laws.

1. Share of a finished lock that the drawing hides: bangs and fringe .15 to .35, crown .4, side locks and flicks .3 to .6, back hair .5 to .85. A lock with much less has a root that is too short.
   Overlap at the sides: about .04 (2 percent of the face width).
2. Bend of a lock at full swing: fringe 6 degrees, bangs 8, side locks 11, hanging locks and pigtails 13, back hair 8, nape 5, crown 2.5.
3. The outer half arrives about a tenth of a second after the inner half. A head shake settles in one to two seconds. More looks like wet string, less like plastic.
4. The right half runs 6 to 8 percent slower than the left one, so the hair does not swing like a mirror image.
5. Far locks at a wide turn swing less than the near ones.
6. Hair shadow on the forehead: soft, 4 to 8 px under the fringe, moves with its lock, gone from the cheek once it turns away.
7. Turn tone: the mean colour of the hair moves less than about 3 of 255 per half degree.

## 4. Artwork from an image service

People may need another service to generate images of hair or items for the full body. The way back into the model matters more than the picture:

1. Cut first with what the drawing gives. The request then shows each lock at its place with its complete predicted outline; hidden areas are flat and pale. `oc.py ask --set locks` for hair, `--set items` for clothes, boots, tail and the like, `--set stills` for whole heads.
2. The predicted outline must be complete, with the root, the belly and the tip. A partial outline comes back as a partial lock.
3. Prompts ask for one change on the given picture and repeat the character's facts (`"art": {"who": ..., "keep": ...}` in oc.json).
4. What comes back is shifted by some px, a little larger and recoloured. `oc.py intake` finds the shift, adapts the tone and refuses a lock that overlaps its request by less than about .8.
5. The drawn paint stays where the drawing shows it; the finished art fills what was hidden.
6. A smoother, rounder lock beats one that keeps every jag of the first cut. When a service rounds off a jagged spot, take that shape.
7. Look at `art/locks/check/locks.png` (request, result, both outlines over each other) before cutting again.

## 5. Hair from training videos

A clip of a model whose hair moves well is worth more than any table. Take from it:

1. Which locks move together and which alone. Watch a slow turn, then a quick shake, frame by frame.
2. Angle of a lock at its largest swing, time from the head's stop to the tip's stop, number of overshoots.
3. What happens at the roots: they do not move at all against the skull.
4. What the far side does at a turn: which lock goes behind which, and at what angle.
5. Where the shadow on the forehead stays when the head turns.

Take the reaction, not the shapes and not the colours: those come from the user's own character. Quick movements hide frames, so slow the clip down before reading it.

## 6. Checks

1. Each lock alone at 4x on a bright, a dark and a saturated ground: one belly, smooth edges, no dent, no spur, pointed tip, closed root.
2. All locks of one group side by side: same line weight, same softness.
3. Each lock hidden in turn: finished hair below it.
4. `oc.py exposed`: roots (yellow) must not come into sight; predicted paint (red) may, when it looks finished.
5. `oc.py turn` in both directions, then the close-up of every position it names.
6. The back of the head at both ends of the turn, with the nod up and down.
7. Jump from one side to the other, pictures after 120, 300, 600 and 1200 ms: no lock leaves the head, no root shows, no lock passes through the face.
8. The finished page beside the last one the user called good.
