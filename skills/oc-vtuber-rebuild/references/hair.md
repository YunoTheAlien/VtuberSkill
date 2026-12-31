# Hair

The keys and rules in short. Why they are there, the order of work and what failed before: [hair-step-by-step.md](hair-step-by-step.md).

## How anime hair is layered
Roof tiles: a cap, then crown locks from the parting, then fringe and bangs, side locks over the ears' lower edge, flicks outside, back hair behind face and neck. Neighbours overlap like tiles, alternating
in front and behind. Every lock is thin at the root, has one belly, and tapers to a point. No lock ends in a cut.

1. One layer per lock that could swing alone. A fork that moves as one is one lock.
2. Roots start deep under the lock in front, in every view, not only from the front. They lie in shade, carry no highlight and fade in.
3. Behind the side locks lies back hair with strand paint (`strands`), pointed at its lower end. A plain dark block there reads as a hole.
4. No drawn line between crown and front locks at the parting; soft creases there stay soft.
5. The crown reaches below the front hair.

## Cutting a lock
`stroke` along the middle, `start` for the hidden beginning, `end` for a hidden tip, `barrier` against neighbours, `shape` for wide locks that others cross.
`flow` (on by default) fits both edges again over the whole length: the width grows to one belly and shrinks to the tip, drawn edges count far more than predicted ones. Without it the joint between
drawn and predicted outline leaves dents, blunt shoulders and sausage roots. `wave`: bends longer than this many px are kept as drawn curls.
Colours of invented strands are read from the drawn locks, never chosen.

## The turn: one lock, one paint
A lock keeps the same finished paint from -30 to 30. Do not swap it for a piece cut from a side drawing and do not fade it out: two drawings never agree in tone, so a swap is seen as a jump from dark to
light, and a fade without a successor is seen as hair that vanishes. The side drawing tells only WHERE the lock lies there. In the marks file of the side picture a strand gets `line` (middle) and `sides`
(both edges, root to tip); the lock is then fitted between those edges and only changes its foreshortening (format in views.md).

1. Trace the edges at 4x to 6x with a px grid. The upper edge of the top lock is the drawn hair line.
2. Extend an edge 4 to 8 px under a neighbour that lies on top of it, otherwise a slit opens between the two halfway through the turn.
3. Hide the same share of the lock's length under the lock above it as in the front view. A root that comes into sight makes the lock slide down the face as if it hung on nothing.
4. Check that the front line and the paint agree: a root whose paint lies beside its construction line comes out grey and stretched.
5. Locks on the far side are not faded, they go behind something: behind the face, the neck or the near lock. Hair on the back of the head moves opposite to the face, so give it a place there.
6. Cap and crown stay visible for the whole turn; the bangs lie on them and any gap shows them instead of skin.
7. Give locks a finer mesh (`"cell": 7`), the bend at the root needs it.

Hair that exists in no front view (under-hair behind the ear, nape) is the only thing taken from the side picture (`view`, `home`). It lies behind everything, so its appearance is covered.

## Hard shade bands
Paint from a side drawing or a layer model often has flat bands with hard steps that read as cel shading beside softly painted locks. `"even": {"size": 5, "share": 0.85, "rim": 0.22}` on the piece turns them
into gradients inside the ink lines; the ink itself stays. Colour that sticks out beyond the ink is paint of the neighbour: trim it.

## Soft side locks
`"cut": {"gentle": {"line": 1.25, "root": 0.3, "blur": 3, "detail": 0.25, "rim": 0.16, "tone": ["#rrggbb", 0.5]}}` paints a finished lock again: thin lines that fade out towards the root, a soft light over the belly, the
drawn detail kept by the share `detail`. Without `tone` the colours stay as drawn. Use it where a lock was drawn far bolder than its neighbours; leave locks alone that already look right.
`"calm": {"area": [[x, y], ...], "dark": 0.9}` fills an area smoothly that something else covered in the drawing (foot of an ear on the crown).
For traced side artwork `calm` does the same and `wipe` takes an area away and draws a line along the new edge. Lay its edge along the wanted outline of the lock, or it bites into the tip.

## Pigtails and buns
1. The root is closed and rounded and goes under the cap by about its own width; an open end shows as a cut when the head turns.
2. Behind the face lies the back of the head in the colour of the cap (role `nape`, no swing), wide enough to fill the outline at the full turn. The near pigtail lies in front of it, the far one behind the face.
3. Put the last point of a stroke on the drawn tip. A stroke that ends before the tip makes `flow` round the lock off too early.

## Swing
Each lock is a rod bent from its root plus a lag of its outer half. Channels `HairFront`, `HairSide`, `Twin`, hidden tracks `h0` to `h3`. The pendulums use Live2D's own arithmetic, left and right run at slightly
different speeds. The far locks swing less at a wide turn. Do not raise the values until ends whip: a head shake should settle in one to two seconds.

## Finished locks from an image service
`oc.py ask --set locks` writes sheets (suggested service: GPT): drawn paint kept, predicted area flat and pale, complete predicted outline around each lock, places stored. `oc.py intake` registers what comes back. A lock that
fits worse than about .8 overlap is not used; ask again after a change of outline. Rounded, complete shapes are preferred to pixel-true but jagged ones.
