# Body, skirt, legs, tail, swing

## Head, neck, shoulders
The head leads; neck, shoulders and hips follow about .1 s later through a soft spring. The neck shifts .35 of the head's way sideways and .28 up and down, leans up to 4 degrees, and never changes its form. Test quick shakes: nothing may
pop out of the collar.

Skin of the chest that touches the choker gets `"seat": [y0, y1]`: above y0 it goes with the neck, below y1 with the chest, so neck, choker and collar stay in line at every turn.

## Long tops
A part with the role `garment` takes its share of turn, lean and shift at the height of `marks.waist` from there downwards, so its hem falls straight. Trousers below it are `leg` rows; they turn from the hips also without side pictures.
`"heights"` in oc.json replaces the knots of the body profile (normally five marks and the points between them). It is a last resort: first check the marks.

## Hips: one level
`"lower": {"with": ["Belt", "Buckle", ...], "level": y}`. Belt, skirt and tail take turn, roll and shift at one height, so they stay locked to each other. `keep` = share of the hip offset of the side pictures.

## Skirt
A pleated skirt is a row of stiff slats, each with straight sides, its own hem and a shaded return hidden under its neighbour.
`"cut": {"slat": {"left", "right", "hem", "lap", "first"}}` and `lower.waist` = lower edge of the belt. Each slat turns about its hinge at the belt, no two by the same amount, with a small lag of its own (track h4). All slats take their place from
one smooth map belt to skirt: separate maps open gaps, clipped maps make waves. The back of the skirt is a dark layer behind the legs. Legs and shorts go with the two ends of the belt, the buckle comes round further.

## Legs (`scripts/vt/legs.py`)
Two soft rods with hip, knee and ankle, read from the paint. Everything on a leg follows the same middle line.

| key in `lower` | meaning |
|---|---|
| `stance` | distance of the feet at rest as a share of the drawn one. Wide stances turn into slanted frames when the hips shift; .8 worked for a character drawn with feet apart |
| `feet` | share of the hip way the feet follow at a turn (.5). Feet nailed to the floor look stretched, even though clips of a planted model show 0 |
| `pivot` | degrees the paint goes round the leg and the toes point to the side |
| `knee` | px the knee leads; the near knee gives in more |
| `lean` | share the feet follow at a lean (.2): the weight goes over standing feet |
| `lag` | px the knees arrive late (track h5, pendulum "Legs") |

Never lift one hip alone at a turn: the hem of the shorts slopes against the skirt.

## Tail
A rod held at its root with first and second order terms (`Tail`, `TailTip` and their products), so a wide swing makes nothing longer. Give `middle`: the middle line root to tip. Idle: two slow waves for tail and tip with a phase shift. Inertia: a slow chain of two
pendulums driven by body and head, thrown against the move, overshoots, settles in two to three seconds. Default bend 20 degrees for the whole, 26 for the outer half. Stripes use the same `middle` and the mask of the tail.

## Physics
`assets/motion/physics.json`: chains with Live2D's arithmetic (length, mobility, delay, acceleration), the same numbers go into physics3.json. A longer link and a smaller delay swing slower. Limit outputs softly (1.2). Change single chains by name under `"physics"` in oc.json.

## Breath, idle
Breath moves chest and head up a little, arms along, nothing below the belt except the hips' bob. Ears twitch now and then on their own.

## Tests
Turn both ways slowly and as a jump; lean; nod; then watch 120, 300, 600, 1200 ms after the jump. Look at: hem level, gaps between slats, feet, tail length, collar.
