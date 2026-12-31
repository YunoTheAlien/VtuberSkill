# Side pictures: end points of the turn

Format and mathematics: header of `scripts/vt/views.py`. Between front and side everything is interpolated on the path of a point on a turning head, x(a) = u + o sin a + e (1 - cos a).

## Marks file
1. `anchor`: one point of the choker in front and there. `feet`: middle between the ankles in both.
2. `fields`: parts that move as one sheet with pairs [x, y, X, Y]. **All of the face is one field** (skin, eyes, brows, marks, nose, mouth); then no eye can leave the head. Lids, nose and each ear get
   their own dense pairs. 30 to 150 pairs for a face, 6 to 20 for a piece of cloth.
3. `strands`: the middle line of each lock in the side picture, root to tip. `width`, `hidden`, `start`, `front` for special cases.
   Better, and needed for every lock of a wide turn: `{"line": [...], "sides": [[...], [...]], "tips": false}`, the two edges of the lock from root to tip. The half widths of the finished lock are measured
   from its own paint and laid between those edges, so the lock keeps its texture and its shape and only gets narrower or wider.
4. `seeds`: strokes on everything between the strands, clothes and ears too. `behind`: parts that lie behind the face there.

Take pairs on corners that exist in both pictures. For bands put them always on the same edge. One wrongly read pair pulls all its neighbours: when a part bulges, print the leftover of each pair first.

## Checking
`oc.py match` prints how far the model is from the side pictures, triangles that turn over and the worst areas; look at the close-ups. The template angle that fits the face gives `span`.

## What is not taken from the pictures
1. Neck: a pole, carried by the body.
2. Hips: drawn three-quarter views push them forward. `lower.keep` keeps only a part of it.
3. Chin: image services lower it at a turn. `"jaw": {"lift": .025}` raises it again. With a jaw line read from the user's own reference clip, `"jaw": {"shape": "jaw.json", "base": .7, "lift": .025}` blends that line in as
   base shape (`base` 0..1); the format of the file stands at `jaw()` in `scripts/vt/views.py`.
4. Belt, skirt, legs, tail: they follow the belt by their own rules (motion.md), not by pairs of their own.

## Wider turns
Three-quarter pictures give about 45 degrees. For 75 to 80 degrees use the profile pictures as a third knot per side: `"turns": {"left45": {"at": -16.3}, "left90": {"at": -30}, ...}` and `yaw`, the head angle in
degrees per 5 slider units. Read the angle of a three-quarter picture from the face, not from its name. Both sides must reach equally far. Slider thresholds (fades) have to be scaled with the new mapping.

1. Follow the way a clean model turns: up to about half of the slider the nose stays a small dot inside the face; at about two thirds its tip breaks the line of the far cheek; only the last fifth is a
   profile. If the nose breaks the outline early the head looks rounded and awkward.
2. The face contour goes by height onto the profile line, as a thin strip of its own (`FaceLine`) that lies on the skin edge. Far eye and far mouth corner are cut by the face and fade just before they
   would be seen outside of it.
3. The same ear for the whole turn. A second ear cut from the profile drawing reads as a change of style. The same goes for every other feature.
4. The profile picture says how things look there; clips say how things get there. Where both disagree, take the movement from the clip.
5. Lay the finished profile over a frame of a clip at the same angle (half and half, scaled by eye to chin). Differences in jaw, neck and hair line that no list of numbers shows are seen at once.
6. `trace`, `cut` and the twin lists (`new`, `gone`) put side artwork in the place of front artwork. They are a fallback for things that no front view shows. Everything else moves with its front paint.

## Ears on the head
1. One solid drawn piece, the front drawing, at every angle. Per view it gets one affine map: place of the foot, one scale across, one along. Values that read well: near ear .97 of its width at 45 degrees
   and .86 at the profile, far ear .76 and .42, height .9 or more. An ear traced from the side drawing gets smoothed on the way and looks like another ear.
2. Pin the foot: the lower fifth lies under the front lock in every view, on the hair line of the skull. A foot in the open shows a gap and the ear seems to float or to slide down.
3. The far ear changes to behind the cap (`switch`) while it is small and mostly covered; print the number of px that change there and move the slider value until it is near zero.
4. Both halves of a crown need arcs of equal length in both turn views, or one half stretches.

## Jaw and neck
1. Measured on a finished model: the jaw leaves the chin at about 30 degrees and runs in one soft curve behind the side lock to the ear lobe. A drawn corner that goes up at 90 degrees looks like a mask.
2. The neck is one clear step darker than the face, darkest directly under the jaw and parallel to it. `"neckshade": [14, -6]` in oc.json: px the shade sinks at the front of the neck and rises at its back at a full turn.
   The colours stand in the rows of neck and neckshade.
3. The nod of side hair has to match the crown it hangs from; `tune` with `"nod"` corrects a single part.

Run `oc.py turn` afterwards: it walks through the turn in half degrees and names the slider position of every swap.
