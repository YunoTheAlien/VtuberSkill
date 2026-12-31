# Face, eyes, mouth, moods

## Eyes
1. Layers: White, Iris, Shine (rides on the iris), LashLow, Crease, Lash. White and iris contain no skin and no lash. The white runs from lid to lid.
2. Draw order: iris below the lash, shine above the iris, lash above all.
3. Closing: the upper lash bends down onto the closing line as one layer, its corner and spikes shrink toward it. No second picture for the closed eye, else two lids are seen during a blink.
   At 0 only the lash is left. Check 1, .75, .5, .25, .1, .01, 0, at both turns and with gaze at its limits.
4. Offsets of lids and gaze are measured in the turned face (local scale), so the far eye closes on its own line and stays in the head.
5. Smiling lids and wide eyes are own keys.
6. `"iris": [x, y, rx, ry]` is moved onto the drawn rim when it lies beside it; `"fit": false` keeps the given numbers. The iris ends at its ellipse, nothing of it goes on under the lash.
7. `"close": {"bow": 1, "down": 0}` per eye: bend of the closed line (0 straight, 1 as measured) and px it lies lower. Small or very bold lashes look calmer with .2.

## Nose
One tiny dot of shade and one tiny glint, visible at every turn. Lines or big shadows make it float.

## Mouth
`oc.json "mouth"`: the closed line and its width. Eleven traced shapes hang on two lip lines: closed, form -1/0/1 at opening 0/.5/1, U and O (header of `scripts/vt/mouth.py`).
1. A mouth gets narrower when it opens. Only a smile stays wide, at most 1.2 of the closed width.
2. Upper teeth are a thin band under the lip; a third of the opening looks like a beaver. The tongue is a low hill at the bottom, dark all round it (about half of the opening in width and height).
3. U and O take the place of form and opening, they are not added.
4. Pout is a shape of its own, not a frown.
5. The inside is cut by the lip lines and never squashed. At a wide turn the whole mouth is cut by the face.

## Talking
A row of random syllables looks like a machine. Take the timing from a clip of a talking model or person: `oc.py talk clip.mp4 --at "t,x,y,half" --to t -o talk.json` gives opening, width and corner height per
frame. What was measured on a finished model:

1. Openings come in groups with the breath; between two groups the mouth rests in a small smile. Every opening has a height of its own, most are small.
2. Width by opening (closed = 1): .06 -> .87, .16 -> .72, .25 -> .58, .33 -> .44. The mouth gets round, it does not grow like a box.
3. It opens faster than it closes. The corners go with the mood of the sentence, not with the syllable.
4. The tongue belongs to the inside: a low hill in the lower half, never wider than the opening. At a turn it stays away from the edge of the face with a dark gap (role attribute `inside`: one flat piece that far behind the lips); a tongue that follows the lips sticks out at the side. Put out, it is about half as wide as the mouth and hangs from inside over the lower lip.
5. In profile the far end of the mouth is a point on the outline of the face: no line inside the opening, no upright line at the edge, no lower teeth. The rig folds the far half up there (`Rig.fold`), the lower teeth fade before it.
6. Head and brows move with the talk.

No clip data is bundled. All of it comes from training videos the user provides, else a stranger's manner of speaking ends up in the character:
1. `"viewer": {"talk": "talk.json"}` in oc.json plays the measured track with the button "Talk". Without it the page invents syllables, which is enough to judge shapes, not to judge timing.
2. `"viewer": {"perform": {"file": "perform.json", "clip": file, "start": s, "crop": [x0, y0, x1, y1]}}` adds the button "Camera test": a stretch of head, lids, brows and mouth of a person or tracked model, with the clip beside it.
   `perform.json`: `{"fps": 30, "n": frames, "tracks": {channel: [values]}}`, channels as in [rig.md](rig.md) (AngleX, AngleY, AngleZ, EyeL, EyeR, BrowY, Open, Form ...). The piece of the clip is packed into the page, or the browser will not find it. Without the file the button is left out.

## Moods
`assets/viewer/viewer.json` for the page, `assets/live2d/moods.json` for hotkeys. A character adds or removes moods by name under `"moods"`. Useful set: smile, laugh, pout, puff, secret, surprised, sad, angry, wink, blush, eye glow,
tongue out. Ask which expressions the user's present model has and keep the same keys.

## Reusing measured shapes
`assets/motion/template.json` holds the starting numbers of the base rig, measured once on a finished model: how a lid closes, how lips part, how depth is spread over a head. No picture, no drawing. The character's own outline, eyes and mouth from `oc.json` replace
its shapes. `"template": file` in oc.json takes another one, for a user who has a finished model of the same style. Clip numbers of one model for skin, neck and clothes never go to another one: they read as jelly there.
