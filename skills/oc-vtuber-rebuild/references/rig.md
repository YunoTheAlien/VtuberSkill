# The rig

`scripts/vt/rig.py` (Python) and `assets/viewer/rig.js` (page) hold the same formulas; `check_page.py` compares them. Change both or neither.

## Order of a frame
1. Rest place + offsets in the part's own space: gaze, brow, expression keys (scaled by the turned face), dangling items.
2. Head: nod as a solid turn about an axis .45 unit below the eyes, then yaw by depth, silhouette rule (what turns away stays on the outline), turn keyforms, contour line, roll and shift at the neck.
3. Body: yaw, roll and shift by height (`prof`: four shares per height for yaw, roll, sideways, up and down).
4. Swing in turned space: hair, breath, arms, skirt, tail, legs.

## Channels and signs
AngleX + = face to the viewer's right. AngleY + = up. AngleZ + = clockwise. BodyX -1..1 (turn), BodyY + = up, BodyZ + = lean to the viewer's right. BallX + = right, **BallY + = down**, BrowY + = up. Smile, Wide, Form, Open, U, O, Pout, Secret, Puff.
Swing: HairFront, HairSide, Twin, Breath, Arm, own channels, products such as `Tail*Tail`, hidden tracks h0..h5 per side. A channel with sides is given as `TailL`/`TailR`.
Opacity curves (`fade`) read turn, aturn, far, bturn, eye, crease, open, pout, smile, wide, nod or a control of their own with a capital letter (Cheek, EyeGlow).

## Stiff or clips
`"motion": "stiff"` (default): the head is a solid piece turned by depth, the neck a pole, the body stiff. Depth comes from the side pictures. `"motion": "clips"` keeps numbers fitted to clips; only for the character those clips show.
Sizes: head, face and hair scale with `unit`, everything that hangs on the body with the size of the body (`oc.bu`: from shoulder to hip, or `"body"` in oc.json times `unit`), so a big head does not throw a small trunk around.
Default tilt at slider 30: 14 degrees. Nod: .85 degree per slider degree, the head sinks and rises a little with it.

## Corrections
1. `tune` in oc.json: depth, sway, turn and nod of single parts for what stills cannot tell.
2. `drag`: units that neck and shoulders shift at BodyX 1 and BodyY 1, degrees of lean.
3. `nod`: pitch, shift, height of the axis.
4. `order`: when far locks go behind the face (`switch`, `far`).
Finer meshes where a part bends strongly or where two halves of one part go different ways (shorts): `cell` or `mesh`.
