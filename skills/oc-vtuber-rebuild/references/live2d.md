# Live2D export for VTube Studio

`oc.py live2d oc.json -o <new folder>` writes model3.json, moc3, textures, physics3, cdi3, expressions, idle motion, vtube.json, icon, and a zip beside it. Code: `live2d.py` (deformers and keys), `moc3.py` (file and Core), `vts.py` (folder, checks).

The way from the drawing to the running model, installing and camera included: [vtube-studio.md](vtube-studio.md). This page holds the technical facts.

## Delivering
The user copies the folder into `VTube Studio/VTube Studio_Data/StreamingAssets/Live2DModels`. Do not write there, do not start or change the program, unless the user asked for exactly that. Give the zip and one line of instruction. Look first (read only) which folders are there: an older model of the same character often has the same folder name, and unpacking would overwrite it. Name the folder in the zip with character and number.

## Facts about the runtime (Core 5)
1. Live2D's L is the CHARACTER's left, the viewer's right, `.r` here. AngleX + = face to the viewer's right, AngleY + = up, EyeBallY + = up (BallY here is down), BodyAngle +-10.
2. An object is not evaluated outside its key range: every key list must reach both ends of the parameter, else the part vanishes.
3. In the file the front side of a triangle runs clockwise on the screen; the loader turns it round. Flag 4 = double sided (inner mouth, flipped hair).
4. Values within .01 of a key snap to it. Draw orders are whole numbers. Opacity of a deformer multiplies down. Rotation deformers turn clockwise in degrees. Warps are bilinear inside 0..1.
5. File: 64 byte head, 160 offsets, arrays on 64 byte borders.
6. A mesh may have several masks.

## Structure
1. HeadRoll (rotation) carries all of the head. Hair and face have their own turn keys. Body and arms have their own deformers. Keys per layer: as few as keep every vertex within the tolerance.
2. Every layer of an eye and every brow lies flat in a lattice of its own that has the shape of the turned face. One shared lattice does not fit layers of different depth: shine and iris slid up to 5 px over each other.
3. The mouth has keys for turn, nod and speech together. At a wide turn its far half folds up on the face contour; a lattice cannot do that, the mouth then sits whole and bent on the cheek. All mouth layers use the same keys, so lips, teeth and tongue stay in step.
4. What only shows or hides a layer goes into a deformer with opacity keys. As keys of the mesh they multiply with all others (the file grew from 90 to 434 MB).

## Ranges of the camera
A webcam does not read 0 to 1. Fully open eyes of one tester read .30 to .35 and closed ones .10 to .20, a comfortable smile already .5 at rest. With the ranges of the sample models the eyes stay half shut, a small squint closes them, and the mouth jumps from closed to wide open.
1. `vts.ROWS` holds careful numbers for webcams: input ranges end where a face really gets, both ends are clamped so that open stays open, eyes and mouth are smoothed a little, lids narrow only for a real smile, and the mouth gets 0 to 1 instead of 0 to 2.
2. Better are measured numbers: `oc.py fit` measures the person, lets them adjust by eye and checks what the loaded model does ([vtube-studio.md](vtube-studio.md), section 8). Tell the user beforehand about the permission window; do not connect on your own.
3. Rows by hand: `"tracking": {"Eye open left": [in from, in to, out from, out to, smoothing]}` in oc.json. When a user has moved the sliders in the program, read the `.vtube.json` there (read only) and take the numbers over, else the next export throws their work away.

## Checks
The finished folder is opened with the Core of the installed VTube Studio (read only), all vertices are compared with the rig on random poses, and `<name> file beside rig.png` is written beside the zip: opened file and rig at the same twelve poses. Look at it, above all at mouth and far eye: a mean error of 1 px can still be a wrong mouth. Only then say it loads. Tracking feel, lip sync and hotkeys can only
be judged by the user in the program: say so.
