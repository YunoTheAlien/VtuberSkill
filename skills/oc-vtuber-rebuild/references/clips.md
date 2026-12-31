# Training videos and clips

It is best to have the user provide training videos of what they want to replicate, in terms of overall performance, faces and other items (hair, tail, clothes). That data tells the best way to the final result, and referencing is fine.
"Training" means here: the clips are looked at and measured, frame by frame. No network is trained on them. Useful clips:

1. A face close up while talking for a minute or more, best with the person's own camera picture beside the model.
2. A slow turn to both sides as far as it goes, then quick shakes, nod, tilt, lean.
3. The whole body moving: skirt, legs, tail.
4. Expressions one after the other.
5. The highest resolution there is, without overlays over the face. Several short clips are better than a long one.

Ask what each clip is meant for ("the mouth in this one, the hair in that one") and take only that from it. Looks come from the user's own character, movement from the clips.
Do not put anything measured from one user's clips into this skill or into another character.

Clips are the best source for proportions, mouth shapes, hair swing and timing. They are the wrong source for skin, neck and cloth numbers.

## What to take
1. **Hair**: swing size, lag, how long it settles.
2. **Mouth and lids**: medians of 20 to 30 aligned frames at 4 texels per px, at a few openings and forms. Trace lip lines, do not copy opacity blends.
3. **Proportions** front and turned: eye to mouth to chin, width of the jaw by height at 45 degrees.
4. **How parts react**: shares of the head's way in neck and shoulders, shares of the belt's way in skirt, knee and foot, delays.
5. **Texture**: the clip with the highest zoom.

## First look at a clip
1. `oc.py frames clip.mp4 -o sheet.png`: thirty frames with their times. `--at 12 --to 20` looks closer, `--at "12.4;13.05"` writes single frames in full size.
2. `oc.py compare oc.json --file frame.png --at "..." --rest "..."`: finds the turn and nod of the reference in a frame and shows where the model differs from it, whatever the shape of its head ([fast-start.md](fast-start.md), section 3).
3. `oc.py talk clip.mp4`: mouth of a talking person or model, frame by frame ([face.md](face.md)).

## Reading a clip
1. Quick movement: go frame by frame. A shown slider value is the best angle; without one use feature matches for the start, then photometric refinement with several restarts.
2. Sync to the video's own frame times. Background plate = densest colour per pixel.
3. Keep a mask of what was really seen. Look at pictures for visibility, not only at numbers.
4. Order of a fit: camera and pose, turn keyforms, slack, textures, geometry, expressions, order angles, contour, lower body, small parts.
5. Limits: large meshes through a lattice, coarse to fine blur, rigid parts on affine bases, never refit all keyforms with one absolute penalty.
6. Closed eyes need separate art; plain skin cannot be tracked; small highlights are outline strips.

## The jelly trap
Fitting every vertex of face, neck, body and clothes to frames gives a low error and a model that wobbles like jelly, because compression noise and reading errors become motion. Project such parts onto rigid or affine motion and keep free
numbers only for hair. If a page looks worse than the one before, go back to the earlier one.

The fitting scripts for clips are not bundled. The method above is enough to write the few that a given clip needs; keep them beside the character, not in this skill.
