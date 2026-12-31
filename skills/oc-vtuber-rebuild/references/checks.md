# Checks and pages

## After each cut
1. `oc.py sheet`: every layer alone. Wrong colours, frayed edges, halves.
2. `oc.py rest`: neutral pose against the drawing. Without `--box` it looks at the head; give the box of the whole figure once. Below 1 percent of pixels over .1 outside of areas that were changed on purpose.
3. `oc.py exposed`: where poses show predicted paint (red) or roots (yellow). Zero is not the aim; what shows must look finished.

## Against a reference
1. `oc.py compare`: a frame of the user's video or any picture against the model at the same turn and nod, with numbers per place (fast-start.md, section 3). Do it once for a turn to each side and once for a nod, after the base is right and before the hair.
2. Heads differ. Judge the way a place travels, not where it sits.

## Views and poses
1. `oc.py match` for the side pictures; both directions; no turned-over triangles in the face.
2. Turn -30, -22, -15, -8, 8, 15, 22, 30, each with nod up and down. Eye never leaves the head, nose visible, jaw not lower than in front, far side without holes, cheeks without blotches.
3. Lids 1, .75, .5, .25, .1, .01, 0, with gaze at its limits. Mouth: start of speech, wide smile, U, O, pout.
4. `oc.py turn`: the whole turn in small steps, both directions. A change much larger than its neighbours (over about x1.6) is a swap or a switch; hair colour should move by less than about 3 of 255 per step;
   the list of fading hair should hold only hair behind everything. A single pose cannot show these faults, the user sees them at once while dragging the slider.
5. Outline of head and hair over a grid of turn and nod: no thorn, no notch, no thin crumb outside.
6. Lean, body up and down, breath, tail and skirt at both ends.
7. Bright, dark and saturated ground.
8. Quick movement: pictures 120, 300, 600 and 1200 ms after a jump from one side to the other.

## The page
`oc.py page` builds one HTML file without any outside link: model, layers (hide, solo), sliders, moods, physics, tour. `check_page.py` opens it in a real browser, compares it with the Python rig on 24 poses, runs the pendulums for 240 steps, names sliders without any effect, presses every button and takes pictures. Look at
those pictures before handing over.

Name pages `<character> <number> preview.html`. A new number for each update; the user compares versions side by side, so an overwritten page is lost feedback. Only a page nobody has seen yet may be built again under its number (`--replace`).

## What to write to the user
Link, what changed, what to look at, what is open. Which poses were looked at and which were only measured. Which artwork is inferred.

## Speed
Cut with `--only` and a box that contains the whole part. Run renders in parallel, but only as many as the machine has free cores for. Loops over poses in one process: building the model takes longer than a picture.
