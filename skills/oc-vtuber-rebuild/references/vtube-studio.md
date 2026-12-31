# From the drawing to VTube Studio

The whole pipeline in order, with what is checked at each station and what the user does. Technical facts on the file format, keys and deformers: [live2d.md](live2d.md).

Contents: 1 Overview. 2 Before the export. 3 Export. 4 What is in the folder. 5 Checks. 6 Installing. 7 First start with a camera. 8 Calibrating user and model. 9 Hotkeys, physics, sound. 10 Updates. 11 When something is wrong.

## 1. Overview

```
pictures, clips -> oc.json -> cut parts -> rig -> preview page -> Live2D folder -> VTube Studio -> calibration of user and model
                               looked at           looked at        opened again     by the user    numbers back
                               one by one          by the user      with the Core                   into the export
```

1. The preview page and the export come from the same rig. Faults are fixed there, never in the exported folder.
2. The export needs no Live2D Cubism Editor. The skill writes the runtime files itself. It does not make a `.cmo3` project file, so the model cannot be opened for editing in the Cubism Editor.
3. VTube Studio must be installed only for the last check (its Live2D Core opens the finished file, read only) and for wearing the model.

## 2. Before the export

1. The user has seen a preview page and named what is wrong; those things are fixed. An export takes much longer to judge than a page.
2. `oc.py turn` passes, `check_page.py` passes.
3. `title` in oc.json carries character and number. The model folder gets this name later.
4. Moods: ask which expressions and keys the user's present model has and keep the same keys. `"moods"` in oc.json adds, changes or removes by name.

## 3. Export

`python $K/oc.py live2d oc.json -o "Live2D/001/<name> 001"`

1. The last part of the path becomes the name of the model folder, so it carries character and number. Written are the folder, a zip beside it and a picture that compares file and rig. A simple figure takes seconds, a detailed one minutes.
2. Size: as few keys per layer as keep each vertex within the tolerance. A detailed character with 169 meshes came to 83 MB, a simple one stays far below. When it gets much larger, look for a layer whose keys multiply (live2d.md, Structure).
3. A new state gets a new folder number. Never write over a folder the user may have installed.

## 4. What is in the folder

| file | what for |
|---|---|
| `<name>.model3.json` | index; VTube Studio looks for this file |
| `<name>.moc3` | meshes, deformers, keys, draw order |
| `<name>.4096/texture_00.png` ... | the parts, each one once |
| `<name>.physics3.json` | pendulums for hair, ears, tail, skirt, legs, arms: the same numbers as on the page |
| `<name>.cdi3.json` | readable names of the parameters |
| `<name>.vtube.json` | settings of VTube Studio: ranges of the camera, hotkeys, icon, idle motion |
| `*.exp3.json` | one expression per mood |
| `Idle.motion3.json` | what moves on its own: tail, ears; only when the character has them |
| `icon.jpg` | picture in the model list |

Parameters have the default names of Live2D (`ParamAngleX`, `ParamEyeLOpen`, `ParamMouthOpenY` ...), so the automatic set-up of VTube Studio and most plugins understand the model. Additional ones have plain names (tail, ears, puff, pout).

## 5. Checks

1. The exporter opens the finished folder with the Core of the installed VTube Studio: all meshes present, no error.
2. Random poses: places, opacity and draw order of file and rig are compared. Typical good result: median below 1 px, neutral pose 0 px.
3. `file beside rig.png`: look at mouth and far eye at the turned poses. Averages hide a wrong mouth.
4. Unpack the zip into an empty folder and open that copy once more (`vts.Folder(path)` in `scripts/vt/vts.py`), because the zip is the file the user gets. The exporter does not do this by itself.
5. Not testable here: how the tracking feels, lip sync, light in the program. Say so in the report.

## 6. Installing

The user does this, or allows it explicitly for one named folder. Text for the user:

1. Unpack the zip. It holds one folder with the name of the character and its number.
2. Copy that folder into `VTube Studio/VTube Studio_Data/StreamingAssets/Live2DModels` (Steam: right click on VTube Studio, Manage, Browse local files). On a Mac: `Contents/Resources/Data/StreamingAssets/Live2DModels` inside the app.
3. Start VTube Studio, or open its model list again, and choose the model by its icon.
4. When the program offers its automatic set-up: decline. The folder already has settings with ranges for a webcam; the automatic set-up replaces them.

Look first which folders are there. An older model with the same folder name would be overwritten, so names carry a number. Do not remove an old version; the user does that.
Source for path and files: VTube Studio wiki, "Loading your own Models".

## 7. First start with a camera

Ask the user to look at these points and to tell what is off:

1. Camera chosen and tracking on. Head turn, nod and tilt go the right way.
2. Eyes: fully open when relaxed, fully closed in a blink, halfway in between.
3. Mouth: follows speech in small steps, not only open and closed.
4. Turn the head quickly: hair settles, nothing comes loose at neck, collar, ears.
5. Lean to both sides: hips, skirt and legs stay together.
6. Each hotkey once.

A camera shows faults that no slider shows, because all values move at the same time. Expect one or two rounds here.

## 8. Calibrating user and model

Cameras and faces differ: an open eye may count as .3 on one camera and .6 on another. Eyes that stay half shut or a mouth that jumps are nearly always a matter of ranges, not of the drawing. Do this after the first export already, not only at the end:
it finds faults that sliders do not show.

`oc.py fit oc.json` writes `Camera fit.html`, a local page. Tell the user before it is opened: VTube Studio must be running with "Start API" switched on and the model loaded, and it will show one window asking for permission. The page reads numbers, no camera
picture, sends nothing out and changes nothing in VTube Studio. It has four parts:

1. **Measure.** Ten short poses, about a minute and a half: rest, eyes closed, smile, mouth open, talking, turn, nod, tilt, gaze, brows. From these come the ranges for this face, this camera and this light, with the resting face as the middle.
2. **Adjust by eye.** The person changes in steps what does not feel right: eyes open wider, close sooner, mouth opens further, lips close sooner, stronger smile, head moves further, calmer or quicker. Bars show at once what the model would get.
3. **Use the numbers.** A box for plain words about what still looks wrong, and `tracking.json` with everything. A table for typing in by hand is there too.
4. **Check the model.** The page reads what the loaded model did in the poses and says line by line what is right, what is not and what to change: eyes fully open and fully shut, mouth closed at rest, steps between closed and open while talking, smile, head straight at rest, reach and
   direction of the turn, delay, whether hair and skirt swing, gaze, and whether the measured numbers have arrived in the model at all.

Then the round between user and Claude:

1. The user hands over `tracking.json`. `oc.py fit oc.json --file tracking.json -o <model folder>` keeps the numbers for every later export and writes them into the finished folder; without `-o` only the former. The command prints the numbers, the steps changed by eye, every line of the check that is not
   ok and the person's own words. Writing into the installation needs the user's permission; otherwise give them the changed `.vtube.json` or the table.
2. Load the model again in VTube Studio, press "Check the model again" (six poses). An earlier `tracking.json` can be opened in the page to go on adjusting without measuring again.
3. What stays wrong after the numbers are in is a fault of the model, not of the camera. Read the line and go to its place:

| line that stays wrong | place to fix |
|---|---|
| eye open or closed, although the bar is full or empty | lids of the model at 1 and 0 (face.md) |
| mouth jumps although the bar wanders | mouth shapes between closed and open (face.md) |
| head not straight at rest | `axis`, or the neutral picture itself is turned |
| turn reaches the end but looks small | `span` and side pictures (views.md); compare with a frame of the reference (fast-start.md) |
| hair and skirt do not swing although physics is on | chains under `"physics"`, inputs of the pendulum (motion.md) |
| "no control named ..." | parameter missing in the export (live2d.md) |

By hand: `"tracking": {"Eye open left": [in from, in to, out from, out to, smoothing]}` in oc.json. An input range ends where the face really gets, both ends are clamped. More smoothing means less shaking and more delay. If the user moved sliders in the program, read the `.vtube.json`
there (read only) and take those numbers over before the next export.

A new camera, new glasses or another light: measure again. Each person who wears the model needs an own file.

## 9. Hotkeys, physics, sound

1. Default keys: F1 all expressions off, F2 to F12 moods. They are in the `.vtube.json` and can be changed in the program.
2. Expressions fade in and add to the tracking or multiply it; a mood that closes the eyes multiplies by 0, so a blink cannot fight with it.
3. Physics strength starts at the middle (50). When everything swings too much, lower it there first; when one group is wrong, change its chain under `"physics"` in oc.json.
4. Mouth shapes U and O listen to the microphone lip sync of VTube Studio when it is switched on; without a microphone the camera moves the mouth alone.

## 10. Updates

1. Fix in the rig, look at the page, export into the next number, install beside the old one.
2. Tracking numbers and moods live in the character's folder, so they come along.
3. The user compares both in the model list and removes the old one when the new one is accepted.

## 11. When something is wrong

| seen in VTube Studio | cause and place to fix |
|---|---|
| model is not in the list | folder one level too deep, or `.model3.json` missing |
| a part is missing or vanishes at some angles | key list does not reach both ends, or triangles run the wrong way (live2d.md) |
| eyes half shut, shut too early | input range of the eyes: calibration (section 8) |
| mouth only open or closed | input range and smoothing of the mouth: calibration (section 8) |
| smiling narrows the eyes all the time | lower end of "Eye smile" too low: resting mouth already counts as a smile |
| left and right swapped | mirror setting of the camera in VTube Studio; Live2D's L is the character's left |
| hair stiff or wild | physics switched off, or strength; then the chains |
| hotkeys do nothing | another program has the key, or keyboard hotkeys are switched off in the program |
| looks right on the page, wrong here | a fault of the export: compare with `file beside rig.png` at the same pose |
| wrong here and on the page | a fault of the rig: fix there and export again |
