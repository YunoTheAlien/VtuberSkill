# Fast start: measure against the user's own reference, build in this order

Read this first for every new character. Characters differ in height, head size and head shape, so nothing about size is taken from another model. This chapter tells what is measured, against what, and in which order the model grows, so that the
first moving page comes early and no work is done twice.

Contents: 1 What is fixed and what is measured. 2 First pass. 3 Checking against a reference. 4 Order of the build. 5 Unusual builds. 6 What used to cost the time.

## 1. What is fixed and what is measured

| fixed, comes with this skill | measured, comes from this user |
|---|---|
| rules of movement: neck is a pole, head is a solid piece, locks hang from a covered root, cloth is stiff | height of every joint, width of the face, size of the head against the body |
| how a lid closes, how lips part, how a pendulum settles | shape of eyes, lids, mouth, nose, jaw, ears |
| roles, layer order, export, checks | where every part lies when the head is turned (side pictures) |
| starting numbers in shares of the face width | how far and how fast things move (training videos), how the camera reads the face (Camera fit) |

The scripts scale with the character: head and face with `unit` (half the face width at eye level), the body with its own size from shoulder to hip, heights with `marks`. A number in px copied from another character is always wrong.

## 2. First pass

1. Ask for the pictures, the training videos and what each video is meant for. Ask at the same time whether GPT can be used for images. All questions in one message: waiting for answers costs more than the work in between.
2. `oc.py start <folder>/oc.json --picture front.png --views left=a.png@-30,right=b.png@30`. It reads axis, face width, eye line, chin, hips and sole from the picture and writes `work/look/start.png`.
3. Look at `start.png`. **Green lines were read from the picture, red ones are estimates.** Correct every line that lies wrong in `oc.json`; `oc.py view` gives close-ups with a grid. Take the time here: every later part hangs on these numbers, and a wrong one is paid for with a new cut of everything.
   a. `unit`: hair often covers the cheeks, then the number read is too small. The purple lines must touch the edge of the face at eye level, also where hair hides it.
   b. `hip`: hip joints, not the belt. With a long top or a skirt it is an estimate: about half way between chin and sole, a little higher.
   c. `chin`: tip of the chin, not the shadow below it.
4. `oc.py frames clip.mp4 -o sheet.png` for each video: frames with their times. Note the times of: looking straight ahead, full turn left and right, eyes shut, wide open mouth, quick shake. These frames are the references of section 3.
5. Write the image requests now (`oc.py ask`), not when the paint is missing. The user can have the pictures made while the face is built.

## 3. Checking against a reference

| question | reference | command |
|---|---|---|
| does the model at rest look like the drawing? | the user's front picture | `oc.py rest` |
| does it look right when turned? | the user's own side pictures | `oc.py match`, `oc.py turn` |
| does it move like the example they want? | a frame of their training video, a picture of another model | `oc.py compare` |
| does it react like the person? | the person before the camera | `oc.py fit` ([vtube-studio.md](vtube-studio.md)) |

`compare` in steps:

1. `oc.py frames clip.mp4 --at "3.20;7.85" -o ref.png` writes two frames in full size: one that looks straight ahead, one with the turn or nod in question.
2. Read the same places in both, in px: `eye` (middle between both eyes) or `eyeL` and `eyeR`, `chin`, `nose`, `mouth`, and at the edge of the face `cheekL`, `cheekR` (.45 of the way from the eyes down to the chin) and `jawL`, `jawR` (.8 of the way). `L` is the left of the screen. Crop and enlarge the frame for this, 2 px matter.
3. `oc.py compare oc.json --file ref-7.85.png --at "eyeL=..;eyeR=..;chin=..;nose=..;mouth=..;cheekL=..;cheekR=.." --rest "<the same places in the frame at rest>" -o compare.png`
4. It finds the slider position of the reference, lays both over each other by eyes and chin, and prints how far each place is off, in shares of the distance eye to chin. `--rest` takes the shape of the reference's head out, so only the movement is compared. Without it the turn is still found, the nod is a guess.
   `--pose AngleX=20,AngleY=-5` sets the pose by hand.
5. Reading it: .02 is reading error. From about .05 look at the picture. The same sign at both ends of the turn means the axis is off. Growing with the turn means the depth of that part or `span` is off. Only one place off means that part has a wrong place in the side picture.

What to take from a foreign reference: how far nose, cheek and jaw travel, how much the neck follows, when an ear is covered, how long hair swings, how the mouth passes from closed to open. What not to take: height, head shape, eye size, colours, line style, hair cut. If the user wants those too, they belong into the
drawing first (a request to the image service), not into the rig.

## 4. Order of the build

Each stage ends with something that can be looked at. Go on when its test is passed, not when it is perfect.

| stage | build | passed when |
|---|---|---|
| 1. Skeleton | marks; face, neck, eyes, mouth; front hair, back hair and body as a few large pieces | `rest` shows the drawing. **Page 1 goes to the user now** |
| 2. The base moves right | side pictures, turn both ways, nod, tilt; jaw, neck and collar | `match` and `compare` fit, eyes stay on the head, neck is a pole, no hole at any slider. Export once and try it with the camera |
| 3. Face | lids, mouth shapes, talking from the video, moods | all lid positions, small steps between closed and open |
| 4. Hair | one lock of each kind to the end, then the others; back hair; ears | roots covered at every angle, tips pointed, `turn` without jumps |
| 5. Body | clothes, slats of a skirt, legs, tail, items | nothing stretches, hem and belt stay together |
| 6. Finish | swing, shadows, idle movement, hotkeys, Live2D, Camera fit | the check on the Camera fit page is ok in every line |

1. Base before detail. A change of depth, `span` or `marks` moves every lock, so hair that was finished before stage 2 has to be done again.
2. One of each kind before all of a kind. The first lock, the first slat and the first boot show the faults; the others then follow in one go.
3. The camera early. A model that looks right with sliders can still keep its eyes half shut before a camera. The export of stage 2 finds that while it is cheap.
4. Rows without `cut` are left out, so an unfinished model always builds.
5. Cut with `--only` and `--box`, run independent commands side by side, show a page after every stage and after every fixed area.

## 5. Unusual builds

| build | what to look at |
|---|---|
| small body, big head | the body gets its own scale from shoulder to hip. If the trunk still leans too much or too little at the turn, set `"body"` (its size in units, 1 = a tall figure, about .35 for a chibi) |
| tall figure, small head | enlarge before cutting: the face needs 90 px or more from cheek to cheek, better 180. Ask for a separate picture of the head |
| wide or round head | far eye reaches the outline early: `"span": [14, 30]` to `[17, 30]` |
| long narrow head | nod shows more than turn; check hair at the forehead with `poses --set head` |
| long or thick neck | the neck stays a pole; look at the collar in both leans |
| hair over one eye, closed or very small eyes, mask, snout | the eye line cannot be read, `start.png` shows red lines: set `eye`, `chin` and `unit` by hand |
| not symmetric | `"mirror": false`, every right part with its own numbers |
| hat, horns, big ears | they do not count for `head`; the centre of the skull stays .2 unit above the eyes |

`python $K/selftest.py <new folder> --build chibi` (also `tall`, `round`, `long`) draws a test figure of that build and takes it through the whole way. Run the one that is nearest to the character after changes to the scripts.

## 6. What used to cost the time

| detour | instead |
|---|---|
| proportions set by eye, corrected after the hair was done | `start.png` first, `compare` in stage 2 |
| numbers of a clip used for skin, neck and cloth: jelly | only hair, mouth and timing from clips ([clips.md](clips.md)) |
| visible piece of a lock joined with a guessed rest: dents, blunt ends | whole lock in one shape from the start ([hair-step-by-step.md](hair-step-by-step.md)) |
| side drawing faded in for the turn: colour jumps, changing ears | one paint for the whole turn ([views.md](views.md)) |
| turn direction taken from a file name | read nose and toes in the picture |
| missing paint asked for late | requests in the first pass |
| camera tried at the very end | export at stage 2 |
| old page overwritten, earlier good state lost | new number every time |

Do not promise a time. How long it takes depends on the number of locks and items and on the rounds of feedback; say which stage is reached and what the next page will show.
