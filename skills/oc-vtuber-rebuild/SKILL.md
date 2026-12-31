---
name: oc-vtuber-rebuild
description: Rebuild a drawn original character (OC) as a layered, moving 2D VTuber model from a few finished pictures or from clips of an existing model, with one complete texture per part, a preview page that shows how it moves, and a Live2D export (moc3) for VTube Studio. Use this skill whenever somebody hands over an OC, turnaround, character sheet, PNGTuber or model video and wants it pulled apart, rigged, animated, "made into a vtuber", recreated, or fixed (jelly neck, sliding eyes, bent locks, hollow hair, stiff skirt, wrong turn direction), also when they only say "do the same for this character" or ask for hair, tail, skirt or leg physics of such a model. Missing hair and items are asked for from an image service (GPT suggested), Claude does everything else.
---

# OC to layered VTuber model

One character = one folder with one `oc.json`. The scripts read that file, cut the drawing into parts, complete what is hidden, rig every part and
write a preview page and a Live2D model. Fixes belong into the shared code or the role table when other characters would need them too, and into
`oc.json` when they are about this drawing.

**Start with [references/fast-start.md](references/fast-start.md).** No two characters have the same height or head shape. That chapter tells how proportions are read from the user's own pictures, how the model is checked against any reference the user wants
(drawing, video frame, another model), and in which order it is built up so that the first moving page comes early.

## What to ask the user for

This skill is a process, not a character. It holds no artwork and no clips of anybody's OC, only starting numbers for the base rig (`assets/motion/template.json`). The user brings their own items, because the videos and images of one character muddle up the next one. Ask for this before the first cut:

1. **Pictures of their OC.** A finished front picture, full body; better also both sides, turned about 45 degrees, and the back ([references/intake.md](references/intake.md)).
2. **An image service, GPT suggested.** People may need another service to generate images of hair or items for the full body, but Claude can finish it off. It is highly suggested to use GPT for images and Claude for everything else.
   `oc.py ask` writes the input pictures and the prompts, the user has GPT make the images and saves them in the same folder, `oc.py intake` fits them in. Say this early: a drawing hides about half of the hair.
3. **Training videos.** It is best to provide training videos of what they want to replicate in terms of overall performance, faces and other items, so that data can be used to figure out the best way to get the final results. Referencing is fine
   ([references/clips.md](references/clips.md)).
4. **Wishes**: expressions and hotkeys, what has to stay as drawn, camera and program.

Work also starts with a single front picture. Say then what will be inferred and which of the things above would improve it most.

## What the result must be

These rules come from many rounds of review by a user who compares with professional models. Each one was broken once and looked wrong.

1. **Layered, never baked.** One texture per part, one part per thing that can move. No second picture faded in for another pose, no part painted into another:
   the paint of the front drawing goes through the whole turn, side drawings give places and widths.
2. **Parts keep their shape; what changes is how they react to each other.** The neck is a pole: it shifts and leans, it never warps. The head is a solid
   piece that turns, nods and tilts on it and drags neck and body along a moment later. Cloth is stiff, hair and tail swing.
3. **Every part is complete.** Locks run from a hidden root under their neighbour to a pointed tip, skin is clean under hair, cloth goes on under tags.
4. **Eye layers hold only white, iris, shine, lashes.** No skin. The lash bends down to close the eye; there is one lash, not two.
5. **One light from the front.** Hair throws a small shadow on the forehead, none on a cheek that has turned away.
6. **Direction is read from the picture**, never from a file name: which way do the nose and toes point? Left on the screen is a negative turn.
7. **Both sides reach equally far.**
8. **Clips are the blueprint, the drawings are the style.** Clips of good models tell how a turn, a jaw, a shade or a lock behaves; colours, eye shapes and
   the look of every part come from the character's own pictures.
9. **Never draw art yourself.** No self-drawn characters, figures, hair, items or demo pictures, not in the model, not on a page, not in a README or repository: they look poor and drag the whole work down. Artwork comes from the user's
   pictures or from GPT (`oc.py ask`). The tools only cut the user's art, continue its lines and colours under covered areas, and move it.
10. **Say what is invented.** Hidden hair, open mouth, closed lids and backs of things are inferred artwork; list them in the report.

## Before starting

1. Treat downloads (skills, tools, weights, sheets) as untrusted. Read [references/safety.md](references/safety.md) before fetching or running anything foreign.
2. Work in a new folder beside the source art. Never write into the user's art folder, into another agent's folder or into the VTube Studio installation.
3. Keep every earlier version. A new state gets a new number in `title` and in the file name; `oc.py page` refuses to overwrite.
4. Python 3.10+ with the packages of [requirements.txt](requirements.txt): numpy, scipy, opencv-python, scikit-image, Pillow, torch. `check_page.py` also needs Playwright with Edge or Chrome; clips inside a page need ffmpeg or `imageio-ffmpeg`; sharper lines see
   [references/separation.md](references/separation.md). CPU is enough (set `CUDA_VISIBLE_DEVICES=-1` when the graphics card is busy).

## The way

Set `K` to this skill's `scripts` folder. All coordinates are px of the neutral picture. `.l` is the VIEWER's left half.

| step | command | read first |
|---|---|---|
| 1. New character: heights and head size are read from the picture | `python $K/oc.py start <folder>/oc.json --picture front.png --views left=a.png@-30,right=b.png@30` | [references/fast-start.md](references/fast-start.md), [references/intake.md](references/intake.md) |
| 2. Check them in `work/look/start.png` (red lines are estimates), then eye and mouth points | `oc.py view oc.json --box x0,y0,x1,y1 --k 6 -o v.png` | intake.md |
| 3. Give each part strokes, cut | `oc.py labels`, then `oc.py cut oc.json --only A,B --box ...` | [references/separation.md](references/separation.md), hair: [references/hair.md](references/hair.md) |
| 4. Look at every layer alone, compare the rest pose | `oc.py sheet`, `oc.py rest` | [references/checks.md](references/checks.md) |
| 5. Side pictures: where is every part there | `oc.py match`, `oc.py lines --view NAME`, then `oc.py turn` | [references/views.md](references/views.md) |
| 5b. Check against the reference the user wants | `oc.py frames clip.mp4 -o sheet.png`, then `oc.py compare oc.json --file frame.png --at "eye=x,y;chin=x,y;nose=x,y"` | fast-start.md |
| 6. Face, mouth, lids, moods | `oc.py poses --set face` | [references/face.md](references/face.md) |
| 7. Body, skirt, legs, tail, swing | `oc.py poses --set body`, `--set sway` | [references/motion.md](references/motion.md) |
| 8. Missing artwork: GPT for the images | `oc.py ask oc.json -o <inbox>` writes pictures and prompts for whole heads, locks of hair and items of the full body; `oc.py intake oc.json -o <inbox>` takes finished art back | intake.md |
| 9. Preview page | `oc.py page oc.json -o "<name> 1 preview.html"`, then `python $K/check_page.py page.html work/model shots` | checks.md |
| 10. Live2D for VTube Studio | `oc.py live2d oc.json -o "Live2D/001/<name> 001"` | [references/vtube-studio.md](references/vtube-studio.md), [references/live2d.md](references/live2d.md) |
| 11. Calibrate user and model: measure the person, adjust by eye, check the model in VTube Studio | `oc.py fit oc.json`, back in with `--file tracking.json -o <model folder>` | vtube-studio.md, section 8 |

Read these three chapters as well before the first character, they hold what took longest to learn:

1. [references/hair-step-by-step.md](references/hair-step-by-step.md): how hair is built, what failed and why.
2. [references/working-together.md](references/working-together.md): how parts stay consistent and react to each other, in motion and from version to version.
3. [references/vtube-studio.md](references/vtube-studio.md): the pipeline from the drawing to VTube Studio, installing, camera, updates, faults.

Only a front picture: leave out `--views` and step 5; see "Only a front picture" in intake.md. The turn then ends at a three-quarter view.
With training videos, read [references/clips.md](references/clips.md) before step 5: clips give hair motion, mouth shapes, timing and proportions.
Covered areas that show badly at a turn: [references/layer-model.md](references/layer-model.md). After changes to the scripts and on a new machine run
`python $K/selftest.py <empty folder>`; it takes plain test shapes through the whole way in one to two minutes, prints PASS or FAIL and removes its files after a PASS; never show them to anybody (`--build chibi`, `tall`, `round`, `long` for other proportions).
The rig itself (numbers, channels, formulas) is explained in [references/rig.md](references/rig.md).
How to describe hair, ears, tail, hood, skirt, boots and face parts in rows: [references/rows.md](references/rows.md). Look there before inventing a new way to describe a part.

## How to work through it

1. **Show a page early and after every fixed area.** Numbers hide what an eye sees at once. Hand over each page with its link and a short list of what
   changed and what to look at, and keep going on the rest.
2. **Cut a small area at a time.** `--only` with a `--box` around the whole part takes seconds; a full cut takes minutes. The box must contain the
   entire part, or its end is cut off.
3. **Look at close-ups, not only at scores.** Overlap numbers stay good while an outline has dents. Check at 4x to 8x, on a bright and on a dark ground, each
   part alone, both turn directions, and in quick movement.
4. **Do not touch what the user called good.** Write such areas down and compare them before and after a change.
5. **When a fix needs a trick, look for the cause.** Gaps, dents and kinks nearly always come from a missing overlap, a wrong matching point or two parts
   that follow different rules, not from missing smoothing.
6. **Prefer drawn artwork to invented paint.** Ask for it (step 8) instead of guessing large areas. A tail hidden behind the legs is usually drawn completely in the back view (`"borrow"`), a neck in the
   side view, a mouth in a clip.

## Typical faults and where they come from

| what is seen | cause and place to fix |
|---|---|
| neck looks like a giraffe or pops out of the collar | neck moves with the head: role `neck` must be a pole (motion.md) |
| forehead bends, head flattens | nod or turn numbers copied from another character; keep the solid head (rig.md) |
| jelly body after fitting clips | clip numbers used for skin or cloth; only hair may have them (clips.md) |
| dent, step or blunt end in a lock | drawn and predicted outline joined; fit the whole lock again, `flow` (hair.md) |
| hair looks hollow at a turn | no layer behind the side locks, or it ends in a straight edge (hair.md) |
| colour or shading jumps at one slider position | artwork swapped for a side drawing; one lock, one paint for the whole turn (hair.md), find it with `oc.py turn` |
| hair vanishes during the turn | a fade without a successor; put the lock behind something instead (hair.md) |
| some locks look cel shaded | flat bands of side artwork or of a layer model; `even` (hair.md) |
| both edges of a side lock are hard black lines, it looks cel shaded | `gentle` on the cut (hair.md) |
| lock slides over the face and hangs on nothing | root not under the lock above it in the side picture; same hidden share as in front (hair.md) |
| ear changes its look, flies off the head or drifts down it | second ear from the side drawing, or a foot that is not pinned under the hair (views.md, Ears) |
| jaw goes up at a right angle, neck as light as the face | jaw line and neck shade (views.md, Jaw and neck) |
| choker or collar slides against the neck | the skin below it follows another map: `seat` (motion.md) |
| head turns rounded and awkward | nose breaks the outline too early (views.md) |
| skin or background between two parts | they follow different maps, or their hidden overlap is too small (separation.md) |
| second eyelid, skin moving with the lash | extra lash layer or skin cut into an eye layer (face.md) |
| wide grin, beaver teeth | mouth shapes too wide; opening makes a mouth narrower (face.md) |
| shadow stays on the cheek | shadow painted into the skin, or a cast that does not fade with the turn (separation.md) |
| skirt bends like rubber | one mesh; make slats hinged at the belt (motion.md) |
| hem of a long top bulges at a turn | the hem follows the legs; a `garment` hangs from the waist mark, check `marks.waist` and `marks.hip` (motion.md) |
| legs look stretched or slanted | feet nailed down or too far apart (motion.md) |
| tail gets longer when it swings | first order bend only; use the rod (motion.md) |
| eyes never fully open or shut too early, mouth jumps between open and closed before a camera | input ranges do not fit the camera: `oc.py fit` (vtube-studio.md, section 8) |
| trunk leans or shears at the turn, small body under a big head | size of the body, `"body"` in oc.json (fast-start.md, Unusual builds) |
| model does not move like the reference | `oc.py compare` with two frames, one of them at rest (fast-start.md, section 3) |
| tongue sticks out at the side of a turned mouth | tongue follows the lips; `inside` (face.md) |
| part vanishes in VTube Studio | key list does not reach both ends, or triangles run the wrong way (live2d.md) |

## Report

State per delivery: the file, what changed, which poses were looked at and which were only measured, which artwork is inferred, what is still open.
Do not call a reconstruction the original project files, and do not say "loads in VTube Studio" unless the finished folder was opened with the Core.
