# Keeping everything consistent and working together

Single parts can be perfect and the model still looks broken, because a viewer sees how parts react to each other. This chapter holds the rules that keep a model in one piece: in motion, in looks, and from one
version to the next. Details per area: [motion.md](motion.md), [views.md](views.md), [hair-step-by-step.md](hair-step-by-step.md), [separation.md](separation.md).

Contents: 1 One idea behind all rules. 2 Who follows whom. 3 Contacts between parts. 4 One light, one paint, one line. 5 Consistent over the turn. 6 Consistent over versions. 7 Table of contacts to check.

## 1. One idea behind all rules

It is not about changing the shape of items but about the reaction of items together. A neck that bends, a face that stretches and a skirt that waves are all the same mistake: the part was bent to make up for a
neighbour that moved differently. So:

1. Parts keep their shape. The head turns as one solid piece, the neck is a pole, cloth is stiff. Only hair, tail and hanging things swing.
2. When two parts drift apart, give both the same movement at the place where they touch. Do not stretch one of them.
3. When something shows between two parts, make the hidden overlap larger. Do not paint over it.

## 2. Who follows whom

```
hips ---- belt, skirt, tail root, top of the legs        one level, one map
  |         legs: hip, knee, ankle; feet follow a part of the way
chest --- shoulders, arms, collar, hood                  stiff, a little breath
  |         skin at the choker goes over from chest to neck ("seat")
neck ---- pole: shifts and leans, never bends            shadow of the chin lies on it
  |
head ---- solid: turns, nods, tilts                      leads every movement
  |         face features, ears (pinned foot), hair roots
hair ---- rods held at their roots                       arrives last
```

1. The head leads. Neck, shoulders and hips follow about a tenth of a second later through a soft spring; hair, tail and cords arrive last. This order is what makes a model look alive.
2. The head drags the neck along by about a third of its own way sideways, a little less up and down, and the shoulders by a small rest. A head that moves over a fixed body looks cut out; a neck that takes the
   whole way looks like a giraffe.
3. The hips have ONE level. Belt, buckle, skirt, tail root and the top of the legs take turn, tilt and shift at the same height. Two levels are seen at once as a sliding belt.
4. A follower never leads: hair does not pull the head outline, a sleeve does not bend the arm.

## 3. Contacts between parts

1. **Roots are pinned.** Hair, ears, tail and cords have a root that lies under something and does not move against it. The lower fifth of an ear lies under the front lock at every angle. Check roots first when
   something seems to float.
2. **Same map for neighbours.** Skirt slats take their places from one smooth map from belt to hem. Shorts, thigh, stocking and boot hang on one middle line per leg. The whole face (skin, eyes, brows, marks, nose,
   mouth) is one field. Separate maps for neighbours open gaps, whatever their numbers say.
3. **Over and under.** The part behind goes on under the part in front: 1.6 px where soft edges meet, 2 to 3 px around ears, about 2 percent of the face width between hair layers, more for what swings far.
4. **The outline belongs to the part in front.** Else a double line shows or none.
5. **Masks instead of matching.** Iris inside the white, tongue and teeth inside the mouth, mouth inside the face, stripes inside the tail. A mask cannot drift.
6. **Cut by the face, not squeezed.** At a wide turn the far eye and the far half of the mouth end at the face outline.
7. **Things on things.** Laces ride on the boot, a tag on the zip, the shine on the iris: `ride`, `mask` or the same middle line. And the zip goes on behind the tag, because the tag moves.

## 4. One light, one paint, one line

1. One light source, from the front. Hair throws a small shadow on the forehead. When the head turns, no shadow may wander over the cheek. The neck is one clear step darker than the face, darkest under the jaw.
2. Shadows are layers of their own or they are not there. A shadow painted into skin becomes a blotch as soon as its cause moves.
3. One paint per part for all angles and moods. Artwork from another drawing is only used for things that no front view shows, and lies behind everything.
4. One line weight. Predicted outlines use the ink colour and the width that was measured in the drawing. Compare a drawn and an invented part side by side.
5. One softness. When most hair is painted softly, a single lock with hard bands looks foreign, however good it is alone.
6. Colours are read from the drawing, never chosen.
7. Moods use the same parts. A closed eye is the same lash bent down, not a second picture.

## 5. Consistent over the turn

1. Both directions reach equally far and use the same slider steps.
2. The face keeps its order: nose inside the face up to about half the slider, breaking the far cheek line at about two thirds, profile only in the last fifth.
3. Features keep their style. The same ears, the same lash, the same locks at every angle; they get narrower, they do not change.
4. Nothing appears or disappears in the open. A part may go behind another one while it is covered.
5. `oc.py turn` walks through the turn in half degrees and names each jump. Run it after every change of hair, ears, face or order, and compare with the numbers of the last version.

## 6. Consistent over versions

1. **Every state gets a number**, in the title, the page and the export. Nothing is overwritten: the user compares versions side by side and often finds that an older one did one thing better.
2. **What was called good is written down** (area, version, picture) and compared before and after each change. People name what is wrong and expect the rest to stay as it is.
3. **Go back early.** When a new page looks worse than the one before, take the old state and bring over single fixes. Do not repair the repair.
4. **One thing at a time.** One area per page, with a line on what to look at. Ten changes at once cannot be judged.
5. **Fixes go to the right place.** A rule that other characters need goes into the shared scripts or the role table, a number for this drawing into its `oc.json`. Two copies of one rule drift apart.
6. **Same formulas everywhere.** The preview page, the Python rig and the Live2D file show the same model. `check_page.py` and the export check compare them. A fault that is only in one of them is a fault of
   that step, not of the drawing.
7. **Own references only.** Each character starts from its own pictures and clips. Do not carry shapes, colours or clip numbers of an earlier character over; that is how one model spoils the next.

## 7. Table of contacts to check

Look at these places after every change, at the full turn to both sides, nod up and down, lean, and 120 to 600 ms after a jump:

| place | must hold | when it fails |
|---|---|---|
| chin and neck | neck stays under the chin, shade under the jaw | neck moves with the head, or `neckshade` too short |
| neck and collar | nothing pops out of the collar | follow share of the neck too large |
| choker and skin | same place on the skin | `seat` of the chest |
| hair root and skull | no root in sight | deeper `start`, larger cap |
| ear and hair | foot covered | place of the foot per view |
| far eye and face outline | eye never leaves the head | one field for the face |
| mouth and jaw | mouth ends at the outline | mouth cut by the face, tongue `inside` |
| shoulder and sleeve | no gap, no double line | overlap, order |
| belt, skirt, tail root | one level | `lower.with`, `lower.level` |
| slat and slat | overlap keeps its direction | one map for all slats |
| shorts, thigh, boot | one middle line | `legs` settings, stance |
| foot and floor | feet give way a little, no slide | `feet`, `lean` |
