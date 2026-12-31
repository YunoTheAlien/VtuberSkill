# Separation: complete parts out of one drawing

`oc.py cut` floods outward from the strokes of all parts at once. The flood stops at drawn lines and colour edges, so two parts meet on the line between them. All keys: header of
`scripts/vt/cut.py`.

## Sharper lines (optional)
The source is enlarged four times before it is cut. With a Real-ESRGAN x4 model lines stay sharp, without one plain Lanczos is used, which is enough to work. The script looks for `RealESRGAN*x4*.safetensors` (or `.pth`) in
`.tools/models` or `models/upscale_models` of the folders above, and in a ComfyUI installation (read only); `VT_UPSCALER=<file>` names another one. It needs the packages `spandrel` and `safetensors`. Nothing is downloaded by the
scripts: the user fetches the model, safetensors preferred ([safety.md](safety.md)). The enlarged pictures are kept in `work/enlarged`.

## Strokes
1. A stroke runs along the middle of a part, from root to tip for hair. Every separate visible piece needs one; every neighbour too, or it is swallowed.
2. Where the drawing has no line between two parts give a `barrier`. It begins on the bold outer line, not beside it.
3. Look with `oc.py labels`: yellow borders, red = paint that belongs to nobody. This shows only the visible pieces. Check `oc.py sheet` and `oc.py lines` for the whole parts.
4. A stroke point inside a neighbour's area makes it leak. A part made of numbers alone still needs a `seed` so that its area does not go to somebody else.

## Hidden areas
1. An outline belongs to the part in front. The part behind loses it and goes on below: `reach` (px) or a full `shape` with `outline`.
2. Wanted overlap: 1.6 px where two soft edges meet, 2 to 3 px around ears, about 2 percent of the face width between hair layers, more for whatever moves a lot.
3. `shape`: closed curve of the whole part; a point given twice is a corner. Keep the hidden side slightly narrower than the part in front, else its corners look out at a turn.
4. `reach` over plain background is limited: a part grows below its neighbours, not into the open.
5. `trim` takes spurs off a smooth outline (ends of lines that belonged to what lies behind).
6. Pin holes below laces and zips are closed automatically in cloth.
7. `mend` paints cloth as if a tag was not there; `repeat` tiles a zip or a chain, so it goes on behind its slider.
8. `borrow` takes the paint of the whole part from another drawn view (tail from the back view): colours of the part and of its surroundings, 15 to 30 matching points on corners of
   marks and tips of tufts, and the soft light of the front view is laid over it. One drawn source has no seam; use it before inventing paint.
9. Skin and back hair under everything: a layer model can supply the paint (layer-model.md).

## Skin
Skin gets `plain`: one smooth outline, one clean colour, soft rim. Every shadow, smear of a feature or piece of outline that stays in the skin shows as a blotch as soon as the hair or
head moves. The colour is read away from shadows. The face shape is closed under the hair; its thin jaw line is warm dark, not black.

Shadows are layers: `casts` in oc.json lists the locks that throw one on the forehead. Each cast has the outline and all numbers of its own lock. The light comes from the front, so casts of
side locks fade between 3 and 10 degrees of turn. The neck has one shadow below the chin, nothing more.

## Flat cel drawings
Drawings with even fills and one line width need nearly every part as `"plain": {"shape": [...], "color": "#...", "line": ...}`: the outline is drawn again with the line width of the picture and no seam can show.
`"plain"`, `"gentle"` and `"calm"` of a `.*` row are given for the left part and mirrored for the right one.
Add nothing the drawing does not have: no brows, no nose, no shadow on the forehead, when there are none. Sliders without a part to move are left out of the page.

## Small things
1. Marks, brows, lashes, nose: `exact` outlines read from the picture at 20x.
2. `pick` with a colour takes stripes, laces, buttons out of a larger part; give them `mask` when they must not leave it.
3. Rigid items (buckle, slider, tag): exact outline, `solid`.
4. The base colour below a white item needs no light rim: a pale halo beside dark hair is background and is never continued.

## Faults that numbers do not show
A frayed or dented outline has a fine overlap score. Look at each layer alone at 4x on a saturated ground. A light speck in a notch is background that was filled as a hole.
