# Paint for covered areas from a layer model

A decomposition model splits one finished picture into about twenty complete layers (head, neck, back hair, front hair, ears, top ...). Its layers are softer than the drawing and
sometimes wrong, so they are never used as parts. They only supply paint for what the drawing does not show: skin and brow under hair, neck under the chin, back hair behind the face.

## When it is worth it
1. Covered skin or back hair comes into sight at a turn and the continued paint looks blurred.
2. A graphics card with 10 GB or more is free. Otherwise ask for the artwork (`oc.py ask`) or draw it with `shape`, `plain`, `tuft`.

## The model that was checked
See-through, https://github.com/shitagaki-lab/see-through, commit fc4440db7c076518e313f378e28b1504e9886a95 (Apache-2.0), weights `layerdifforg/seethroughv0.0.2_layerdiff3d` in the revision
4477e6ce529bc6a141732e1a55a4932176db3b89 (safetensors). Read safety.md first; a newer commit is a new program and has to be read again. A ComfyUI node with the same purpose was rejected because it contained compiled files
without source: do not take one of those in its place without reading it.

## Run
1. Code, packages and weights each in an own quarantine folder. Nothing goes into the user's Python or ComfyUI.
2. `python -I -B scripts/layermodel/run.py CODE PACKAGES WEIGHTS OUT picture.png [--size 1280] [--steps 30] [--seed 42] [--offload]`. The starter takes only the layer step, removes tokens from the
   environment, forbids network, other programs and writing outside OUT (`guard.py`), and loads weights only as plain numbers.
3. Give it a square of the head and shoulders, cut from the finished picture; the smaller the area, the finer the paint. Note upper left corner and size in canonical px.
4. `python -I scripts/layermodel/store.py OUT art/layers/<view>` keeps the layers that hold something.
5. oc.json: `"layers": {"neutral": {"dir": "art/layers/neutral", "x": left, "y": top, "size": width}, "045": {...}}`. The cutter then takes hidden paint from there (header of `scripts/vt/layers.py`).

## Look at the result
Layers side by side on a saturated ground. Usual faults: hair in the skin layer, both ears in one layer, flat bands of shade (`even`, hair.md), a tone that is off (the cutter adapts it to the drawing).
All of this paint is inferred artwork: say so in the report.
