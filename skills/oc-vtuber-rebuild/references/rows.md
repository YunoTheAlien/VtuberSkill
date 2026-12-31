# Rows by example

One row for each common kind of part: layered hair, animal ears, tail, hood, jacket, pleated skirt, boots. Only the way a part is described is given, no drawing: `[x, y]`, `y0` and `#rrggbb` stand for
places and colours that have to be read from your own picture, numbers without a name are settings that worked. Look a part up here before inventing a new way to describe it. What the
keys mean stands in the headers of `scripts/vt/config.py` and `scripts/vt/cut.py`. A small complete character that runs as it is: `assets/example/oc.json`.

`X.*` is written for the viewer's left half and mirrored for the right one; `"r": {...}` replaces single keys there.

## Hair

```json
["HairCap", "fringe", {"sway": [], "cut": {"shape": [[x, y], ...], "from": ["LockO", "LockA", "LockB", "LockC", "LockD"], "shade": 0.8, "fill": "smooth", "outline": ["ink", 1.1]}}],
["HairBack", "nape", {"cut": {"layer": "back hair", "stroke": [[[x, y], ...], ...], "clip": [[x, y], ...], "root": [x, y], "tip": [x, y], "reach": 0, "fill": "smooth", "strands": {"lines": [[[x, y], ...], ...], "width": 6.5, "seed": 14, "root": 0.25, "tip": 0.75, "keep": 1.5}, "tuft": {"mass": [[x, y], ...], "locks": [lock, lock, ...], "root": 0.08, "tip": 0.5, "seed": 9}}}],
["Nape.*", "nape", {"cut": {"stroke": [[[x, y], ...], ...], "root": [x, y], "tip": [x, y], "reach": 40, "fill": "strand", "r": {"stroke": [[[x, y], ...], ...], "shape": [[x, y], ...], "tuft": {"mass": [[x, y], ...], "locks": [lock, lock, ...], "root": 0.08, "tip": 0.6, "seed": 13, "line": 1.4}}, "shape": [[x, y], ...], "tuft": {"mass": [[x, y], ...], "locks": [lock, lock, ...], "root": 0.08, "tip": 0.6, "seed": 12, "line": 1.4}}}],
["Crown.*", "crown", {"cut": {"stroke": [[x, y], ...], "reach": 14, "r": {"stroke": [[x, y], ...], "shape": [[x, y], ...], "calm": {"area": [[x, y], ...], "dark": 0.9}}, "flow": false, "shape": [[x, y], ...], "ink": false, "finished": false, "fill": "strand", "calm": {"area": [[x, y], ...], "dark": 0.9}}}],
["LockA.*", "bang", {"cut": {"stroke": [[x, y], ...], "reach": 14, "r": {"stroke": [[x, y], ...]}}, "switch": null, "cell": 7}],
["LockB", "fringe", {"cut": {"stroke": [[x, y], ...], "reach": 14, "shape": [[x, y], ...]}, "cell": 7}],
["FlickA.*", "flick", {"cut": {"stroke": [[x, y], ...], "reach": 16, "r": {"stroke": [[x, y], ...], "barrier": [[x, y], ...], "start": [[x, y], ...]}, "barrier": [[x, y], ...], "start": [[x, y], ...], "gentle": {"line": 1.25, "root": 0.3, "blur": 3.0, "detail": 0.25, "rim": 0.16, "tone": ["#rrggbb", 0.5]}}, "switch": 18, "sway": ["HairFront", "HairSide", "Twin", "h0", "h1", "h2", "h3"], "cell": 7}],
["SideLock.*", "sidelock", {"cut": {"stroke": [[x, y], ...], "reach": 14, "r": {"stroke": [[x, y], ...], "start": [[x, y], ...], "barrier": [[x, y], ...]}, "start": [[x, y], ...], "barrier": [[x, y], ...], "gentle": {"line": 1.25, "root": 0.3, "blur": 4.0, "detail": 0.15, "rim": 0.16, "tone": ["#rrggbb", 0.5]}}, "switch": 7, "cell": 7}],
["HairBase.l", "sidelock", {"swing": 8, "switch": 7, "cut": {"tuft": {"mass": null, "locks": [lock, lock, ...], "root": 0.05, "tip": 0.34, "seed": 31, "line": 1.0}, "root": [x, y], "tip": [x, y]}, "fade": [["turn", [[1.15, 1], [2.31, 0]]]]}],
["BackLock.*", "backhair", {"cut": {"stroke": [[x, y], ...], "reach": 10, "r": {"stroke": [[x, y], ...], "start": [[x, y], ...], "tone": ["FlickE.r", 0.85]}, "start": [[x, y], ...], "tone": ["FlickE.l", 0.85], "gentle": {"line": 1.25, "root": 0.3, "blur": 3.0, "detail": 0.2, "rim": 0.16, "tone": ["#rrggbb", 0.5]}}, "switch": null, "cell": 7}],
["HairSide.l", "backhair", {"switch": null, "cut": {"view": "270", "home": [[x, y], ...], "root": [x, y], "tip": [x, y], "trace": {"shape": [[x, y], ...], "use": ["HairMass", "HairNearA", "NapeNear", "BackLock", "Nape", "FlickE"], "layer": "back hair", "not": [[[x, y], ...], ...], "ink": [[[x, y], ...], ...], "calm": [[[x, y], ...], ...], "wipe": [[[x, y], ...], ...]}, "even": {"size": 5, "share": 0.85, "rim": 0.22, "wide": 4, "tone": [0.44, 0.14, 0.58]}}, "fade": [["turn", [[1.15, 0], [2.31, 1]]]]}],
```

## Ears and tail

```json
["EarRim.*", "animalear", {"cut": {"stroke": [[x, y], ...], "root": [x, y], "tip": [x, y], "reach": 12, "fill": "smooth", "axis": x}, "switch": 13}],
["EarShell.*", "animalear", {"cut": {"stroke": [[[x, y], ...], ...], "root": [x, y], "tip": [x, y], "reach": 20, "fill": "smooth", "axis": x}, "switch": 13}],
["EarBandA.*", "animalear", {"mask": "EarShell", "cut": {"root": [x, y], "tip": [x, y], "fill": "smooth", "axis": x, "poly": [[x, y], ...], "sharp": true, "pick": ["#rrggbb", 42], "sign": "light"}, "switch": 13}],
["Tail", "animaltail", {"cut": {"stroke": [[[x, y], ...], ...], "shape": [[x, y], ...], "root": [x, y], "tip": [x, y], "fill": "smooth", "outline": ["ink", 1.6], "middle": [[x, y], ...], "borrow": {"view": "back", "flip": true, "own": ["#rrggbb", ...], "other": ["#rrggbb", ...], "drop": ["#rrggbb", ...], "area": [[x, y], ...], "pairs": [[x, y, X, Y], ...]}}, "sway": ["Tail", "TailTip"], "mesh": [7, 19]}],
["TailBandA", "animaltail", {"mask": "Tail", "cut": {"root": [x, y], "tip": [x, y], "poly": [[x, y], ...], "sharp": true, "pick": ["#rrggbb", 42], "sign": "light", "middle": [[x, y], ...]}, "sway": ["Tail", "TailTip"]}],
```

## Face

```json
["Face", "face", {"cut": {"stroke": [[[x, y], ...], ...], "shape": "face", "outline": ["ink", 1.6], "fill": "smooth", "plain": {"smooth": 5, "color": "#rrggbb", "rim": ["#rrggbb", 5], "line": ["#rrggbb", 1.25], "tone": 0.25}}, "mesh": [17, 81], "rows": [y0, y1, step]}],
["FaceLine", "faceline", {"cut": {"strip": "Face"}, "mesh": [3, 81], "fade": [["aturn", [[8, 0], [14, 1]]]]}],
["Mark.*", "mark", {"cut": {"exact": [[x, y], ...], "lift": true, "sign": "dark", "r": {"exact": [[x, y], ...]}}, "fade": [["far", [[15.5, 1], [18, 0]]]]}],
["Blush.*", "blush", {"cut": {"drawn": true}}],
["Nose", "nose", {"mesh": [3, 3], "fade": [["aturn", [[16.5, 1], [18.5, 0]]]], "cut": {"draw": [{"curve": [[x, y, width], ...], "color": "#rrggbb", "alpha": 0.95}]}}],
["NoseLine", "noseline", {"mesh": [3, 3], "fade": [["aturn", [[16.5, 1], [18.5, 0]]]], "cut": {"draw": [{"curve": [[x, y, width], ...], "color": "#rrggbb", "alpha": 0.8}]}}],
["LipShade", "lipshade", {"cut": {"poly": [[x, y], ...], "lift": true, "sign": "dark"}}],
["LipGlint", "lipshade", {"cut": {"poly": [[x, y], ...], "lift": true, "sign": "light"}}],
["Mouth", "mouth", {"cut": {"mouth": true}}],
["MouthIn", "mouthin", {"cut": {"mouth": true}}],
["Tongue", "tongue", {"cut": {"mouth": true}}],
["TongueOut", "tongueout", {"cut": {"mouth": true}}],
["White.*", "white", {"cut": {"eye": "white"}, "fade": [["eye", [[0.05, 0], [0.09, 1]]], ["far", [[22, 1], [24, 0]]]]}],
["Iris.*", "iris", {"cut": {"eye": "iris"}, "fade": [["eye", [[0.05, 0], [0.09, 1]]], ["far", [[22, 1], [24, 0]]]]}],
["Shine.*", "shine", {"cut": {"eye": "shine"}, "fade": [["eye", [[0.05, 0], [0.09, 1]]], ["far", [[22, 1], [24, 0]]]]}],
["Lash.*", "lash", {"cut": {"eye": "lash"}, "mask": null, "fade": [["eye", [[0, 0], [0.03, 1]]], ["far", [[22, 1], [24, 0]]]]}],
["LashLow.*", "lashlow", {"cut": {"eye": "lashlow"}, "fade": [["eye", [[0.05, 0], [0.09, 1]]], ["far", [[22, 1], [24, 0]]]]}],
["Crease.*", "crease", {"cut": {"eye": "crease"}, "fade": [["crease", [[0, 0], [1, 1]]], ["far", [[22, 1], [24, 0]]]]}],
["Brow.*", "brow", {"cut": {"exact": [[x, y], ...], "profile": true, "lift": true, "sign": "dark", "r": {"exact": [[x, y], ...]}}, "fade": [["far", [[21, 1], [23.5, 0]]]]}],
["BrowInk.*", "brow", {"cut": {"exact": [[[x, y, width], ...], ...], "color": "#rrggbb", "alpha": 0.92, "on": "hair", "lift": true, "r": {"exact": [[[x, y, width], ...], ...]}}, "fade": [["far", [[21, 1], [23.5, 0]]]]}],
```

## Neck and body

```json
["Neck", "neck", {"cut": {"plain": {"shape": [[x, y], ...], "color": "#rrggbb", "rim": ["#rrggbb", 7], "line": ["#rrggbb", 1.7], "open": [[x, y], ...]}, "seed": [[[x, y], ...], ...]}}],
["NeckShade", "neckshade", {"cut": {"plain": {"like": "Neck", "shape": [[x, y], ...], "color": "#rrggbb", "line": null, "edge": 0.5, "alpha": 0.92}}}],
["Choker", "choker", {"cut": {"stroke": [[x, y], ...], "reach": 0}}],
["Chest", "torso", {"cut": {"stroke": [[[x, y], ...], ...], "shape": [[x, y], ...], "fill": "smooth", "outline": ["ink", 1.6], "plain": {"smooth": 1.2, "rim": ["#rrggbb", 5], "line": ["ink", 1.6], "open": [[x, y], ...], "tone": 0.45, "keep": [[[x, y], ...], ...]}}, "seat": [y0, y1]}],
["Shoulder.*", "arm", {"cut": {"stroke": [[x, y], ...], "shape": [[x, y], ...], "fill": "smooth", "outline": ["ink", 1.9]}}],
["Belly", "torso", {"cut": {"stroke": [[[x, y], ...], ...], "shape": [[x, y], ...], "fill": "smooth"}}],
```

## Clothes

```json
["Hood.*", "hoodrim", {"cut": {"stroke": [[[x, y], ...], ...], "reach": 16, "fill": "smooth", "barrier": [[x, y], ...], "shape": [[x, y], ...]}, "cell": 10}],
["HoodInner.*", "hoodrim", {"cut": {"stroke": [[[x, y], ...], ...], "fill": "smooth", "barrier": [[x, y], ...], "shape": [[x, y], ...]}, "cell": 9}],
["HoodLining.*", "hoodback", {"cut": {"stroke": [[[x, y], ...], ...], "fill": "smooth", "shape": [[x, y], ...], "outline": ["ink", 1.6]}}],
["HoodBack.l", "hoodback", {"cut": {"view": "315", "stroke": [[x, y], ...], "shape": [[x, y], ...], "sharp": true, "home": [[x, y], ...], "fill": "smooth"}, "fade": [["bturn", [[2, 0], [4, 1]]]]}],
["Jacket.*", "garment", {"cut": {"stroke": [[[x, y], ...], ...], "fill": "smooth", "shape": [[x, y], ...], "mend": [{"area": [[x, y], ...], "like": [y0, y1]}]}}],
["Hem", "torso", {"cut": {"stroke": [[[x, y], ...], ...], "reach": 12, "fill": "smooth"}}],
["Sleeve.*", "arm", {"cut": {"stroke": [[[x, y], ...], ...], "reach": 5, "fill": "smooth", "outline": ["ink", 1.5]}}],
["Cuff.*", "arm", {"cut": {"stroke": [[[x, y], ...], ...], "reach": 3, "fill": "smooth"}}],
["Hand.*", "hand", {"cut": {"stroke": [[[x, y], ...], ...], "shape": null, "reach": 34, "fill": "smooth"}}],
["ZipEdge.*", "torso", {"cut": {"stroke": [[x, y], ...], "reach": 3, "fill": "smooth"}}],
["Zip", "torso", {"cut": {"stroke": [[x, y], ...], "repeat": {"line": [[x, y], ...], "width": 12.4, "from": [y0, y1], "end": 11.5}}}],
["ZipSlider", "torso", {"solid": 40, "cut": {"stroke": [[x, y], ...], "exact": [[x, y], ...]}}],
["ZipPull", "hanging", {"cut": {"stroke": [[x, y], ...], "exact": [[x, y], ...]}}],
["Belt", "torso", {"cut": {"stroke": [[[x, y], ...], ...], "reach": 14, "fill": "smooth"}}],
["Buckle", "torso", {"solid": 40, "cut": {"stroke": [[x, y], ...], "reach": 0, "fill": "smooth"}}],
```

## Skirt, legs, shoes

```json
["Pleat5", "skirt", {"mirror": false, "sway": ["h4"], "cut": {"stroke": [[x, y], ...], "reach": 14, "fill": "smooth", "slat": {"left": [[x, y], ...], "right": [[x, y], ...], "hem": [[x, y], ...], "lap": [8, 12]}}}],
["SkirtUnder", "skirt", {"cut": {"stroke": [[[x, y], ...], ...], "shape": [[x, y], ...], "fill": "smooth", "plain": {"shape": [[x, y], ...], "color": "#rrggbb", "line": ["ink", 1.7], "tone": 0}}}],
["Shorts", "leg", {"wrap": true, "cut": {"stroke": [[[x, y], ...], ...], "shape": [[x, y], ...], "fill": "smooth", "barrier": [[[x, y], ...], ...]}, "mesh": [52, 11]}],
["Thigh.*", "leg", {"cut": {"stroke": [[x, y], ...], "shape": [[x, y], ...], "fill": "smooth"}, "cell": 11}],
["Stocking.*", "leg", {"cut": {"stroke": [[[x, y], ...], ...], "reach": 26, "fill": "smooth", "barrier": [[[x, y], ...], ...], "trim": 4}, "cell": 11}],
["Boot.*", "leg", {"cut": {"stroke": [[[x, y], ...], ...], "reach": 4, "fill": "smooth", "r": {"stroke": [[[x, y], ...], ...]}}, "cell": 11}],
["Laces.*", "leg", {"cut": {"poly": [[x, y], ...], "sharp": true, "pick": ["#rrggbb", 46], "r": {"poly": [[x, y], ...]}}}],
["BootTrim.*", "leg", {"cut": {"poly": [[x, y], ...], "sharp": true, "pick": ["#rrggbb", 52], "r": {"poly": [[x, y], ...]}}}],
```
