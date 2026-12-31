"""finished layer runs -> art/layers/<view>/<layer>.png (only layers that hold something); python -I store.py run_folder target_folder"""
import sys, os
import numpy as np
from PIL import Image
a, b = sys.argv[1:3]
os.makedirs(b, exist_ok=True)
for f in sorted(os.listdir(a)):
    if not f.endswith('.png') or f.startswith('src_'):
        continue
    im = Image.open(os.path.join(a, f)).convert('RGBA')
    q = np.asarray(im)[..., 3]
    s = float((q > 128).mean())
    if s < .0002:
        continue
    im.save(os.path.join(b, f), optimize=True)
    print(os.path.basename(b), f, im.size, f'{100 * s:.1f}% {os.path.getsize(os.path.join(b, f)) // 1024} KB')
