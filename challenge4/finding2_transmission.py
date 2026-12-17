"""Finding 2: the specimen transmission function (js/physics.js transmission()) compresses the projected phase with
tanh (saturating at 1.25 rad) and absorbs only where the phase is above its mean. Shown here: how image contrast
(std/mean of a noise-free gold-on-carbon image at -60 nm) grows with gold thickness."""
import numpy as np
from common import tk, tem_image
tem = tk.connect()
for th in (1, 2, 5, 10, 15, 30, 60, 100):
    im = tem_image(tem, -60, 0, 0, th)
    print(f"gold thickness {th:4d} nm: image contrast {im.std():.3f}, darkest/mean {im.min():.3f}, brightest/mean {im.max():.3f}")
tem.close()
