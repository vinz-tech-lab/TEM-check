"""Finding 3: radiolysis damage advances in steps of 1/40 of the damage fraction (js/sim.js radiolysis():
qs = Math.round(q * 40) / 40), so under a constant beam the specimen stays frozen and then jumps.
dose=0.4 gives 0.2 e/A^2/s; apoferritin's critical dose is ~5 e/A^2, so q rises steadily (~0.04 per second)."""
import numpy as np
from common import tk
tem = tk.connect(); tem.fresh_specimen()
tem.set(mode="tem", specimen="bio", kV=300, fov_nm=20, dose=0.4)
prev, cc = None, []
for t in range(41):
    im = np.asarray(tem.acquire().arrays["image"], float)
    if prev is not None: cc.append(float(np.corrcoef(prev.ravel(), im.ravel())[0, 1]))
    prev = im; tem.step(5)                                    # 0.25 s of beam between frames
cc = np.array(cc)
print("frame-to-frame change (1 - correlation), 0.25 s apart, x1e4:", np.round((1 - cc) * 1e4, 1).tolist())
print(f"frames with no change at all: {np.sum(cc > 0.999999)} of {len(cc)}")
tem.close()
