"""Column contrast in the dumped STEM images: Sr (brightest) and Ti-O column peak heights over the image minimum
(vacuum-like O-free background), and correlation with the HAADF 70-200 mrad image."""
import json, numpy as np
from scipy import ndimage
L = json.load(open('arr/log.json')); res = {}
def load(t, w): return np.fromfile(f'arr/{t}.f32', np.float32).reshape(w, w).astype(float)
ref = load('in70', L[0]['w'])
def cols(im):
    s = ndimage.gaussian_filter(im, 0.8); mx = (ndimage.maximum_filter(s, 9) == s); h = np.sort(s[mx][s[mx] > np.percentile(s, 50)])
    k = np.argmax(np.diff(h)) + 1; lo = np.percentile(s, 2)
    return (h[k:].mean() - lo), (h[:k].mean() - lo), lo, s.max()
for l in L:
    im = load(l['tag'], l['w']); a, b, lo, mx = cols(im); c = np.corrcoef(im.ravel(), ref.ravel())[0, 1]
    res[l['tag']] = dict(**l, bright=a, second=b, ratio=a / b if b else None, floor=lo, max=mx, corr_haadf70=c, mean=im.mean())
    print(f"{l['tag']:16s} {l['type']:5s} in {l['detIn']:3d} out {l['detOut']:3d} camLCal {l['camLCal']}: bright/second column {a/b if b else float('nan'):.2f}  max {mx:.3g} mean {im.mean():.3g}  corr(HAADF70) {c:+.4f}")
json.dump(res, open('stem_detectors.json', 'w'), indent=1)
