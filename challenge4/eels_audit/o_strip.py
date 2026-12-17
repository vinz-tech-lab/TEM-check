import sys, numpy as np
exec(open('ti_strip.py').read().split('for x in')[0])
def bgsub(E, y, a, b):
    pre = (E > a) & (E < b); A = np.polyfit(np.log(E[pre]), np.log(y[pre]), 1); return y - np.exp(np.polyval(A, np.log(E)))
for x in (20, 50, 64, 78, 108):
    tem.set(eels_offset_eV=500)
    acc = None
    for yp in range(0, 128, 4):
        tem.set(mode='eels', specimen='sto', kV=200, eels_offset_eV=440, eels_dispersion=0.1, eels_current_pA=1000, eels_exposure_s=1, eels_probe=[x, yp])
        a = tem.acquire(); y = np.asarray(a.arrays['spectrum'], float); acc = y if acc is None else acc + y
    c = a.meta['calibration']; E = c['energy_start_eV'] + c['energy_eV_per_channel'] * (np.arange(len(acc)) + 0.5)
    ti = bgsub(E, acc, 445, 453); o = bgsub(E, acc, 515, 528)
    Iti = ti[(E > 455) & (E < 475)].sum(); Io = o[(E > 530) & (E < 560)].sum()
    print(f'strip x {x:3d} ({(x-64)*0.39:+5.1f} A): O K / Ti L2,3 integrated ratio {Io/Iti:.3f}', flush=True)
