# Finding: radiolysis damage advances in steps of 1/40, so the specimen freezes and then jumps

**Team:** V.J. Benavides
**TEM-view commit:** 54f8bba11a448ea0872020695580ede2923d27b8 (+ kit patch 0001)

## Reproduce

`python finding3_radiolysis_steps.py`: apoferritin in ice, 300 kV, dose=0.4 (0.2 e/A^2/s, critical dose ~5 e/A^2),
41 noise-free frames 0.25 s apart. 24 of 40 consecutive frame pairs are identical (correlation 1.000000); the others
jump by ~2e-4 every ~0.75 s.

## What should happen

TEM-view's own model is continuous: q = 1 - exp(-D/Dc), D linear in time, so the specimen should change in every frame.
Sim.radiolysis() (js/sim.js) builds the specimen from qs = round(q*40)/40.

## How much it matters

Dose series look like discrete events instead of steady degradation (the signature Challenge 5 teaches to read as an
instrument step); fitted damage kinetics get a staircase with up to 1/80 error in q.

## Suggested fix

fix_radiolysis_steps.patch: 1/4000 step for scripts, 1/40 kept for the live display. Tested: 0 of 40 identical
frames, change 0.2-0.4e-4 in every frame. Larger jumps (37-115e-4) at the same times with and without the fix come
from another discrete process (candidate: the hydrogen-bubble threshold in projectMaps()).
