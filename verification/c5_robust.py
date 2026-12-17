import sys, csv, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/c5'); import classify_origin as co
from sklearn.metrics import f1_score
from pathlib import Path
D = Path('/home/claude/repo/TEM-view-hackathon-2026/challenges/05-sample-instrument-beam/data')
cases = list(csv.DictReader(open(D / 'cases.csv'))); lab = dict(pd.read_csv(D / 'dev_labels.csv').values[:, :2])
F = {c['case']: co.features(*(lambda d: (d['frames'], d['stage_nm']))(np.load(D / c['file'])), float(c['pixel_A'])) for c in cases}
N = co.norms(cases, F)
def run():
    return {c['case']: co.decide(c, F[c['case']], N)[0] for c in cases}
def dscore(P):
    ks = list(lab); y = np.array([lab[k] for k in ks]); p = np.array([P[k] for k in ks]); con = np.array([next(c for c in cases if c['case'] == k)['specimen'] in ('gr', 'bio') for k in ks])
    return 50 * (f1_score(y, p, average='macro') + f1_score(y[con], p[con], average='macro'))
ref = run(); print('reference dev score %.1f' % dscore(ref))
test = [c['case'] for c in cases if c['split'] == 'test']
for nm in ('HOT_PIXELS', 'GAIN', 'DRIFT_A', 'Z_STEP'):
    v0 = getattr(co, nm)
    for f in (0.7, 1.3):
        setattr(co, nm, v0 * f); P = run(); setattr(co, nm, v0)
        print(f'{nm} x{f}: dev {dscore(P):.1f}, test predictions changed {sum(P[k] != ref[k] for k in test)}/60')
print('\nprior margins on test cases:')
for c in cases:
    if c['split'] != 'test': continue
    if c['specimen'] == 'gr': print(c['case'], 'gr', c['kV'], 'kV')
    if c['specimen'] == 'bio': print(c['case'], 'bio dose %.1f e/A2' % (float(c['dose_e_per_A2_per_s']) * 10))
