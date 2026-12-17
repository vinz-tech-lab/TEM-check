"""Ch5 independent approach: data-only features (no specimen, kV or dose priors) + a learned classifier,
validated by leave-one-out on the 30 labelled dev cases, then compared with the submitted rule-based predictions."""
import numpy as np, pandas as pd, json, sys, warnings
from scipy import ndimage, stats
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/c5'); import classify_origin as co
D = '/home/claude/repo/TEM-view-hackathon-2026/challenges/05-sample-instrument-beam/data/'
cases = pd.read_csv(D + 'cases.csv'); dev = pd.read_csv(D + 'dev_labels.csv'); lab = dict(zip(dev.iloc[:, 0], dev.iloc[:, 1]))
rows = []
for _, c in cases.iterrows():
    z = np.load(D + c.file); f = z['frames'].astype(float); st = z['stage_nm']; px = st * 10 / c.pixel_A
    x = co.features(f, st, c.pixel_A)
    # real-space change in the specimen frame, beyond Poisson noise (new): register each frame on frame 0 by the
    # stage log plus the measured residual shift, then compare low-passed differences
    t = int(np.ceil(np.abs(px).max())) + 8; g = [a / a.mean() for a in f]; ex = []
    for j in range(1, len(f)):
        b = co.fshift(g[j], *(px[j] - px[0])); dx, dy = co.shift_between(g[0][t:-t, t:-t], b[t:-t, t:-t]); b = co.fshift(b, -dx, -dy)
        d = (b - g[0])[t:-t, t:-t]; noise = (1 / f[0].mean() + 1 / f[j].mean())  # Poisson variance of normalised frames
        ex.append(max(d.var() - noise, 0) / max(g[0][t:-t, t:-t].var() - 1 / f[0].mean(), 1e-9))
    ex = np.array(ex)
    rows.append(dict(case=c.case, spec=c.specimen, nhot=x['nhot'], gain=x['gain'], drift=x['drift'].max(),
                     ring=x['ring'].max(), astig=x['astig'].max(), ringstep=x['ring'].max() / (x['ring'].mean() + 1e-9),
                     contrast=np.abs(x['contrast']).sum(), ctrend=x['contrast'].sum(),
                     exfin=ex[-1], exmono=stats.spearmanr(np.arange(4), ex).correlation if ex.std() > 0 else 0, exstep=(np.diff(np.r_[0, ex]).max() / (ex[-1] + 1e-9))))
X = pd.DataFrame(rows).set_index('case'); X.to_csv('c5_ml_features.csv')
feats = ['nhot', 'gain', 'drift', 'ring', 'astig', 'ringstep', 'contrast', 'ctrend', 'exfin', 'exmono', 'exstep']
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score
Xd = X.loc[list(lab)]; yd = np.array([lab[k] for k in Xd.index])
def loo(make, cols):
    pred = []
    for i in range(len(yd)):
        m = np.ones(len(yd), bool); m[i] = False; mdl = make().fit(np.log1p(np.abs(Xd[cols].values[m])) * np.sign(Xd[cols].values[m]), yd[m])
        pred.append(mdl.predict(np.log1p(np.abs(Xd[cols].values[[i]])) * np.sign(Xd[cols].values[[i]]))[0])
    return np.array(pred)
contested = Xd.spec.isin(['gr', 'bio']).values
def sc(p): return 50 * (f1_score(yd, p, average='macro') + f1_score(yd[contested], p[contested], average='macro'))
for nm, mk in [('random forest', lambda: RandomForestClassifier(300, min_samples_leaf=2, random_state=0)), ('logistic', lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)))]:
    p = loo(mk, feats); print(f'{nm} data-only LOO dev score {sc(p):.1f}  (macro-F1 {100*f1_score(yd,p,average="macro"):.1f})')
sub = pd.read_csv('/home/claude/c5/predictions_ch5.csv').set_index('case')
print('submitted rules on dev:', round(sc(sub.loc[Xd.index, 'origin'].values), 1))
# fit on all dev, predict test, compare with submission
mdl = RandomForestClassifier(300, min_samples_leaf=2, random_state=0).fit(np.log1p(np.abs(Xd[feats].values)) * np.sign(Xd[feats].values), yd)
T = X.drop(index=list(lab)); pt = mdl.predict(np.log1p(np.abs(T[feats].values)) * np.sign(T[feats].values))
agree = (pt == sub.loc[T.index, 'origin'].values); print(f'test agreement RF(data-only) vs submitted rules: {agree.sum()}/{len(agree)}')
print(pd.crosstab(sub.loc[T.index, 'origin'].values, pt, rownames=['rules'], colnames=['RF']))
dis = T.index[~agree]; print('disagreements:'); print(pd.DataFrame({'spec': T.loc[dis, 'spec'], 'rules': sub.loc[dis, 'origin'], 'RF': pt[~agree], 'exfin': T.loc[dis, 'exfin'].round(3), 'exmono': T.loc[dis, 'exmono'].round(2)}).to_string())
imp = sorted(zip(mdl.feature_importances_, feats), reverse=True); print('RF importances:', [(f, round(v, 3)) for v, f in imp])
# beam signature vs priors on all cases
print('\nbeam real-space signature (exfin, exmono) by dev label:')
print(Xd.assign(y=yd).groupby('y')[['exfin', 'exmono', 'ring', 'drift']].median().round(3))
print('\n--- with the physics priors as one extra feature ---')
pri = {r.case: float(co.beam_prior(r)[0]) for _, r in cases.iterrows()}
X['prior'] = [pri[k] for k in X.index]; Xd = X.loc[list(lab)]; feats2 = feats + ['prior']
for nm, mk in [('random forest', lambda: RandomForestClassifier(300, min_samples_leaf=2, random_state=0)), ('logistic', lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)))]:
    p = loo(mk, feats2); print(f'{nm} priors+data LOO dev score {sc(p):.1f}')
# threshold sensitivity of the submitted rules (generalisation proxy)
import importlib
base = {k: getattr(co, k) for k in ('HOT_PIXELS', 'GAIN', 'DRIFT_A', 'Z_STEP')}
print('rule thresholds', base)
