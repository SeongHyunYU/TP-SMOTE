"""
experiments/bench3.py
최종 생성기(bs_final: Bernoulli 이진 + 순서형 규칙 + 체위 one-hot 그룹 + clipping) 포함 전체 벤치마크.
- 모든 baseline 에 동일한 변수 타입 정보를 줌 (retype 결과). bs_old / bs_v2 는 이전 결과 재현용으로 원래 타입 사용.
- 합성 샘플 유효성 측정: 체위 합 != 1, BCS/ASA/호흡징후 비정수, 이진 변수 0/1 이탈 비율
usage: PYTHONPATH=. python experiments/bench3.py 30
"""
import sys, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from experiments.common import load, retype, augment, fit_predict, pooled_metrics, POSITION, ORDINAL

METHODS = ['noaug', 'classwt', 'smote', 'smotenc', 'borderline', 'adasyn',
           'bs_old', 'bs_v2', 'bs_final', 'bs_final_noclip', 'lr']
ORIG_TYPE = {'bs_old', 'bs_v2'}

nseed = int(sys.argv[1])
X, y, names, ftm = load(); ftm2 = retype(names, ftm); n = len(y)
pos_idx = [names.index(c) for c in POSITION]
ord_idx = [names.index(c) for c in ORDINAL]
bin_idx = [i for i, t in ftm2.items() if t == 'binary']
observed = {j: np.unique(X[:, j]) for j in range(X.shape[1])}
GEN = ['smote', 'smotenc', 'borderline', 'adasyn', 'bs_old', 'bs_v2', 'bs_final', 'bs_final_noclip']

# ---------- 합성 샘플 유효성 ----------
val = []
for s in range(5):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        for m in GEN:
            Xa, ya = augment(m, X[tr], y[tr], ftm if m in ORIG_TYPE else ftm2, s)
            S = Xa[len(tr):]
            if len(S) == 0: continue
            def unobs(cols):  # 실제 데이터에 없는 값을 가진 열이 하나라도 있는 합성 샘플 비율
                bad = np.zeros(len(S), bool)
                for c in cols:
                    bad |= ~np.isin(np.round(S[:, c], 6), np.round(observed[c], 6))
                return bad.mean()
            val.append(dict(method=m,
                            position_invalid=np.mean(np.abs(S[:, pos_idx].sum(1) - 1) > 1e-6),
                            binary_unobserved=unobs(bin_idx),
                            ordinal_unobserved=unobs(ord_idx),
                            BCS_unobserved=unobs([names.index('BCS (9 stage)')])))
vd = pd.DataFrame(val).groupby('method').mean().loc[GEN]
print("=== 합성 샘플 유효성 (합성 샘플 중 비율, 25 fold 평균) ===")
print((vd * 100).round(1).to_string())
vd.to_csv("results/bench3_validity.csv")

# ---------- 성능 ----------
oof = {m: np.zeros((nseed, n)) for m in METHODS}; rows = []; t0 = time.time()
for s in range(nseed):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        for m in METHODS:
            Xa, ya = augment(m, X[tr], y[tr], ftm if m in ORIG_TYPE else ftm2, s)
            oof[m][s, te] = fit_predict(m, Xa, ya, X[te], s)[0]
    for m in METHODS:
        r = pooled_metrics(y, oof[m][s]); r.update(seed=s, method=m); rows.append(r)
    print(f"seed {s} ({time.time()-t0:.0f}s)", flush=True)
df = pd.DataFrame(rows); df.to_csv("results/bench3_results.csv", index=False)
np.savez("results/bench3_oof.npz", y=y, **oof)
cols = ['AUC', 'PRAUC', 'F1', 'Sens', 'Spec', 'Brier', 'CalSlope', 'CalInt']
g = df.groupby('method')[cols]
print("\n=== 평균 (%d seeds) ===" % nseed); print(g.mean().round(3).loc[METHODS].to_string())
print("\n=== sd ==="); print(g.std().round(3).loc[METHODS].to_string())

# ---------- case-level paired bootstrap (seed 평균 OOF) ----------
rng = np.random.RandomState(0); P = {m: oof[m].mean(0) for m in METHODS}
boots = []
while len(boots) < 2000:
    i = rng.randint(0, n, n)
    if y[i].sum() >= 3: boots.append(i)
def bs(m, f): return np.array([f(y[i], P[m][i]) for i in boots])
A = {m: bs(m, roc_auc_score) for m in ['bs_final_noclip', 'classwt', 'smotenc', 'bs_v2', 'noaug']}
Pr = {m: bs(m, average_precision_score) for m in A}
print("\n=== bs_final 점추정 [case-level bootstrap 95% CI] ===")
for nm, d in [('AUC', A), ('PR-AUC', Pr)]:
    full = roc_auc_score(y, P['bs_final_noclip']) if nm == 'AUC' else average_precision_score(y, P['bs_final_noclip'])
    print(f"  {nm}: {full:.3f} [{np.percentile(d['bs_final_noclip'],2.5):.3f}, {np.percentile(d['bs_final_noclip'],97.5):.3f}]  (유병률 {y.mean():.3f})")
print("=== bs_final - 상대 (paired bootstrap) ===")
for o in ['classwt', 'smotenc', 'bs_v2', 'noaug']:
    for nm, d in [('AUC', A), ('PR-AUC', Pr)]:
        x = d['bs_final_noclip'] - d[o]
        print(f"  vs {o:8s} {nm:6s}: {x.mean():+.3f} [{np.percentile(x,2.5):+.3f}, {np.percentile(x,97.5):+.3f}] P>0={np.mean(x>0):.2f}")
