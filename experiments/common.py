"""results/common.py : 공통 유틸 (증강 팩토리, 모델, 메트릭)"""
import os
import warnings
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             brier_score_loss)
from imblearn.over_sampling import SMOTE, SMOTENC, BorderlineSMOTE, ADASYN

from data.loader import load_data
from augmentation.bs_smote import BoundaryStabilizedSMOTE
from augmentation.bs_smote_v2 import BoundaryStabilizedSMOTEv2

warnings.filterwarnings('ignore')
DATA = os.environ.get("TPSMOTE_DATA", os.path.join("data", "Raw_data.xlsx"))
os.makedirs("results", exist_ok=True)   # all result files are written here
FIXED_GB = dict(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8)


DROP_FEATURES = ['Flumazenil (ug/kg)', 'Naloxone (ug/kg)']   # 길항제(reversal) 변수 제거: 30개 변수


def load(drop=None):
    """drop=None 이면 DROP_FEATURES 제거 (환경변수 REV_KEEP_ALL=1 이면 32개 변수 전부 사용)"""
    import os
    X, y, names, ftm = load_data(path=DATA, verbose=False)
    if drop is None:
        drop = [] if os.environ.get('REV_KEEP_ALL') == '1' else DROP_FEATURES
    keep = [i for i, n in enumerate(names) if n not in drop]
    X = X[:, keep]; names = [names[i] for i in keep]
    ftm = {j: ftm[i] for j, i in enumerate(keep)}
    return X, y, names, ftm


# 등급형(순서형) 이산 변수. 코드에서 'binary' 로 분류되어 있던 Temperature, Intra-Hypoxemia, intra-Hypercapnia,
# Soft palate enlongation 도 실제 값은 0/1/2 또는 0~10 의 등급이라 순서형으로 재분류
ORDINAL = ['ASA(5)', 'BCS (9 stage)', 'respiratory symptoms', 'Soft palate enlongation',
           'Temperature', 'Intra-Hypoxemia', 'intra-Hypercapnia']
POSITION = ['Position(RL)', 'Position(LL)', 'Position(VD)', 'Position(DV)']


def retype(names, ftm):
    """변수 타입 재정의 (논문 Table 1 기준)
    continuous / binary / ordinal (ASA, BCS, 호흡 징후) / group (체위 one-hot 4열 = 명목형 1개 변수)
    성별은 binary. 반환: 새 type map. 'group' 타입 열은 하나의 one-hot 묶음으로 취급."""
    t = dict(ftm)
    for i, n in enumerate(names):
        if n in ORDINAL:
            t[i] = 'ordinal'
        elif n in POSITION:
            t[i] = 'group'
        elif n == '성별':
            t[i] = 'binary'
    return t


def _groups(ftm):
    cols = [j for j, t in ftm.items() if t == 'group']
    return [cols] if cols else []


def augment(method, Xtr, ytr, ftm, seed):
    """증강만 수행. 반환: X_aug, y_aug"""
    npos = int(ytr.sum())
    k = max(1, min(5, npos - 1))
    disc = [i for i, t in ftm.items() if t in ('binary', 'categorical', 'ordinal', 'group')]
    if method == 'bs_final':   # 최종 방법: 체위 그룹 + 순서형 규칙 + Bernoulli 이진 (ftm 은 retype 결과여야 함)
        return BoundaryStabilizedSMOTEv2(k_neighbors=k, feature_type_map=ftm, onehot_groups=_groups(ftm),
                                         random_state=seed).fit_resample(Xtr, ytr)
    if method == 'bs_final_noclip':
        return BoundaryStabilizedSMOTEv2(k_neighbors=k, feature_type_map=ftm, onehot_groups=_groups(ftm),
                                         clip=False, random_state=seed).fit_resample(Xtr, ytr)
    if method in ('noaug', 'classwt', 'lr'):
        return Xtr, ytr
    if method == 'smote':
        return SMOTE(k_neighbors=k, random_state=seed).fit_resample(Xtr, ytr)
    if method == 'smotenc':
        return SMOTENC(categorical_features=disc, k_neighbors=k, random_state=seed).fit_resample(Xtr, ytr)
    if method == 'borderline':
        return BorderlineSMOTE(k_neighbors=k, m_neighbors=10, random_state=seed).fit_resample(Xtr, ytr)
    if method == 'adasyn':
        return ADASYN(n_neighbors=k, random_state=seed).fit_resample(Xtr, ytr)
    if method == 'bs_old':
        return BoundaryStabilizedSMOTE(k_neighbors=k, feature_type_map=ftm, random_state=seed).fit_resample(Xtr, ytr)
    if method == 'bs_v2':
        return BoundaryStabilizedSMOTEv2(k_neighbors=k, feature_type_map=ftm, random_state=seed).fit_resample(Xtr, ytr)
    if method == 'bs_v2_noclip':   # type-aware only
        return BoundaryStabilizedSMOTEv2(k_neighbors=k, feature_type_map=ftm, clip=False, random_state=seed).fit_resample(Xtr, ytr)
    if method == 'bs_v2_cliponly':  # clipping only (all continuous)
        return BoundaryStabilizedSMOTEv2(k_neighbors=k, feature_type_map=ftm, type_aware=False, random_state=seed).fit_resample(Xtr, ytr)
    raise ValueError(method)


def balanced_weights(y):
    npos = y.sum(); nneg = len(y) - npos
    return np.where(y == 1, len(y) / (2 * npos), len(y) / (2 * nneg))


def fit_predict(method, Xa, ya, Xte, seed, gb_params=None):
    """증강된 train 으로 학습 후 Xte 확률 반환 (scaler 는 증강 train 기준)"""
    sc = StandardScaler().fit(Xa)
    A, T = sc.transform(Xa), sc.transform(Xte)
    if method == 'lr':
        m = LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000).fit(A, ya)
        return m.predict_proba(T)[:, 1], m, sc
    p = dict(FIXED_GB if gb_params is None else gb_params)
    m = GradientBoostingClassifier(random_state=seed, **p)
    sw = balanced_weights(ya) if method == 'classwt' else None
    m.fit(A, ya, sample_weight=sw)
    return m.predict_proba(T)[:, 1], m, sc


def cal_slope_intercept(y, p):
    eps = 1e-6
    lg = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps))).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lg, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def pooled_metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    slope, icpt = cal_slope_intercept(y, p)
    return dict(AUC=roc_auc_score(y, p), PRAUC=average_precision_score(y, p),
                F1=f1_score(y, pred, zero_division=0), Sens=tp / max(tp + fn, 1),
                Spec=tn / max(tn + fp, 1), TP=tp, FP=fp, Brier=brier_score_loss(y, p),
                CalSlope=slope, CalInt=icpt)
