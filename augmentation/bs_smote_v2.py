"""
augmentation/bs_smote_v2.py

BS-SMOTE v2: Eq. 2 수정판 (원본 bs_smote.py 는 보존)

변경점
  - binary : 기존 `1 if lam > 0.5 else 0`  (seed/neighbor 값과 무관, 한 샘플의 모든 binary 가 동일)
             → feature 별로 독립 Bernoulli(lam) 를 뽑아 neighbor 값(x_nn[j]) 또는 seed 값(xi[j]) 선택
               P(x_new[j] = x_nn[j]) = lam,  P(x_new[j] = xi[j]) = 1 - lam
               (seed 와 neighbor 가 같으면 그 값이 유지됨)
  - scale_for_knn=True 이면 neighbor search 를 z-score 공간에서 수행 (생성은 원래 스케일)
  - continuous / categorical / clipping 은 원본과 동일
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors


class BoundaryStabilizedSMOTEv2:
    def __init__(self, k_neighbors=5, feature_type_map=None,
                 lb_percentile=1, ub_percentile=99,
                 scale_for_knn=False, type_aware=True, clip=True,
                 onehot_groups=None, random_state=42):
        # type_aware=False : 모든 feature 를 연속형처럼 보간 (ablation)
        # clip=False       : percentile clipping 제거 (ablation)
        # onehot_groups    : [[col, col, ...], ...] one-hot 으로 인코딩된 명목형 변수 묶음.
        #                    묶음 전체를 seed 또는 neighbor 의 값 그대로 가져옴 (확률 lam) → 항상 유효한 조합
        # feature type 'ordinal' : 이진과 동일한 선택 규칙 (관측된 단계 중 seed/neighbor 값 하나)
        self.onehot_groups = onehot_groups or []
        self.type_aware = type_aware
        self.clip = clip
        self.k_neighbors = k_neighbors
        self.feature_type_map = feature_type_map or {}
        self.lb_percentile = lb_percentile
        self.ub_percentile = ub_percentile
        self.scale_for_knn = scale_for_knn
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)

    def _generate_sample(self, xi, x_nn, lb, ub):
        n_features = len(xi)
        x_new = np.zeros(n_features)
        lam = self.rng.uniform(0, 1)
        grouped = set()
        if self.type_aware:
            for g in self.onehot_groups:
                grouped.update(g)
                src = x_nn if self.rng.uniform() < lam else xi
                for j in g:
                    x_new[j] = src[j]
        for j in range(n_features):
            if j in grouped:
                continue
            ftype = self.feature_type_map.get(j, 'continuous') if self.type_aware else 'continuous'
            if ftype == 'continuous':
                x_new[j] = xi[j] + lam * (x_nn[j] - xi[j])
            elif ftype in ('binary', 'ordinal'):
                x_new[j] = x_nn[j] if self.rng.uniform() < lam else xi[j]
            else:
                x_new[j] = xi[j]
            if self.clip:
                x_new[j] = np.clip(x_new[j], lb[j], ub[j])
        return x_new

    def fit_resample(self, X, y):
        classes, counts = np.unique(y, return_counts=True)
        majority_class = classes[np.argmax(counts)]
        minority_class = classes[np.argmin(counts)]
        X_min = X[y == minority_class]
        n_maj = int((y == majority_class).sum())
        n_min = len(X_min)
        n_to_generate = n_maj - n_min
        if n_to_generate <= 0:
            return X.copy(), y.copy()

        lb = np.percentile(X, self.lb_percentile, axis=0)
        ub = np.percentile(X, self.ub_percentile, axis=0)

        k = max(1, min(self.k_neighbors, n_min - 1))
        if self.scale_for_knn:
            mu, sd = X.mean(axis=0), X.std(axis=0)
            sd[sd == 0] = 1.0
            Z_min = (X_min - mu) / sd
        else:
            Z_min = X_min
        nn = NearestNeighbors(n_neighbors=k + 1, metric='euclidean').fit(Z_min)
        neighbors = nn.kneighbors(Z_min, return_distance=False)[:, 1:]

        synthetic = []
        for _ in range(n_to_generate):
            idx = self.rng.randint(0, n_min)
            nn_idx = neighbors[idx][self.rng.randint(0, k)]
            synthetic.append(self._generate_sample(X_min[idx], X_min[nn_idx], lb, ub))
        synthetic = np.array(synthetic)

        X_res = np.vstack([X, synthetic])
        y_res = np.concatenate([y, np.full(n_to_generate, minority_class)])
        return X_res, y_res
