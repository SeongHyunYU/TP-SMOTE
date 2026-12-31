"""
augmentation/bs_smote.py

Boundary-Stabilized SMOTE (BS-SMOTE)
────────────────────────────────────
기존 SMOTE:
    x̃ = xᵢ + λ·(x_nn - xᵢ),  λ ~ U(0,1)

BS-SMOTE 추가 제약:

① Feature-type aware generation
    연속형:  x̃ʲ = xᵢʲ + λ·(x_nnʲ - xᵢʲ)
    범주형:  x̃ʲ = mode(xᵢʲ, x_nnʲ)
    바이너리: x̃ʲ = 1 if λ > 0.5 else 0

② Physiological feasibility projection
    x̃ʲ = clip(x̃ʲ, lb_j, ub_j)
    lb_j = train set 1st percentile
    ub_j = train set 99th percentile
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors


class BoundaryStabilizedSMOTE:
    """
    Boundary-Stabilized SMOTE with feature-type aware generation
    and physiological feasibility projection.

    Parameters
    ----------
    k_neighbors : int
        SMOTE에서 사용할 nearest neighbor 수
    feature_type_map : dict
        {feature_index: 'continuous' | 'binary' | 'categorical'}
    lb_percentile : float
        하한 클리핑 percentile (default: 1)
    ub_percentile : float
        상한 클리핑 percentile (default: 99)
    random_state : int
    """

    def __init__(
        self,
        k_neighbors=5,
        feature_type_map=None,
        lb_percentile=1,
        ub_percentile=99,
        random_state=42
    ):
        self.k_neighbors = k_neighbors
        self.feature_type_map = feature_type_map or {}
        self.lb_percentile = lb_percentile
        self.ub_percentile = ub_percentile
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)

    def _compute_bounds(self, X_train):
        """Train set 전체 기준 physiological bounds 계산"""
        lb = np.percentile(X_train, self.lb_percentile, axis=0)
        ub = np.percentile(X_train, self.ub_percentile, axis=0)
        return lb, ub

    def _generate_sample(self, xi, x_nn, lb, ub):
        """
        단일 synthetic sample 생성

        xi    : seed sample
        x_nn  : nearest neighbor sample
        lb/ub : physiological bounds
        """
        n_features = len(xi)
        x_new = np.zeros(n_features)
        lam = self.rng.uniform(0, 1)

        for j in range(n_features):
            ftype = self.feature_type_map.get(j, 'continuous')

            if ftype == 'continuous':
                # ① 연속형: 선형 보간
                x_new[j] = xi[j] + lam * (x_nn[j] - xi[j])

            elif ftype == 'binary':
                # ① 바이너리: 확률적 선택
                x_new[j] = 1.0 if lam > 0.5 else 0.0

            else:
                # ① 범주형: seed sample 값 유지 (더 안전)
                x_new[j] = xi[j]

            # ② Physiological feasibility projection
            x_new[j] = np.clip(x_new[j], lb[j], ub[j])

        return x_new

    def fit_resample(self, X, y):
        """
        minority class를 oversampling하여 balanced dataset 반환

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
        y : np.ndarray, shape (n_samples,)

        Returns
        -------
        X_resampled, y_resampled
        """
        classes, counts = np.unique(y, return_counts=True)
        majority_class = classes[np.argmax(counts)]
        minority_class = classes[np.argmin(counts)]

        X_maj = X[y == majority_class]
        X_min = X[y == minority_class]
        n_maj = len(X_maj)
        n_min = len(X_min)
        n_to_generate = n_maj - n_min

        if n_to_generate <= 0:
            return X.copy(), y.copy()

        # Physiological bounds (train 전체 기준)
        lb, ub = self._compute_bounds(X)

        # k-NN on minority samples
        k = min(self.k_neighbors, n_min - 1)
        if k < 1:
            k = 1
        nn = NearestNeighbors(n_neighbors=k + 1, metric='euclidean')
        nn.fit(X_min)
        neighbors = nn.kneighbors(X_min, return_distance=False)
        # 자기 자신 제외
        neighbors = neighbors[:, 1:]

        # Synthetic sample 생성
        synthetic = []
        for _ in range(n_to_generate):
            # seed sample 랜덤 선택
            idx = self.rng.randint(0, n_min)
            xi = X_min[idx]

            # neighbor 중 하나 랜덤 선택
            nn_idx = neighbors[idx][self.rng.randint(0, k)]
            x_nn = X_min[nn_idx]

            x_new = self._generate_sample(xi, x_nn, lb, ub)
            synthetic.append(x_new)

        synthetic = np.array(synthetic)

        X_resampled = np.vstack([X, synthetic])
        y_resampled = np.concatenate([y, np.full(n_to_generate, minority_class)])

        return X_resampled, y_resampled

    def get_generation_stats(self, X, y):
        """생성 전후 통계 반환 (논문 Table용)"""
        X_res, y_res = self.fit_resample(X, y)
        stats = {
            'original_minority': int((y == 1).sum()),
            'original_majority': int((y == 0).sum()),
            'generated': int((y_res == 1).sum()) - int((y == 1).sum()),
            'total_after': len(y_res),
        }
        return stats


if __name__ == "__main__":
    # 간단한 테스트
    np.random.seed(42)
    X_test = np.random.randn(100, 5)
    y_test = np.array([0]*90 + [1]*10)

    ftype_map = {0: 'continuous', 1: 'continuous',
                 2: 'binary', 3: 'categorical', 4: 'continuous'}

    bs = BoundaryStabilizedSMOTE(k_neighbors=3, feature_type_map=ftype_map)
    X_res, y_res = bs.fit_resample(X_test, y_test)
    print(f"Before: {y_test.shape}, After: {y_res.shape}")
    print(f"Minority before: {(y_test==1).sum()}, after: {(y_res==1).sum()}")
