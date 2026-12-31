"""
data/loader.py
데이터 로드 및 전처리 모듈 - Raw_data.xlsx 기준
FiO2 제거 버전
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# The clinical data are not distributed with this code (privacy / ethics restrictions).
# Point TPSMOTE_DATA to your own copy, or place it at data/Raw_data.xlsx.
DATA_PATH = os.environ.get("TPSMOTE_DATA", os.path.join("data", "Raw_data.xlsx"))

FEATURE_TYPES = {
    'continuous': [
        'weight (kg)', 'BCS (9 stage)', '나이 (year)', 'min',
        'Hydromorphone (mg/kg)', 'Propofol (mg/kg)', 'Alfaxalone (mg/kg)',
        'Flumazenil (ug/kg)', 'Naloxone (ug/kg)',
        'Compliance (mL/cmH20/kg)', 'Tidal volume', 'Peak pressure',
        'min post induction',
    ],
    'binary': [
        'brachycephalic breeds', 'respiratory symptoms',
        'Soft palate enlongation', 'Morphological change',
        'MEAN <45 mmHg', 'SYS >180 mmHg', 'Hypercapnia',
        'Bronchospasm', 'Bradycardia', 'Temperature',
        'Intra-Hypoxemia', 'intra-Hypercapnia',
        'Position(RL)', 'Position(LL)', 'Position(VD)', 'Position(DV)',
        'RMK'
    ],
    'categorical': [
        'ASA(5)'
    ]
}

# label leakage + 품종 + FiO2 제거
LEAKAGE_COLS = ['PaO2(recovery)', 'PaCO2(recovery)']
DROP_COLS    = ['품종', 'FiO2']


def load_data(path=DATA_PATH, verbose=True):
    df = pd.read_excel(path, header=None)
    data = df.iloc[3:, :].copy().reset_index(drop=True)

    feature_cols = list(range(3, 39))
    chart_col = 1
    label_col = 41
    feature_names = df.iloc[2, feature_cols].tolist()

    # 중복 차트번호 제거
    before = len(data)
    data = data.drop_duplicates(subset=[data.columns[chart_col]], keep='first')
    if verbose:
        print(f"[Loader] 중복 제거: {before} → {len(data)}행")

    # feature, label 추출
    X_raw = data.iloc[:, feature_cols].copy()
    y_raw = data.iloc[:, label_col].copy()
    X_raw.columns = feature_names

    # leakage + 품종 + FiO2 제거
    exclude = LEAKAGE_COLS + DROP_COLS
    X_raw = X_raw.drop(columns=exclude, errors='ignore')
    feature_names = list(X_raw.columns)
    if verbose:
        print(f"[Loader] 제거된 feature: {exclude}")

    # 성별 인코딩
    X_raw['성별'] = X_raw['성별'].astype(str).str.strip()
    X_raw['성별'] = X_raw['성별'].replace({'F': 'FS', 'M': 'MC'})
    X_raw['성별'] = LabelEncoder().fit_transform(X_raw['성별'].astype(str))

    # 숫자형 변환
    for col in X_raw.columns:
        X_raw[col] = pd.to_numeric(X_raw[col], errors='coerce')

    # 결측치 행 제거
    X_raw['__label__'] = y_raw.values
    before_na = len(X_raw)
    X_raw = X_raw.dropna()
    if verbose:
        print(f"[Loader] 결측치 행 제거: {before_na} → {len(X_raw)}행")

    y = X_raw['__label__'].astype(int).values
    X = X_raw.drop(columns=['__label__']).values.astype(float)

    if verbose:
        print(f"[Loader] 최종: X={X.shape}, Normal={(y==0).sum()}, Abnormal={(y==1).sum()}")
        print(f"[Loader] Feature 수: {X.shape[1]}개")

    # feature 타입 매핑
    feature_type_map = {}
    for i, fname in enumerate(feature_names):
        if fname in FEATURE_TYPES['continuous']:
            feature_type_map[i] = 'continuous'
        elif fname in FEATURE_TYPES['binary']:
            feature_type_map[i] = 'binary'
        else:
            feature_type_map[i] = 'categorical'

    return X, y, feature_names, feature_type_map


if __name__ == "__main__":
    X, y, feature_names, feature_type_map = load_data()
    print(f"\nFeature 목록 ({len(feature_names)}개):")
    for i, (name, ftype) in enumerate(zip(feature_names, feature_type_map.values())):
        print(f"  [{i:2d}] {name:35s} ({ftype})")
