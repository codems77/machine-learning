# Food Delivery Analytics & Time Prediction

배달 환경과 배달원 특성을 분석하고, 음식점과 배달 목적지 간 거리 및 교통·날씨 정보를 이용하여 배달 소요 시간을 예측하는 머신러닝 프로젝트입니다.

## 프로젝트 구성

| 분석 | 방법 | 목표 |
|---|---|---|
| 배달 유형 탐색 | Min-Max Scaling, K-Means, Elbow Method, PCA, Silhouette Score | 배달원 특성별 군집을 찾고 배달 시간·날씨·교통 분포 비교 |
| 배달 시간 예측 | Haversine distance, One-Hot Encoding, Linear Regression, Random Forest | 거리 단독 기준선과 다변량 회귀 모델 비교 |

기술 스택: Python, pandas, NumPy, scikit-learn, Matplotlib, Jupyter.

## 데이터 및 처리 흐름

원본 노트북은 음식 배달 데이터의 `train.csv`를 사용합니다. 데이터 파일은 저장소에 포함되어 있지 않으며, 정확한 원본 다운로드 링크와 재배포 조건은 확인되지 않았습니다. 사용 권한이 있는 동일 형식의 CSV를 `data/train.csv`에 준비하세요. 필요한 컬럼은 [data/README.md](data/README.md)를 참고하세요.

- 회귀: 문자열·결측치 정리 → 위경도 기반 직선 거리(km) 계산 → 80:20 분할 → 학습 데이터에서 전처리 및 모델 학습 → 테스트 평가(MAE, RMSE, R²) → 잔차·변수 중요도 분석.
- 군집화: 배달원 나이·평점·차량 상태 → 중앙값 대체 및 Min-Max Scaling → Elbow Method(k=1~10), K-Means(k=7) → PCA 2차원 시각화 → Silhouette Score 및 군집별 배달 환경 분석. 날씨·교통은 원본과 동일하게 군집의 입력이 아니라 사후 비교 항목입니다.

## 기존 노트북의 저장된 실험 결과

| 실험 | 기록된 지표 |
|---|---|
| Random Forest (기본) | R² 0.7964 / MAE 0.3592 |
| Random Forest (깊이·분할 조건 조정) | Train MAE 0.33 / Test MAE 0.35 |
| 조정 모델 5-fold CV | 평균 MAE 0.3516 |
| K-Means (k=7) | Silhouette Score 0.5087 |
| 거리 단독 Linear Regression | R² -0.0054 / MAE 0.6819 |

**해석상 주의:** 위 지표는 당시 노트북 출력이며 재실행 결과가 아닙니다. 회귀 원본에서는 타깃까지 표준화했으므로 MAE 단위는 분이 아니라 표준화된 값입니다. 전처리를 분할 전에 수행한 평가 누수 가능성도 있습니다. 거리 단독 회귀는 별도 필터링된 샘플로 평가되어 Random Forest와 직접 비교하기 어렵습니다.

## 개선된 실행 코드

원래 실험을 변경하지 않고 별도의 실행 스크립트로 정리했습니다.

- 개인 Google Drive/Colab 경로 의존성 제거
- 회귀 타깃을 실제 분 단위로 유지하고 학습 데이터에서만 결측치 대체·인코딩 학습
- 거리 단독 선형 회귀와 Random Forest를 동일한 분할에서 비교
- Random Forest 기본/제한 깊이 모델 비교, 학습 데이터 교차 검증, 테스트 예측 및 잔차 저장
- 군집화에 실제 사용한 세 개의 피처 명시, 날씨 및 교통 분포 사후 비교
- 결과 그래프 및 표를 `outputs/`에 저장

원본 CSV가 없어 개선 코드의 실제 데이터 성능은 아직 검증하지 못했습니다. 기존 성능 수치를 개선 코드의 성과로 사용하지 않습니다.

## 실행 방법

Python 3.10 이상을 권장합니다. 저장소 루트에서 실행합니다.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python scripts/train_regression.py --data data/train.csv
python scripts/analyze_clusters.py --data data/train.csv
```

결과는 각각 `outputs/regression/`, `outputs/clustering/`에 생성됩니다. 전체 실루엣 계산은 데이터 크기에 따라 오래 걸릴 수 있어 개선 스크립트는 기본 5,000개 표본으로 평가합니다. 표본은 고정 seed로 선택합니다.

## 저장소 구조

```text
machine-learning/
├── notebooks/
│   └── original/
│       ├── delivery_time_prediction.ipynb
│       └── delivery_type_clustering.ipynb
├── scripts/
│   ├── train_regression.py
│   └── analyze_clusters.py
├── data/
│   └── README.md
├── requirements.txt
├── .gitignore
└── README.md
```

원본 노트북: [배달시간 예측](notebooks/original/delivery_time_prediction.ipynb) · [배달 유형 군집화](notebooks/original/delivery_type_clustering.ipynb). 원본 코드와 출력은 보존되어 있으며 과거 Colab 경로가 포함되어 있습니다.
