# Steel Plates Faults (`STF`) — 강판 표면 결함 다중분류 프로젝트

> **Dataset:** UCI Machine Learning Repository #198 (*Steel Plates Faults*, Semeion / Centro Sviluppo Materiali, Italy)  
> **Scope (Initial Milestone):** `00` 핵심 EDA → `01` Baseline · 불균형 처리(`none` / `weighted` / `SMOTE`) · 피처 실험(A~D) → `02` 규제 중심 하이퍼파라미터 튜닝 · `SHAP` 해석  
> **Key Metric:** `Macro F1` (12.2배 클래스 불균형 대응, 7개 유형을 `1/7`씩 동등 비중 평가)

---

## 1. 프로젝트 개요 & 데이터 구조

컨베이어 라인 위를 지나는 스테인리스 강판 표면의 **광학 검사 측정값 27개**를 바탕으로, 검출된 결함 1건이 **공식 7개 결함 유형 중 어디에 속하는지** 분류하는 불균형 다중분류 문제입니다.

- **데이터 규모:** `1,941행 × 34열` (`27`개 수치 입력 변수 + `7`개 원-핫 타깃 열)
- **원본 품질:** 결측치 `0건`, 중복 행 `0건`, 모든 행의 타깃 원-핫 합이 정확히 `1` (단일 라벨), `TypeOfSteel_A300 + TypeOfSteel_A400 == 1` (상호 배타 → 모델링 시 완전 중복 열 `A400` 제거하여 **`Base_26`** 구성)
- **클래스 불균형:** 최다 `Other_Faults (673건, 34.7%)` vs 최소 `Dirtiness (55건, 2.8%)` → **약 `12.2배` 격차**

![컨베이어 위 강판 27개 변수 구조 지도](img/01_plate_variable_map.png)

### 27개 입력 변수 5개 그룹 요약

| 그룹 | 열 수 | 주요 변수 | 핵심 의미 |
| :--- | :---: | :--- | :--- |
| **① 위치·좌표** | 5 | `X_Minimum`, `X_Maximum`, `Y_Minimum`, `Y_Maximum`, `Edges_Index` | 결함 경계상자(Bounding Box) 좌표 및 강판 끝 기준 상대 거리(`0`=끝, `1`=중앙) |
| **② 크기·면적** | 7 | `Pixels_Areas`, `X_Perimeter`, `Y_Perimeter`, `LogOfAreas`, `Log_X_Index`, `Log_Y_Index`, `SigmoidOfAreas` | 결함 픽셀 면적·둘레 및 로그·시그모이드 스케일 크기 지표 |
| **③ 형상·방향** | 7 | `Empty_Index`, `Square_Index`, `Orientation_Index`, `Outside_X_Index`, `Outside_Global_Index`, `Edges_X_Index`, `Edges_Y_Index` | 경계상자 내부 빈 비율, 정사각형 근접도, 가로(`-1`)/세로(`+1`) 방향성, 외곽 매끈함 |
| **④ 밝기·명암** | 4 | `Sum_of_Luminosity`, `Minimum_of_Luminosity`, `Maximum_of_Luminosity`, `Luminosity_Index` | 결함 픽셀 밝기 총합·최솟값·최댓값·정규화 밝기 지수 |
| **⑤ 공정·강종** | 4 | `Length_of_Conveyer`, `TypeOfSteel_A300`, `TypeOfSteel_A400`, `Steel_Plate_Thickness` | 컨베이어 가로 스캔 폭, 강종(`A300`/`A400`), 강판 두께 |

---

## 2. 도메인 이해: 7종 결함과 데이터 범위 경계

![강판 표면 결함 7종 형태 가이드](img/02_rolling_defects_guide.png)

| 결함 유형 (`UCI` 원문) | 건수 (`%`) | 데이터상 대표 특징 (EDA 확인) |
| :--- | :---: | :--- |
| `Other_Faults` | `673` (`34.7%`) | 위 6종 외 기타·복합 결함 묶음 — `Bumps`·`Pastry`와 경계가 가장 넓게 겹침 |
| `Bumps` | `402` (`20.7%`) | 표면 돌기·요철, `A300` 비중이 높음 (`35.9%`) |
| `K_Scatch` *(원본 오타 유지)* | `391` (`20.1%`) | 매우 큰 가로형 긁힘 (`Orientation_Index` 중앙값 `-0.515`), `A400`에 `390/391건` 집중 |
| `Z_Scratch` | `190` (`9.8%`) | 가늘고 긴 세로·평행형 긁힘, `A300` 비중이 높음 (`172/190건`) |
| `Pastry` | `158` (`8.1%`) | 층상 얼룩·벗겨짐·눌림 형태, 세로형(`+0.667`)이며 가장 분류가 어려운 병목 유형 |
| `Stains` | `72` (`3.7%`) | 초소형 면적(`LogOfAreas ≈ 1.0~1.4`), `A400`에 `71/72건` 집중 |
| `Dirtiness` | `55` (`2.8%`) | 최소 표본 클래스, 뚜렷한 세로형(`Orientation_Index +0.800`) |

![공정 배경(냉각·조직) vs 우리 데이터(Surface 결함) 범위 구분](img/03_surface_vs_structure.png)

> **데이터 공식 범위 주의 (`UCI #198`):**  
> - 원본 데이터는 완성 강판의 **표면 광학 검사 수치**만 제공하며, 압연 방식(열연/냉연)·냉각 속도·두께 물리 단위·내부 균열(`Crack`) 라벨은 포함되어 있지 않습니다.  
> - 외부 이미지 데이터셋(NEU)이나 합성 데이터(Kaggle Playground S4E3)는 피처 정의·분포가 달라 원본 UCI 데이터와 혼합하지 않습니다.

---

## 3. 핵심 EDA 인사이트 (`00_STF_Init_EDA_Summary.ipynb`)

### ① 통계적 이상치 ≠ 오류 (`Pixels_Areas` IQR 보존)
- `Pixels_Areas`의 IQR 상한(`Q3 + 1.5×IQR = 1,929` 픽셀)을 넘는 데이터는 `395건`이지만, 그중 **`326건(82.5%)`이 원래 크게 발생하는 정상 `K_Scatch`**입니다.
- 따라서 면적 이상치를 일괄 제거하면 핵심 결함인 `K_Scatch`의 대부분을 잃게 되므로 **모두 보존**합니다.
- 면적만으로 초소형(`Stains`)과 초대형(`K_Scatch`)은 1차 구분되지만, 가운데 구간(`LogOfAreas ≈ 2.0`)에는 나머지 5종이 겹쳐 **강종·공정·방향·명암** 정보가 필수입니다.

![Pixels_Areas 로그 분포 및 IQR 기준선](img/04_pixels_areas_iqr.png)

### ② 물리 규칙 위반 2건 정밀 점검 (행 `518`, `591`)
- 전체 `1,941건` 중 **`1,939건(99.9%)`**은 `Minimum_of_Luminosity ≤ Sum_of_Luminosity / Pixels_Areas ≤ Maximum_of_Luminosity` 규칙을 정확히 만족합니다.
- 위반된 **`2건(0.1%, 모두 K_Scatch)`**을 공식 관계식 `Luminosity_Index = (Sum_of_Luminosity / Pixels_Areas) / 128 - 1`로 역산한 결과:
  - **행 `518`:** `Sum_of_Luminosity = 764` (`K_Scatch` 중앙값 `654,358` 대비 850배 작음) → `Luminosity_Index = -0.9989`까지 연쇄 오염.
  - **행 `591`:** `Sum = 589,956`과 `Luminosity_Index = -0.2309`는 정상이며, 전체 `1,941행` 중 유일하게 `Min == Max (132 == 132)`로 기록된 예외 사례.
- 다른 26개 측정값이 정상이므로 **행 전체 삭제 대신 위반 셀만 `NaN` 처리 후 `Train` 폴드 중앙값으로 대치**합니다.

### ③ 강종(`A300` vs `A400`) 비율(%) + 건수(n) 동시 해석
- 강종별 분모가 `A300 (777건)` vs `A400 (1,164건)`으로 1.5배 다르며, `A300`에는 `K_Scatch`와 `Stains`가 **각 1건(`0.1%`)**뿐입니다.
- 따라서 강종별로 모델을 쪼개면 교차검증 분할 자체가 깨지므로, **단일 통합 모델 + `TypeOfSteel_A300` 핵심 특성 활용** 전략을 채택합니다.

![강종별 결함 비율 및 실제 건수 히트맵](img/05_steel_fault_heatmap.png)

![A300 vs A400 결함 비중 및 공정 배경 참고 가설](img/06_a300_a400_metallurgy.png)

*(※ AISI 300계 오스테나이트 vs 400계 페라이트/마르텐사이트 물성 차이는 배경 이해용 참고 가설이며, UCI 공식 문서에서 강종 규격이 확정되지 않았으므로 인과 단정을 피합니다.)*

### ④ 역산 검증된 형상·외곽 지표 수식 (`r = 1.000` 일치)
`00` 노트북에서 원본 수치를 직접 역산해 변수 의미를 검증했습니다. 특히 `Empty_Index`는 강판 전체 여백이 아니라 **결함 경계상자 내부의 빈 비율**이며, `Edges_X/Y_Index`는 강판 가장자리가 아니라 **결함 외곽선의 매끈함**을 뜻합니다.

| 지표명 | 역산 수식 | 정확한 의미 |
| :--- | :--- | :--- |
| `Outside_X_Index` | `X_Width / Length_of_Conveyer` | 컨베이어 가로 스캔 폭 중 결함이 차지하는 비율 |
| `Edges_Index` | `min(X_Min, Conveyer - X_Max) / (Conveyer / 2)` | 강판 양쪽 끝 기준 상대 거리 (`0`=끝, `1`=중앙) |
| `Empty_Index` | `1 - Pixels_Areas / (X_Width × Y_Height)` | **결함 경계상자 내부**에서 결함이 없는 빈 비율 |
| `Square_Index` | `min(X_W, Y_H) / max(X_W, Y_H)` | `1 - \|Orientation_Index\|` (정사각형 근접도) |
| `Edges_X_Index` / `Y` | `X_Width / X_Perimeter`, `Y_Height / Y_Perimeter` | 결함 가로/세로 외곽선의 매끈함 (`1`에 가까울수록 단순) |
| `Orientation_Index` | `(Y_Height - X_Width) / max(Y_H, X_W)` | `-1`(가로형, `K_Scatch`) ~ `+1`(세로형, `Dirtiness`·`Pastry`) |
| `Outside_Global_Index` | `{0.0: Y<X, 0.5: Y==X, 1.0: Y>X}` | `Orientation_Index`의 3단계 이산 요약 |

![컨베이어 스캔 폭 및 가로/세로 방향성 가이드](img/07_conveyer_orientation_guide.png)

---

## 4. 검증 설계 & 평가 지표 (`01`, `02` 공통)

- **데이터 분할 (누수 0%):** `Stratified 80/20` (`random_state=42`) → **`Train 1,552건`** / 봉인 **`Holdout Test 389건`**
- **교차검증:** `Train` 내부 `5-Fold Stratified CV` (`1,552건` 안에서만 모델 비교·피처 실험·하이퍼파라미터 튜닝)
- **파이프라인 격리:** `SimpleImputer(median)`, `PowerTransformer(yeo-johnson)`(선형·SVM·KNN 전용), `SMOTE`를 모두 `Pipeline` / `ImbPipeline` 내부에 배치해 **검증 폴드로 정보가 새는 누수(Data Leakage)를 원천 차단**했습니다.
- **핵심 지표 `Macro F1`:** 클래스별 `Precision`과 `Recall`의 조화평균(`F1`)을 7개 유형에 `1/7`씩 동일 가중치로 평균합니다. (소수 결함 `Dirtiness 55건`도 다수 결함 `Other_Faults 673건`과 동등하게 반영)

![왜 Accuracy 대신 Macro F1(조화평균)을 쓰는가](img/08_metrics_guide.png)

---

## 5. Baseline · 불균형 처리 · 피처 실험 (`01_STF_Baseline_Imbalance_and_Experiments.ipynb`)

### ① 7개 모델 × 불균형 처리 전/후 (`Base_26`, Train 5-Fold CV)

| 순위 | Model | Imbalance Mode | Train Macro F1 | **CV Macro F1** | CV Std | Overfit Gap | CV Bal. Acc | CV Accuracy |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **HistGB** | `smote` | 1.0000 | **0.8216** | 0.0282 | 0.1784 | 0.8190 | 0.8003 |
| 2 | **XGBoost** | `smote` | 0.9999 | **0.8201** | 0.0176 | 0.1798 | 0.8280 | 0.8015 |
| 3 | **LightGBM** | `smote` | 1.0000 | **0.8189** | 0.0243 | 0.1811 | 0.8192 | 0.8015 |
| 4 | LightGBM | `weighted` | 1.0000 | 0.8094 | 0.0241 | 0.1906 | 0.8085 | 0.7887 |
| 5 | XGBoost | `none` | 1.0000 | 0.8074 | 0.0333 | 0.1926 | 0.7944 | 0.7912 |
| 6 | HistGB | `weighted` | 1.0000 | 0.8062 | 0.0265 | 0.1938 | 0.8015 | 0.7842 |
| 7 | HistGB | `none` | 1.0000 | 0.8030 | 0.0273 | 0.1970 | 0.7899 | 0.7790 |
| 8 | LightGBM | `none` | 1.0000 | 0.8025 | 0.0231 | 0.1975 | 0.7951 | 0.7855 |
| 9 | RandomForest | `weighted` | 0.9924 | 0.7962 | 0.0261 | 0.1962 | 0.7925 | 0.7758 |
| 10 | RandomForest | `smote` | 0.9955 | 0.7955 | 0.0225 | 0.2000 | 0.8121 | 0.7764 |
| 11 | RandomForest | `none` | 0.9938 | 0.7803 | 0.0262 | 0.2135 | 0.7655 | 0.7687 |
| 12 | SVM_RBF | `smote` | 0.8184 | 0.7395 | 0.0207 | 0.0789 | 0.7881 | 0.7203 |
| 15 | KNN_7 | `none` | 0.7798 | 0.7196 | 0.0107 | 0.0602 | 0.7341 | 0.7068 |
| 16 | LogisticRegression | `none` | 0.7349 | 0.7070 | 0.0303 | 0.0279 | 0.7040 | 0.7075 |

*(전체 19개 조합 상세: [data/results/model_comparison.csv](data/results/model_comparison.csv))*

![7개 모델 불균형 처리 전후 CV Macro F1 비교](img/09_cv_macro_f1_comparison.png)

- **트리/부스팅 4종은 모두 `SMOTE`·`weighted`로 `Macro F1`·`Balanced Acc`·`Accuracy`가 동반 상승**했습니다 (`HistGB +0.0186`, `LightGBM +0.0164`, `XGBoost +0.0127`).
- 반면 **`LogisticRegression`·`KNN`은 불균형 처리 후 `Balanced Acc`는 올랐지만 오탐 증가로 `Macro F1`이 하락**하는 전형적인 Precision–Recall Trade-off를 보였습니다.

### ② 피처 실험 A~D (1위 모델 `HistGB + smote` 고정, 한 번에 1가지만 변경)

| Experiment | N_Features | CV Macro F1 | CV Std | CV Bal. Acc | Delta vs Base | 해석 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Base_26` | 26 | 0.8216 | 0.0282 | 0.8190 | `0.0000` | 기준선 (`A400` 제거 + 행 518/591 마스킹) |
| **`A_plus_LumRange`** | **27** | **0.8291** | **0.0205** | **0.8247** | **`+0.0076`** | **명암차(`Max - Min`) 추가 → 유일한 뚜렷한 개선 + 편차 감소** |
| `D_raw_width_height` | 26 | 0.8231 | 0.0219 | 0.8208 | `+0.0015` | `Log_X/Y` → 원시 폭/높이 교체 (미세 변화) |
| `B_relative_X` | 25 | 0.8226 | 0.0255 | 0.8199 | `+0.0011` | 절대 X 좌표 → 상대 X 중심 교체 (미세 변화) |
| **`C_drop_process`** | **23** | **0.7310** | **0.0420** | **0.7338** | **`-0.0906`** | **강종·컨베이어·두께 제외 시 `-9.1%p` 급락 → 핵심 근거 확증** |

---

## 6. 규제 중심 하이퍼파라미터 튜닝 & `SHAP` 해석 (`02_STF_Tuning_and_Final_Evaluation.ipynb`)

`01`에서 효과가 검증된 **`FE_27` (`Base_26 + Luminosity_Range`)**과 상위 부스팅 3종(`HistGB`, `LightGBM`, `XGBoost`)으로 동일 조건 비교(`none` vs `smote`) 및 **`RandomizedSearchCV` (20회 × 5-Fold)** 튜닝을 수행했습니다.

### ① 불균형 처리 전/후 동일 조건 비교 (`FE_27`, Train 5-Fold CV)

| Model | Imbalance | Accuracy | Macro Precision | Macro Recall | **Macro F1** | Balanced Acc | Overfit Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| HistGB | Before (`none`) | 0.7900 | 0.8367 | 0.8018 | 0.8140 | 0.8018 | 0.1860 |
| **HistGB** | **After (`smote`)** | **0.8022** | **0.8400** | **0.8247** | **0.8291** | **0.8247** | **0.1709** |
| LightGBM | Before (`none`) | 0.7887 | 0.8325 | 0.7976 | 0.8088 | 0.7976 | 0.1912 |
| **LightGBM** | **After (`smote`)** | **0.8067** | **0.8309** | **0.8289** | **0.8265** | **0.8289** | **0.1735** |
| XGBoost | Before (`none`) | 0.7951 | 0.8409 | 0.8019 | 0.8157 | 0.8019 | 0.1843 |
| XGBoost | After (`smote`) | 0.7932 | 0.8119 | 0.8205 | 0.8133 | 0.8205 | 0.1864 |

### ② 하이퍼파라미터 튜닝 결과 (`FE_27 + smote`, 5-Fold CV)

| Model | Before CV F1 | **Tuned CV F1** | Delta F1 | Before Gap | Tuned Gap | **Tuned Std** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** | 0.8265 | **0.8312** | `+0.0047` | 0.1735 | **0.1688** | **0.0131** |
| HistGB | 0.8291 | 0.8296 | `+0.0004` | 0.1709 | 0.1704 | 0.0233 |
| XGBoost | 0.8133 | 0.8205 | `+0.0072` | 0.1864 | 0.1768 | 0.0165 |

### ③ 봉인 Holdout Test (`n = 389`) 3단계 비교 & 소표본 변동성 주의

| Stage | Accuracy | Macro Precision | Macro Recall | **Macro F1** | Balanced Acc | Total Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Baseline (`HistGB, none, Base_26`) | 0.8123 | 0.8237 | 0.8176 | 0.8200 | 0.8176 | 73 |
| **2. 01 Winner (`HistGB, smote, Base_26`)** | **0.8175** | **0.8342** | **0.8332** | **0.8326** | **0.8332** | **71** |
| 3. Final Tuned (`LightGBM, smote, FE_27`) | 0.7969 | 0.8200 | 0.8203 | 0.8193 | 0.8203 | 79 |

![Baseline vs Final Tuned 혼동행렬 비교](img/10_holdout_cm_baseline_vs_tuned.png)

- **왜 `CV 1위 (LightGBM 0.8312)`가 단일 Holdout에서는 `0.8193`일까?**  
  최소 클래스인 `Dirtiness (11건)`는 1건 개선만으로 F1이 `0.818 → 0.909 (+0.091)` 뛰는 반면, `{Other_Faults, Bumps, Pastry}` 경계 몇 건의 흔들림이 단일 Holdout 점수를 크게 움직입니다.  
  → **단일 Holdout 1회 점수로 모델을 고르는 실수(Test Overfitting)를 피하고, 항상 교차검증 평균과 분산(`Std`)을 기준으로 판단**해야 합니다.
- **오분류 병목 확인:** 전체 오분류의 **약 70% 이상**이 `{Other_Faults, Bumps, Pastry}` 3개 클래스 내부에서 발생합니다.

### ④ `SHAP` Global & Local 해석 (`LightGBM`, `FE_27`)

| 순위 | Feature | Mean `\|SHAP\|` | 그룹 |
| :-: | :--- | :---: | :--- |
| 1 | `Steel_Plate_Thickness` | **0.9653** | 공정·강종 |
| 2 | `Length_of_Conveyer` | **0.6546** | 공정·강종 |
| 3 | `TypeOfSteel_A300` | **0.5259** | 공정·강종 |
| 4 | `Square_Index` | **0.4441** | 형상·방향 |
| 5 | `Orientation_Index` | **0.3562** | 형상·방향 |
| 6 | **`Luminosity_Range`** *(파생)* | **0.3508** | **밝기·명암** |

![Global SHAP Top 15](img/11_shap_global_top15.png)

![Local SHAP 오분류 1건 사례(Row 1815)](img/12_shap_local_misclassified.png)

- `01`의 공정 변수 제거 실험(`C_drop_process: -0.0906`)과 일치하게 **상위 3개가 모두 공정·강종 변수**이며, 직접 추가한 **`Luminosity_Range`가 전체 6위**로 모델 의사결정에 크게 기여했습니다.
- *(※ `SHAP`은 모델 예측에 대한 기여도이며, Feature → Target 사이의 물리적 인과관계를 의미하지 않습니다.)*

---

## 7. 폴더 구조 & 실행 방법

```text
steel_plates_faults/
├── README.md                                        # 분석 스토리 · 결과 요약 · 코드 가이드
├── requirements.txt                                 # 필수 Python 패키지 목록
├── 00_STF_Init_EDA_Summary.ipynb                    # EDA · 품질/물리 규칙 점검 · 수식 검증
├── 01_STF_Baseline_Imbalance_and_Experiments.ipynb  # 7개 모델 x 불균형 처리 · 피처 실험 A~D
├── 02_STF_Tuning_and_Final_Evaluation.ipynb         # 규제 튜닝 · Holdout 3단계 비교 · SHAP
├── data/
│   ├── steel_plates_faults.csv                      # UCI #198 변환 CSV (1,941 x 34)
│   └── results/                                     # 01·02 실험 결과 CSV (7종)
├── backup/
│   ├── steel+plates+faults.zip                      # UCI #198 원본 아카이브
│   └── df2csv.py                                    # 원본 zip -> data/steel_plates_faults.csv 변환 스크립트
└── img/                                             # README용 EDA·모델링·SHAP 시각화 (12종)
```

### 환경 설치 및 재현

```bash
pip install -r requirements.txt

# (선택) backup/ 원본 zip에서 data/steel_plates_faults.csv 재생성
python backup/df2csv.py
```

노트북은 로컬(`data/steel_plates_faults.csv`)을 우선 탐색하며, Google Colab 환경에서도 실행 가능합니다. `00` → `01` → `02` 순서로 실행하면 모든 표와 `data/results/*.csv`가 동일 시드(`RANDOM_STATE=42`)로 재현됩니다.

---

## 8. 한계점 및 향후 확장 방향

1. **선행 논문(`0.91~0.93`)과의 비교 주의:** 일부 선행 연구(Kordatos 2021, Kharal 2020 등)는 `Train/Test` 분할 **이전**에 `SMOTE`/`ADASYN`을 적용해 데이터 누수가 발생했기 때문에, 본 프로젝트의 누수 차단(`ImbPipeline`) 결과(`~0.83`)와 단순 비교할 수 없습니다.
2. **소표본 변동성 & 병목 3종:** `{Other_Faults, Bumps, Pastry}` 경계 오분류가 전체 오류의 대부분을 차지합니다.
3. **향후 실험 예정 (Next Milestone):**
   - `Repeated Stratified 5×5 CV (25-Fold)` 기반 안정성 재검증
   - `SMOTE` 계열(`BorderlineSMOTE`, `SMOTENC` 등) 및 추가 모델군·피처 검증
   - 오분류 진단 및 확률 보정(Calibration) 탐색, Streamlit 대시보드 연동

---

## 최종 마감 업데이트 (`03` ~ `07` · `Streamlit` · 공정·비용 근거)

### 1) 최종 챔피언 & 이중화(`2-Tier` 선택형) 성적 (`Holdout n=389`, 누수 0%)
> ※ `2-Tier`는 병렬 실행이 아니라, 현장 CPU·리스크 기준에 따라 **경량판(`Basic`) vs 고정밀/안전판(`Advanced`) 중 1개를 선택해 단독 실행**하는 구조입니다.

| 버전 / 모델 | 7종 Macro F1 (Acc) | 3등급 Acc (F1) | 상 Recall | 하 정밀도 (`상→하` 유출) | 평균 벌점 (`절감률`) | `>0.90` 오답 | 속도 (`크기`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`STF Basic`** (`LGBM+SMOTE`) | `0.8255` (`80.7%`) | `95.9%` (`0.9347`) | `97.6%` | `88.0%` (`3건`) | `0.2468` (`-65.6%`) | `52건` | **`0.23ms`** (`7.6MB`) |
| **★ `Advanced` 균형형** (`Raw+Bayes 0.60`) | **`0.8314`** (`80.5%`) | **`96.4%`** (`0.9435`) | `98.4%` | `91.7%` (`2건`) | `0.2339` (`-67.4%`) | `17건` | **`0.35ms`** (`15.5MB`) |
| **★ `Advanced` 안전형** (`Cal+Bayes 0.70`) | `0.8182` (`79.2%`) | `96.1%` (**`0.9449`**) | **`99.2%`** | **`100.0%`** (**`0건`**) | **`0.2288`** (**`-68.1%`**) | **`0건`** | `1.90ms` (`15.5MB`) |

### 2) 핵심 검증 결론
- **강종(`A300`/`A400`) 분리 · 2단계 직렬 · `Bumps vs Other` 이진 ML(`SVM`·`QDA`·`MLP`·`IsolationForest`)**: 모두 단독 `LGBM(0.8544)` 미만 → **통합 1개 모델 유지**.
- **출력 경로 `3등급`(하 세정 / 중 연마 / 상 격리)**: 7종 오답의 **77~80%**가 같은 `상`등급 내부 혼동이라, 공정 라우팅 기준에서 `96.4%` 및 치명 유출 `0건` 달성.
- **데이터 한계 (정직한 고지)**: UCI #198 원본에는 강판 ID·결함 깊이·실제 처리 단가/인건비 기록이 없으므로 `docs/`의 원화 금액은 **시나리오 가정 예시**입니다.

### 3) 추가 문서 & 대시보드 실행
- **공정·비용 근거 요약 PDF:** [`docs/STF_Process_Cost_Evidence_Brief.pdf`](docs/STF_Process_Cost_Evidence_Brief.pdf)
- **엑셀 시뮬레이션:** `docs/STF_Treatment_Cost_Simulation.xlsx` · `docs/STF_Dual_Model_Scenario_Summary.xlsx`
- **Streamlit 대시보드 실행:**
  ```bash
  streamlit run app.py
  ```
