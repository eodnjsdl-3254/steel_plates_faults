# Steel Plates Faults (STF) — 강판 표면 결함 7종 분류

UCI #198 Steel Plates Faults 표면 검사 기록(**1,941건 · 27개 광학/설비 피처**)으로 결함을 **7종 다중 분류**하는 KANT DS 팀 프로젝트 저장소입니다.

> **★ 메인 통합 검증 노트:** [16_STF_EDA_and_Cost_Summary.ipynb](16_STF_EDA_and_Cost_Summary.ipynb)  
> 외부 요약 CSV 없이 **원본 [data/steel_plates_faults.csv](data/steel_plates_faults.csv) 하나**에서 출발해 EDA · 팀 확정 전처리(`baseline_fixed` + `Luminosity_Range`) · 1-Tier/2-Tier 전통 ML 모델링 · 3단 평가 · 상대 손실 절감률 · 통계 검정(`H₀`)까지 **100% 재현**합니다.

---

## 1. 핵심 결과 한눈에 보기 (`16`번 실측 기준)

> ### ★ 최종 결론 (3줄 요약)
> 1. **설비 구조:** `(폭 × 두께)` 조합이 **`91.9%` 전용 라인**이며, 일반 4종·일부 `Bumps`는 특정 설비 집중 / `상` 3종은 전반 혼재 → **`2-Tier` 구조 설계**
> 2. **모델 성능:** **100% 전통 ML `2-Tier ExtraTrees`** — `7종 F1 0.8336` · `3경로 96.9%` · `상→하 치명 유출 1건` · `상대 손실 -70.3%` *(신규 라인 `GroupKFold`: `CatBoost` 유출 `14→6건`)*
> 3. **절감 효과 *(예시)*:** 정밀 검수 대상 **`-34.7%` 축소** → `1,000건`당 **`-28.9시간` · 단순 최저임금 약 `-29.8만 원`** *(현장 단가 대입 시 실제 ROI 즉시 환산)*

| 검증 항목 | 대표 모델 | 실측 성적 | 비고 |
| :--- | :--- | :--- | :--- |
| **기존 라인 (`Stratified 3F`)** | `2-Tier: LGBM → CatBoost` | **7종 F1 `0.8193 (±0.0069)`** · 3경로 **`96.2%`** · 벌점 `0.2612` | 단일 `1-Tier(0.8194, 0.2700)`와 동급 성능 + 더 낮은 벌점 |
| **신규 규격 (`GroupKFold 3F`, 239라인)** | `2-Tier: LGBM → CatBoost` | **7종 F1 `0.7331 (±0.0195)`** · 3경로 **`92.6%`** · **5점 유출 `6건`** | `1-Tier(0.7256, 91.4%, 14건)` 대비 **전 항목 우위 · 치명 유출 절반 이하** |
| **봉인 Holdout (`389건`)** | **`2-Tier: LGBM → ExtraTrees`** | **7종 F1 `0.8336`** · 3경로 **`96.9%`** · **상대 손실 `70.3%` 절감** | **병목 `Bumps/Pastry/Other` 3종 동시 1위** · **`상→하` 단 1건** · 과신 오답 `48→3건` |
| **통계 검정 (`H₀`, Holdout 389)** | `1T SV+B0.6 → 2T★ ET` | **정답 `15 vs 31` (`McNemar p = 0.0259★`)** · `ΔF1 +0.0303` | `Bootstrap` 신뢰구간이 `0`을 스치는 항목(`p=0.076~0.107`)은 한계 투명 보고 |

---

## 2. 저장소 폴더 구조

```text
Stf/
├── 16_STF_EDA_and_Cost_Summary.ipynb            # ★ 메인 노트: EDA · 전처리 · 모델 가성비 검증표 (실행 결과 포함)
├── README.md                                    # 프로젝트 요약 · 결과 · 재현 안내 (16번 기준)
├── app.py                                       # Streamlit 탐색 대시보드 (final_16 / archive 자동 호환)
├── requirements.txt
│
├── data/
│   ├── steel_plates_faults.csv                  # 원본 UCI #198 데이터 (1,941건 × 34열)
│   ├── baseline_fixed.csv                       # 팀 공통 전처리 기준선 CSV (23피처 · K_Scratch · NaN 2칸)
│   └── results/
│       ├── final_16/                            # ★ 16번 최종 차트 6장(stf_16_fig1~6.png) & 실측 CSV 4종
│       └── archive/                             # 00~15 단계별 탐색 실험 결과 CSV·PNG 아카이브
│
├── notebooks_archive/                           # 00~15 중간 탐색 노트북 + 팀 전처리 참고본
│   ├── preprocessing_baseline_fixed.ipynb       # 팀 공통 전처리(baseline_fixed.csv 생성) 참고 노트북
│   └── 00_STF_Init_EDA_Summary.ipynb ~ 15_STF_Final_3Tier_Metrics_Summary.ipynb
│
├── docs/
│   ├── STF_MCAR_MAR_MNAR_Guide.md               # 결측·이상치(518·591·621) MCAR/MAR/MNAR 판단 가이드
│   ├── stf_mcar_mar_mnar_visual.png             # MCAR/MAR/MNAR 시각 요약
│   ├── gamma_ai_prompt.txt                      # 발표자료(Gamma AI) 생성용 프롬프트
│   ├── STF_Dual_Model_Scenario_Summary.xlsx     # 운영 시나리오 요약
│   ├── STF_Treatment_Cost_Simulation.xlsx       # 처리비용 시뮬레이션
│   └── tableau/                                 # 07 태블로 교차검증 산출물(STF_07_*, build_tableau.py, tableau.txt)
│
├── img/                                         # 도메인·EDA 정적 설명 이미지 (01~12)
└── backup/                                      # UCI 원본 아카이브 및 변환 스크립트(df2csv.py)
```

---

## 3. `16`번 분석 흐름 & 핵심 근거

### ① EDA ① — 불균형 · `K_Scratch` 이상치 보존 · 밝기 오류 3건 ([stf_16_fig1_eda_quality.png](data/results/final_16/stf_16_fig1_eda_quality.png))
* **데이터 건강검진:** `1,941건`, `NaN 0`, `중복 0`, 기하·경계 **8규칙 위반 0건**, **13개 지표 재계산 어긋남 0건**, 타깃 오타 교정(`K_Scatch → K_Scratch`).
* **12.2배 불균형 (`1a`):** `Other_Faults(673, 34.7%)` vs `Dirtiness(55, 2.8%)` → 단순 정확도 대신 **`7종 Macro F1`**을 공식 지표로 채택.
* **이상치 행 삭제 `0건` (`1b`):** 면적(`Pixels_Areas`) IQR 상한 초과 `395건` 중 **`326건(82.5%)`이 `K_Scratch`**. 오류가 아닌 결함 자체 특징이므로 전원 보존.
* **정밀 밝기 규칙 위반 3건 (`1c`):** `1,938 / 1,941건(99.85%)` 일치. 위반 3건(`518·591·621`, 모두 `K_Scratch/A400`) 중 `518`(Index)·`591`(Min) 2칸만 폴드 내 `Train` 중앙값(`MCAR`, 누수 0%)으로 대치하고, 오차 `4`뿐인 `621`은 유지. *(상세: [docs/STF_MCAR_MAR_MNAR_Guide.md](docs/STF_MCAR_MAR_MNAR_Guide.md))*

![EDA 1: 불균형, K_Scratch 이상치 보존, 밝기 오류 3건](data/results/final_16/stf_16_fig1_eda_quality.png)

### ② EDA ② — 컨베이어 폭 × 두께 = 전용 생산라인(`91.9%`) & 설비별 결함 지도 ([stf_16_fig2_production_lines.png](data/results/final_16/stf_16_fig2_production_lines.png))
* **폭 4개 무리 (`2a`):** `Length_of_Conveyer`는 가운데(`1,411~1,600`, 단 4건)가 빈 채 좁은 계열(`~1360`, `~1395`)과 넓은 계열(`~1650`, `~1690`)로 나뉨(`84개` 고유값 · `X_Max ≤ Conveyer` 위반 0건 · 짝수 `85.3%`).
* **전용 라인 분리 (`2b`):** `(정확한 폭 × 두께)` **227개 조합**만으로 **`A300/A400`이 `98.1%` 갈리고, 데이터의 `91.9%`(215/227 조합)가 100% 전용 라인**. `Max_Luminosity`를 3중으로 더해도 `+0.1%p`뿐이라 라인 구분 핵심은 **`강종 × 폭 × 두께`**.
* **설비별 결함 발생 지도 (`2c`):**
  * **`K_Scratch`:** `A400 | ~1395 | T40`의 **88%** + `~1360 | T40`의 **43%** (전체의 `96.7%`가 T40 라인)
  * **`Z_Scratch`:** `A300 | ~1360 | T70`의 **80%** (전체의 `89.5%`)
  * **`Stains`:** `A400 | ~1360 | T50`의 **73%** (전체의 `98.6%`)
  * **`Bumps` 다발 설비:** `A300 | ~1690 | T60`(**83%**), `A300 | ~1360 | T80`(**78%**) — 반면 `T70(51/47%)`, `T80(44/50%)`는 `Other_Faults`와 반반 혼재.
  * **시사점:** 일반 4종은 설비 단서가 강하지만 `상` 3종(`Bumps · Pastry · Other_Faults`)은 여러 라인에 분산 → **`2-Tier` 전문 분리**와 **신규 규격 `GroupKFold` 재학습 필요성**의 물리적 근거.

![EDA 2: 컨베이어 4무리, 전용 라인 91.9%, 상위 10개 설비별 결함 지도](data/results/final_16/stf_16_fig2_production_lines.png)

### ③ 전처리 검증 · `3-Fold` 기준 · `1-Tier` 모델 계단 ([stf_16_fig3_prep_and_1tier.png](data/results/final_16/stf_16_fig3_prep_and_1tier.png))
* **`3-Fold` 선택 근거 (`3a`):** 최소 클래스 `Dirtiness(55건)` 재현율 표준편차가 **`3F(±0.113) < 5F(±0.117) < 10F(±0.176)`**로 `3-Fold`가 가장 안정적.
* **전처리 검증 (`3b`, [final_16_prep_ablation.csv](data/results/final_16/final_16_prep_ablation.csv)):** 팀 `baseline_fixed(23)` vs `+Luminosity_Range(24)`는 `Δ = -0.0001`(사실상 동률), `MAR` 대치 `+0.0012`, `Outside_X` 유지 `-0.0018`(제거 확정). 반면 **`Conveyer` 이진화(`-0.0093`) · 제거(`-0.0231`) · `X/Y` 제거(`-0.0147`)** 시 뚜렷한 하락.
* **`1-Tier` 모델 계단 (`3c`):** `Logistic(0.732)` · `DecisionTree(0.710, 과적합)` → `RandomForest(0.802)` → `LGBM(0.814)` → **`LGBM+SMOTE(0.817)`**. 다수 클래스 삭제(`RUS`)는 **`0.688`로 붕괴**.

![전처리 검증, 3-Fold 안정성, 1-Tier 모델 계단](data/results/final_16/stf_16_fig3_prep_and_1tier.png)

### ④ 3단 평가 지표 (`Stratified 3F` vs `GroupKFold 3F`) & 봉인 Holdout ([stf_16_fig4_3tier_groupkfold.png](data/results/final_16/stf_16_fig4_3tier_groupkfold.png) · [stf_16_fig5_cost_efficiency.png](data/results/final_16/stf_16_fig5_cost_efficiency.png))
* **`2-Tier` 구조 (100% 전통 ML):**
  * **Tier 1 (`LGBM+SMOTE`, 5경로):** 일반 4종 즉시 분류 + 헷갈리는 `상` 3종을 `Complex_Faults`로 안전 집결.
  * **Tier 2 (`ExtraTrees` / `CatBoost`, `NoSMOTE`, 3종 전문):** `Complex_Faults`만 받아 `Bumps · Pastry · Other_Faults` 정밀 분리.
* **신규 규격 `GroupKFold 3F` ([final_16_3tier_cv_robustness.csv](data/results/final_16/final_16_3tier_cv_robustness.csv)):** 못 본 `(강종×두께×컨베이어)` 239개 라인에서 평균 하락 + `±Std` 3배 확대가 나타나지만, **`2-Tier CatBoost`가 `7종 F1(0.7331) · 3경로(92.6%) · 5점 유출(14→6건)` 전부 1위**.
* **봉인 Holdout 389 ([final_16_holdout389_e2e.csv](data/results/final_16/final_16_holdout389_e2e.csv)):** **`2-Tier ExtraTrees`가 `7종 F1 0.8336 · 3경로 96.9% · 상대 손실 70.3% 절감 · 병목 3종 동시 1위 · 상→하 유출 단 1건 · 과신 오답 48→3건`** 달성.

![3단 평가 지표: Stratified 3F vs GroupKFold 3F](data/results/final_16/stf_16_fig4_3tier_groupkfold.png)
![봉인 Holdout 389 처리 가성비 파레토, 병목 3종, 3경로 혼동행렬](data/results/final_16/stf_16_fig5_cost_efficiency.png)

### ⑤ 가성비(비용 대비 효용) 중심 모델 평가 & 원화 환산 구조 ([final_16_holdout389_e2e.csv](data/results/final_16/final_16_holdout389_e2e.csv))

> **단순 7종 점수만으로는 현업의 “가성비”가 보이지 않습니다.**  
> 모델이 틀렸을 때 발생하는 **위험의 크기**(치명 `상→하` 유출 = `5점`, 일반 보류·과검 = `1~2점`)와 **운영 부담**(GPU 불필요 CPU 경량성, 과신 오답 감소)을 함께 비교했습니다.

#### 1) 상대 손실 행렬 (`PENALTY_TABLE`, 정답 = `0점`)
| 실제 \ 예측 | `하` (세정 검토) | `중` (연마 검토) | `상` (보류·정밀 검수) |
| :--- | :---: | :---: | :---: |
| **`하`** (`Stains · Dirtiness`) | `1.0` | `1.0` | `2.0` *(과검)* |
| **`중`** (`K_Scratch · Z_Scratch`) | `3.0` | `1.0` | `1.0` |
| **`상`** (`Bumps · Pastry · Other`) | **`5.0` *(치명 유출)*** | `3.0` | `1.0` |

* **전수 보류 기준선 (AI 없음):** Holdout `389건` 전부를 최빈 `상`등급(`Other_Faults`)으로 보낼 때 평균 벌점 = **`0.7172`**
* **상대 손실 절감률(%)** = `(1 − 모델 평균 벌점 / 0.7172) × 100` *(높을수록 우수)*

#### 2) Holdout `389건` 모델별 가성비 성적표 (100% 전통 ML)
| 파이프라인 | 7종 F1 | 3경로 정확도 | 평균 벌점 | **상대 손실 절감률** | `상→하` 유출 | 과신 오답 (`≥0.90`) | CPU 속도 *(경량성)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1T: Basic LGBM+SMOTE` | `0.8201` | `96.4%` | `0.2442` | `65.9%` | `3건` | `48건` | `0.22 ms/행` |
| `1T: SoftVote+Bayes0.60` | `0.8032` | `95.1%` | `0.2494` | `65.2%` | `1건` | `3건` | `0.62 ms/행` |
| `2T: LGBM → LGBM` | `0.8192` | `96.9%` | `0.2391` | `66.7%` | `1건` | `32건` | `0.20 ms/행` |
| **`2T★: LGBM → ExtraTrees`** | **`0.8336`** | **`96.9%`** | **`0.2134`** | **`70.3%` (1위)** | **`1건`** | **`3건`** | `0.49 ms/행` |
| `2T★: LGBM → CatBoost` | `0.8115` | `96.9%` | `0.2519` | `64.9%` | `1건` | `8건` | **`0.13 ms/행` (최고속)** |

* **왜 `2-Tier ExtraTrees`가 가성비 1위인가?**
  * 단일 앙상블(`1T SoftVote+Bayes0.60`)보다 **더 가볍고(`0.49 < 0.62ms`), 7종 F1(`+0.0303`)·3경로(`+1.8%p`)·상대 손실 절감률(`+5.1%p`)을 모두 앞섭니다.** (`McNemar p = 0.0259★`)
  * 과신 오답(`48 → 3건`)까지 극적으로 줄어, **사람이 헷갈리는 건만 선별해 검수하는 효율**이 가장 뛰어납니다.
* **단순 검수 시간 · 인건비 절감 계산식 *(고용노동부 고시 2026년 최저시급 `10,320원/시간 = 172원/분`, 정밀 검수 `5분/건 = 860원/건` 가정 · 실측 아님)*:**
  * `절감 시간 = (전수 검수 − 2-Tier 정밀 검수) × 5분` ｜ `단순 인건비 절감 = 절감 시간 × 10,320원`

  | 구분 (`2T★ ET` vs 전수 보류) | 정밀 검수 대상 | 검수 시간 | 단순 인건비 *(예시)* |
  | :--- | :---: | :---: | :---: |
  | Holdout `389건` (전수 보류) | `389건` (100%) | `32.4시간` | `334,540원` |
  | Holdout `389건` (`2T★ ET`) | **`254건` (65.3%)** | **`21.2시간`** | **`218,440원`** |
  | **▶ 절감 (`389건` 기준)** | **`-135건 (-34.7%)`** | **`-11.3시간`** | **`-116,100원`** |
  | **▶ 절감 (`1,000건` 환산)** | **`-347건 (-34.7%)`** | **`-28.9시간`** | **`약 -29.8만 원`** |

  * *한계 1줄:* 숙련 인건비 · 재처리비 · 유출 클레임비는 현장 단가 확보 시 `PENALTY_TABLE`에 대입해 최종 원화(₩) ROI로 환산합니다. *(CPU `0.13~0.49ms/행`은 GPU 불필요 인프라 경량성 지표)*

### ⑥ 통계 검정 (`H₀`) & 결론 요약 ([stf_16_fig6_h0_forest.png](data/results/final_16/stf_16_fig6_h0_forest.png))
* **통계 검정 ([final_16_h0_tests.csv](data/results/final_16/final_16_h0_tests.csv)):** `1T SoftVote+Bayes0.60 → 2T★ ExtraTrees`에서 정답 `15 vs 31`(**`McNemar p = 0.0259★`**)으로 유의 개선 확인. 나머지 `Bootstrap CI`가 `0`을 통과하는 항목(`p ≥ 0.05`)은 표본(`n=389`) 한계로 투명하게 보고.

![H0 통계 검정 Forest Plot](data/results/final_16/stf_16_fig6_h0_forest.png)

> **부록 참고 (`notebooks_archive/12_STF_TabPFN_Benchmark_and_Ensemble.ipynb`):** 사전학습 트랜스포머 `TabPFN v2`는 전통 ML 과제 범위 외 + GPU 필요하므로 부록 참고용으로만 보관하고, **공식 최종 모델은 100% 전통 ML `2-Tier`**로 확정했습니다.

---

## 4. 재현 및 실행 방법

### 1) `16`번 노트북 실행 (Colab 또는 로컬 Jupyter)
1. [16_STF_EDA_and_Cost_Summary.ipynb](16_STF_EDA_and_Cost_Summary.ipynb)를 열고 **모두 실행(Run All)**합니다. *(CPU 약 1.5~2분 소요)*
2. 실행 시 차트 6장(`stf_16_fig1~6.png`)과 실측 CSV 4종(`final_16_*.csv`)이 [data/results/final_16/](data/results/final_16/)에 자동 저장됩니다.

### 2) Streamlit 탐색 대시보드 실행 (선택)
```bash
python -m pip install -r requirements.txt
streamlit run app.py
```
* 원본 CSV 재생성이 필요하면 저장소 루트에서 `python backup/df2csv.py`를 실행합니다.
