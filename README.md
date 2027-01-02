# Steel Plates Faults (STF) — 강판 표면 결함 7종 분류

UCI #198 Steel Plates Faults 표면 검사 기록(**1,941건 · 27개 광학/설비 피처**)으로 결함을 **7종 다중 분류**하는 KANT DS 팀 프로젝트 저장소입니다.

> **★ 시작부터 종결까지 단일 완결 노트북:** [16_STF_EndToEnd_Unified_Final_Report.ipynb](16_STF_EndToEnd_Unified_Final_Report.ipynb)  
> 외부 요약 CSV에 의존하지 않고 **원본 [data/steel_plates_faults.csv](data/steel_plates_faults.csv) 하나**에서 출발해 EDA · 팀 확정 전처리(`baseline_fixed` + `Luminosity_Range`) · 1-Tier/2-Tier 전통 ML 모델링 · 3단 평가 · 처리 가성비 · 통계 검정(`H₀`)까지 100% 재현합니다.

---

## 1. 저장소 폴더 구조 (`16` 완결본 중심 정리)

```text
Stf/
├── 16_STF_EndToEnd_Unified_Final_Report.ipynb   # ★ 메인 단일 완결 보고서 (원본 CSV -> 전체 분석 100% 재현)
├── README.md                                    # 프로젝트 요약 및 재현 안내
├── app.py                                       # Streamlit 탐색 대시보드 (final_16 / archive 자동 호환)
├── requirements.txt
│
├── data/
│   ├── steel_plates_faults.csv                  # 원본 UCI #198 데이터 (1,941건 × 34열)
│   ├── baseline_fixed.csv                       # 팀 공통 전처리 기준선 CSV (23피처 · K_Scratch · NaN 2칸)
│   └── results/
│       ├── final_16/                            # ★ 16번 완결본 최종 차트(6장) & 실측 CSV(4종) 전용 폴더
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

## 2. 핵심 분석 흐름 & 확정 기준 (`16`번 완결본 요약)

### ① 데이터 무결성 & 팀 확정 전처리 (`baseline_fixed` + `Luminosity_Range`)
* **원본 무결성:** `1,941건`, `NaN 0건`, `중복 0건`, 기하·경계 **8규칙 위반 0건**, **13개 지표 수식 재계산 어긋남 0건**, 타깃 오타 교정(`K_Scatch → K_Scratch`).
* **이상치 행 삭제 `0건`:** IQR 기준 삭제 시 전체의 `42.5%`가 손실되며, 면적 상단 이상치 `395건` 중 `326건(82.5%)`이 `K_Scratch` 자체 특징. (`1676·1680`행도 물리 규칙을 만족하므로 보존)
* **정밀 밝기 규칙 (`Min×(Area−1)+Max ≤ Sum ≤ Max×(Area−1)+Min`):** `1,938 / 1,941건(99.85%)` 일치.
  * `Min·Max` 측정 영역 검증: `Area ≤ 10px` 평균 `Max−Min = 19.3` vs `≥ 1,000px` 평균 `82.1` (**4.2배**) → `Sum·Min·Max` 모두 결함 안쪽 픽셀 측정값.
  * 규칙 위반 3건(`518·591·621`, 모두 `K_Scratch/A400`): `518`(`Luminosity_Index=NaN`), `591`(`Minimum_of_Luminosity=NaN`)만 폴드 내 `Train` 중앙값 대치(`MCAR`, 누수 0%), `621`은 합 오차 `4`뿐이라 유지. 상세 근거는 [docs/STF_MCAR_MAR_MNAR_Guide.md](docs/STF_MCAR_MAR_MNAR_Guide.md) 참고.
* **피처 정리 (`27 → 23 + 1 = 24피처`):**
  * 중복 4열 제거: `Pixels_Areas`, `SigmoidOfAreas`, `Sum_of_Luminosity`, `Outside_X_Index` (`log10` 변환 시 `Log_X_Index`와 상관 `0.997`).
  * `TypeOfSteel_A400`, `Y_Maximum` 유지 + 왜도 5열 `log1p`(`Log1p_*`) 적용.
  * **핵심 파생변수 1개 추가:** `Luminosity_Range = (Max − Min).clip(lower=0)` *(반드시 `SimpleImputer` 대치 직후 생성 · SHAP 전체 6위 · 기존 실험 기준 `+0.0076` 및 분산 축소)*.

### ② 양자화와 “생산라인 = 강종 × 컨베이어 폭 × 두께” 검증
* **`Steel_Plate_Thickness`:** 24개 고유값 중 **`93.9%`가 10의 배수** (표준 제품 규격).
* **`Length_of_Conveyer`:** `X_Maximum ≤ Length_of_Conveyer` (**위반 0건**), 84개 고유값(`85.3%` 짝수), 가운데 빈 구간(`1,411~1,600`, 단 4건) 양쪽에 **2대 계열 + 4개 무리**(`~1360`, `~1395`, `~1650`, `~1690`) 분포.
* **생산라인 순수도 검증:** `(정확한 컨베이어 폭 × 두께)` **227개 조합**을 합치면 **`A300 / A400` 구분 정확도 `98.1%`, 전체 행의 `91.9%`(215/227 조합)가 100% 전용 생산라인**으로 분리됩니다.
* **결함의 극단적 라인 집중:** `Stains 98.6%`(`A400|~1360|T50`), `K_Scratch 96.7%`(`A400|T40`), `Z_Scratch 89.5%`(`A300|~1360|T70`)는 특정 라인에 쏠려 있는 반면, **`상`등급 3종(`Bumps · Pastry · Other_Faults`)은 전 라인에 넓게 분산**되어 있습니다.

![강종별 결함 비율과 건수](img/05_steel_fault_heatmap.png)

### ③ 공식 모델 (`100% 전통 ML 2-Tier`) & 3단 평가 지표
* **왜 `3-Fold` 기준인가?** 최소 클래스 `Dirtiness(55건)`는 `10-Fold`에서 검증 건수가 `5.5건`뿐이라 분산이 폭증하므로, 팀 공통 안정화 기준으로 **`3-Fold`**를 채택했습니다.
* **왜 `2-Tier` 구조인가?**
  * **Tier 1 (`LGBM + SMOTE`, 5경로):** 라인에 집중된 일반 4종(`Stains · Dirtiness · K_Scratch · Z_Scratch`)을 즉시 선별하고, 여러 라인에 흩어진 병목 `상` 3종을 **`Complex_Faults`**로 안전하게 모아 **치명 `상→하` 유출을 억제**.
  * **Tier 2 (`ExtraTrees` / `CatBoost`, `NoSMOTE`, 3종 전문):** `Complex_Faults`만 넘겨받아 `Bumps · Pastry · Other_Faults` 경계만 정밀 분리.
* **3단 평가 체계:**
  1. **공식 메인 (`Stratified 3F · 7종 Macro F1`):** 기존 생산라인 기준 균형 분류 성능.
  2. **보조 ① (`3경로 · 1차 우선 검토 후보 경로`):** 현장 최종 처분 전 단계의 가설 매핑(`하` 세정 검토 / `중` 연마 검토 / `상` 보류·정밀 검수) + 팀 상대 손실 행렬 기반 **처리 가성비(손실 절감률 × CPU `ms/행`)**.
  3. **보조 ② (`StratifiedGroupKFold 3F` — `239`개 종합 라인 조합):** 못 본 `(강종 × 두께 × 컨베이어)` 라인 조합을 통째로 떼어 평가 → 평균 하락과 **폴드 간 표준편차(`±Std`) 3~5배 폭증**을 통해 **"새 규격·새 설비 도입 시 초기 재학습(Calibration) 필수"**라는 실무 조건을 입증하고, 그럼에도 `2-Tier`가 **`3경로 ~92%` 및 치명 5점 유출 절반 방어**를 달성함을 확인.

> **부록 참고 (`notebooks_archive/12_STF_TabPFN_Benchmark_and_Ensemble.ipynb`):** 사전학습 트랜스포머 `TabPFN v2`는 GPU 환경에서 전통 ML 대비 소폭 상승(`+1~2%p` 절감)이나 추론 속도 `6~25배` 손해 및 전통 ML 과제 범위 외이므로 참고 부록으로만 유지하고, **공식 최종 모델은 100% 전통 ML `2-Tier`**로 확정했습니다.

---

## 3. 실행 및 재현 방법

### 1) 단일 완결 보고서 실행 (권장 — Colab 또는 로컬 Jupyter)
1. [16_STF_EndToEnd_Unified_Final_Report.ipynb](16_STF_EndToEnd_Unified_Final_Report.ipynb)를 열고 **모두 실행(Run All)**합니다. *(CPU 기준 약 1.5~2분 소요)*
2. 실행이 끝나면 최종 차트 6장(`stf_16_fig1~6.png`)과 실측 CSV 4종(`final_16_*.csv`)이 [data/results/final_16/](data/results/final_16/)에 자동 생성됩니다.

### 2) Streamlit 탐색 대시보드 실행 (선택)
```bash
python -m pip install -r requirements.txt
streamlit run app.py
```
* 원본 CSV 재생성이 필요하면 저장소 루트에서 `python backup/df2csv.py`를 실행합니다.
