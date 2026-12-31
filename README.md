# Steel Plates Faults (STF) — 강판 표면 결함 분류

UCI Steel Plates Faults의 표면 검사 기록으로 **검출된 결함을 7종으로 분류**합니다. 결함 유형은 원인 분석에 남기고, 운영 시뮬레이션에서는 검수 우선·세정 후보·연마 후보로 연결합니다.

| 현재 결과 | 수치 |
| --- | --- |
| 데이터 | 1,941건 · 입력 변수 27개 · 결함 유형 7개 |
| 반복 CV SoftVote | 7종 Macro F1 **0.8336** |
| 389건 홀드아웃 균형형 | 7종 Macro F1 **0.8314** · 경로 정확도 **96.4%** |
| 389건 홀드아웃 안전형 | 7종 Macro F1 **0.8182** · 경로 정확도 **96.1%** |
| 최신 밝기 품질 점검 | 픽셀 수·최솟값·최댓값과 밝기 합계가 불일치하는 기록 **3건** |

## 1. 데이터와 EDA

[UCI 원본 데이터 설명](https://archive.ics.uci.edu/dataset/198/steel+plates+faults) · [프로젝트 CSV](data/steel_plates_faults.csv) · [EDA 노트북](00_STF_Init_EDA_Summary.ipynb)

| 결함 | 건수 | 전체 비율 |
| --- | ---: | ---: |
| Other_Faults | 673 | 34.7% |
| Bumps | 402 | 20.7% |
| K_Scatch (원본 열 이름) | 391 | 20.1% |
| Z_Scratch | 190 | 9.8% |
| Pastry | 158 | 8.1% |
| Stains | 72 | 3.7% |
| Dirtiness | 55 | 2.8% |

- **강종별 분모**는 A300 777건, A400 1,164건입니다. A300의 K_Scatch와 Stains는 각 1건이어서 두 강종을 합친 모델에 강종 변수를 넣었습니다. 분할은 결함 유형의 비율을 유지하도록 층화했습니다.
- **면적 상위 표본**은 실제 결함 특성을 보여줍니다. IQR 상한을 넘는 395건 중 326건이 K_Scatch여서 면적 기준으로 일괄 제거하면 해당 유형을 크게 잃습니다.
- **Other_Faults·Bumps·Pastry** 사이에서 오분류가 많이 발생합니다. 이 결과는 진단 개선 우선순위에 활용하고, 현장 검수 우선순위는 실제 조치와 오분류 비용을 확보해 검증해야 합니다.

![강종별 결함 비율과 건수](img/05_steel_fault_heatmap.png)

## 2. 밝기 데이터 품질 재점검

`Sum_of_Luminosity`는 결함 픽셀들의 밝기 합계로 해석합니다. `Sum_of_Luminosity / Pixels_Areas`는 평균 밝기, `Maximum_of_Luminosity - Minimum_of_Luminosity`는 밝기 범위입니다.

초기 EDA는 평균이 최솟값과 최댓값 사이에 있는지 검사해 2건을 찾았습니다. 이번에는 **픽셀 수와 양쪽 극값을 동시에 만족하는 합계의 범위**까지 확인했습니다. 픽셀 수가 `n ≥ 2`이고 같은 픽셀 집합에서 집계했다면, 최솟값과 최댓값이 각각 한 번 이상 관측되므로 합계는 `(n − 1) × min + max`부터 `min + (n − 1) × max`까지입니다.

| CSV 줄 (헤더 포함) | 0부터 센 행 인덱스 | 픽셀 수 | 최소·최대 | 기록된 합계 | 가능한 합계 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 520 | 518 | 5,357 | 123·134 | 764 | 658,922–717,827 |
| 593 | 591 | 5,993 | 132·132 | 589,956 | 791,076 |
| 623 | 621 | 2 | 126·133 | 255 | 259 |

623번째 줄의 평균 `255 / 2 = 127.5`는 126~133 안에 있어 기존 검사에는 걸리지 않습니다. 픽셀이 두 개라면 극값이 각각 한 픽셀의 밝기이므로 합은 259로 고정됩니다. **원본 픽셀과 집계 코드가 없어 어느 열의 값이 어긋났는지는 확인할 수 없습니다.**

일부 기존 노트북에는 첫 두 사례에 대한 마스킹 실험이 있습니다. 이번 3건은 별도의 품질 재점검 결과이며 아래 모델 수치는 기존 저장 결과입니다. 파생변수의 영향은 세 사례를 표시한 뒤 포함·마스킹 조건에서 비교할 수 있습니다.

## 3. 모델링과 검증 흐름

학습 1,552건과 홀드아웃 389건을 결함 유형으로 층화해 분할했습니다(80/20, 시드 42). 초기 모델 비교는 학습 데이터 안의 5-fold CV로 진행했고, 이후 일부 실험은 반복 25-fold CV로 비교했습니다. **7종 Macro F1**은 유형별 F1을 동일하게 평균하므로 표본이 적은 Dirtiness도 같은 비중으로 봅니다.

| 단계 | 실험 및 확인한 결과 |
| --- | --- |
| [00 · EDA](00_STF_Init_EDA_Summary.ipynb) | 결함 분포, 강종, 크기·형상·밝기와 변수 관계 점검 |
| [01 · 베이스라인·불균형·피처](01_STF_Baseline_Imbalance_and_Experiments.ipynb) | HistGB + SMOTE CV Macro F1 0.8216. 밝기 범위를 추가한 실험 0.8291 |
| [02 · 튜닝·SHAP](02_STF_Tuning_and_Final_Evaluation.ipynb) | 튜닝 LightGBM CV 0.8312. 강종·두께·컨베이어 기록값과 밝기 범위의 모델 기여를 점검 |
| [03](03_STF_Categorical_Grouping_and_Final_Model.ipynb)–[05c](05c_STF_Breakthrough_FE_and_Specialist.ipynb) · 확장 실험 | 범주화, 군집화, 불균형 처리, PCA, 상호작용 및 특화 모델 비교 |
| [06 · 최종 모델](06_STF_Final_Model_and_Holdout.ipynb) · [06b · 비용 민감 판단](06b_STF_Cost_Sensitive_and_Calibration.ipynb) | 앙상블, 확률 보정과 오분류 벌점을 반영한 의사결정 실험 |
| [07 · 최종 비교](07_STF_Champion_and_Trio_Binary_Check.ipynb) | Basic·Advanced 비교, 경로 정확도와 검수 우선 유형의 오분류 분석 |

[모델 비교 CSV](data/results/final_07_champion_comparison.csv) · [홀드아웃 예측 CSV](data/results/final_07_holdout_predictions.csv)

## 4. 검수 우선 판단과 복구 경로

세 경로는 7종 예측에 팀의 조치 기준을 매핑한 **선택지**입니다. 먼저 검수 우선 여부를 판단하고, 복구 후보에는 세정 또는 연마를 제안합니다. 실제 조치와 출하 여부는 결함 깊이, 잔여 두께, 오염 상태, 고객 규격을 현장에서 확인해 결정합니다.

| 경로 | 팀이 연결한 유형 |
| --- | --- |
| 검수 우선 | Bumps, Pastry, Other_Faults |
| 세정 후보 | Stains, Dirtiness |
| 연마 후보 | K_Scatch, Z_Scratch |

| 모델 | 7종 Macro F1 | 경로 정확도 | 검수 배정 | 검수 우선 유형에 세정 제안 | 검수 우선 유형에 연마 제안 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Advanced 균형형 (Raw + Bayes 0.60) | 0.8314 | 96.4% (375/389) | 254 | 2 | 2 |
| Advanced 안전형 (Calibrated + Bayes 0.70) | 0.8182 | 96.1% (374/389) | 259 | 0 | 2 |

- **2개 경로와 3개 경로의 정확도가 동일했습니다.** 두 모델 모두 세정과 연마를 서로 바꿔 예측한 사례가 0건입니다. 세정과 연마가 별도 작업 지시로 이어질 때, 복구 후보를 두 경로로 나눌 운영 가치가 있습니다.
- **안전형은 5건을 더 검수로 보내고**, 검수 우선 유형에 복구를 제안한 건수를 4건에서 2건으로 줄였습니다. 발표의 **‘유출 0건’은 검수 우선 → 세정** 기준입니다. 검수 우선 → 연마는 2건입니다.
- 경로 정확도는 **팀의 매핑 기준**으로 집계했습니다. 강판 ID·실제 처리 이력·단가가 없어 현장 정확도와 실측 비용 절감액은 추가 검증이 필요합니다. **68.1% 감소**는 전건 검수 정책 대비 팀 벌점 감소율입니다.

[처리비용 시나리오 엑셀](docs/STF_Treatment_Cost_Simulation.xlsx) · [모델별 운영 시나리오](docs/STF_Dual_Model_Scenario_Summary.xlsx)

## 5. 재현과 대시보드

저장소 루트에서 실행합니다.

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

- **Streamlit**은 [app.py](app.py)에서 EDA와 저장된 홀드아웃의 실제·예측 유형, 오분류 사례 및 밝기·형상 지표를 탐색합니다.
- **노트북**은 `00`부터 위 모델링 흐름을 따라 실행합니다. 저장된 결과는 [data/results/](data/results/)에 있습니다.
- **원본 CSV 재생성**이 필요하면 [backup/](backup/)의 UCI 아카이브와 변환 스크립트를 사용해 저장소 루트에서 `python backup/df2csv.py`를 실행합니다.

## 공식 과제 체크리스트 보충 (`08`) & 귀무가설($H_0$) 가설검정 (`09`)
- **지정 4대 모델 완성 (`08`, `5-Fold CV Macro F1`):** `LightGBM+SMOTE 0.8340` > `sklearn GBM+SMOTE 0.8186` (`sample_weight 0.8163`, `none 0.7969`) > `RandomForest+SMOTE 0.8012` > `LogisticRegression(none) 0.7215` (수렴 `119/3000`) > `DecisionTree(d=10) 0.7213` (`depth=None Overfit 0.280 → 0.186`).
- **`Random Under Sampling (RUS)` 정보 손실 입증 (`08`):** `none(1,552) 0.8122` → `RUS_mild(1,120) 0.8058` → `RUS_cap150(828) 0.7944` → **`RUS_auto(308) 0.6796 (-0.1326 붕괴)`** vs **`SMOTE_auto(3,766) 0.8340`**.
- **밝기 물리 복원 & 귀무가설($H_0$: 차이=0) 검정 (`09`, `Holdout 389` · `McNemar` + `paired Bootstrap 10,000회`):**
  - `α=0.05`에서 $H_0$를 기각하는 단일 모델 변경은 없었음 *(정직한 한계 명시)*.
  - `Baseline_None → Basic_SMOTE`: 정답 수 동일(`10 vs 10`)이나 **희소 클래스 개선으로 `ΔMacro F1 +0.0245 (p=0.0952)`** → `Macro F1` 사용 근거.
  - `SV_Raw → Adv_Bal(0.60)`: 손해 `0건`(`0 vs 2`)으로 `ΔF1 +0.0107` · `ΔPenalty -0.0257 (p=0.1042)` 일관 개선.

## `3-Fold` 근거 (`10`) & 가설 검증형 최종 완전체 (`11`)
- **`3-Fold × 5` vs `5-Fold × 5` vs `10-Fold × 5` (`10` Part 4, `LGBM+SMOTE`):**
  - **`3-Fold × 5` (`n_tr≈1,034`, 검증 `Dirtiness≈14.7건`):** `Macro F1 0.8108 ± 0.019`, `Dirtiness Std 0.102`, `Holdout(0.8070)` 차이 **`+0.004`** *(최적 안정성 — 팀 비교 메인)*
  - **`5-Fold × 5` (`n_tr≈1,241`, 검증 `Dirtiness≈8.8건`):** `Macro F1 0.8272 ± 0.027`, `Dirtiness Std 0.123` *(학습량 `+20%` 확보 보조)*
  - **`10-Fold × 5` (`n_tr≈1,396`, 검증 `Dirtiness≈4.4건`):** `Macro F1 0.8266 ± 0.034`, `Dirtiness Std 0.183` *(분산 폭증 → 제외)*
- **추가 노트북:**
  - `10_STF_Unified_Baseline_and_StatsTest.ipynb`: 팀원 `improvement_axes.md` 전처리/불균형(`SVMSMOTE`, `Other RUS` Trade-off) + `3F/5F/10F` 시각화
  - `11_STF_Final_Summary_Hypothesis_Report.ipynb`: 팀 공식 `baseline_fixed.csv`(`1,941건 · 23단서 · K_Scratch · NaN 2개`) 기반 **`H1~H8` 가설 검증형 최종 완전체 요약 + `H₀` 통계 검정**
