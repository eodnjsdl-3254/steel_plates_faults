# `16`번 단일 완결 보고서 최종 산출물 폴더 (`final_16`)

루트의 [16_STF_EndToEnd_Unified_Final_Report.ipynb](../../../16_STF_EndToEnd_Unified_Final_Report.ipynb)를 실행하면 아래 최종 시각화(6장)와 실측 CSV(4종)가 이 폴더에 자동 저장됩니다.

### 생성되는 시각화 (`stf_16_fig1~6.png`)
- `stf_16_fig1_eda_quality.png` — 클래스 불균형(12.2배) · `Min·Max` 결함 안쪽 증거(4.2배) · 정밀 밝기 오류 3건(`518·591·621`)
- `stf_16_fig2_production_lines.png` — 컨베이어 4개 무리 · `(폭×두께)` `A300/A400` 91.9% 전용 생산라인 · 7종 결함 라인 집중도
- `stf_16_fig3_prep_and_1tier.png` — `3F/5F/10F` 소표본 분산 · 전처리 축(`baseline_fixed 23` vs `+LumRange 24` · `MCAR vs MAR`) · 1-Tier 모델 계단 & `RUS` 붕괴
- `stf_16_fig4_3tier_groupkfold.png` — 3단 평가 지표(`Stratified 3F` vs `GroupKFold 3F` `±Std` 오차막대 · 3경로 · 5점 유출)
- `stf_16_fig5_cost_efficiency.png` — 봉인 Holdout 389 처리 가성비 파레토 · 병목 `상` 3종 F1 · `3×3` 3경로 혼동행렬
- `stf_16_fig6_h0_forest.png` — `H₀` 통계 검정(`McNemar` + `Paired Bootstrap 2,000회`) Forest Plot

### 생성되는 실측 CSV (`final_16_*.csv`)
- `final_16_prep_ablation.csv` — `baseline_fixed(23)` vs `+LumRange(24)` · `MCAR vs MAR` · `Conveyer` 이진화/제거 3-Fold 비교
- `final_16_3tier_cv_robustness.csv` — `Stratified 3F` vs `StratifiedGroupKFold 3F(239라인)` 평균·표준편차·3경로·5점 유출
- `final_16_holdout389_e2e.csv` — 봉인 Holdout 389 종단간 5종 파이프라인 성능·벌점 절감률·CPU 속도(`ms/행`)
- `final_16_h0_tests.csv` — `1-Tier` 대비 `2-Tier` 통계 검정(`McNemar p`, `95% Bootstrap CI`)
