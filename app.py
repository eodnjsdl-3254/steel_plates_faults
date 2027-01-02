from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager

# OS별 한글 폰트 자동 설정 (그래프 깨짐 방지)
for fname in ["Malgun Gothic", "AppleGothic", "NanumGothic"]:
    if any(f.name == fname for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fname
        break
plt.rcParams["axes.unicode_minus"] = False

st.set_page_config(
    page_title="STF · 강철 결함 불균형 분류 대시보드",
    page_icon="🏭",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "data" / "steel_plates_faults.csv"
RES_DIR = ROOT / "data" / "results"
FAULT_COLS = ["Pastry", "Z_Scratch", "K_Scatch", "Stains", "Dirtiness", "Bumps", "Other_Faults"]


@st.cache_data
def load_raw():
    df = pd.read_csv(DATA_CSV)
    df["Fault_Type"] = df[FAULT_COLS].idxmax(axis=1)
    df["Steel_Type"] = np.where(df["TypeOfSteel_A300"] == 1, "A300", "A400")
    df["X_Width"] = df["X_Maximum"] - df["X_Minimum"]
    df["Y_Height"] = df["Y_Maximum"] - df["Y_Minimum"]
    df["Mean_Luminosity"] = df["Sum_of_Luminosity"] / df["Pixels_Areas"]
    df["Luminosity_Range"] = df["Maximum_of_Luminosity"] - df["Minimum_of_Luminosity"]
    return df


def load_csv(name: str):
    for p in (RES_DIR / "final_16" / name, RES_DIR / name, RES_DIR / "archive" / name):
        if p.exists():
            return pd.read_csv(p)
    return None


df = load_raw()

st.title("🏭 STF · Steel Plates Faults (강철 결함 불균형 분류)")
st.caption("UCI #198 원본 1,941건 · 누수 차단 Stratified 80/20 + Train 5-Fold / 25-Fold CV 기반 대시보드 (팀: 강판의 연금술사)")

tabs = st.tabs([
    "0. 07 최종 챔피언 · 이중화",
    "1. 데이터 · EDA",
    "2. 불균형 처리 전/후",
    "3. 피처 · 모델 비교",
    "4. 최종 결과 · SHAP · 재검토",
    "5. 의사결정 · 한계",
])

# ------------------------------------------------------------------
# Tab 0: 07 Final Champion, Dual Model Spec & Bumps vs Other Benchmark
# ------------------------------------------------------------------
with tabs[0]:
    champ07 = load_csv("final_07_champion_comparison.csv")
    dual07 = load_csv("final_07_dual_model_spec.csv")
    bin07 = load_csv("final_07_bumps_vs_other_25fold.csv")
    pred07 = load_csv("final_07_holdout_predictions.csv")

    if champ07 is not None:
        r_bal = champ07.loc[champ07["Model"].str.contains("Raw \\+ Bayes \\(a=0.60\\)")].iloc[0]
        r_safe = champ07.loc[champ07["Model"].str.contains("Cal\\(sig\\)\\+Bayes")].iloc[0]
        st.subheader("최종 챔피언 & 이중화(2-Tier) 모델 요약 (`Holdout n=389` · `07` 실측)")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("균형형 7종 Macro F1", f"{r_bal['7Cls_MacroF1']:.4f}", "Raw SoftVote + Bayes(0.60)")
        k2.metric("균형형 3등급 정확도", f"{r_bal['3Grade_Acc']*100:.1f}%", f"3등급 F1 {r_bal['3Grade_MacroF1']:.4f}")
        k3.metric("안전형 상→하 5점 유출", f"{int(r_safe['Leak_5pt'])}건", f"하 정밀도 {r_safe['Low_Prec']*100:.0f}% · >0.90 오답 {int(r_safe['Over90_Wrong'])}건")
        k4.metric("안전형 평균 벌점", f"{r_safe['Mean_Penalty']:.4f}", f"전수격리 대비 {(r_safe['Mean_Penalty']/0.7172-1)*100:.1f}%")

        st.dataframe(champ07.style.format(precision=4), use_container_width=True)
        st.caption(
            "해석: `STF Basic` (LGBM+SMOTE, 7.6MB, 0.23ms/행)이 경량 기본 모델이며, "
            "`Advanced 균형형`(Raw+Bayes 0.60)은 7종·3등급 정확도 1위, "
            "`Advanced 안전형`(Cal+Bayes 0.70)은 5점 치명 유출 0건 · >0.90 고확신 오답 0건 · 최저 벌점(0.2288)을 달성했습니다."
        )

    c_l07, c_r07 = st.columns([1.0, 1.05])
    with c_l07:
        if dual07 is not None:
            st.subheader("이중화 모델 운영 스펙 (`Basic` vs `Advanced`)")
            st.dataframe(dual07.style.format(precision=4), use_container_width=True)
        if pred07 is not None:
            st.subheader("`07` Holdout 혼동행렬 모델별 비교")
            m_choice = st.selectbox(
                "예측 모델 선택",
                ["Pred_SV_Raw_Bayes06", "Pred_SV_Cal_Bayes07", "Pred_SV_Raw", "Pred_Basic"],
                index=0,
            )
            cm07 = pd.crosstab(pred07["Actual"], pred07[m_choice]).reindex(index=FAULT_COLS, columns=FAULT_COLS, fill_value=0)
            fig, ax = plt.subplots(figsize=(6.4, 4.3))
            sns.heatmap(cm07, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.tick_params(axis="x", rotation=28)
            ax.set_xlabel(f"Predicted ({m_choice})")
            ax.set_ylabel("Actual")
            st.pyplot(fig)
            plt.close(fig)

    with c_r07:
        if bin07 is not None:
            st.subheader("`Bumps vs Other_Faults` 이진 ML 벤치마크 (`25-Fold`)")
            bp = bin07.sort_values("ROC_AUC_25F")
            fig, ax = plt.subplots(figsize=(6.8, 4.5))
            colors = ["#059669" if "LGBM" in m else "#64748B" for m in bp["Model"]]
            ax.barh(bp["Model"], bp["ROC_AUC_25F"], color=colors, alpha=0.9)
            ax.set_xlim(0.65, 0.90)
            ax.set_xlabel("25-Fold CV ROC-AUC")
            for i, v in enumerate(bp["ROC_AUC_25F"]):
                ax.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=8.3)
            st.pyplot(fig)
            plt.close(fig)
            st.caption("해석: RBF-SVM(0.8158) · QDA(0.7863) · MLP(0.7608) · Open-Set IsolationForest(0.7554) 모두 단독 LGBM(0.8544) 미만 → 트리 외 기법 추가 돌파 불가 확인.")
            st.dataframe(bin07.style.format(precision=4), use_container_width=True)

    if champ07 is None:
        st.info("`data/results/final_07_champion_comparison.csv`가 없습니다. `07` 노트북 실행 후 자동 표시됩니다.")

# ------------------------------------------------------------------
# Tab 1: EDA
# ------------------------------------------------------------------
with tabs[1]:
    c1, c2, c3, c4 = st.columns(4)
    vc = df["Fault_Type"].value_counts()
    c1.metric("전체 결함 건수", f"{len(df):,}건")
    c2.metric("입력 / 타깃 열", "27 / 7열")
    c3.metric("클래스 불균형 배수", f"{vc.max() / vc.min():.1f}x")
    c4.metric("물리 규칙 모순(행 518·591)", "2건 (0.1%)")

    col_l, col_r = st.columns([1.05, 1.0])
    with col_l:
        st.subheader("타겟 분포 (7개 결함)")
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        vc_df = vc.reset_index()
        vc_df.columns = ["Fault_Type", "Count"]
        sns.barplot(data=vc_df, x="Count", y="Fault_Type", palette="Set2", ax=ax)
        for i, v in enumerate(vc_df["Count"]):
            ax.text(v + 8, i, f"{v} ({v/len(df)*100:.1f}%)", va="center", fontsize=8.5)
        ax.set_xlim(0, vc.max() * 1.24)
        ax.set_xlabel("Count")
        ax.set_ylabel("")
        st.pyplot(fig)
        plt.close(fig)
        st.caption("해석: Other_Faults(673건) vs Dirtiness(55건)로 12.2배 불균형 → Accuracy 대신 Macro F1을 핵심 지표로 사용합니다.")

    with col_r:
        st.subheader("강종(A300/A400) × 결함 구성비(%) 및 건수")
        ct_cnt = pd.crosstab(df["Steel_Type"], df["Fault_Type"])[FAULT_COLS]
        ct_pct = ct_cnt.div(ct_cnt.sum(axis=1), axis=0) * 100
        annot = ct_pct.copy().astype(str)
        for r in ct_pct.index:
            for c in ct_pct.columns:
                annot.loc[r, c] = f"{ct_pct.loc[r, c]:.1f}%\n(n={ct_cnt.loc[r, c]})"
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        sns.heatmap(ct_pct, annot=annot, fmt="", cmap="YlGnBu", cbar=False, ax=ax, annot_kws={"size": 7.8})
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=25)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("해석: K_Scatch의 99.7%(390/391)가 A400이며, A300의 K_Scatch·Stains는 각 1건뿐이라 비율과 건수(n)를 함께 봐야 합니다.")

    st.subheader("면적 분포(LogOfAreas) · 방향성(Orientation_Index) 탐색")
    feat_opt = st.selectbox("확인할 변수", ["LogOfAreas", "Orientation_Index", "Luminosity_Range", "Pixels_Areas"])
    fig, ax = plt.subplots(figsize=(10, 3.6))
    if feat_opt == "Pixels_Areas":
        sns.boxplot(data=df, x="Fault_Type", y=feat_opt, palette="Set2", ax=ax)
        ax.set_yscale("log")
        ax.axhline(1929, color="#DC2626", ls="--", label="IQR Upper = 1,929")
        ax.legend()
    else:
        sns.boxplot(data=df, x="Fault_Type", y=feat_opt, palette="Set2", ax=ax)
    ax.tick_params(axis="x", rotation=20)
    st.pyplot(fig)
    plt.close(fig)
    st.caption("해석: Pixels_Areas IQR 상한(1,929) 초과 395건 중 326건(82.5%)은 오류가 아닌 K_Scatch 정상 분포입니다.")

# ------------------------------------------------------------------
# Tab 2: Imbalance Handling
# ------------------------------------------------------------------
with tabs[2]:
    st.subheader("불균형 처리 전/후 비교 (`Train 5-Fold CV`, 누수 0%)")
    imb_df = load_csv("imbalance_deepdive.csv")
    if imb_df is not None:
        top_row = imb_df.iloc[0]
        base_row = imb_df[imb_df["Strategy"].str.contains("None")].iloc[0]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("최고 전략", str(top_row["Strategy"]).split(". ", 1)[-1])
        k2.metric("CV Macro F1", f"{top_row['CV_Macro_F1']:.4f}", f"{top_row['CV_Macro_F1'] - base_row['CV_Macro_F1']:+.4f}")
        k3.metric("Pastry F1 변화", f"{top_row['Pastry_F1']:.3f}", f"{top_row['Pastry_F1'] - base_row['Pastry_F1']:+.3f}")
        k4.metric("Accuracy", f"{top_row['Accuracy']:.4f}", f"{top_row['Accuracy'] - base_row['Accuracy']:+.4f}")

        show_n = st.slider("표시할 상위 전략 수 (18개 중)", 5, len(imb_df), 12)
        plot_df = imb_df.head(show_n).sort_values("CV_Macro_F1")
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        colors = ["#059669" if "Borderline" in s else ("#2563EB" if "SMOTENC" in s else "#64748B") for s in plot_df["Strategy"]]
        ax.barh(plot_df["Strategy"], plot_df["CV_Macro_F1"], color=colors, alpha=0.9)
        ax.set_xlim(max(0.50, plot_df["CV_Macro_F1"].min() - 0.03), plot_df["CV_Macro_F1"].max() + 0.025)
        ax.set_xlabel("Train 5-Fold CV Macro F1")
        for i, v in enumerate(plot_df["CV_Macro_F1"]):
            ax.text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=8.3)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("해석: BorderlineSMOTE는 헷갈리는 경계 소수 샘플만 집중 보강하는 증강 기법(모델 아님)으로, 단일 5-Fold 1위(0.8349)를 기록했습니다.")

        st.info("💡 `BorderlineSMOTE`는 헷갈리는 경계 샘플만 집중 증강해 1위(0.8349)를 기록했습니다. 물리적 정합성(`중간 강종값 0.0%`)이 중요하면 `SMOTENC + TrioW`(0.8306)가 깔끔한 대안입니다.")
        st.dataframe(imb_df.style.format(precision=4), use_container_width=True)
    else:
        st.warning("`data/results/imbalance_deepdive.csv`가 없습니다.")

    rub_df = load_csv("rubric_model_comparison.csv")
    if rub_df is not None:
        st.subheader("과제 양식 기준 비교표 (전/후 `Accuracy` · `Precision` · `Recall` · `F1`)")
        st.dataframe(rub_df.style.format(precision=4), use_container_width=True)

# ------------------------------------------------------------------
# Tab 3: Feature Engineering & Model Families
# ------------------------------------------------------------------
with tabs[3]:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("확장 모델군 비교 (`04`, `FE_27 + SMOTE`)")
        fam_df = load_csv("model_families_and_ensemble.csv")
        if fam_df is not None:
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            sns.barplot(data=fam_df, x="CV_Macro_F1", y="Model", palette="viridis", ax=ax)
            ax.set_xlim(0.70, 0.86)
            for i, v in enumerate(fam_df["CV_Macro_F1"]):
                ax.text(v + 0.0015, i, f"{v:.4f}", va="center", fontsize=8.2)
            st.pyplot(fig)
            plt.close(fig)
            st.caption("해석: LightGBM 단독(0.8312)이 SoftVote·ExtraTrees·SVM·MLP를 모두 앞섰습니다.")
            st.dataframe(fam_df.style.format(precision=4), use_container_width=True)

    with col2:
        st.subheader("PCA · 신규 물리 파생변수 (`05`, `BorderlineSMOTE`)")
        fe_df = load_csv("pca_and_fe_experiments.csv")
        if fe_df is not None:
            pdf = fe_df.sort_values("Delta_vs_Base")
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            ax.barh(pdf["Experiment"], pdf["Delta_vs_Base"], color=["#059669" if d > 0 else "#DC2626" for d in pdf["Delta_vs_Base"]])
            ax.axvline(0, color="#374151", lw=0.9)
            ax.set_xlabel("Delta CV Macro F1 vs Base_FE27")
            st.pyplot(fig)
            plt.close(fig)
            st.caption("해석: Global_PCA_95%(-0.0886) 급락 — 트리 모델은 원본 물리 축을 유지하는 것이 유리하며, 상위 미세 상승(+0.002)은 25-Fold에서 사라졌습니다.")
            st.dataframe(fe_df.style.format(precision=4), use_container_width=True)

    st.subheader("원-핫 · 범주 묶기 (`03`) & 25-Fold 최종 승부")
    c_left, c_right = st.columns(2)
    cat_df = load_csv("categorical_encoding_experiments.csv")
    rep_df = load_csv("repeated_25fold_final_selection.csv")
    if cat_df is not None:
        c_left.dataframe(cat_df.style.format(precision=4), use_container_width=True)
    if rep_df is not None:
        c_right.dataframe(rep_df.style.format(precision=4), use_container_width=True)

    lum_df = load_csv("sum_luminosity_handling.csv")
    ab_df = load_csv("final_ablation_25fold.csv")
    if lum_df is not None or ab_df is not None:
        st.subheader("최종 조합 25-Fold 검증 (`06`)")
        if lum_df is not None:
            st.dataframe(lum_df.style.format(precision=4), use_container_width=True)
        if ab_df is not None:
            st.dataframe(ab_df.style.format(precision=4), use_container_width=True)

# ------------------------------------------------------------------
# Tab 4: Final Holdout, SHAP, Case Diagnostics & Two-Track Review
# ------------------------------------------------------------------
with tabs[4]:
    champ_df = load_csv("final_champion_holdout.csv")
    old_h = load_csv("final_holdout_metrics.csv")
    pred_df = load_csv("final_champion_predictions.csv")

    # 1) 상단 요약 카드 + 검증 단계 맥락 명시
    if pred_df is not None:
        err_all = pred_df[~pred_df["Correct"]]
        hi_err = err_all[err_all["Max_Proba"] > 0.90]
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("봉인 Holdout 평가", f"{len(pred_df)}건", "LightGBM · 06 평가")
        s2.metric("전체 오분류", f"{len(err_all)}건", f"오답률 {len(err_all)/len(pred_df)*100:.1f}%")
        s3.metric("0.90 초과 고확신 오답", f"{len(hi_err)}건", f"오답의 {len(hi_err)/len(err_all)*100:.1f}%")
        s4.metric("25-Fold 안정 1위", "0.8331", "LightGBM + SMOTE_auto (FE_27)")
        st.caption(
            f"맥락 요약: 정답 중앙 확률 {pred_df[pred_df['Correct']]['Max_Proba'].median():.4f} / "
            f"오답 중앙 확률 {err_all['Max_Proba'].median():.4f} → 모델이 망설여 틀리기보다 "
            "확률 과신(Overconfidence) + {Other_Faults, Bumps, Pastry} 경계 겹침이 핵심 원인입니다."
        )

    if champ_df is not None:
        st.subheader("최종 봉인 Holdout(389건) 비교 (`06` — 모델 · 샘플러 · 단계 명시)")
        st.dataframe(champ_df.style.format(precision=4), use_container_width=True)
    elif old_h is not None:
        st.subheader("Holdout(389건) 중간 비교 (`02` 기준 — `06` 실행 시 자동 갱신)")
        st.dataframe(old_h.style.format(precision=4), use_container_width=True)

    col_s, col_cm = st.columns(2)
    with col_s:
        st.subheader("Global SHAP Top 15 (`mean |SHAP|`, `02` LightGBM)")
        shap_df = load_csv("shap_global_importance.csv")
        if shap_df is not None:
            shap_df.columns = ["Feature", "mean_abs_shap"]
            top15 = shap_df.head(15).iloc[::-1]
            fig, ax = plt.subplots(figsize=(6.5, 4.8))
            ax.barh(top15["Feature"], top15["mean_abs_shap"], color="#2563EB", alpha=0.88)
            ax.set_xlabel("Mean |SHAP| across 7 classes")
            st.pyplot(fig)
            plt.close(fig)
            st.caption("※ SHAP은 모델 예측 기여도이며 인과관계가 아닙니다. 공정·강종(#1~3)과 명암차(#6)가 핵심입니다.")

    with col_cm:
        cm_df = load_csv("final_champion_cm.csv")
        if cm_df is not None:
            st.subheader("최종 Holdout 혼동행렬 (`06`, `LightGBM + BL-SMOTE`, `n=389`)")
            cm_mat = cm_df.set_index(cm_df.columns[0])
            fig, ax = plt.subplots(figsize=(6.5, 4.8))
            sns.heatmap(cm_mat, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.tick_params(axis="x", rotation=30)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig)
            plt.close(fig)
            st.caption("해석: 오분류의 대부분이 {Other_Faults, Bumps, Pastry} 3종 사이에 몰려 있으며, Dirtiness(11건) 1건 차이가 Macro F1을 ±0.008 흔듭니다.")
        else:
            pcls = load_csv("per_class_comparison.csv")
            if pcls is not None:
                st.subheader("클래스별 변화 (`02` 기준)")
                st.dataframe(pcls.style.format(precision=4), use_container_width=True)

    # 2) 혼동행렬 출발 사례 탐색 (정답 vs 선택 오답 특성 비교)
    if pred_df is not None:
        merged = pred_df.merge(
            df.reset_index().rename(columns={"index": "row_id"})[
                ["row_id", "TypeOfSteel_A300", "Steel_Plate_Thickness", "LogOfAreas",
                 "X_Width", "Y_Height", "Orientation_Index", "Mean_Luminosity", "Luminosity_Range"]
            ],
            on="row_id",
            how="left",
        )
        st.divider()
        st.subheader("혼동행렬 사례 탐색 — 정답 vs 특정 오답 특성 비교")
        f1, f2 = st.columns(2)
        act_list = sorted(merged["Actual"].unique())
        default_act = act_list.index("Bumps") if "Bumps" in act_list else 0
        sel_act = f1.selectbox("1) 실제 결함 유형 (Actual)", act_list, index=default_act)

        sub_act = merged[merged["Actual"] == sel_act]
        wrong_preds = sorted(sub_act[~sub_act["Correct"]]["Predicted"].unique())
        if wrong_preds:
            default_wp = wrong_preds.index("Other_Faults") if "Other_Faults" in wrong_preds else 0
            sel_wp = f2.selectbox("2) 비교할 오답 예측 (Predicted)", wrong_preds, index=default_wp)

            grp_ok = sub_act[sub_act["Correct"]]
            grp_ng = sub_act[sub_act["Predicted"] == sel_wp]
            st.write(f"**`{sel_act}` 정답 `{len(grp_ok)}건`** vs **`{sel_act} → {sel_wp}` 오답 `{len(grp_ng)}건`** (중앙값 비교)")

            comp_cols = ["Steel_Plate_Thickness", "LogOfAreas", "X_Width", "Y_Height",
                         "Orientation_Index", "Mean_Luminosity", "Luminosity_Range", "Max_Proba"]
            comp_tbl = pd.DataFrame({
                f"정답 ({sel_act}, n={len(grp_ok)})": grp_ok[comp_cols].median(),
                f"오답 ({sel_act}→{sel_wp}, n={len(grp_ng)})": grp_ng[comp_cols].median(),
            })
            comp_tbl.loc["A300 비중(%)"] = [
                grp_ok["TypeOfSteel_A300"].mean() * 100 if len(grp_ok) else np.nan,
                grp_ng["TypeOfSteel_A300"].mean() * 100 if len(grp_ng) else np.nan,
            ]
            st.dataframe(comp_tbl.style.format("{:,.3f}"), use_container_width=True)
            with st.expander(f"선택 오답 원본 행 보기 (`{sel_act} → {sel_wp}`, {len(grp_ng)}건)"):
                st.dataframe(
                    grp_ng[["row_id", "Steel_Type", "Actual", "Predicted", "Max_Proba",
                            "Steel_Plate_Thickness", "LogOfAreas", "Orientation_Index", "Luminosity_Range"]]
                    .sort_values("Max_Proba", ascending=False),
                    use_container_width=True,
                )
        else:
            st.success(f"`{sel_act}`는 Holdout에서 오답이 0건입니다.")

        # 3) 재검토 목록 2갈래: ① 저확신 후보(망설임) vs ② 고확신 오답(확신하고 틀림)
        st.divider()
        st.subheader("재검토 목록 2갈래 — 망설인 사례 vs 확신하고 틀린 사례")
        rt1, rt2 = st.tabs([
            "① 저확신 후보 (모델이 망설인 사례)",
            f"② 고확신 오답 (> 0.90, {len(hi_err)}건 — 과신·경계 겹침)",
        ])
        with rt1:
            thr = st.slider("최대 예측 확률(Max_Proba) 상한 (실측 과신 반영, 기본 0.65)", 0.45, 0.90, 0.65, 0.05)
            low_sub = merged[merged["Max_Proba"] < thr].sort_values("Max_Proba")
            st.write(
                f"기준 `< {thr:.2f}` 대상: **{len(low_sub)}건 ({len(low_sub)/len(merged)*100:.1f}%)** | "
                f"그중 실제 오분류: **{(~low_sub['Correct']).sum()}건 "
                f"({(~low_sub['Correct']).mean()*100 if len(low_sub) else 0:.1f}%)**"
            )
            st.caption("해석: 트리 부스팅은 확률이 0.9+로 쏠리는 과신(Overconfidence) 경향이 있어 0.45 이하에선 0건이 나오며, 0.60~0.70 구간부터 실제 경계 사례가 잡힙니다.")
            st.dataframe(
                low_sub[["row_id", "Steel_Type", "Actual", "Predicted", "Correct", "Max_Proba",
                         "Steel_Plate_Thickness", "LogOfAreas", "Orientation_Index", "Luminosity_Range"]],
                use_container_width=True,
            )
        with rt2:
            hi_merged = merged[(~merged["Correct"]) & (merged["Max_Proba"] > 0.90)].sort_values("Max_Proba", ascending=False)
            trio_cnt = hi_merged["Actual"].isin(["Other_Faults", "Bumps", "Pastry"]).sum()
            st.write(
                f"전체 오답 `{len(err_all)}건` 중 **`{len(hi_merged)}건 ({len(hi_merged)/len(err_all)*100:.1f}%)`**이 "
                f"0.90 초과 고확신 오답이며, 그중 **`{trio_cnt}건`**이 `{{Other_Faults, Bumps, Pastry}}` 소속입니다."
            )
            st.caption("해석: 모델이 강하게 확신하고도 틀린 사례들은 알고리즘 부족보다 라벨 경계 겹침·정보 한계를 보여 주며, 향후 확률 보정(CalibratedClassifierCV)이 필요합니다.")
            st.dataframe(
                hi_merged[["row_id", "Steel_Type", "Actual", "Predicted", "Max_Proba",
                           "Steel_Plate_Thickness", "LogOfAreas", "Orientation_Index", "Luminosity_Range"]],
                use_container_width=True,
            )

# ------------------------------------------------------------------
# Tab 5: Decisions & Limitations
# ------------------------------------------------------------------
with tabs[5]:
    st.subheader("팀 의사결정 결론 & 데이터 한계")
    decisions = pd.DataFrame([
        ["A300 1건짜리 예외 (K_Scatch, Stains)", "삭제하지 않고 안고 감 (Soft 확률 처리)", "하드 룰 제거 시 실제 예외 100% 놓침"],
        ["A300 / A400 모델 분할 여부", "통합 1개 모델 유지", "분할 시 표본 반토막·1건 검증 불가 (해석 시만 분리 점검)"],
        ["IQR 초과 K_Scatch (326건)", "삭제/Capping 금지, 원본 보존", "오류가 아닌 정상 대형 분포"],
        ["행 518·591 밝기 모순", "행 보존, 오류 셀만 정제 (2건=0.1%)", "518은 Sum·Lum_Index 오염, 591은 Min==Max(132) 이상 (영향 미미)"],
        ["복합 결함 · 확률 과신", "공식 7클래스 유지 + 저확신(<0.65) · 고확신 오답(>0.90) 2갈래 진단", "오답 중앙 확률 0.8685, 0.90 초과 오답 36건(46.2%) → 향후 Probability Calibration 필요"],
        ["~0.83 점수 천장의 의미", "현재 27개 정형 데이터 기준 실질적 상한으로 판단", "0.90+ 도약은 알고리즘보다 Other_Faults 재라벨링 · 원본 결함 이미지(Vision) 확보가 핵심"],
        ["논문(0.91~0.93) 비교 주의", "직접 비교 금지", "분할 전 SMOTE/ADASYN 선적용 누수 존재"],
    ], columns=["구분", "결정", "근거 / 한계"])
    st.table(decisions)

    with st.expander("원본 데이터 34열 요약 통계 보기"):
        st.dataframe(df.describe().T[["min", "50%", "max", "mean", "std"]].round(3), use_container_width=True)
