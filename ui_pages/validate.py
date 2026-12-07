import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ui_pages.shared import (
    setup_plot_style, apply_axes_style, render_kpi_card,
    render_aligned_table, run_batch_anomaly_inference, log_activity
)


def render(ctx):
    metadata = ctx['metadata']
    features = ctx['features']
    thresh_iqr = ctx['thresh_iqr']
    thresh_opt = ctx['thresh_opt']
    parity_info = ctx['parity_info']
    df_raw = ctx['df_raw']
    df_filtered = ctx['df_filtered']
    file_name = ctx['file_name']

    st.markdown("### ✅ Validate — Model Evaluation, Threshold & Parity Verification")

    # 1. Model Information & Parity Status
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Model Type", f"{metadata.get('model_type', 'Autoencoder')}", f"{len(features)} inputs · {ctx['norm_mode']}", "#F47B32")
    with m2:
        render_kpi_card("FP32-TFLite Parity", parity_info.get('status', 'Verified'), f"Max diff: {parity_info.get('max_abs_error', 0.0):.2e}", "#10b981" if parity_info.get('parity_ok', True) else "#C84C4C")
    with m3:
        render_kpi_card("Trained Nominal Rows", f"{metadata.get('nominal_trained_samples', 0):,}", f"Total: {metadata.get('total_samples', 0):,}", "#E98B4C")
    with m4:
        render_kpi_card("Optimal Threshold", f"{thresh_opt:.5f}", f"Baseline IQR: {thresh_iqr:.5f}", "#D97706")

    with st.expander("📄 Trained Model Benchmark Reference (`model_metadata.pkl`)", expanded=False):
        trained_files = metadata.get('trained_on_files', [])
        if trained_files:
            st.markdown("**Trained On:** " + ", ".join(f"`{f}`" for f in trained_files))
        st.markdown(f"**Rolling MSE Window:** `{metadata.get('rolling_window', 3)}` samples | **Mean Abs Parity Error:** `{parity_info.get('mean_abs_error', 0.0):.3e}`")
        tr_rep = metadata.get('threshold_report', {})
        if tr_rep:
            m_opt_tr = tr_rep.get('metrics_optimal', {})
            m_iqr_tr = tr_rep.get('metrics_iqr', {})
            tr_tbl = pd.DataFrame({
                "Metric": ["Threshold Cutoff", "Accuracy", "Precision", "Recall (TPR)", "F1 Score", "False Alarm Rate (FAR)", "ROC AUC"],
                "Baseline (IQR)": [
                    f"{thresh_iqr:.5f}",
                    f"{m_iqr_tr.get('accuracy', 0)*100:.2f}%",
                    f"{m_iqr_tr.get('precision', 0)*100:.2f}%",
                    f"{m_iqr_tr.get('recall', 0)*100:.2f}%",
                    f"{m_iqr_tr.get('f1', 0):.4f}",
                    f"{m_iqr_tr.get('far', 0)*100:.2f}%",
                    f"{m_iqr_tr.get('roc_auc', 0):.4f}",
                ],
                "Optimized (Max F1)": [
                    f"{thresh_opt:.5f}",
                    f"{m_opt_tr.get('accuracy', 0)*100:.2f}%",
                    f"{m_opt_tr.get('precision', 0)*100:.2f}%",
                    f"{m_opt_tr.get('recall', 0)*100:.2f}%",
                    f"{m_opt_tr.get('f1', 0):.4f}",
                    f"{m_opt_tr.get('far', 0)*100:.2f}%",
                    f"{m_opt_tr.get('roc_auc', 0):.4f}",
                ],
            })
            render_aligned_table(
                tr_tbl,
                col_align={"Metric": "left", "Baseline (IQR)": "right", "Optimized (Max F1)": "right"},
            )

    # 2. Active Dataset Validation Controls
    col_v1, col_v2 = st.columns([3.0, 1.1])
    with col_v1:
        val_scope = st.radio(
            f"Validation Scope ({file_name}):",
            options=["Active Filtered Records", "Full Dataset (All Rows)"],
            horizontal=True,
            key="val_eval_scope",
        )
    with col_v2:
        st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
        run_val = st.button("▶️ Run Model Validation", type="primary", width="stretch", key="val_run_btn")

    target_eval_df = df_filtered.copy() if "Active" in val_scope else df_raw.copy()
    cache = st.session_state.get('anomaly_batch_cache')

    if run_val:
        with st.spinner(f"Validating model on {len(target_eval_df):,} records from {file_name}..."):
            cache = run_batch_anomaly_inference(ctx, target_eval_df, val_scope)
            st.session_state.workflow_state['validation'] = True
            log_activity(
                activity_type="Validation Performed",
                dataset=file_name,
                model_version=metadata.get('model_type', 'autoencoder'),
                status="Passed" if parity_info.get('parity_ok', True) else "Warning",
                summary=f"F1={cache['f1_active']:.3f}, Acc={cache['acc_active']*100:.1f}%, AUC={cache['eval_roc_auc']:.3f}",
                details={
                    'accuracy': cache['acc_active'],
                    'precision': cache['prec_active'],
                    'recall': cache['rec_active'],
                    'f1': cache['f1_active'],
                    'far': cache['far_active'],
                    'roc_auc': cache['eval_roc_auc'],
                },
            )

    if cache is None:
        st.info("Click **▶️ Run Model Validation** above to compute live confusion matrix, ROC curve, and threshold metrics for the active dataset.")
        return

    st.session_state.workflow_state['validation'] = True
    if cache.get('dataset_name') != file_name:
        st.warning(f"Showing validation results for `{cache.get('dataset_name')}`. Click **▶️ Run Model Validation** to validate on `{file_name}`.")

    # 3. Validation Metrics 6-Column Strip
    diff_f1 = cache['f1_active'] - cache['f1_iqr']
    diff_far = cache['far_active'] - cache['far_iqr']
    diff_acc = cache['acc_active'] - cache['acc_iqr']
    diff_prec = cache['prec_active'] - cache['prec_iqr']
    diff_rec = cache['rec_active'] - cache['rec_iqr']

    e1, e2, e3, e4, e5, e6 = st.columns(6)
    with e1:
        render_kpi_card("Accuracy", f"{cache['acc_active']*100.0:.1f}%", f"Δ {diff_acc*100:+.1f}%", "#2E8B57")
    with e2:
        render_kpi_card("Precision", f"{cache['prec_active']*100.0:.1f}%", f"Δ {diff_prec*100:+.1f}%", "#F47B32")
    with e3:
        render_kpi_card("Recall (TPR)", f"{cache['rec_active']*100.0:.1f}%", f"Δ {diff_rec*100:+.1f}%", "#E98B4C")
    with e4:
        render_kpi_card("F1 Score", f"{cache['f1_active']:.3f}", f"Δ {diff_f1:+.3f}", "#F5B27F")
    with e5:
        render_kpi_card("ROC AUC", f"{cache['eval_roc_auc']:.3f}", f"TPR: {cache['tpr_active']*100:.1f}%", "#D97706")
    with e6:
        render_kpi_card("False Alarm", f"{cache['far_active']*100.0:.1f}%", f"Δ {diff_far*100:+.1f}%", "#D96B3A")

    # 4. Threshold Comparison + Export Reports side-by-side with Graphs
    st.markdown("#### ⚖️ Threshold Analysis & Validation Plots")
    comp_df = pd.DataFrame({
        "Metric": ["Threshold Cutoff", "F1 Score", "Accuracy", "Precision", "Recall (TPR)", "False Alarm Rate"],
        "Baseline (IQR)": [
            f"{thresh_iqr:.5f}", f"{cache['f1_iqr']:.4f}", f"{cache['acc_iqr']*100:.2f}%",
            f"{cache['prec_iqr']*100:.2f}%", f"{cache['rec_iqr']*100:.2f}%", f"{cache['far_iqr']*100:.2f}%"
        ],
        "Active Optimized": [
            f"{cache['active_eval_thresh']:.5f}", f"{cache['f1_active']:.4f}", f"{cache['acc_active']*100:.2f}%",
            f"{cache['prec_active']*100:.2f}%", f"{cache['rec_active']*100:.2f}%", f"{cache['far_active']*100:.2f}%"
        ],
        "Delta": [
            f"{cache['active_eval_thresh'] - thresh_iqr:+.5f}",
            f"{diff_f1:+.4f}",
            f"{diff_acc*100:+.2f}%",
            f"{diff_prec*100:+.2f}%",
            f"{diff_rec*100:+.2f}%",
            f"{diff_far*100:+.2f}%",
        ],
    })

    t_col, g1_col, g2_col = st.columns([1.25, 1.0, 1.0])
    with t_col:
        render_aligned_table(
            comp_df,
            col_align={"Metric": "left", "Baseline (IQR)": "right", "Active Optimized": "right", "Delta": "right"},
        )
        ex1, ex2 = st.columns(2)
        with ex1:
            st.download_button(
                "📥 Metrics CSV",
                data=comp_df.to_csv(index=False).encode('utf-8'),
                file_name="validation_threshold_comparison.csv",
                mime="text/csv",
                width="stretch",
                key="val_dl_summary",
            )
        with ex2:
            res_df = cache['res_df']
            view_order = ['Anomaly_Status', 'Reconstruction_MSE', 'Threshold', 'Anomaly_Score'] + [f for f in features if f in res_df.columns][:8]
            st.download_button(
                "📥 Audit CSV",
                data=res_df[view_order].to_csv(index=False).encode('utf-8'),
                file_name="telemetry_anomaly_audit_table.csv",
                mime="text/csv",
                width="stretch",
                key="val_dl_audit",
            )

    cm_active = cache['cm_active']
    with g1_col:
        fig_cm, ax_cm = plt.subplots(figsize=(5.2, 3.6), **setup_plot_style())
        cax_cm = ax_cm.imshow(cm_active, cmap='Oranges')
        fig_cm.colorbar(cax_cm, ax=ax_cm, fraction=0.046, pad=0.04)
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(['Normal', 'Anomaly'], color='#252525', fontsize=8.5)
        ax_cm.set_yticklabels(['Normal', 'Anomaly'], color='#252525', fontsize=8.5)
        apply_axes_style(ax_cm, title=f"Confusion Matrix (F1={cache['f1_active']:.3f})", xlabel="Predicted", ylabel="Reference")
        labels_cm = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                ax_cm.text(
                    j, i, f"{labels_cm[i][j]}\n{cm_active[i, j]:,}",
                    ha='center', va='center',
                    color='#FFFFFF' if cm_active[i, j] > cm_active.max() / 2 else '#24262B',
                    fontweight='bold', fontsize=8.5,
                )
        plt.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with g2_col:
        fig_roc, ax_roc = plt.subplots(figsize=(5.2, 3.6), **setup_plot_style())
        ax_roc.plot(cache['fpr_arr'], cache['tpr_arr'], color='#F47B32', linewidth=2.0, label=f"ROC (AUC={cache['eval_roc_auc']:.3f})")
        ax_roc.plot([0, 1], [0, 1], color='#6B7280', linestyle='--', linewidth=1.2, label='Random')
        apply_axes_style(ax_roc, title=f"ROC Curve (AUC={cache['eval_roc_auc']:.3f})", xlabel="FAR", ylabel="TPR")
        ax_roc.legend(loc="lower right", facecolor='#FFFFFF', edgecolor='#E5E7EB', fontsize=7.8)
        plt.tight_layout()
        st.pyplot(fig_roc)
        plt.close(fig_roc)
