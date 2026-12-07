import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from ui_pages.shared import (
    FEATURE_PALETTE, setup_plot_style, apply_axes_style,
    render_kpi_card, render_dataframe_aligned,
    run_batch_anomaly_inference, log_activity
)


def render(ctx):
    features = ctx['features']
    scaler = ctx['scaler']
    thresh_iqr = ctx['thresh_iqr']
    thresh_opt = ctx['thresh_opt']
    active_threshold = ctx['active_threshold']
    metadata = ctx['metadata']
    interpreter = ctx['interpreter']
    input_details = ctx['input_details']
    output_details = ctx['output_details']
    df_raw = ctx['df_raw']
    df_filtered = ctx['df_filtered']
    file_name = ctx['file_name']

    st.markdown("### 🚨 Classify — Telemetry Anomaly Detection")

    cls_tab1, cls_tab2 = st.tabs(["📦 Batch Classification", "🎛️ Live Single-Sample Predictor"])

    # =====================================================================
    # TAB A: BATCH ANOMALY CLASSIFICATION
    # =====================================================================
    with cls_tab1:
        active_eval_thresh = thresh_opt

        # Compact Configuration & Action Bar
        col_tc1, col_tc2, col_tc3 = st.columns(3)
        with col_tc1:
            render_kpi_card("Active Dataset", f"{file_name}", f"Normalization: {ctx['norm_mode']}", "#F47B32")
        with col_tc2:
            render_kpi_card("Active Threshold (Max F1)", f"{thresh_opt:.5f}", f"Ref IQR: {thresh_iqr:.5f}", "#10b981")
        with col_tc3:
            rolling_win_disp = int(metadata.get('rolling_window', 3))
            render_kpi_card("MSE Smoothing Window", f"{rolling_win_disp} samples", "Rolling moving average", "#E98B4C")

        if set(st.session_state.get('selected_input_features', features)) != set(features):
            st.info(
                f"Classification uses the active trained model ({len(features)} channels). "
                f"{len(st.session_state.selected_input_features)} features selected in Dataset Analysis — retrain there or in MCU Fit to update."
            )

        col_b1, col_b2 = st.columns([3.0, 1.1])
        with col_b1:
            batch_eval_scope = st.radio(
                "Evaluation Scope:",
                options=["Active Filtered Records", "Full Dataset (All Rows)"],
                horizontal=True,
                key="cls_eval_scope",
            )
        with col_b2:
            st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
            execute_batch = st.button("▶️ Run Anomaly Detection", type="primary", width="stretch", key="cls_run_btn")

        target_eval_df = df_filtered.copy() if "Active" in batch_eval_scope else df_raw.copy()

        cache = st.session_state.get('anomaly_batch_cache')
        need_recompute = (
            execute_batch
            or (cache is not None and st.session_state.get('last_thresh') != active_eval_thresh)
        )

        if need_recompute:
            with st.spinner(f"Running vectorized Autoencoder inference on {len(target_eval_df):,} records..."):
                cache = run_batch_anomaly_inference(ctx, target_eval_df, batch_eval_scope)
                log_activity(
                    activity_type="Classification Executed",
                    dataset=file_name,
                    model_version=metadata.get('model_type', 'autoencoder'),
                    status="Completed",
                    summary=f"{cache['anomaly_count']:,} anomalies / {len(cache['res_df']):,} samples ({cache['anomaly_pct']:.2f}%)",
                    details={
                        'scope': batch_eval_scope,
                        'threshold': active_eval_thresh,
                        'anomaly_count': cache['anomaly_count'],
                        'normal_count': cache['normal_count'],
                        'anomaly_pct': cache['anomaly_pct'],
                    },
                )

        if cache is not None:
            if cache.get('dataset_name') != file_name:
                st.warning(f"Showing cached results for `{cache.get('dataset_name')}`. Click **▶️ Run Anomaly Detection** to evaluate `{file_name}`.")

            res_df = cache['res_df']
            mse_errors = cache['mse_errors']
            detected_anomalies = cache['detected_anomalies']
            anomaly_count = cache['anomaly_count']
            normal_count = cache.get('normal_count', len(res_df) - anomaly_count)
            anomaly_pct = cache['anomaly_pct']

            # Overall Classification KPIs
            k1, k2, k3, k4, k5 = st.columns(5)
            with k1:
                render_kpi_card("Total Classified", f"{len(res_df):,}", cache.get('scope_label', 'Batch'), "#F47B32")
            with k2:
                render_kpi_card("Normal Samples", f"{normal_count:,}", f"{100.0 - anomaly_pct:.2f}% healthy", "#10b981")
            with k3:
                render_kpi_card("Anomalies", f"{anomaly_count:,}", "Flagged outliers", "#C84C4C")
            with k4:
                render_kpi_card("Anomaly Rate", f"{anomaly_pct:.2f}%", "Outlier ratio", "#F47B32")
            with k5:
                render_kpi_card("Active Threshold", f"{cache['active_eval_thresh']:.5f}", f"IQR Ref: {thresh_iqr:.5f}", "#D97706")

            # Side-by-side Timeline + Feature-Level MSE
            v_col1, v_col2 = st.columns(2)
            with v_col1:
                fig_err, ax_err = plt.subplots(figsize=(6.4, 3.8), **setup_plot_style())
                sample_indices = np.arange(len(mse_errors))
                ax_err.plot(sample_indices, mse_errors, color='#F47B32', alpha=0.6, linewidth=1.0, label='Smoothed MSE')
                ax_err.scatter(sample_indices[detected_anomalies], mse_errors[detected_anomalies], color='#C84C4C', s=13, alpha=0.85, label=f'Anomalies ({anomaly_count:,})')
                ax_err.axhline(cache['active_eval_thresh'], color='#D97706', linestyle='--', linewidth=1.8, label=f"Active ({cache['active_eval_thresh']:.4f})")
                ax_err.axhline(thresh_iqr, color='#6B7280', linestyle=':', linewidth=1.4, label=f"IQR Ref ({thresh_iqr:.4f})")
                apply_axes_style(ax_err, title="Anomaly Timeline (Reconstruction MSE)", xlabel="Sample Index", ylabel="MSE (log)")
                ax_err.set_yscale('log')
                ax_err.legend(loc="upper right", facecolor='#FFFFFF', edgecolor='#E5E7EB', fontsize=7.8)
                plt.tight_layout()
                st.pyplot(fig_err)
                plt.close(fig_err)

            with v_col2:
                per_feat_all = cache.get('per_feat_mse_all')
                per_feat_anom = cache.get('per_feat_mse_anom')
                if per_feat_all is not None and len(per_feat_all) == len(features):
                    fig_fb, ax_fb = plt.subplots(figsize=(6.4, 3.8), **setup_plot_style())
                    y_pos = np.arange(len(features))
                    ax_fb.barh(y_pos - 0.18, per_feat_all, height=0.35, color='#F5B27F', label='All Samples')
                    ax_fb.barh(y_pos + 0.18, per_feat_anom, height=0.35, color='#F47B32', label='Anomalies')
                    ax_fb.set_yticks(y_pos)
                    ax_fb.set_yticklabels(features, fontsize=7.8)
                    apply_axes_style(ax_fb, title="Feature-Level Mean Squared Error", xlabel="MSE")
                    ax_fb.legend(loc="lower right", facecolor='#FFFFFF', edgecolor='#E5E7EB', fontsize=7.8)
                    plt.tight_layout()
                    st.pyplot(fig_fb)
                    plt.close(fig_fb)

            # Detailed Classification Audit Table & Export
            hdr_f1, hdr_f2 = st.columns([2.6, 1.2])
            with hdr_f1:
                filter_table = st.radio(
                    "Detailed Classification Results:",
                    options=["All Samples", "Anomalies Only (⚠️)", "Normal Only (✅)"],
                    horizontal=True,
                    key="cls_filter_table",
                )
            if filter_table == "Anomalies Only (⚠️)":
                display_df = res_df[res_df['Anomaly_Status'] == "⚠️ ANOMALY"]
            elif filter_table == "Normal Only (✅)":
                display_df = res_df[res_df['Anomaly_Status'] == "✅ NORMAL"]
            else:
                display_df = res_df

            view_order = ['Anomaly_Status', 'Reconstruction_MSE', 'Threshold', 'Anomaly_Score'] + [f for f in features if f in display_df.columns][:8]
            with hdr_f2:
                st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
                csv_download = display_df[view_order].to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Audit CSV",
                    data=csv_download,
                    file_name="telemetry_anomaly_audit_table.csv",
                    mime="text/csv",
                    width="stretch",
                    key="cls_dl_csv",
                )

            col_cfg = {
                "Anomaly_Status": st.column_config.TextColumn("Status", width="small"),
                "Reconstruction_MSE": st.column_config.NumberColumn("MSE", format="%.5f"),
                "Threshold": st.column_config.NumberColumn("Threshold", format="%.5f"),
                "Anomaly_Score": st.column_config.NumberColumn("Score (x)", format="%.2f"),
            }
            render_dataframe_aligned(display_df[view_order].head(250), column_config=col_cfg, height=300)
        else:
            st.info("Click **▶️ Run Anomaly Detection** above to classify the active telemetry dataset.")

    # =====================================================================
    # TAB B: LIVE SINGLE-SAMPLE PREDICTOR
    # =====================================================================
    with cls_tab2:
        col_sim1, col_sim2 = st.columns([1.15, 1.0])

        with col_sim1:
            st.markdown("##### 📡 Telemetry Input Channels")
            col_pre1, col_pre2 = st.columns(2)
            with col_pre1:
                if st.button("🎲 Load Random Record", width="stretch", key="live_rand_btn"):
                    rand_row = df_raw.sample(1).iloc[0]
                    for feat in features:
                        if feat in rand_row:
                            st.session_state[f'slider_{feat}'] = float(rand_row[feat])

            with col_pre2:
                if st.button("🚨 High-Anomaly Preset", width="stretch", key="live_anom_btn"):
                    for feat in features:
                        mean_val = float(scaler.mean_[features.index(feat)])
                        std_val = float(np.sqrt(scaler.var_[features.index(feat)]))
                        if 'rpm' in feat.lower() or 'speed' in feat.lower():
                            st.session_state[f'slider_{feat}'] = mean_val + 5.0 * std_val
                        elif 'current' in feat.lower():
                            st.session_state[f'slider_{feat}'] = mean_val + 4.5 * std_val
                        elif 'vibration' in feat.lower():
                            st.session_state[f'slider_{feat}'] = mean_val + 6.0 * std_val
                        else:
                            st.session_state[f'slider_{feat}'] = mean_val

            # 2-column slider grid to minimize vertical scroll
            sim_inputs = [None] * len(features)
            ranges = metadata.get('feature_ranges', {})
            sl_cols = st.columns(2)
            for idx, feat in enumerate(features):
                f_min = ranges.get(feat, {}).get('min', float(scaler.mean_[idx] - 3.0 * np.sqrt(scaler.var_[idx])))
                f_max = ranges.get(feat, {}).get('max', float(scaler.mean_[idx] + 3.0 * np.sqrt(scaler.var_[idx])))
                f_mean = ranges.get(feat, {}).get('mean', float(scaler.mean_[idx]))
                if f_min >= f_max:
                    f_min = f_mean - 10.0
                    f_max = f_mean + 10.0

                cur_val = float(np.clip(st.session_state.get(f'slider_{feat}', f_mean), f_min, f_max))
                step_val = (f_max - f_min) / 100.0 if (f_max - f_min) > 0 else 0.1
                with sl_cols[idx % 2]:
                    val = st.slider(
                        f"{feat}",
                        min_value=round(f_min, 3),
                        max_value=round(f_max, 3),
                        value=round(cur_val, 3),
                        step=round(step_val, 3) if step_val > 0.001 else 0.001,
                        key=f'slider_{feat}',
                    )
                    sim_inputs[idx] = val

        with col_sim2:
            st.markdown("##### 🎯 Real-Time Anomaly Prediction Output")
            sim_raw = np.array([sim_inputs], dtype=np.float32)
            sim_scaled = scaler.transform(sim_raw).astype(np.float32)

            interpreter.set_tensor(input_details[0]['index'], sim_scaled)
            interpreter.invoke()
            sim_reconstructed = interpreter.get_tensor(output_details[0]['index'])[0]

            per_feature_mse = (sim_scaled[0] - sim_reconstructed) ** 2
            sample_mse = float(np.mean(per_feature_mse))
            is_sample_anomaly = (sample_mse > active_threshold)
            anomaly_score = sample_mse / (active_threshold if active_threshold > 0 else 1.0)

            sk1, sk2 = st.columns(2)
            with sk1:
                if is_sample_anomaly:
                    render_kpi_card("System Health", "⚠️ ANOMALY", f"Score: {anomaly_score:.2f}x Cutoff", "#C84C4C")
                else:
                    render_kpi_card("System Health", "✅ NORMAL", f"Score: {anomaly_score:.2f}x Cutoff", "#10b981")
            with sk2:
                render_kpi_card("Reconstruction MSE", f"{sample_mse:.5f}", f"Threshold: {active_threshold:.5f}", "#F47B32")

            norm_score = min(2.5, anomaly_score)
            st.progress(min(1.0, norm_score / 2.0))
            st.caption(f"MSE: **{sample_mse:.5f}** | Threshold: **{active_threshold:.5f}** | Ratio: **{anomaly_score:.2f}x**")

            fig_feat_err, ax_feat_err = plt.subplots(figsize=(6.4, 3.6), **setup_plot_style())
            feature_color_map = {name: FEATURE_PALETTE[i % len(FEATURE_PALETTE)] for i, name in enumerate(features)}
            bar_colors = [feature_color_map.get(name, FEATURE_PALETTE[i % len(FEATURE_PALETTE)]) for i, name in enumerate(features)]
            ax_feat_err.barh(features, per_feature_mse, color=bar_colors, height=0.66, edgecolor='#FFFFFF', linewidth=0.5)
            ax_feat_err.axvline(active_threshold, color='#D97706', linestyle='--', linewidth=1.5, label='Active Threshold')
            apply_axes_style(ax_feat_err, title="Per-Channel Squared Reconstruction Error", xlabel="MSE")
            ax_feat_err.legend(loc="lower right", facecolor='#FFFFFF', edgecolor='#E5E7EB', fontsize=7.8)
            plt.tight_layout()
            st.pyplot(fig_feat_err)
            plt.close(fig_feat_err)
