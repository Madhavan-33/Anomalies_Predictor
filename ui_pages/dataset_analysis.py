import os
import re
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mcu_catalog_engine as mcu_engine
from ui_pages.shared import (
    setup_plot_style, apply_axes_style, render_kpi_card,
    render_aligned_table, render_dataframe_aligned, log_activity
)


def _format_size(num_bytes):
    if num_bytes is None:
        return "N/A"
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024.0:.1f} KB"
    return f"{num_bytes / (1024.0 * 1024.0):.2f} MB"


def render(ctx):
    file_name = ctx['file_name']
    file_source = ctx['file_source']
    df_raw = ctx['df_raw']
    df_filtered = ctx['df_filtered']
    numeric_dataset_cols = ctx['numeric_dataset_cols']
    all_selectable_cols = ctx['all_selectable_cols']
    available_model_features = ctx['available_model_features']
    filter_step = ctx['filter_step']

    st.markdown(f"### 📊 Dataset Analysis & Feature Configuration — `{file_name}`")

    file_size_bytes = None
    if isinstance(file_source, str) and os.path.exists(file_source):
        file_size_bytes = os.path.getsize(file_source)
    elif hasattr(file_source, 'size'):
        file_size_bytes = file_source.size

    ds_base_name = os.path.splitext(file_name)[0]
    n_rows_raw, n_cols_raw = df_raw.shape

    # 1. Dataset Metadata Overview
    d1, d2, d3, d4, d5 = st.columns(5)
    with d1:
        render_kpi_card("Dataset Name", ds_base_name, file_name, "#F47B32")
    with d2:
        render_kpi_card("Total Rows", f"{n_rows_raw:,}", f"Filtered: {len(df_filtered):,}", "#2E8B57")
    with d3:
        render_kpi_card("Columns", f"{n_cols_raw}", f"{len(numeric_dataset_cols)} num · {len(st.session_state.derived_features)} der", "#E98B4C")
    with d4:
        render_kpi_card("File Size", _format_size(file_size_bytes), f"Step 1:{filter_step}", "#D97706")
    with d5:
        render_kpi_card("INPUT / OUTPUT", f"{len(st.session_state.selected_input_features)} / {len(st.session_state.selected_output_features)}", "Configured channels", "#F5B27F")

    # 2. Dedicated Wide Dataset Preview & Values Table
    st.markdown("#### 📋 Dataset Preview & Values")
    tbl_ctrl1, tbl_ctrl2, tbl_ctrl3 = st.columns([1.4, 1.0, 1.0])
    with tbl_ctrl1:
        view_source = st.radio("Source:", ["Filtered Dataset", "Full Raw Dataset"], horizontal=True, key="ds_tbl_src")
    with tbl_ctrl2:
        row_limit = st.selectbox("Rows to Display:", options=[50, 100, 250, 500, 1000], index=1, key="ds_tbl_rows")
    with tbl_ctrl3:
        start_row = st.number_input("Start Row:", min_value=0, max_value=max(0, len(df_raw) - 1), value=0, step=50, key="ds_tbl_start")

    df_view = df_filtered if view_source == "Filtered Dataset" else df_raw
    render_dataframe_aligned(df_view.iloc[int(start_row):int(start_row) + int(row_limit)], height=280)

    # 3. Feature Configuration (INPUT / OUTPUT / DERIVED) side-by-side
    st.markdown("#### 🎛️ Feature Configuration (INPUT / OUTPUT / DERIVED)")
    fc_col1, fc_col2 = st.columns([1.15, 1.0])

    with fc_col1:
        input_choice = st.multiselect(
            "INPUT Features (Raw & Derived):",
            options=all_selectable_cols,
            default=[f for f in st.session_state.selected_input_features if f in all_selectable_cols],
            key="ds_input_select",
        )
        if input_choice != st.session_state.selected_input_features:
            st.session_state.selected_input_features = input_choice
            st.rerun()

        out_mode = st.radio(
            "OUTPUT Structure:",
            ["Autoencoder Reconstruction (Outputs = Inputs)", "Custom Output Target(s)"],
            horizontal=True,
            key="ds_out_mode",
        )
        if out_mode == "Autoencoder Reconstruction (Outputs = Inputs)":
            st.session_state.selected_output_features = list(st.session_state.selected_input_features)
        else:
            output_choice = st.multiselect(
                "OUTPUT Features:",
                options=all_selectable_cols,
                default=[f for f in st.session_state.selected_output_features if f in all_selectable_cols],
                key="ds_output_select",
            )
            if output_choice != st.session_state.selected_output_features:
                st.session_state.selected_output_features = output_choice
                st.rerun()

        in_set = set(st.session_state.selected_input_features)
        out_set = set(st.session_state.selected_output_features)
        der_set = set(st.session_state.derived_features.keys())
        role_rows = []
        for col_n in all_selectable_cols:
            tags = []
            if col_n in in_set:
                tags.append("INPUT")
            if col_n in out_set:
                tags.append("OUTPUT")
            if col_n in der_set:
                tags.append("DERIVED")
            role_rows.append({
                "Column": col_n,
                "Source": "Derived" if col_n in der_set else "Raw Dataset",
                "Role": " + ".join(tags) if tags else "Unused",
            })
        render_aligned_table(
            pd.DataFrame(role_rows),
            col_align={"Column": "left", "Source": "left", "Role": "left"},
            max_height=210,
        )

    with fc_col2:
        st.markdown("##### ✨ Derived Feature Generator (Create & Edit)")
        der_r1, der_r2 = st.columns(2)
        with der_r1:
            der_type = st.selectbox(
                "Calculation Method:",
                options=["ratio", "product", "difference", "rolling_mean", "rolling_std", "rate_of_change", "custom"],
                format_func=lambda x: {
                    "ratio": "Ratio: A / (B + ε)",
                    "product": "Product: A × B",
                    "difference": "Difference: A - B",
                    "rolling_mean": "Rolling Mean (W)",
                    "rolling_std": "Rolling Std (W)",
                    "rate_of_change": "Rate of Change: Δ A",
                    "custom": "Custom Formula",
                }[x],
                key="ds_der_type",
            )
        with der_r2:
            col_a_sel = st.selectbox("Source Column A:", options=numeric_dataset_cols, index=0, key="ds_der_col_a")

        col_b_sel = None
        param_w_sel = 50
        custom_expr_sel = ""
        der_r3, der_r4 = st.columns(2)
        with der_r3:
            if der_type in ["ratio", "product", "difference"]:
                col_b_sel = st.selectbox("Source Column B:", options=numeric_dataset_cols, index=min(1, len(numeric_dataset_cols) - 1), key="ds_der_col_b")
            elif der_type in ["rolling_mean", "rolling_std"]:
                param_w_sel = st.slider("Window W:", min_value=5, max_value=200, value=50, step=5, key="ds_der_w")
            elif der_type == "custom":
                custom_expr_sel = st.text_input(
                    "Formula:",
                    value=f"{re.sub(r'[^a-zA-Z0-9_]', '_', col_a_sel)} * 1.5",
                    key="ds_der_expr",
                )
        with der_r4:
            default_name_s = f"{col_a_sel[:5]}_{der_type}_{col_b_sel[:5] if col_b_sel else param_w_sel}"
            name_input_s = st.text_input("Feature Name:", value=default_name_s, key="ds_der_name")

        if st.button("➕ Add / Update Derived Feature", type="primary", width="stretch", key="ds_btn_add_der"):
            if name_input_s:
                st.session_state.derived_features[name_input_s] = {
                    'type': der_type,
                    'col_a': col_a_sel,
                    'col_b': col_b_sel,
                    'param': param_w_sel,
                    'formula': custom_expr_sel,
                }
                if name_input_s not in st.session_state.selected_input_features:
                    st.session_state.selected_input_features.append(name_input_s)
                log_activity(
                    activity_type="Derived Feature Configured",
                    dataset=file_name,
                    status="Updated",
                    summary=f"Configured derived feature '{name_input_s}' ({der_type})",
                )
                st.rerun()

        if st.session_state.derived_features:
            for d_k in list(st.session_state.derived_features.keys()):
                d_cfg = st.session_state.derived_features[d_k]
                c_dk1, c_dk2, c_dk3 = st.columns([2.6, 0.85, 0.65])
                with c_dk1:
                    st.code(f"{d_k} [{d_cfg['type']}] ← {d_cfg.get('col_a')}", language="text")
                with c_dk2:
                    if st.button("✏️ Edit", key=f"ds_edit_{d_k}", width="stretch"):
                        st.session_state['ds_der_name'] = d_k
                        st.session_state['ds_der_type'] = d_cfg.get('type', 'ratio')
                        if d_cfg.get('col_a') in numeric_dataset_cols:
                            st.session_state['ds_der_col_a'] = d_cfg.get('col_a')
                        if d_cfg.get('col_b') in numeric_dataset_cols:
                            st.session_state['ds_der_col_b'] = d_cfg.get('col_b')
                        st.session_state['ds_der_w'] = int(d_cfg.get('param', 50))
                        st.session_state['ds_der_expr'] = d_cfg.get('formula', '')
                        st.rerun()
                with c_dk3:
                    if st.button("🗑️", key=f"ds_del_{d_k}", width="stretch"):
                        del st.session_state.derived_features[d_k]
                        if d_k in st.session_state.selected_input_features:
                            st.session_state.selected_input_features.remove(d_k)
                        if d_k in st.session_state.selected_output_features:
                            st.session_state.selected_output_features.remove(d_k)
                        st.rerun()

    with st.expander("🛠️ Retrain Anomaly Model with Active Feature Configuration", expanded=False):
        rt1, rt2, rt3 = st.columns([1.4, 1.2, 1.2])
        with rt1:
            ds_norm_mode = st.selectbox(
                "Drift Handling:",
                options=["regime_aware", "rolling", "global"],
                format_func=lambda x: "Regime-Aware (Throttle)" if x == "regime_aware" else ("Rolling Detrending" if x == "rolling" else "Global Scaler"),
                key="ds_retrain_norm",
            )
        with rt2:
            st.markdown("<div style='height: 22px;'></div>", unsafe_allow_html=True)
            ds_nominal_only = st.checkbox("Train on Nominal Data Only", value=True, key="ds_retrain_nom")
        with rt3:
            st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
            if st.button("🛠️ Retrain Anomaly Model", type="primary", width="stretch", key="ds_retrain_btn"):
                with st.spinner("Retraining Anomaly Detection model with configured columns..."):
                    res_tr = mcu_engine.train_and_quantize_columns(
                        df=df_raw,
                        input_features=st.session_state.selected_input_features,
                        output_features=st.session_state.selected_output_features,
                        epochs=25, batch_size=64, lr=0.003, iqr_k=1.5,
                        norm_mode=ds_norm_mode, train_nominal_only=ds_nominal_only,
                    )
                    st.cache_resource.clear()
                    log_activity(
                        activity_type="Model Retrained",
                        dataset=file_name,
                        model_version="autoencoder_dynamic_columns",
                        status="Completed",
                        summary=f"Trained {res_tr['num_inputs']} inputs → {res_tr['exact_tflite_bytes']:,} B TFLite",
                    )
                    st.success("✅ Model retrained & re-exported successfully!")
                    st.rerun()

    # 4. Dataset Exploration Tabs
    st.markdown("#### 🔬 Dataset Exploration & Quality Diagnostics")
    exp_tab1, exp_tab2, exp_tab3 = st.tabs([
        "📏 Feature Statistics",
        "🩺 Missing Values & Data Quality",
        "📊 Distributions & Correlation"
    ])

    with exp_tab1:
        stat_cols = [c for c in all_selectable_cols if c in df_filtered.columns]
        if stat_cols:
            desc_df = df_filtered[stat_cols].describe().T[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']].round(3).reset_index()
            desc_df = desc_df.rename(columns={'index': 'Feature'})
            desc_df['count'] = desc_df['count'].astype(int)
            render_aligned_table(desc_df, col_align={'Feature': 'left'}, max_height=300)

    with exp_tab2:
        dup_rows = int(df_raw.duplicated().sum())
        total_missing = int(df_raw.isna().sum().sum())
        q1, q2, q3 = st.columns(3)
        with q1:
            render_kpi_card("Missing Cells", f"{total_missing:,}", f"Across {n_rows_raw * n_cols_raw:,} cells", "#10b981" if total_missing == 0 else "#f59e0b")
        with q2:
            render_kpi_card("Duplicate Rows", f"{dup_rows:,}", "Exact duplicates", "#10b981" if dup_rows == 0 else "#f59e0b")
        with q3:
            render_kpi_card("Numeric Channels", f"{len(numeric_dataset_cols)}", "Active numeric pool", "#F47B32")

        qual_rows = []
        for c in df_raw.columns:
            miss_c = int(df_raw[c].isna().sum())
            miss_pct = (miss_c / max(1, len(df_raw))) * 100.0
            qual_rows.append({
                "Column": c,
                "Dtype": str(df_raw[c].dtype),
                "Missing": miss_c,
                "Missing %": round(miss_pct, 2),
                "Unique": int(df_raw[c].nunique(dropna=True)),
            })
        render_aligned_table(
            pd.DataFrame(qual_rows),
            col_align={"Column": "left", "Dtype": "center", "Missing": "right", "Missing %": "right", "Unique": "right"},
            max_height=280,
        )

    with exp_tab3:
        ec1, ec2 = st.columns(2)
        with ec1:
            if available_model_features:
                ds_dist_feat = st.selectbox("Distribution Feature:", options=available_model_features, key="ds_dist_feat")
                fig_d, ax_d = plt.subplots(figsize=(6.4, 3.7), **setup_plot_style())
                vals = df_filtered[ds_dist_feat].dropna()
                ax_d.hist(vals, bins=35, color='#F47B32', edgecolor='#FFFFFF', alpha=0.85, density=True)
                apply_axes_style(ax_d, title=f"Distribution: {ds_dist_feat}", xlabel=ds_dist_feat, ylabel="Density")
                plt.tight_layout()
                st.pyplot(fig_d)
                plt.close(fig_d)
        with ec2:
            corr_sub = available_model_features[:min(10, len(available_model_features))]
            if len(corr_sub) >= 2:
                corr_m = df_filtered[corr_sub].corr()
                fig_cm, ax_cm = plt.subplots(figsize=(6.4, 4.05), **setup_plot_style())
                cax = ax_cm.imshow(corr_m.values, cmap='coolwarm', vmin=-1.0, vmax=1.0)
                fig_cm.colorbar(cax, ax=ax_cm, fraction=0.046, pad=0.04)
                ax_cm.set_xticks(range(len(corr_sub)))
                ax_cm.set_yticks(range(len(corr_sub)))
                ax_cm.set_xticklabels(corr_sub, color='#252525', fontsize=7.2, rotation=40, ha='right')
                ax_cm.set_yticklabels(corr_sub, color='#252525', fontsize=7.2)
                apply_axes_style(ax_cm, title="Pearson Correlation Matrix")
                plt.tight_layout()
                st.pyplot(fig_cm)
                plt.close(fig_cm)
