import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ui_pages.shared import (
    FEATURE_PALETTE, setup_plot_style, apply_axes_style,
    render_kpi_card, render_aligned_table, render_dataframe_aligned, log_activity
)


def render(ctx):
    file_name = ctx['file_name']
    df_raw = ctx['df_raw']
    df_filtered = ctx['df_filtered']
    available_model_features = ctx['available_model_features']
    active_threshold = ctx['active_threshold']
    metadata = ctx['metadata']
    filter_step = ctx['filter_step']

    st.session_state.workflow_state['analysis'] = True
    log_activity(
        activity_type="Analysis Performed",
        dataset=file_name,
        model_version=metadata.get('model_type', 'autoencoder'),
        status="Completed",
        summary=f"Analyzed {len(df_filtered):,} records across {len(available_model_features)} telemetry channels",
        dedup_key=f"analysis_{file_name}_{filter_step}_{len(available_model_features)}",
    )

    st.markdown(f"### 📈 Telemetry Data Analysis — `{file_name}`")

    # 1. Sensor Data Overview KPIs + Inline Configuration Expander
    n_rows, n_cols = df_filtered.shape
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Filtered Records", f"{n_rows:,}", f"Original: {len(df_raw):,}", "#F47B32")
    with c2:
        render_kpi_card("Schema Columns", f"{n_cols}", "Parsed dataset fields", "#2E8B57")
    with c3:
        render_kpi_card("Active Features", f"{len(available_model_features)}", "Telemetry channels", "#E98B4C")
    with c4:
        render_kpi_card("Active Threshold", f"{active_threshold:.5f}", f"Norm: {metadata.get('norm_mode', 'regime_aware')}", "#D97706")

    with st.expander("⚙️ Analysis Configuration & Selected Channels", expanded=False):
        st.markdown(
            f"**Dataset:** `{file_name}` | **Resolution:** `{'1:1 Full' if filter_step == 1 else f'Every {filter_step} sample'}` "
            f"| **Regime Column:** `{metadata.get('regime_col', 'Throttle (%)')}`"
        )
        st.markdown("**Selected Channels:** " + ", ".join(f"`{f}`" for f in available_model_features))

    # 2. Sensor Trends (Multi-Channel Telemetry Waveform Profile)
    st.markdown("#### 📉 Sensor Trends — Multi-Channel Telemetry Waveform")
    colors_palette = FEATURE_PALETTE
    feature_color_map = {name: FEATURE_PALETTE[i % len(FEATURE_PALETTE)] for i, name in enumerate(available_model_features)}

    col_w1, col_w2 = st.columns([3.2, 1.0])
    with col_w2:
        selected_wave_features = st.multiselect(
            "Channels to Plot:",
            options=available_model_features,
            default=available_model_features[:min(12, len(available_model_features))],
            key="an_wave_feats",
        )
        max_win = max(50, min(1500, len(df_filtered)))
        sample_window = st.slider(
            "Display Window:",
            min_value=min(50, max_win),
            max_value=max_win,
            value=min(250, max_win),
            step=25,
            key="an_wave_win",
        )

    with col_w1:
        if selected_wave_features:
            fig_waves, ax_waves = plt.subplots(figsize=(11.5, 4.0), **setup_plot_style())
            plot_sub = df_filtered.head(sample_window).reset_index(drop=True)
            for idx, col_name in enumerate(selected_wave_features):
                if col_name in plot_sub.columns:
                    c_min, c_max = plot_sub[col_name].min(), plot_sub[col_name].max()
                    norm_vals = (plot_sub[col_name] - c_min) / (c_max - c_min + 1e-6)
                    ax_waves.plot(
                        plot_sub.index,
                        norm_vals,
                        label=col_name,
                        color=feature_color_map.get(col_name, colors_palette[idx % len(colors_palette)]),
                        linewidth=1.9,
                        alpha=0.95,
                    )
            apply_axes_style(
                ax_waves,
                title=f"Normalized Telemetry Signals (First {sample_window} Samples)",
                xlabel="Sample Index",
                ylabel="Normalized [0 - 1]",
            )
            ax_waves.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.20),
                facecolor='#FFFFFF',
                edgecolor='#E5E7EB',
                fontsize=8.2,
                ncol=min(4, len(selected_wave_features)),
                framealpha=1.0,
            )
            fig_waves.subplots_adjust(bottom=0.28)
            plt.tight_layout()
            st.pyplot(fig_waves)
            plt.close(fig_waves)
        else:
            st.info("Select one or more channels to render the waveform profile.")

    # 3. Feature Distribution & Cross-Sensor Correlation Heatmap (side-by-side)
    st.markdown("#### 🔥 Feature Distributions & Correlation Matrix")
    col_dist, col_corr = st.columns(2)
    with col_dist:
        if available_model_features:
            chosen_dist_feat = st.selectbox("Inspect Distribution Feature:", options=available_model_features, index=0, key="an_dist_feat")
            fig_dist, ax_dist = plt.subplots(figsize=(6.4, 3.8), **setup_plot_style())
            feat_data = df_filtered[chosen_dist_feat].dropna()
            ax_dist.hist(feat_data, bins=35, color='#F47B32', edgecolor='#FFFFFF', alpha=0.85, density=True)
            apply_axes_style(ax_dist, title=f"Distribution: {chosen_dist_feat}", xlabel=chosen_dist_feat, ylabel="Density")
            plt.tight_layout()
            st.pyplot(fig_dist)
            plt.close(fig_dist)
            s_mean, s_std, s_min, s_max = feat_data.mean(), feat_data.std(), feat_data.min(), feat_data.max()
            st.caption(f"Mean: `{s_mean:.3f}` | Std: `{s_std:.3f}` | Min: `{s_min:.3f}` | Max: `{s_max:.3f}`")

    with col_corr:
        corr_subset = available_model_features[:min(10, len(available_model_features))]
        corr_matrix = None
        if len(corr_subset) >= 2:
            corr_matrix = df_filtered[corr_subset].corr()
            fig_c, ax_c = plt.subplots(figsize=(6.4, 4.15), **setup_plot_style())
            cax = ax_c.imshow(corr_matrix.values, cmap='coolwarm', vmin=-1.0, vmax=1.0)
            cbar = fig_c.colorbar(cax, ax=ax_c, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(colors='#6B7280')
            ax_c.set_xticks(range(len(corr_subset)))
            ax_c.set_yticks(range(len(corr_subset)))
            ax_c.set_xticklabels(corr_subset, color='#252525', fontsize=7.2, rotation=40, ha='right')
            ax_c.set_yticklabels(corr_subset, color='#252525', fontsize=7.2)
            for i in range(len(corr_subset)):
                for j in range(len(corr_subset)):
                    val = corr_matrix.iloc[i, j]
                    txt_col = '#FFFFFF' if abs(val) > 0.4 else '#6B7280'
                    ax_c.text(j, i, f"{val:.2f}", ha='center', va='center', color=txt_col, fontsize=6.5, fontweight='bold')
            apply_axes_style(ax_c, title="Cross-Feature Pearson Correlation Heatmap")
            plt.tight_layout()
            st.pyplot(fig_c)
            plt.close(fig_c)

    # 4. Operating Behaviour Analysis + Results & Observations (side-by-side)
    regime_col = ctx['regime_col']
    ob_col, obs_col = st.columns([1.65, 1.0])
    with ob_col:
        if regime_col and regime_col in df_filtered.columns and available_model_features:
            st.markdown(f"#### 🧭 Operating Behaviour by `{regime_col}`")
            regime_feats = [f for f in available_model_features if f != regime_col][:5]
            if regime_feats:
                regime_summary = df_filtered.groupby(regime_col)[regime_feats].agg(['mean', 'std']).round(3)
                regime_summary.columns = [f"{col} ({stat})" for col, stat in regime_summary.columns]
                reg_tbl = regime_summary.reset_index()
                render_aligned_table(reg_tbl, max_height=240)

    with obs_col:
        st.markdown("#### 📝 Observations")
        if corr_matrix is not None and len(corr_subset) >= 2:
            cm_vals = corr_matrix.copy()
            np.fill_diagonal(cm_vals.values, 0.0)
            max_pair = cm_vals.abs().stack().idxmax()
            max_r = corr_matrix.loc[max_pair[0], max_pair[1]]
            st.info(f"**Top Linear Pair:** `{max_pair[0]}` vs `{max_pair[1]}` ($r = {max_r:.3f}$).")
        red_pct = ((len(df_raw) - len(df_filtered)) / max(1, len(df_raw))) * 100.0
        st.info(f"**Sampling:** `{len(df_filtered):,}` rows active (`{red_pct:.1f}%` downsampling reduction).")

    with st.expander("📋 Telemetry Raw Header Preview (Top 5 Rows)", expanded=False):
        render_dataframe_aligned(df_raw.head(5))
