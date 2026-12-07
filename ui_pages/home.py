import os
import html
import streamlit as st
import pandas as pd
import mcu_catalog_engine as mcu_engine
from ui_pages.shared import (
    render_kpi_card, render_html, load_active_mcu_catalog,
    find_board_image, render_board_image_html,
    get_board_manufacturer, get_board_attribution
)


def render(ctx):
    st.markdown("### 🏠 Home — Hardware Board Inventory & Platform Overview")
    st.caption("Overview of target MCU hardware inventory, active telemetry dataset, automated compatibility summary, and recent session activity.")

    active_catalog = load_active_mcu_catalog()
    features = ctx['features']
    num_in = max(1, len(features))
    num_out = num_in
    raw_in_count = sum(1 for c in features if c not in st.session_state.get('derived_features', {}))

    exact_bytes = os.path.getsize("anomaly_model.tflite") if os.path.exists("anomaly_model.tflite") else None
    exact_arena = 12288 if exact_bytes is not None else None

    if len(active_catalog) > 0:
        df_ranked = mcu_engine.rank_mcu_boards(
            catalog_df=active_catalog,
            num_inputs=num_in,
            num_outputs=num_out,
            num_raw_analog_inputs=raw_in_count,
            window_size=50,
            exact_tflite_bytes=exact_bytes,
            exact_tensor_arena_bytes=exact_arena,
            safety_margin_pct=0.20,
        )
        total_boards = len(active_catalog)
        evaluated_boards = len(df_ranked)
        compat_count = int((df_ranked['fit_status'] == 'COMFORTABLE FIT').sum())
        cond_count = int((df_ranked['fit_status'] == 'TIGHT FIT').sum())
        incompat_count = int((df_ranked['fit_status'] == 'EXCEEDS MEMORY').sum())
        fit_lookup = df_ranked.set_index('board_id').to_dict(orient='index')
    else:
        total_boards = evaluated_boards = compat_count = cond_count = incompat_count = 0
        fit_lookup = {}

    # 1. Five Summary Metric Cards aligned in one consistent row
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Total Boards", f"{total_boards}", "Catalog + custom", "#F47B32")
    with k2:
        render_kpi_card("Boards Evaluated", f"{evaluated_boards}", f"{num_in} active features", "#E98B4C")
    with k3:
        render_kpi_card("Compatible", f"{compat_count}", "Comfortable Fit", "#10b981")
    with k4:
        render_kpi_card("Conditional", f"{cond_count}", "Tight Fit (<20% margin)", "#f59e0b")
    with k5:
        render_kpi_card("Incompatible", f"{incompat_count}", "Exceeds Memory", "#C84C4C")

    # 2. Equal-Height 3-Column Snapshot: Active Dataset | Latest Classification | Recent Activity
    ov_col1, ov_col2, ov_col3 = st.columns(3)

    with ov_col1:
        df_raw = ctx['df_raw']
        df_filtered = ctx['df_filtered']
        hist = st.session_state.get('activity_history', [])
        recent_ds = []
        for h in hist:
            ds = h.get('dataset')
            if ds and ds != '-' and ds not in recent_ds:
                recent_ds.append(ds)
        recent_ds_txt = ", ".join(recent_ds[:3]) if recent_ds else ctx['file_name']
        render_html(f"""
        <div class="eng-card eng-card-eq">
            <div style="font-weight:800; font-size:12.5px; color:#C65C1B; margin-bottom:6px;">📂 ACTIVE TELEMETRY DATASET</div>
            <div class="board-spec-row"><span class="board-spec-k">File</span><span class="board-spec-v">{html.escape(ctx['file_name'])}</span></div>
            <div class="board-spec-row"><span class="board-spec-k">Rows (Filtered / Raw)</span><span class="board-spec-v">{len(df_filtered):,} / {len(df_raw):,}</span></div>
            <div class="board-spec-row"><span class="board-spec-k">Schema / Active</span><span class="board-spec-v">{df_raw.shape[1]} cols · {len(features)} ch</span></div>
            <div class="board-spec-row"><span class="board-spec-k">Recent</span><span class="board-spec-v" style="font-family:Inter,sans-serif;">{html.escape(recent_ds_txt)}</span></div>
        </div>
        """)

    with ov_col2:
        batch_cache = st.session_state.get('anomaly_batch_cache')
        if batch_cache:
            tot_r = len(batch_cache['res_df'])
            anom_c = batch_cache['anomaly_count']
            norm_c = tot_r - anom_c
            render_html(f"""
            <div class="eng-card eng-card-eq">
                <div style="font-weight:800; font-size:12.5px; color:#C65C1B; margin-bottom:6px;">🚨 LATEST CLASSIFICATION</div>
                <div class="board-spec-row"><span class="board-spec-k">Dataset</span><span class="board-spec-v">{html.escape(str(batch_cache.get('dataset_name', ctx['file_name'])))}</span></div>
                <div class="board-spec-row"><span class="board-spec-k">Normal / Anomaly</span><span class="board-spec-v">{norm_c:,} / {anom_c:,}</span></div>
                <div class="board-spec-row"><span class="board-spec-k">Anomaly Rate</span><span class="board-spec-v">{batch_cache['anomaly_pct']:.2f}%</span></div>
                <div class="board-spec-row"><span class="board-spec-k">F1 / ROC AUC</span><span class="board-spec-v">{batch_cache['f1_active']:.3f} / {batch_cache['eval_roc_auc']:.3f}</span></div>
            </div>
            """)
        else:
            render_html("""
            <div class="eng-card eng-card-eq">
                <div style="font-weight:800; font-size:12.5px; color:#C65C1B; margin-bottom:6px;">🚨 LATEST CLASSIFICATION</div>
                <div style="font-size:12.5px; color:#68717B; padding:18px 0;">
                    No batch classification run in this session yet. Open <b>Classify</b> to evaluate telemetry records.
                </div>
            </div>
            """)

    with ov_col3:
        if hist:
            rows_act = "".join(
                f"<div class='board-spec-row'><span class='board-spec-k'>{html.escape(h['activity_type'])}</span>"
                f"<span class='board-spec-v' style='font-family:Inter,sans-serif; font-weight:600;'>{html.escape(h['timestamp'].split(' ')[1])} · {html.escape(h['status'])}</span></div>"
                for h in hist[:4]
            )
            render_html(f"""
            <div class="eng-card eng-card-eq">
                <div style="font-weight:800; font-size:12.5px; color:#C65C1B; margin-bottom:6px;">🕒 RECENT SESSION ACTIVITY</div>
                {rows_act}
            </div>
            """)
        else:
            render_html("""
            <div class="eng-card eng-card-eq">
                <div style="font-weight:800; font-size:12.5px; color:#C65C1B; margin-bottom:6px;">🕒 RECENT SESSION ACTIVITY</div>
                <div style="font-size:12.5px; color:#68717B; padding:18px 0;">
                    Session events will appear here as actions run.
                </div>
            </div>
            """)

    # 3. Visual Board Inventory Grid (Consistent image box + Manufacturer + Specs)
    st.markdown(f"#### 🧩 Microcontroller Board Inventory ({total_boards} Boards)")

    if total_boards == 0:
        st.warning("No boards found in catalog.")
        return

    def _go_mcu_fit(board_name_target):
        st.session_state.selected_board_name = board_name_target
        st.session_state.active_page = "mcu_fit"

    cols_per_row = 3
    rows_list = [active_catalog.iloc[i:i + cols_per_row] for i in range(0, len(active_catalog), cols_per_row)]

    for row_chunk in rows_list:
        cols = st.columns(cols_per_row)
        for col_idx, (_, b_row) in enumerate(row_chunk.iterrows()):
            with cols[col_idx]:
                b_id = b_row['Board_ID']
                b_name = b_row['Board_Name']
                b_fam = b_row['Family']
                mfg = get_board_manufacturer(b_id, b_name, b_fam)
                attrib = get_board_attribution(b_id)
                fit_info = fit_lookup.get(b_id, {})
                fit_badge = fit_info.get('status_badge', 'Evaluated')
                img_path = find_board_image(b_id, b_name)
                img_box_html = render_board_image_html(b_id, b_name, b_fam)

                render_html(f"""
                <div class="board-card">
                    {img_box_html}
                    <div class="board-card-title" title="{html.escape(str(b_name))}">{html.escape(str(b_name))}</div>
                    <div class="board-card-sub">{html.escape(str(mfg))} · {html.escape(str(b_row['MCU_Part_Number']))}</div>
                    <div style="margin-bottom:6px; font-size:11.5px; font-weight:700;">{html.escape(str(fit_badge))}</div>
                    <div class="board-spec-row"><span class="board-spec-k">Architecture</span><span class="board-spec-v">{html.escape(str(b_row['Core_Architecture']))}</span></div>
                    <div class="board-spec-row"><span class="board-spec-k">CPU Frequency</span><span class="board-spec-v">{b_row['Clock_MHz']:.0f} MHz</span></div>
                    <div class="board-spec-row"><span class="board-spec-k">Flash (Usable / Total)</span><span class="board-spec-v">{b_row['Usable_Flash_KB']:.0f} / {b_row['Total_Flash_KB']:.0f} KB</span></div>
                    <div class="board-spec-row"><span class="board-spec-k">SRAM (Usable / Total)</span><span class="board-spec-v">{b_row['Usable_SRAM_KB']:.0f} / {b_row['Total_SRAM_KB']:.0f} KB</span></div>
                    <div class="board-spec-row"><span class="board-spec-k">ADC</span><span class="board-spec-v">{int(b_row['ADC_Resolution_Bits'])}-bit · {int(b_row['Max_ADC_Channels'])} ch</span></div>
                </div>
                """)

                if img_path is not None:
                    b_col1, b_col2, b_col3 = st.columns([1.0, 1.0, 0.9])
                    with b_col1:
                        st.button(
                            "⚙️ MCU Fit",
                            key=f"home_fit_{b_id}",
                            width="stretch",
                            on_click=_go_mcu_fit,
                            args=(b_name,),
                        )
                    with b_col2:
                        with open(img_path, "rb") as f_img:
                            st.download_button(
                                "📥 Image",
                                data=f_img.read(),
                                file_name=os.path.basename(img_path),
                                key=f"home_dl_img_{b_id}",
                                width="stretch",
                            )
                    with b_col3:
                        with st.expander("Specs", expanded=False):
                            st.markdown(f"- **Board ID:** `{b_id}` (`{b_fam}`)")
                            st.markdown(f"- **FPU/DSP:** {b_row['Core_FPU_DSP_Notes']}")
                            st.markdown(f"- **Overheads:** `{b_row['Reserved_Flash_Overhead_KB']:.0f} KB` Flash / `{b_row['Reserved_SRAM_Overhead_KB']:.0f} KB` SRAM")
                            st.markdown(f"- **Interfaces:** `{b_row['Supported_Interfaces']}`")
                            st.markdown(f"- **Use Case:** {b_row['Recommended_Use_Case']}")
                            if attrib:
                                st.caption(attrib)
                else:
                    b_col1, b_col2 = st.columns([1.2, 1.0])
                    with b_col1:
                        st.button(
                            "⚙️ MCU Fit",
                            key=f"home_fit_{b_id}",
                            width="stretch",
                            on_click=_go_mcu_fit,
                            args=(b_name,),
                        )
                    with b_col2:
                        with st.expander("Specs", expanded=False):
                            st.markdown(f"- **Board ID:** `{b_id}` (`{b_fam}`)")
                            st.markdown(f"- **FPU/DSP:** {b_row['Core_FPU_DSP_Notes']}")
                            st.markdown(f"- **Overheads:** `{b_row['Reserved_Flash_Overhead_KB']:.0f} KB` Flash / `{b_row['Reserved_SRAM_Overhead_KB']:.0f} KB` SRAM")
                            st.markdown(f"- **Interfaces:** `{b_row['Supported_Interfaces']}`")
                            st.markdown(f"- **Use Case:** {b_row['Recommended_Use_Case']}")
                            st.caption("No verified photo available for custom template.")
        st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
