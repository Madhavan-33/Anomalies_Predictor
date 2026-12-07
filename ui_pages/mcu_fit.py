import os
import re
import time
import streamlit as st
import pandas as pd
import mcu_catalog_engine as mcu_engine
from ui_pages.shared import (
    HAS_PYSERIAL, HAS_EXPORTER, render_kpi_card,
    render_aligned_table, render_html, load_active_mcu_catalog,
    get_board_manufacturer, log_activity
)

if HAS_PYSERIAL:
    import serial
    import serial.tools.list_ports

if HAS_EXPORTER:
    from mcu_exporter import create_mcu_deployment_zip


def _build_fit_explanation_and_recommendations(board_fit, safety_margin_val, win_size_val, raw_in_count):
    """Derives clear WHY/HOW explanations and actionable recommendations purely from board_fit metrics."""
    tight_pct = (1.0 - safety_margin_val) * 100.0
    flash_pct = board_fit['flash_usage_pct_usable']
    sram_pct = board_fit['sram_usage_pct_usable']
    core_str = f"{board_fit['core_arch']} {board_fit['fpu_notes']}".lower()

    checks = []
    if flash_pct > 100.0:
        checks.append(f"❌ **Flash Constraint Failed:** Model Flash (`{board_fit['model_flash_kb']:.2f} KB`) exceeds usable Flash (`{board_fit['usable_flash_kb']:.1f} KB`, `{flash_pct:.1f}%`).")
    elif flash_pct > tight_pct:
        checks.append(f"🟡 **Flash Headroom Tight:** Model Flash uses `{flash_pct:.1f}%` of usable Flash (`{board_fit['usable_flash_kb']:.1f} KB`), exceeding the `{tight_pct:.0f}%` safe limit.")
    else:
        checks.append(f"✅ **Flash Satisfied:** Model Flash (`{board_fit['model_flash_kb']:.2f} KB`) uses `{flash_pct:.1f}%` of usable Flash (`{board_fit['usable_flash_kb']:.1f} KB`), leaving `{board_fit['remaining_usable_flash_kb']:.1f} KB` free.")

    if sram_pct > 100.0:
        checks.append(f"❌ **SRAM Constraint Failed:** Arena (`{board_fit['tensor_arena_kb']:.1f} KB`) + Window Buffer (`{board_fit['input_window_buffer_kb']:.2f} KB`) = `{board_fit['total_model_sram_kb']:.2f} KB` exceeds usable SRAM (`{board_fit['usable_sram_kb']:.1f} KB`, `{sram_pct:.1f}%`).")
    elif sram_pct > tight_pct:
        checks.append(f"🟡 **SRAM Headroom Tight:** Total model SRAM (`{board_fit['total_model_sram_kb']:.2f} KB`) uses `{sram_pct:.1f}%` of usable SRAM (`{board_fit['usable_sram_kb']:.1f} KB`), leaving only `{board_fit['remaining_usable_sram_kb']:.1f} KB`.")
    else:
        checks.append(f"✅ **SRAM Satisfied:** Total model SRAM (`{board_fit['total_model_sram_kb']:.2f} KB`) uses `{sram_pct:.1f}%` of usable SRAM (`{board_fit['usable_sram_kb']:.1f} KB`), leaving `{board_fit['remaining_usable_sram_kb']:.1f} KB` free.")

    if board_fit['adc_ok']:
        checks.append(f"✅ **ADC Channels Satisfied:** `{raw_in_count}` raw sensor channels fit within `{board_fit['max_adc_channels']}` available ADC channels ({int(board_fit['adc_channels_required'])}/{board_fit['max_adc_channels']}).")
    else:
        checks.append(f"⚠️ **ADC Channels Exceeded:** `{raw_in_count}` raw sensor channels exceed board maximum of `{board_fit['max_adc_channels']}` ADC channels.")

    if "no hardware fpu" in core_str or "cortex-m3" in core_str or "cortex-m0" in core_str:
        checks.append(f"ℹ️ **Compute Note:** `{board_fit['core_arch']}` lacks hardware FPU/DSP SIMD (`{board_fit['estimated_latency_ms']:.3f} ms` estimated latency).")
    else:
        checks.append(f"✅ **Compute Acceleration:** Hardware FPU/SIMD detected (`{board_fit['core_arch']}`, `{board_fit['clock_mhz']:.0f} MHz`, `{board_fit['estimated_latency_ms']:.3f} ms` est. latency).")

    recs = []
    if sram_pct > tight_pct:
        recs.append(f"Reduce **Sliding Window** below `W={win_size_val}` samples (currently `{board_fit['input_window_buffer_kb']:.2f} KB` SRAM) or drop unused derived features in **Dataset Analysis**.")
    if flash_pct > tight_pct:
        recs.append("Keep INT8 quantized TFLite FlatBuffer and prune redundant input channels in **Dataset Analysis**.")
    if not board_fit['adc_ok']:
        recs.append(f"Use external SPI/I2C sensor multiplexing or reduce raw analog inputs from `{raw_in_count}` to `≤ {board_fit['max_adc_channels']}`.")
    if "no hardware fpu" in core_str or "cortex-m3" in core_str or "cortex-m0" in core_str:
        recs.append("Use full INT8 quantization on target firmware to avoid software floating-point emulation.")
    if board_fit['fit_status'] == "COMFORTABLE FIT" and board_fit['adc_ok'] and not recs:
        recs.append("Hardware margins are healthy across Flash, SRAM, and ADC. Proceed directly to **Edge Deployment & Firmware Export** below.")

    return checks, recs


def render(ctx):
    features = ctx['features']
    df_raw = ctx['df_raw']
    file_name = ctx['file_name']
    metadata = ctx['metadata']

    st.markdown("### ⚙️ MCU Fit — Board Compatibility, Resource Analysis & Ranking")

    active_catalog = load_active_mcu_catalog()

    with st.expander("📁 Upload Updated Catalog (.xlsx) or Manage Catalog Data", expanded=False):
        uploaded_cat = st.file_uploader("Upload Updated MCU Catalog (.xlsx):", type=["xlsx"], key="mcu_catalog_uploader")
        if uploaded_cat is not None:
            try:
                new_cat = mcu_engine.load_mcu_catalog(uploaded_cat, sheet_name="MCU_Specs")
                st.session_state.mcu_catalog_df = new_cat
                st.success(f"✅ Loaded {len(new_cat)} boards from uploaded catalog!")
                st.rerun()
            except Exception as e:
                st.error(f"Failed to load catalog: {e}")
        st.caption(f"Current Catalog: `{len(active_catalog)}` boards loaded from `MCU_Specs`.")

    # 1. BOARD SELECTION + HARDWARE PARAMETERS
    st.markdown("#### 🎯 1. Target MCU Board Selection")
    col_cfg1, col_cfg2 = st.columns([1.35, 1.0])

    with col_cfg1:
        board_mode = st.radio("Hardware Source:", ["Select from Built-in Catalog", "Enter Custom Board Specs"], horizontal=True, key="mcu_hw_source")

        board_names = list(active_catalog['Board_Name'].values)
        if not board_names:
            st.error("No MCU boards available in catalog.")
            return

        if 'selected_board_name' not in st.session_state or st.session_state.selected_board_name not in board_names:
            st.session_state.selected_board_name = "STM32H563 Nucleo-144" if "STM32H563 Nucleo-144" in board_names else board_names[0]

        if board_mode == "Select from Built-in Catalog":
            selected_board_idx = board_names.index(st.session_state.selected_board_name) if st.session_state.selected_board_name in board_names else 0
            cur_board_name = st.selectbox(
                "Target Microcontroller Board:",
                options=board_names,
                index=selected_board_idx,
                format_func=lambda x: f"{x} ({active_catalog[active_catalog['Board_Name']==x]['MCU_Part_Number'].values[0]} - {active_catalog[active_catalog['Board_Name']==x]['Family'].values[0]})",
                key="mcu_board_select",
            )
            st.session_state.selected_board_name = cur_board_name
            target_board_row = active_catalog[active_catalog['Board_Name'] == cur_board_name].iloc[0]
        else:
            cb1, cb2 = st.columns(2)
            with cb1:
                c_name = st.text_input("Board Name:", value="Custom Cortex-M Prototype", key="cb_name")
                c_part = st.text_input("Part Number:", value="STM32-CUSTOM", key="cb_part")
                c_fam = st.text_input("Family:", value="Custom STM32", key="cb_fam")
                c_core = st.selectbox("Core Architecture:", ["ARM Cortex-M4F", "ARM Cortex-M7", "ARM Cortex-M33", "Dual-Core Xtensa LX6", "Dual-Core Xtensa LX7", "ARM Cortex-M3"], index=2, key="cb_core")
                c_fpu = st.text_input("FPU/DSP Notes:", value="Hardware FPU, DSP SIMD instructions", key="cb_fpu")
                c_clock = st.number_input("Clock (MHz):", min_value=10.0, max_value=1200.0, value=200.0, step=10.0, key="cb_clock")
            with cb2:
                c_flash = st.number_input("Total Flash (KB):", min_value=16.0, max_value=32768.0, value=1024.0, step=64.0, key="cb_flash")
                c_sram = st.number_input("Total SRAM (KB):", min_value=8.0, max_value=8192.0, value=256.0, step=16.0, key="cb_sram")
                c_ovh_flash = st.number_input("Reserved Flash Overhead (KB):", min_value=0.0, max_value=c_flash - 4.0, value=100.0, step=10.0, key="cb_ovh_flash")
                c_ovh_sram = st.number_input("Reserved SRAM Overhead (KB):", min_value=0.0, max_value=c_sram - 4.0, value=24.0, step=4.0, key="cb_ovh_sram")
                c_adc_ch = st.number_input("Max ADC Channels:", min_value=1, max_value=64, value=16, key="cb_adc_ch")
                c_adc_res = st.selectbox("ADC Resolution (Bits):", [10, 12, 14, 16], index=1, key="cb_adc_res")

            c_usable_flash = max(0.0, c_flash - c_ovh_flash)
            c_usable_sram = max(0.0, c_sram - c_ovh_sram)
            st.caption(f"Usable Flash: `{c_usable_flash:.1f} KB` | Usable SRAM: `{c_usable_sram:.1f} KB`")

            custom_rec = mcu_engine.create_custom_mcu_record(
                board_id=f"MCU-CUST-{len(st.session_state.custom_boards_list)+1}",
                board_name=c_name, part_number=c_part, family=c_fam, core_arch=c_core,
                fpu_dsp_notes=c_fpu, clock_mhz=c_clock, total_flash_kb=c_flash,
                total_sram_kb=c_sram, reserved_flash_kb=c_ovh_flash, reserved_sram_kb=c_ovh_sram,
                adc_resolution_bits=c_adc_res, max_adc_channels=c_adc_ch,
                supported_interfaces="UART, SPI, I2C, CAN", recommended_use_case="User custom prototype",
            )
            if st.button("💾 Save as Target Board & Add to Catalog", width="stretch", key="mcu_save_custom"):
                st.session_state.custom_boards_list.append(custom_rec)
                st.session_state.selected_board_name = c_name
                log_activity(
                    activity_type="Custom Board Added",
                    board=c_name,
                    status="Saved",
                    summary=f"Added {c_name} ({c_usable_flash:.0f}KB Flash / {c_usable_sram:.0f}KB SRAM)",
                )
                st.rerun()
            target_board_row = pd.Series(custom_rec)

    with col_cfg2:
        hw_s1, hw_s2 = st.columns(2)
        with hw_s1:
            win_size_val = st.slider("Sliding Window (W):", min_value=5, max_value=150, value=50, step=5, key="mcu_win_slider")
        with hw_s2:
            safety_margin_val = st.slider("Safety Margin:", min_value=0.05, max_value=0.40, value=0.20, step=0.05, format="%.2f", key="mcu_safety_slider")
        active_inputs_fit = list(st.session_state.get('selected_input_features', features)) or list(features)
        active_outputs_fit = list(st.session_state.get('selected_output_features', active_inputs_fit)) or list(active_inputs_fit)
        st.info(f"**Active Model Bound Automatically:** `{len(features)}` channels (`{metadata.get('model_type', 'Autoencoder')}`). Feature edits are managed in **Dataset Analysis**.")

    num_in = max(1, len(active_inputs_fit))
    num_out = max(1, len(active_outputs_fit))
    raw_in_count = sum(1 for c in active_inputs_fit if c not in st.session_state.derived_features)

    exact_bytes = None
    exact_arena = None
    if os.path.exists("anomaly_model.tflite") and len(features) == num_in and set(features) == set(active_inputs_fit):
        exact_bytes = os.path.getsize("anomaly_model.tflite")
        exact_arena = 12288

    board_fit = mcu_engine.evaluate_board_fit(
        board_row=target_board_row,
        num_inputs=num_in,
        num_outputs=num_out,
        num_raw_analog_inputs=raw_in_count,
        window_size=win_size_val,
        exact_tflite_bytes=exact_bytes,
        exact_tensor_arena_bytes=exact_arena,
        safety_margin_pct=safety_margin_val,
    )

    st.session_state.workflow_state['mcu_fit'] = True
    log_activity(
        activity_type="MCU Fit Evaluation",
        dataset=file_name,
        board=board_fit['board_name'],
        model_version=metadata.get('model_type', 'autoencoder'),
        status=board_fit['fit_status'],
        summary=f"Flash {board_fit['flash_usage_pct_usable']:.1f}% | SRAM {board_fit['sram_usage_pct_usable']:.1f}% | Latency {board_fit['estimated_latency_ms']:.3f} ms",
        dedup_key=f"mcufit_{board_fit['board_id']}_{num_in}_{win_size_val}_{safety_margin_val:.2f}",
    )

    # 2. SELECTED BOARD SPECIFICATIONS (3-column compact grid, equal height)
    import html as _html
    st.markdown("#### 📋 2. Selected Board Specifications")
    b_mfg = get_board_manufacturer(board_fit['board_id'], board_fit['board_name'], board_fit['family'])
    sp1, sp2, sp3 = st.columns(3)
    with sp1:
        render_html(f"""
        <div class="eng-card eng-card-eq">
            <div class="board-spec-row"><span class="board-spec-k">Board Name</span><span class="board-spec-v">{_html.escape(str(board_fit['board_name']))}</span></div>
            <div class="board-spec-row"><span class="board-spec-k">Manufacturer</span><span class="board-spec-v">{_html.escape(str(b_mfg))}</span></div>
            <div class="board-spec-row"><span class="board-spec-k">Part Number</span><span class="board-spec-v">{_html.escape(str(board_fit['part_number']))}</span></div>
            <div class="board-spec-row"><span class="board-spec-k">Architecture</span><span class="board-spec-v">{_html.escape(str(board_fit['core_arch']))}</span></div>
        </div>
        """)
    with sp2:
        render_html(f"""
        <div class="eng-card eng-card-eq">
            <div class="board-spec-row"><span class="board-spec-k">Clock</span><span class="board-spec-v">{board_fit['clock_mhz']:.0f} MHz</span></div>
            <div class="board-spec-row"><span class="board-spec-k">Flash (Tot / Usable)</span><span class="board-spec-v">{board_fit['total_flash_kb']:.0f} / {board_fit['usable_flash_kb']:.0f} KB</span></div>
            <div class="board-spec-row"><span class="board-spec-k">SRAM (Tot / Usable)</span><span class="board-spec-v">{board_fit['total_sram_kb']:.0f} / {board_fit['usable_sram_kb']:.0f} KB</span></div>
            <div class="board-spec-row"><span class="board-spec-k">ADC</span><span class="board-spec-v">{int(target_board_row['ADC_Resolution_Bits'])}-bit · {board_fit['max_adc_channels']} Ch</span></div>
        </div>
        """)
    with sp3:
        render_html(f"""
        <div class="eng-card eng-card-eq">
            <div class="board-spec-row"><span class="board-spec-k">Family</span><span class="board-spec-v">{_html.escape(str(board_fit['family']))}</span></div>
            <div class="board-spec-row"><span class="board-spec-k">FPU / DSP</span><span class="board-spec-v" style="font-family:Inter,sans-serif;">{_html.escape(str(board_fit['fpu_notes']))}</span></div>
            <div class="board-spec-row"><span class="board-spec-k">Interfaces</span><span class="board-spec-v">{_html.escape(str(board_fit['supported_interfaces']))}</span></div>
            <div class="board-spec-row"><span class="board-spec-k">Use Case</span><span class="board-spec-v" style="font-family:Inter,sans-serif;">{_html.escape(str(board_fit['recommended_use_case']))}</span></div>
        </div>
        """)

    # 3. COMPATIBILITY RESULT KPIs
    st.markdown("#### 🏁 3. Compatibility Result")
    kpi_m1, kpi_m2, kpi_m3, kpi_m4 = st.columns(4)
    with kpi_m1:
        render_kpi_card("Target MCU", board_fit['board_name'], f"{board_fit['clock_mhz']:.0f} MHz · {board_fit['family']}", "#F47B32")
    with kpi_m2:
        render_kpi_card("Compatibility Status", board_fit['fit_status'], f"Margin: {safety_margin_val*100:.0f}% · {board_fit['model_source']}", board_fit['status_color'])
    with kpi_m3:
        render_kpi_card("Est. Latency", f"{board_fit['estimated_latency_ms']:.3f} ms", f"{board_fit['total_macs']:,} MACs / inf", "#2E8B57")
    with kpi_m4:
        render_kpi_card("ADC Channels", f"{raw_in_count} / {board_fit['max_adc_channels']} Ch", board_fit['adc_status'], "#E98B4C" if board_fit['adc_ok'] else "#C84C4C")

    # 4. FLASH AND RAM RESOURCE ANALYSIS (side-by-side)
    st.markdown("#### 💾 4. Flash & RAM Resource Analysis")
    col_u1, col_u2 = st.columns(2)

    with col_u1:
        st.markdown(f"**Flash Utilization:** `{board_fit['flash_usage_pct_usable']:.2f}%` of Usable")
        st.progress(min(1.0, max(0.0, board_fit['flash_usage_pct_usable'] / 100.0)))
        flash_rem_col = "#2E8B57" if board_fit["remaining_usable_flash_kb"] > 0 else "#C84C4C"
        render_html(f"""
        <div class="eng-card eng-card-eq">
            <div class="board-spec-row"><span class="board-spec-k">Model Flash Footprint</span><span class="board-spec-v">{board_fit['model_flash_kb']:.2f} KB</span></div>
            <div class="board-spec-row"><span class="board-spec-k">Reserved Flash Overhead</span><span class="board-spec-v">{board_fit['reserved_flash_kb']:.1f} KB</span></div>
            <div class="board-spec-row"><span class="board-spec-k">Total Used / Capacity</span><span class="board-spec-v">{board_fit['total_flash_used_kb']:.2f} / {board_fit['total_flash_kb']:.0f} KB ({board_fit['flash_usage_pct_total']:.1f}%)</span></div>
            <div class="board-spec-row"><span class="board-spec-k">Remaining Usable Flash</span><span class="board-spec-v" style="color:{flash_rem_col};">{board_fit['remaining_usable_flash_kb']:.2f} KB ({(board_fit['remaining_usable_flash_kb']/board_fit['usable_flash_kb'])*100:.1f}%)</span></div>
        </div>
        """)

    with col_u2:
        st.markdown(f"**SRAM Utilization:** `{board_fit['sram_usage_pct_usable']:.2f}%` of Usable")
        st.progress(min(1.0, max(0.0, board_fit['sram_usage_pct_usable'] / 100.0)))
        sram_rem_col = "#2E8B57" if board_fit["remaining_usable_sram_kb"] > 0 else "#C84C4C"
        render_html(f"""
        <div class="eng-card eng-card-eq">
            <div class="board-spec-row"><span class="board-spec-k">Tensor Arena Scratchpad</span><span class="board-spec-v">{board_fit['tensor_arena_kb']:.2f} KB</span></div>
            <div class="board-spec-row"><span class="board-spec-k">Sliding Window Buffer (W={win_size_val})</span><span class="board-spec-v">{board_fit['input_window_buffer_kb']:.2f} KB</span></div>
            <div class="board-spec-row"><span class="board-spec-k">Reserved SRAM Overhead</span><span class="board-spec-v">{board_fit['reserved_sram_kb']:.1f} KB</span></div>
            <div class="board-spec-row"><span class="board-spec-k">Total Used / Capacity</span><span class="board-spec-v">{board_fit['total_sram_used_kb']:.2f} / {board_fit['total_sram_kb']:.0f} KB ({board_fit['sram_usage_pct_total']:.1f}%)</span></div>
            <div class="board-spec-row"><span class="board-spec-k">Remaining Usable SRAM</span><span class="board-spec-v" style="color:{sram_rem_col};">{board_fit['remaining_usable_sram_kb']:.2f} KB ({(board_fit['remaining_usable_sram_kb']/board_fit['usable_sram_kb'])*100:.1f}%)</span></div>
        </div>
        """)

    # 5 & 6. WHY/HOW + OPTIMIZATION RECOMMENDATIONS (side-by-side cards)
    checks, recs = _build_fit_explanation_and_recommendations(board_fit, safety_margin_val, win_size_val, raw_in_count)
    why_col, rec_col = st.columns(2)
    with why_col:
        st.markdown("#### 🔎 5. Why & How Compatibility Was Evaluated")
        for chk in checks:
            st.markdown(f"- {chk}")
        st.caption(f"Rules: `EXCEEDS MEMORY` if Flash or SRAM > 100%; `TIGHT FIT` if > {(1-safety_margin_val)*100:.0f}%; else `COMFORTABLE FIT`.")
    with rec_col:
        st.markdown("#### 💡 6. Optimization Recommendations")
        for r_item in recs:
            st.markdown(f"- {r_item}")

    with st.expander("🔬 Per-Column Storage Contribution Breakdown & Network MACs", expanded=False):
        is_der_map = {c: (c in st.session_state.derived_features) for c in active_inputs_fit}
        df_col_storage, storage_summary = mcu_engine.compute_column_storage_contributions(
            columns=active_inputs_fit,
            is_derived_map=is_der_map,
            window_size=win_size_val,
        )
        sm1, sm2, sm3, sm4 = st.columns(4)
        with sm1:
            render_kpi_card("Input Buffer", f"{storage_summary['total_input_buffer_bytes']} B", "Float32 sample", "#F47B32")
        with sm2:
            render_kpi_card("Scaler Params", f"{storage_summary['total_scaler_param_bytes']} B", "Mean + Std", "#2E8B57")
        with sm3:
            render_kpi_card("Layer 1 Weights", f"{storage_summary['total_layer1_weights_int8_bytes']} B", f"FP32: {storage_summary['total_layer1_weights_fp32_bytes']} B", "#E98B4C")
        with sm4:
            render_kpi_card("Window SRAM", f"{storage_summary['total_sliding_window_sram_bytes']} B", f"{storage_summary['total_sliding_window_sram_bytes']/1024.0:.2f} KB", "#D97706")
        render_aligned_table(
            df_col_storage,
            col_align={"Column_Name": "left", "Feature_Type": "left"},
            max_height=260,
        )

    # 7. BOARD RANKING & COMPARISON TABLE (NEVER HIDDEN, PIXEL-ALIGNED)
    st.markdown("#### 🏆 7. Board Ranking & Comparison Table")
    rank_filter = st.radio(
        "Filter Ranking:",
        ["Show All Boards", "Comfortable Fit Only (🟢)", "Compatible Only (🟢 Comfortable + 🟡 Tight)"],
        horizontal=True,
        key="mcu_rank_filter",
    )

    df_ranked = mcu_engine.rank_mcu_boards(
        catalog_df=active_catalog,
        num_inputs=num_in,
        num_outputs=num_out,
        num_raw_analog_inputs=raw_in_count,
        window_size=win_size_val,
        exact_tflite_bytes=exact_bytes,
        exact_tensor_arena_bytes=exact_arena,
        safety_margin_pct=safety_margin_val,
    )

    if rank_filter == "Comfortable Fit Only (🟢)":
        display_ranked = df_ranked[df_ranked['fit_status'] == "COMFORTABLE FIT"]
    elif rank_filter == "Compatible Only (🟢 Comfortable + 🟡 Tight)":
        display_ranked = df_ranked[df_ranked['fit_status'].isin(["COMFORTABLE FIT", "TIGHT FIT"])]
    else:
        display_ranked = df_ranked

    tbl_display = pd.DataFrame({
        "Rank": display_ranked['Rank'],
        "Board Name": display_ranked['board_name'],
        "Part Number": display_ranked['part_number'],
        "Family": display_ranked['family'],
        "Fit Status": display_ranked['status_badge'],
        "Flash %": display_ranked['flash_usage_pct_usable'].apply(lambda x: f"{x:.1f}%"),
        "SRAM %": display_ranked['sram_usage_pct_usable'].apply(lambda x: f"{x:.1f}%"),
        "Free Flash": display_ranked.apply(lambda r: f"{r['remaining_usable_flash_kb']:.1f} KB ({r['free_flash_pct']:.0f}%)", axis=1),
        "Free SRAM": display_ranked.apply(lambda r: f"{r['remaining_usable_sram_kb']:.1f} KB ({r['free_sram_pct']:.0f}%)", axis=1),
        "Latency": display_ranked['estimated_latency_ms'].apply(lambda x: f"{x:.3f} ms"),
        "ADC": display_ranked['adc_status'],
        "Clock": display_ranked['clock_mhz'].apply(lambda x: f"{int(x)} MHz"),
        "Recommended Use Case": display_ranked['recommended_use_case'],
    })

    render_aligned_table(
        tbl_display,
        col_align={
            "Rank": "center",
            "Board Name": "left",
            "Part Number": "left",
            "Family": "left",
            "Fit Status": "left",
            "Flash %": "right",
            "SRAM %": "right",
            "Free Flash": "right",
            "Free SRAM": "right",
            "Latency": "right",
            "ADC": "left",
            "Clock": "right",
            "Recommended Use Case": "left",
        },
        wrap_cols=["Recommended Use Case"],
    )

    if len(display_ranked) > 0:
        sel_rec_col1, sel_rec_col2 = st.columns([2.2, 1.0])
        with sel_rec_col1:
            rec_chosen = st.selectbox("Quick-Select Ranked Board:", options=display_ranked['board_name'].tolist(), key="rec_select_box")
        with sel_rec_col2:
            st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)
            if st.button("Set as Active Target Board", width="stretch", key="btn_set_rec"):
                st.session_state.selected_board_name = rec_chosen
                st.rerun()

    # 8. EDGE QUANTIZATION, FIRMWARE EXPORT & LIVE UART
    st.markdown("#### 🔌 8. Edge Quantization, Firmware Bundle & Live Physical UART")
    dep_tab1, dep_tab2 = st.tabs(["📦 Quantize & Export Firmware (.ZIP / C Headers)", "⚡ Live UART Serial Connection"])

    with dep_tab1:
        col_btn_train, col_btn_opt = st.columns([1.4, 2.6])
        with col_btn_train:
            train_selected_clicked = st.button("🚀 Train & Quantize Active Columns", type="primary", width="stretch", key="mcu_quant_btn")
        with col_btn_opt:
            st.markdown(f"Active Config: **{num_in}** inputs (`{raw_in_count}` raw, `{num_in - raw_in_count}` derived) ➔ **{num_out}** targets.")

        if train_selected_clicked:
            with st.spinner(f"Training Autoencoder on {num_in} columns & quantizing to TFLite Micro..."):
                train_res = mcu_engine.train_and_quantize_columns(
                    df=df_raw,
                    input_features=active_inputs_fit,
                    output_features=active_outputs_fit,
                    epochs=25, batch_size=64, lr=0.003, iqr_k=1.5,
                    norm_mode=metadata.get('norm_mode', 'regime_aware'),
                    train_nominal_only=metadata.get('train_nominal_only', True),
                )
                st.cache_resource.clear()
                log_activity(
                    activity_type="Model Quantization",
                    dataset=file_name,
                    board=board_fit['board_name'],
                    model_version="autoencoder_dynamic_columns",
                    status="Completed",
                    summary=f"Quantized to {train_res['exact_tflite_bytes']:,} B ({train_res['parity_info']['status']})",
                )
                st.success(f"✅ Trained & Quantized! TFLite: **{train_res['exact_tflite_bytes']:,} B** | Parity: **{train_res['parity_info']['status']}**")
                st.rerun()

        if os.path.exists("anomaly_model.tflite") and os.path.exists("model_config.h") and os.path.exists("model_data.h"):
            d1, d2, d3, d4 = st.columns(4)
            with d1:
                with open("model_data.h", "r", encoding="utf-8") as f_dh:
                    st.download_button("📥 model_data.h", data=f_dh.read(), file_name="model_data.h", mime="text/plain", width="stretch", key="mcu_dl_dh")
            with d2:
                with open("model_config.h", "r", encoding="utf-8") as f_ch:
                    st.download_button("📥 model_config.h", data=f_ch.read(), file_name="model_config.h", mime="text/plain", width="stretch", key="mcu_dl_ch")
            with d3:
                with open("anomaly_model.tflite", "rb") as f_tf:
                    st.download_button("📥 anomaly_model.tflite", data=f_tf.read(), file_name="anomaly_model.tflite", mime="application/octet-stream", width="stretch", key="mcu_dl_tf")
            with d4:
                if HAS_EXPORTER:
                    zip_data = create_mcu_deployment_zip()
                    if st.download_button("📦 Full Firmware .ZIP", data=zip_data, file_name="TinyML_Firmware_Deployment.zip", mime="application/zip", width="stretch", key="mcu_dl_zip"):
                        log_activity(
                            activity_type="Firmware Exported",
                            dataset=file_name,
                            board=board_fit['board_name'],
                            status="Exported",
                            summary="Downloaded TinyML_Firmware_Deployment.zip",
                        )

    with dep_tab2:
        if not HAS_PYSERIAL:
            st.error("pyserial library missing.")
        else:
            cp1, cp2, cp3 = st.columns([1.2, 1.0, 1.4])
            with cp1:
                detected_ports = [p.device for p in serial.tools.list_ports.comports()] or ["COM1", "COM3", "/dev/ttyUSB0"]
                phys_port = st.selectbox("Serial Port:", options=detected_ports, key="uart_port_sel")
            with cp2:
                phys_baud = st.selectbox("Baud Rate:", options=[9600, 19200, 38400, 57600, 115200], index=4, key="uart_baud_sel")
            with cp3:
                st.markdown("<div style='height: 22px;'></div>", unsafe_allow_html=True)
                ub1, ub2 = st.columns(2)
                with ub1:
                    read_phys = st.button("▶️ Read UART", type="primary", width="stretch", key="uart_read_btn")
                with ub2:
                    if st.button("🧹 Clear", width="stretch", key="uart_clear_btn"):
                        st.session_state.phys_history = []

            if read_phys:
                with st.spinner(f"Reading `{phys_port}`..."):
                    try:
                        ser_phys = serial.Serial(phys_port, baudrate=phys_baud, timeout=0.5)
                        p_lines = 0
                        start_t = time.time()
                        while p_lines < 25 and (time.time() - start_t) < 1.5:
                            raw_l = ser_phys.readline().decode('utf-8', errors='ignore').strip()
                            if not raw_l:
                                continue
                            p_lines += 1
                            m_match = re.search(r'SAMPLE=(\d+).*STATUS=(\w+).*MSE=([0-9.]+).*THRESHOLD=([0-9.]+).*SCORE=([0-9.]+)', raw_l)
                            if m_match:
                                st.session_state.phys_history.append({
                                    'Sample': int(m_match.group(1)),
                                    'Status': m_match.group(2),
                                    'MSE': float(m_match.group(3)),
                                    'Threshold': float(m_match.group(4)),
                                    'Score': float(m_match.group(5)),
                                    'Raw': raw_l,
                                })
                        ser_phys.close()
                        log_activity(
                            activity_type="UART Serial Read",
                            board=board_fit['board_name'],
                            status="Completed",
                            summary=f"Read {p_lines} packet(s) from {phys_port} @ {phys_baud} baud",
                        )
                    except Exception as p_ex:
                        st.error(f"Serial Error: {p_ex}")

            if st.session_state.phys_history:
                render_aligned_table(
                    pd.DataFrame(st.session_state.phys_history),
                    col_align={"Sample": "right", "Status": "center", "MSE": "right", "Threshold": "right", "Score": "right", "Raw": "left"},
                    wrap_cols=["Raw"],
                    max_height=240,
                )
            else:
                st.info("No UART packets received yet. Connect microcontroller via USB and click ▶️ Read UART.")
