import os
import html
import streamlit as st
import pandas as pd
from ui_pages.shared import (
    render_kpi_card, render_aligned_table, render_html,
    load_active_mcu_catalog, find_board_image, render_board_image_html,
    get_board_manufacturer, get_board_attribution
)


def render(ctx):
    st.markdown("### 🧩 PCB Data — Hardware Board Library")
    st.caption("Searchable hardware catalog with official board photographs, manufacturer details, memory specifications, and side-by-side comparison.")

    active_catalog = load_active_mcu_catalog()
    if len(active_catalog) == 0:
        st.warning("No boards available in the hardware catalog.")
        return

    # Summary KPIs
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        render_kpi_card("Catalog Boards", f"{len(active_catalog)}", "MCU_Specs + custom", "#F47B32")
    with p2:
        render_kpi_card("MCU Families", f"{active_catalog['Family'].nunique()}", "Microcontroller lines", "#E98B4C")
    with p3:
        render_kpi_card("Max Usable Flash", f"{active_catalog['Usable_Flash_KB'].max():.0f} KB", f"Min: {active_catalog['Usable_Flash_KB'].min():.0f} KB", "#2E8B57")
    with p4:
        render_kpi_card("Max Usable SRAM", f"{active_catalog['Usable_SRAM_KB'].max():.0f} KB", f"Min: {active_catalog['Usable_SRAM_KB'].min():.0f} KB", "#D97706")

    # Search & Filter Bar
    f_col1, f_col2, f_col3, f_col4 = st.columns([1.5, 1.0, 1.0, 1.0])
    with f_col1:
        q_text = st.text_input("Search Board / Part / Use Case:", value="", key="pcb_search_q")
    with f_col2:
        families = ["All"] + sorted(active_catalog['Family'].dropna().unique().tolist())
        sel_fam = st.selectbox("Family:", options=families, key="pcb_fam_filter")
    with f_col3:
        archs = ["All"] + sorted(active_catalog['Core_Architecture'].dropna().unique().tolist())
        sel_arch = st.selectbox("Architecture:", options=archs, key="pcb_arch_filter")
    with f_col4:
        min_sram = st.number_input("Min Usable SRAM (KB):", min_value=0.0, max_value=float(active_catalog['Usable_SRAM_KB'].max()), value=0.0, step=16.0, key="pcb_min_sram")

    filtered_df = active_catalog.copy()
    if q_text.strip():
        ql = q_text.strip().lower()
        mask = (
            filtered_df['Board_Name'].astype(str).str.lower().str.contains(ql)
            | filtered_df['Board_ID'].astype(str).str.lower().str.contains(ql)
            | filtered_df['MCU_Part_Number'].astype(str).str.lower().str.contains(ql)
            | filtered_df['Recommended_Use_Case'].astype(str).str.lower().str.contains(ql)
        )
        filtered_df = filtered_df[mask]
    if sel_fam != "All":
        filtered_df = filtered_df[filtered_df['Family'] == sel_fam]
    if sel_arch != "All":
        filtered_df = filtered_df[filtered_df['Core_Architecture'] == sel_arch]
    if min_sram > 0:
        filtered_df = filtered_df[filtered_df['Usable_SRAM_KB'] >= min_sram]

    st.caption(f"Showing **{len(filtered_df)}** of **{len(active_catalog)}** catalog boards.")

    if len(filtered_df) == 0:
        st.info("No boards match the active filters.")
        return

    lib_tab1, lib_tab2, lib_tab3 = st.tabs(["🗂️ Board Cards & Images", "📋 Full Hardware Table", "⚖️ Side-by-Side Comparison"])

    with lib_tab1:
        cols_per_row = 3
        chunks = [filtered_df.iloc[i:i + cols_per_row] for i in range(0, len(filtered_df), cols_per_row)]
        for chunk in chunks:
            cols = st.columns(cols_per_row)
            for idx, (_, row) in enumerate(chunk.iterrows()):
                with cols[idx]:
                    b_id = row['Board_ID']
                    b_name = row['Board_Name']
                    b_fam = row['Family']
                    mfg = get_board_manufacturer(b_id, b_name, b_fam)
                    attrib = get_board_attribution(b_id)
                    img_path = find_board_image(b_id, b_name)
                    img_box_html = render_board_image_html(b_id, b_name, b_fam)

                    render_html(f"""
                    <div class="board-card">
                        {img_box_html}
                        <div class="board-card-title" title="{html.escape(str(b_name))}">{html.escape(str(b_name))}</div>
                        <div class="board-card-sub">{html.escape(str(mfg))} · {html.escape(str(row['MCU_Part_Number']))}</div>
                        <div class="board-spec-row"><span class="board-spec-k">Arch / Clock</span><span class="board-spec-v">{html.escape(str(row['Core_Architecture']))} · {row['Clock_MHz']:.0f} MHz</span></div>
                        <div class="board-spec-row"><span class="board-spec-k">Flash (Tot/Res/Use)</span><span class="board-spec-v">{row['Total_Flash_KB']:.0f} / {row['Reserved_Flash_Overhead_KB']:.0f} / {row['Usable_Flash_KB']:.0f} KB</span></div>
                        <div class="board-spec-row"><span class="board-spec-k">SRAM (Tot/Res/Use)</span><span class="board-spec-v">{row['Total_SRAM_KB']:.0f} / {row['Reserved_SRAM_Overhead_KB']:.0f} / {row['Usable_SRAM_KB']:.0f} KB</span></div>
                        <div class="board-spec-row"><span class="board-spec-k">ADC</span><span class="board-spec-v">{int(row['ADC_Resolution_Bits'])}-bit · {int(row['Max_ADC_Channels'])} Ch</span></div>
                        <div class="board-spec-row"><span class="board-spec-k">Interfaces</span><span class="board-spec-v">{html.escape(str(row['Supported_Interfaces']))}</span></div>
                    </div>
                    """)

                    if img_path is not None:
                        c_dl, c_sp = st.columns([1.0, 1.0])
                        with c_dl:
                            with open(img_path, "rb") as f_img:
                                st.download_button(
                                    "📥 Image",
                                    data=f_img.read(),
                                    file_name=os.path.basename(img_path),
                                    key=f"pcb_dl_img_{b_id}",
                                    width="stretch",
                                )
                        with c_sp:
                            with st.expander("Details", expanded=False):
                                st.markdown(f"- **Board ID:** `{b_id}` (`{b_fam}`)")
                                st.markdown(f"- **FPU/DSP:** {row['Core_FPU_DSP_Notes']}")
                                st.markdown(f"- **Use Case:** {row['Recommended_Use_Case']}")
                                if attrib:
                                    st.caption(attrib)
                    else:
                        with st.expander("Details & Use Case", expanded=False):
                            st.markdown(f"- **Board ID:** `{b_id}` (`{b_fam}`)")
                            st.markdown(f"- **FPU/DSP:** {row['Core_FPU_DSP_Notes']}")
                            st.markdown(f"- **Use Case:** {row['Recommended_Use_Case']}")
                            st.caption("No verified photograph available for custom template.")
            st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)

    with lib_tab2:
        hw_tbl = pd.DataFrame({
            "ID": filtered_df['Board_ID'],
            "Board Name": filtered_df['Board_Name'],
            "Manufacturer": filtered_df.apply(lambda r: get_board_manufacturer(r['Board_ID'], r['Board_Name'], r['Family']), axis=1),
            "Part Number": filtered_df['MCU_Part_Number'],
            "Architecture": filtered_df['Core_Architecture'],
            "Clock (MHz)": filtered_df['Clock_MHz'].astype(int),
            "Total Flash (KB)": filtered_df['Total_Flash_KB'].astype(int),
            "Usable Flash (KB)": filtered_df['Usable_Flash_KB'].astype(int),
            "Total SRAM (KB)": filtered_df['Total_SRAM_KB'].astype(int),
            "Usable SRAM (KB)": filtered_df['Usable_SRAM_KB'].astype(int),
            "ADC (Bits / Ch)": filtered_df.apply(lambda r: f"{int(r['ADC_Resolution_Bits'])}-bit / {int(r['Max_ADC_Channels'])}ch", axis=1),
            "Interfaces": filtered_df['Supported_Interfaces'],
            "Use Case": filtered_df['Recommended_Use_Case'],
        })
        render_aligned_table(
            hw_tbl,
            col_align={
                "ID": "center", "Board Name": "left", "Manufacturer": "left",
                "Part Number": "left", "Architecture": "left",
                "Clock (MHz)": "right", "Total Flash (KB)": "right", "Usable Flash (KB)": "right",
                "Total SRAM (KB)": "right", "Usable SRAM (KB)": "right",
                "ADC (Bits / Ch)": "center", "Interfaces": "left", "Use Case": "left",
            },
            wrap_cols=["Interfaces", "Use Case"],
        )
        cat_csv = filtered_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            "📥 Export Filtered Hardware Library (CSV)",
            data=cat_csv,
            file_name="pcb_board_library.csv",
            mime="text/csv",
            key="pcb_dl_csv",
        )

    with lib_tab3:
        all_names = active_catalog['Board_Name'].tolist()
        default_cmp = all_names[:min(3, len(all_names))]
        cmp_boards = st.multiselect("Select Boards to Compare:", options=all_names, default=default_cmp, key="pcb_cmp_select")
        if cmp_boards:
            cmp_df = active_catalog[active_catalog['Board_Name'].isin(cmp_boards)].set_index('Board_Name').T.astype(str).reset_index()
            cmp_df = cmp_df.rename(columns={'index': 'Specification'})
            col_a = {"Specification": "left"}
            for b in cmp_boards:
                col_a[b] = "left"
            render_aligned_table(cmp_df, col_align=col_a, wrap_cols=cmp_boards)
        else:
            st.info("Select two or more boards to compare hardware specifications.")
