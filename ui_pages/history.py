import html
import streamlit as st
import pandas as pd
from ui_pages.shared import HAS_EXPORTER, render_kpi_card, render_aligned_table, render_html

if HAS_EXPORTER:
    from mcu_exporter import create_mcu_deployment_zip


def render(ctx):
    st.markdown("### 🕒 History — Session Activity Record")

    history = st.session_state.get('activity_history', [])

    if not history:
        st.info("No activity entries recorded yet. Perform operations across Dataset Analysis, Analysis, Classify, Validate, or MCU Fit to build your session activity record.")
        st.caption("Note: This local application tracks real activity in session memory (`st.session_state`). Persistent multi-session database storage is not configured.")
        return

    df_hist = pd.DataFrame(history)

    # Compact Summary KPIs
    h1, h2, h3, h4 = st.columns(4)
    with h1:
        render_kpi_card("Recorded Activities", f"{len(df_hist)}", "Real session events", "#F47B32")
    with h2:
        render_kpi_card("Datasets Accessed", f"{df_hist[df_hist['dataset'] != '-']['dataset'].nunique()}", "Unique files", "#2E8B57")
    with h3:
        render_kpi_card("Boards Evaluated", f"{df_hist[df_hist['board'] != '-']['board'].nunique()}", "Hardware targets", "#E98B4C")
    with h4:
        render_kpi_card("Latest Event", df_hist.iloc[0]['activity_type'], df_hist.iloc[0]['timestamp'], "#D97706")

    # Filters directly above the History Table
    fc1, fc2, fc3, fc4, fc5 = st.columns(5)
    with fc1:
        types = ["All"] + sorted(df_hist['activity_type'].unique().tolist())
        f_type = st.selectbox("Activity Type:", options=types, key="hist_f_type")
    with fc2:
        boards = ["All"] + sorted(df_hist['board'].unique().tolist())
        f_board = st.selectbox("Board:", options=boards, key="hist_f_board")
    with fc3:
        datasets = ["All"] + sorted(df_hist['dataset'].unique().tolist())
        f_ds = st.selectbox("Dataset:", options=datasets, key="hist_f_ds")
    with fc4:
        statuses = ["All"] + sorted(df_hist['status'].unique().tolist())
        f_stat = st.selectbox("Status:", options=statuses, key="hist_f_stat")
    with fc5:
        dates = ["All"] + sorted(df_hist['date'].unique().tolist(), reverse=True)
        f_date = st.selectbox("Date:", options=dates, key="hist_f_date")

    df_view = df_hist.copy()
    if f_type != "All":
        df_view = df_view[df_view['activity_type'] == f_type]
    if f_board != "All":
        df_view = df_view[df_view['board'] == f_board]
    if f_ds != "All":
        df_view = df_view[df_view['dataset'] == f_ds]
    if f_stat != "All":
        df_view = df_view[df_view['status'] == f_stat]
    if f_date != "All":
        df_view = df_view[df_view['date'] == f_date]

    st.markdown("#### 📋 Activity Log Table")
    display_cols = ['timestamp', 'activity_type', 'dataset', 'board', 'model_version', 'status', 'summary']
    tbl = df_view[display_cols].rename(columns={
        'timestamp': 'Date & Time',
        'activity_type': 'Activity',
        'dataset': 'Dataset',
        'board': 'Board',
        'model_version': 'Model',
        'status': 'Status',
        'summary': 'Summary',
    })
    render_aligned_table(
        tbl,
        col_align={
            "Date & Time": "left",
            "Activity": "left",
            "Dataset": "left",
            "Board": "left",
            "Model": "left",
            "Status": "center",
            "Summary": "left",
        },
        wrap_cols=["Summary"],
        max_height=300,
    )

    if len(df_view) > 0:
        st.markdown("#### 🔎 Activity Details & Quick Revisit")
        options_labels = [f"#{r['id']} | {r['timestamp']} — {r['activity_type']} ({r['dataset']})" for _, r in df_view.iterrows()]
        chosen_lbl = st.selectbox("Select Activity Entry:", options=options_labels, key="hist_detail_sel")
        chosen_idx = options_labels.index(chosen_lbl)
        sel_row = df_view.iloc[chosen_idx]

        d_col1, d_col2 = st.columns([1.45, 1.0])
        with d_col1:
            render_html(f"""
            <div class="eng-card">
                <div style="font-weight:800; font-size:14px; color:#C65C1B; margin-bottom:6px;">{html.escape(str(sel_row['activity_type']))}</div>
                <div class="board-spec-row"><span class="board-spec-k">Timestamp</span><span class="board-spec-v">{html.escape(str(sel_row['timestamp']))}</span></div>
                <div class="board-spec-row"><span class="board-spec-k">Dataset</span><span class="board-spec-v">{html.escape(str(sel_row['dataset']))}</span></div>
                <div class="board-spec-row"><span class="board-spec-k">Board</span><span class="board-spec-v">{html.escape(str(sel_row['board']))}</span></div>
                <div class="board-spec-row"><span class="board-spec-k">Model / Version</span><span class="board-spec-v">{html.escape(str(sel_row['model_version']))}</span></div>
                <div class="board-spec-row"><span class="board-spec-k">Status</span><span class="board-spec-v">{html.escape(str(sel_row['status']))}</span></div>
                <div class="board-spec-row"><span class="board-spec-k">Summary</span><span class="board-spec-v" style="font-family:Inter,sans-serif;">{html.escape(str(sel_row['summary']))}</span></div>
            </div>
            """)
            if sel_row.get('details'):
                st.json(sel_row['details'])

        with d_col2:
            batch_cache = st.session_state.get('anomaly_batch_cache')
            if batch_cache is not None:
                res_df = batch_cache['res_df']
                features = ctx['features']
                view_order = ['Anomaly_Status', 'Reconstruction_MSE', 'Threshold', 'Anomaly_Score'] + [f for f in features if f in res_df.columns][:8]
                st.download_button(
                    "📥 Download Latest Classification CSV",
                    data=res_df[view_order].to_csv(index=False).encode('utf-8'),
                    file_name="telemetry_anomaly_audit_table.csv",
                    mime="text/csv",
                    width="stretch",
                    key="hist_dl_audit",
                )
            if HAS_EXPORTER:
                st.download_button(
                    "📦 Download Firmware Package (.ZIP)",
                    data=create_mcu_deployment_zip(),
                    file_name="TinyML_Firmware_Deployment.zip",
                    mime="application/zip",
                    width="stretch",
                    key="hist_dl_zip",
                )

            def _hist_go(target_pg):
                st.session_state.active_page = target_pg

            c_nav1, c_nav2 = st.columns(2)
            with c_nav1:
                st.button("Open Classify", width="stretch", key="hist_go_cls", on_click=_hist_go, args=("classify",))
            with c_nav2:
                st.button("Open MCU Fit", width="stretch", key="hist_go_fit", on_click=_hist_go, args=("mcu_fit",))

    st.caption("Note: Activity records are stored in session memory (`st.session_state`). Refreshing or restarting the browser resets the session log.")
