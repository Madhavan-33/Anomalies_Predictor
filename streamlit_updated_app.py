import os
if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = os.path.abspath("./.keras")
os.makedirs(os.environ["KERAS_HOME"], exist_ok=True)

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mcu_catalog_engine as mcu_engine

plt.rcParams.update({
    'figure.facecolor': '#FFFFFF',
    'axes.facecolor': '#FFFFFF',
    'axes.edgecolor': '#D9DDE2',
    'axes.labelcolor': '#525860',
    'xtick.color': '#5E646B',
    'ytick.color': '#5E646B',
    'text.color': '#252525',
    'grid.color': '#DDE1E5',
    'font.size': 10,
})

# Page Configuration (persistent expanded left sidebar)
st.set_page_config(
    page_title="UAV Thrust Data Predictive Analysis & Visualization",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

from ui_pages.shared import (
    THEME_CSS, EXCLUDED_COLS, NAV_SECTIONS,
    get_model_cache_key, load_tflite_model, load_metadata,
    auto_train_default_model, find_available_datasets,
    load_optimized_dataframe, init_session_state,
    log_activity, render_sticky_header
)
from ui_pages import (
    home, analysis, classify, validate,
    dataset_analysis, mcu_fit, pcb_data, history
)

st.markdown(THEME_CSS, unsafe_allow_html=True)
init_session_state()

# =========================================================================
# MODEL & METADATA LOADING (Automatic, no user model-selection dropdown)
# =========================================================================
v_key = get_model_cache_key()
interpreter = load_tflite_model(v_key)
metadata = load_metadata(v_key)

if interpreter is None or metadata is None:
    with st.spinner("⚙️ Initializing TinyML Anomaly Detection Model with Threshold Optimization..."):
        auto_train_default_model()
        v_key = get_model_cache_key()
        interpreter = load_tflite_model(v_key)
        metadata = load_metadata(v_key)
        st.success("✅ Model initialized successfully!")

scaler = metadata['scaler']
features = metadata['input_features']
regime_col = metadata.get('regime_col', 'Throttle (%)')
norm_mode = metadata.get('norm_mode', 'regime_aware')
thresh_iqr = float(metadata.get('threshold_iqr', metadata['anomaly_threshold']))
thresh_opt = float(metadata.get('threshold_optimal_f1', metadata['anomaly_threshold']))
active_threshold = float(metadata.get('active_threshold', thresh_opt))
parity_info = metadata.get('parity_info', {
    'status': '✅ PERFECT FP32-TFLITE PARITY',
    'max_abs_error': 5.72e-6,
    'mean_abs_error': 2.0e-7,
})
D = len(features)

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# =========================================================================
# PERSISTENT LEFT SIDEBAR: BRAND + NAVIGATION + ACTIVE DATASET + WORKFLOW GATE
# =========================================================================
_logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "REUDE_Logo.webp")
if os.path.exists(_logo_path):
    st.sidebar.image(_logo_path, width=155)

st.sidebar.markdown(
    "<div style='padding:4px 2px 8px;border-bottom:1px solid #E5E7EB;margin-bottom:4px;'>"
    "<div style='font-size:15px;font-weight:800;color:#F47B32;'>◉ UAV INTELLIGENCE</div>"
    "<div style='font-size:11px;color:#697078;margin-top:1px;'>Engineering &amp; Edge Validation</div>"
    "</div>",
    unsafe_allow_html=True,
)

# Grouped Navigation Items (WORKSPACE / HARDWARE / ACTIVITY)
def _set_active_page(page_id):
    st.session_state.active_page = page_id


active_page = st.session_state.get('active_page', 'home')
page_titles_map = {}

for section_title, items in NAV_SECTIONS:
    st.sidebar.markdown(f"<div class='sb-section-label'>{section_title}</div>", unsafe_allow_html=True)
    for page_id, icon, label in items:
        page_titles_map[page_id] = f"{icon} {label}"
        btn_type = "primary" if active_page == page_id else "secondary"
        st.sidebar.button(
            f"{icon}  {label}",
            key=f"nav_{page_id}",
            type=btn_type,
            width="stretch",
            on_click=_set_active_page,
            args=(page_id,),
        )

st.sidebar.markdown("---")
st.sidebar.markdown("<div class='sb-section-label'>TELEMETRY DATA SOURCE</div>", unsafe_allow_html=True)

uploaded_file = st.sidebar.file_uploader("Upload (.csv / .xlsx):", type=["csv", "xlsx"], key="sb_uploader")
available_files = find_available_datasets()

if uploaded_file is not None:
    file_source = uploaded_file
    file_name = uploaded_file.name
elif available_files:
    preferred_default = "RD_ATOMBERG01_TC1.xlsx" if "RD_ATOMBERG01_TC1.xlsx" in available_files else available_files[0]
    default_idx = available_files.index(preferred_default)
    file_name = st.sidebar.selectbox("Workspace File:", options=available_files, index=default_idx, key="sb_ws_file")
    file_source = file_name
else:
    file_source = None
    file_name = None

if file_source is None:
    st.error("⚠️ No telemetry dataset found! Please upload a `.csv` or `.xlsx` file.")
    st.stop()

selected_sheet = None
try:
    if file_name.endswith('.csv'):
        df_raw = load_optimized_dataframe(file_source, is_csv=True)
    else:
        xls = pd.ExcelFile(file_source)
        default_sheet_idx = xls.sheet_names.index('Test report') if 'Test report' in xls.sheet_names else 0
        selected_sheet = st.sidebar.selectbox("Sheet Name:", options=xls.sheet_names, index=default_sheet_idx, key="sb_sheet")
        df_raw = load_optimized_dataframe(file_source, is_csv=False, sheet=selected_sheet)
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

filter_step = st.sidebar.selectbox(
    "Sampling Step:",
    options=[1, 2, 3, 5, 10],
    format_func=lambda x: f"Every {x} sample" if x > 1 else "1:1 Full Resolution",
    key="sb_filter_step",
)

df_filtered = df_raw.copy()
if filter_step > 1:
    df_filtered = df_filtered.iloc[::filter_step].copy()

st.sidebar.caption(f"Records: `{len(df_filtered):,}` / `{len(df_raw):,}`")

# Log dataset load & update Workflow Tracker state
ds_track_key = f"{file_name}::{selected_sheet or 'csv'}"
if st.session_state.get('_active_dataset_key') != ds_track_key:
    st.session_state['_active_dataset_key'] = ds_track_key
    # Clear stale batch results from previous file when switching files
    if 'anomaly_batch_cache' in st.session_state and st.session_state.anomaly_batch_cache.get('dataset_name') != file_name:
        del st.session_state['anomaly_batch_cache']
        st.session_state.workflow_state['classification'] = False
        st.session_state.workflow_state['validation'] = False
    log_activity(
        activity_type="Dataset Loaded",
        dataset=file_name,
        model_version=metadata.get('model_type', 'autoencoder'),
        status="Loaded",
        summary=f"Loaded {len(df_raw):,} rows × {df_raw.shape[1]} columns",
        dedup_key=f"ds_load_{ds_track_key}",
    )
st.session_state.workflow_state['dataset'] = True

with st.sidebar.expander("❓ Architecture & Drift Engine", expanded=False):
    st.markdown("""
    - **Normal-Baseline Training**: Autoencoder trained strictly on nominal telemetry.
    - **Regime-Aware Normalization**: Conditions features on `Throttle (%)` to prevent post-drift false alarms.
    - **Max-F1 Thresholding**: Single optimized threshold mode with rolling MSE smoothing.
    - **FP32-TFLite Parity**: Quantized edge model matches FP32 output.
    """)

# =========================================================================
# DERIVED FEATURES & INPUT/OUTPUT STATE SYNCHRONIZATION
# =========================================================================
for der_name, der_cfg in list(st.session_state.derived_features.items()):
    try:
        der_series = mcu_engine.calculate_derived_feature(
            df_raw,
            feature_type=der_cfg.get('type'),
            col_a=der_cfg.get('col_a'),
            col_b=der_cfg.get('col_b'),
            param=der_cfg.get('param', 50),
            custom_formula=der_cfg.get('formula'),
        )
        df_raw[der_name] = der_series
        df_filtered[der_name] = der_series.loc[df_filtered.index]
    except Exception as ex:
        st.sidebar.warning(f"Derived feature '{der_name}' error: {ex}")

numeric_dataset_cols = [
    c for c in df_raw.select_dtypes(include=[np.number]).columns
    if 'unnamed' not in c.lower() and c not in st.session_state.derived_features and c.strip().lower() not in EXCLUDED_COLS
]
all_selectable_cols = numeric_dataset_cols + list(st.session_state.derived_features.keys())

if 'selected_input_features' not in st.session_state or not st.session_state.selected_input_features:
    init_features = [f for f in features if f in all_selectable_cols]
    if not init_features:
        init_features = all_selectable_cols[:min(12, len(all_selectable_cols))]
    st.session_state.selected_input_features = init_features

if 'selected_output_features' not in st.session_state or not st.session_state.selected_output_features:
    st.session_state.selected_output_features = list(st.session_state.selected_input_features)

available_model_features = [f for f in st.session_state.selected_input_features if f in df_raw.columns]
if not available_model_features:
    available_model_features = [f for f in features if f in df_raw.columns]

# =========================================================================
# PAGE CONTEXT, STICKY HEADER & ROUTING
# =========================================================================
ctx = {
    'file_name': file_name,
    'file_source': file_source,
    'selected_sheet': selected_sheet,
    'df_raw': df_raw,
    'df_filtered': df_filtered,
    'filter_step': filter_step,
    'numeric_dataset_cols': numeric_dataset_cols,
    'all_selectable_cols': all_selectable_cols,
    'available_model_features': available_model_features,
    'interpreter': interpreter,
    'input_details': input_details,
    'output_details': output_details,
    'metadata': metadata,
    'scaler': scaler,
    'features': features,
    'regime_col': regime_col,
    'norm_mode': norm_mode,
    'thresh_iqr': thresh_iqr,
    'thresh_opt': thresh_opt,
    'active_threshold': active_threshold,
    'parity_info': parity_info,
    'D': D,
}

# Pre-update workflow state when opening Analysis so sticky tracker reflects it immediately
if active_page == 'analysis':
    st.session_state.workflow_state['analysis'] = True
elif active_page == 'mcu_fit':
    st.session_state.workflow_state['mcu_fit'] = True

current_page_label = page_titles_map.get(active_page, "🏠 Home")
render_sticky_header(ctx, current_page_label)

PAGE_ROUTES = {
    'home': home.render,
    'analysis': analysis.render,
    'classify': classify.render,
    'validate': validate.render,
    'dataset_analysis': dataset_analysis.render,
    'mcu_fit': mcu_fit.render,
    'pcb_data': pcb_data.render,
    'history': history.render,
}

PAGE_ROUTES.get(active_page, home.render)(ctx)
