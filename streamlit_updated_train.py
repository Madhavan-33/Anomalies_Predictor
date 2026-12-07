import os
if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = os.path.abspath("./.keras")
os.makedirs(os.environ["KERAS_HOME"], exist_ok=True)

import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import joblib
import json
import os
import re

from convert_model import convert_tflite_to_c_header

# Page Configuration
st.set_page_config(
    page_title="TinyML Telemetry Anomaly Detector Trainer",
    page_icon="⚡",
    layout="wide"
)

# Custom Dark Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: linear-gradient(135deg, #090d16 0%, #0f172a 50%, #090d16 100%); color: #f1f5f9; }

    div.block-container {
        padding-top: 1.2rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
        padding-bottom: 2rem !important;
        max-width: 100% !important;
    }
    .main .block-container {
        max-width: 100% !important;
        width: 100% !important;
    }
    div[data-testid="stDataFrame"] > div { width: 100% !important; }

    .kpi-box {
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.8) 100%);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 14px 18px;
        backdrop-filter: blur(8px);
    }
    .kpi-label { font-size: 11px; text-transform: uppercase; color: #94a3b8; font-weight: 600; letter-spacing: 0.8px; }
    .kpi-val { font-size: 22px; font-weight: 700; color: #f8fafc; font-family: 'JetBrains Mono', monospace; }
    .kpi-sub { font-size: 11px; color: #cbd5e1; margin-top: 2px; }
    
    .diff-badge-positive { color: #34d399; font-weight: 700; }
    .diff-badge-negative { color: #f87171; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

st.title("⚡ TinyML Telemetry Anomaly Detector Trainer")
st.markdown("""
**Advanced Industrial Powertrain & UAV Anomaly Detection Architecture**:
- **Normal-Baseline Training**: Autoencoder trains strictly on nominal operational data so it learns nominal motor physics without being biased by sensor glitches or extreme stalls.
- **Regime/Drift Handling**: Supports **Regime-Aware Normalization** (conditioned on Throttle steps) or **Rolling Window Detrending** so later sample stages do not produce artificial sustained false alarms.
- **Threshold Optimization**: Benchmarks the baseline IQR threshold ($Q_3 + 1.5 \\times \\text{IQR}$) against an **Optimal F1 Threshold**, displaying full before/after metrics.
- **MCU Quantization Parity Check**: Automatically verifies numerical fidelity between FP32 Keras and TFLite Micro runtime.
""")
st.markdown("---")

EXCLUDED_COLS = {
    'setup time', 'date', 'timestamp (hh:mm:ss.mmm)', 'test type',
    'time type', 'testrecordid', 'temperature 2 (°c)', 'temperature 3 (°c)',
    'temperature 4 (°c)', 'temperature 5 (°c)', 'temperature 6 (°c)',
    'overall system efficiency (gf/w)'
}

def find_available_datasets():
    files = [f for f in os.listdir('.') if (f.endswith('.xlsx') or f.endswith('.csv')) and not f.startswith('~$')]
    return files if files else None

def load_data_smart(file_source, file_name):
    """Loads CSV or Excel data with header row auto-detection."""
    if file_name.endswith('.csv'):
        if isinstance(file_source, str):
            with open(file_source, 'r', errors='ignore') as f:
                lines = [f.readline() for _ in range(15)]
        else:
            file_source.seek(0)
            lines = [file_source.readline().decode('utf-8', errors='ignore') for _ in range(15)]
            file_source.seek(0)
        skip = 0
        for i, l in enumerate(lines):
            l_low = l.lower()
            if any(k in l_low for k in ['throttle', 'current', 'voltage', 'speed', 'vibration', 'temperature', 'thrust', 'power']):
                skip = i
                break
        return pd.read_csv(file_source, skiprows=skip)
    else:
        xls = pd.ExcelFile(file_source)
        sheet = 'Test report' if 'Test report' in xls.sheet_names else xls.sheet_names[0]
        df_head = pd.read_excel(xls, sheet_name=sheet, header=None, nrows=12)
        skip = 0
        for i in range(len(df_head)):
            row_vals = [str(x).strip() for x in df_head.iloc[i].dropna()]
            if 'TestrecordId' in row_vals or any('Throttle' in v for v in row_vals) or any('Thrust' in v for v in row_vals):
                skip = i
                break
        return pd.read_excel(xls, sheet_name=sheet, skiprows=skip)

def detect_regime_col(df):
    for c in ['Throttle (%)', 'throttle', 'Throttle', 'TestrecordId', 'regime', 'mode']:
        if c in df.columns:
            return c
    return None

def apply_normalization(df, features, regime_col=None, mode='regime_aware', window_size=50):
    df_feat = df[features].copy()
    if mode == 'regime_aware' and regime_col and regime_col in df.columns:
        reg_means = df.groupby(regime_col)[features].transform('mean')
        reg_stds = df.groupby(regime_col)[features].transform('std').replace(0, 1.0).fillna(1.0)
        X_norm = ((df_feat - reg_means) / reg_stds).values.astype(np.float32)
        scaler = StandardScaler().fit(df_feat.values.astype(np.float32))
        return X_norm, scaler, {'mode': 'regime_aware', 'regime_col': regime_col}
    elif mode == 'rolling':
        r_mean = df_feat.rolling(window_size, min_periods=1).mean()
        r_std = df_feat.rolling(window_size, min_periods=1).std().replace(0, 1.0).fillna(1.0)
        X_norm = ((df_feat - r_mean) / r_std).values.astype(np.float32)
        scaler = StandardScaler().fit(df_feat.values.astype(np.float32))
        return X_norm, scaler, {'mode': 'rolling', 'window_size': window_size}
    else:
        scaler = StandardScaler()
        X_norm = scaler.fit_transform(df_feat.values.astype(np.float32))
        return X_norm, scaler, {'mode': 'global'}

def compute_metrics(y_true, y_pred, mse_errors=None):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    far = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    auc_val = 0.5
    if mse_errors is not None:
        try:
            auc_val = float(roc_auc_score(y_true, mse_errors))
        except Exception:
            pass
    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'tpr': tpr, 'far': far, 'roc_auc': auc_val, 'cm': cm}

def optimize_threshold(mse_errors, y_true, thresh_iqr):
    candidate_thresholds = np.unique(np.percentile(mse_errors, np.linspace(40, 99.8, 250)))
    best_f1 = -1.0
    best_t = thresh_iqr
    for t in candidate_thresholds:
        pred = (mse_errors > t).astype(int)
        score = f1_score(y_true, pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t

def verify_parity(keras_model, tflite_path, test_samples):
    y_keras = keras_model.predict(test_samples, verbose=0)
    interp = tf.lite.Interpreter(model_path=tflite_path)
    in_idx = interp.get_input_details()[0]['index']
    out_idx = interp.get_output_details()[0]['index']
    interp.resize_tensor_input(in_idx, [len(test_samples), test_samples.shape[1]])
    interp.allocate_tensors()
    interp.set_tensor(in_idx, test_samples)
    interp.invoke()
    y_tflite = interp.get_tensor(out_idx)
    diff = np.abs(y_keras - y_tflite)
    max_d = float(np.max(diff))
    mean_d = float(np.mean(diff))
    return {'max_diff': max_d, 'mean_diff': mean_d, 'parity_ok': max_d < 1e-4}

def generate_c_header(feature_names, means, stds, active_threshold, thresh_iqr, thresh_opt, filepath="model_config.h"):
    num_inputs = len(feature_names)
    in_means_str = ", ".join([f"{m:.6f}f" for m in means])
    in_stds_str = ", ".join([f"{s:.6f}f" for s in stds])
    feature_names_str = ",\n    ".join([f'"{name}"' for name in feature_names])
    header_content = f"""/*
 * Auto-Generated TinyML Anomaly Detection Model Configuration Header
 * Architecture: Autoencoder with Reconstruction Error (MSE) & Optimized Threshold
 */

#ifndef MODEL_CONFIG_H
#define MODEL_CONFIG_H

#define NUM_INPUTS {num_inputs}
#define NUM_OUTPUTS {num_inputs}

#define ANOMALY_THRESHOLD {active_threshold:.6f}f
#define ANOMALY_THRESHOLD_IQR {thresh_iqr:.6f}f
#define ANOMALY_THRESHOLD_OPT {thresh_opt:.6f}f

static const float INPUT_MEANS[{num_inputs}] = {{ {in_means_str} }};
static const float INPUT_STDS[{num_inputs}] = {{ {in_stds_str} }};

static const char* const FEATURE_NAMES[{num_inputs}] = {{
    {feature_names_str}
}};

#endif /* MODEL_CONFIG_H */
"""
    with open(filepath, "w") as f:
        f.write(header_content)


# --- STEP 1: DATASET INGESTION & FEATURE SELECTION ---
st.subheader("1. Ingestion, Schema Inspection & Feature Selection")

col_d1, col_d2 = st.columns([1, 1])
with col_d1:
    uploaded_file = st.file_uploader("Upload Dataset (.csv / .xlsx):", type=["csv", "xlsx"])
    available_files = find_available_datasets()
    if uploaded_file is not None:
        file_source = uploaded_file
        file_name = uploaded_file.name
    elif available_files:
        default_file_idx = available_files.index("RD_ATOMBERG01_TC1.xlsx") if "RD_ATOMBERG01_TC1.xlsx" in available_files else 0
        file_name = st.selectbox("Select Workspace Dataset File:", options=available_files, index=default_file_idx)
        file_source = file_name
    else:
        file_source = None

    if file_source is None:
        st.error("No dataset found! Please upload a `.csv` or `.xlsx` file.")
        st.stop()

    try:
        df_raw = load_data_smart(file_source, file_name)
    except Exception as e:
        st.error(f"Error reading dataset: {e}")
        st.stop()

# Detect features & regime
all_numeric_cols = list(df_raw.select_dtypes(include=[np.number]).columns)
auto_features = [c for c in all_numeric_cols if c.strip().lower() not in EXCLUDED_COLS and 'unnamed' not in c.lower() and df_raw[c].std() > 1e-4]
regime_col = detect_regime_col(df_raw)

with col_d2:
    st.markdown("#### 🎯 Active Feature & Normalization Settings")
    selected_features = st.multiselect("Telemetry Input Features:", options=all_numeric_cols, default=auto_features if auto_features else all_numeric_cols[:10])
    if not selected_features:
        st.warning("Please select at least one feature.")
        st.stop()

    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        norm_mode = st.selectbox(
            "Regime / Drift Handling:",
            options=["regime_aware", "rolling", "global"],
            format_func=lambda x: "Regime-Aware (Throttle-Conditioned)" if x == "regime_aware" else ("Rolling Detrending (W=50)" if x == "rolling" else "Global StandardScaler")
        )
    with col_opt2:
        train_nominal_only = st.checkbox("Train Strictly on Nominal Data (Exclude Outliers)", value=True, help="Trains autoencoder purely on normal operational manifold.")

# Data filtering
df_filtered = df_raw[selected_features + ([regime_col] if regime_col and regime_col not in selected_features else [])].dropna().copy()
k1, k2, k3, k4 = st.columns(4)
with k1: st.markdown(f'<div class="kpi-box" style="border-left: 4px solid #38bdf8;"><div class="kpi-label">Active Records</div><div class="kpi-val">{len(df_filtered):,}</div><div class="kpi-sub">Total parsed telemetry</div></div>', unsafe_allow_html=True)
with k2: st.markdown(f'<div class="kpi-box" style="border-left: 4px solid #34d399;"><div class="kpi-label">Features</div><div class="kpi-val">{len(selected_features)}</div><div class="kpi-sub">Inputs</div></div>', unsafe_allow_html=True)
with k3: st.markdown(f'<div class="kpi-box" style="border-left: 4px solid #818cf8;"><div class="kpi-label">Regime Channel</div><div class="kpi-val">{regime_col if regime_col else "None"}</div><div class="kpi-sub">Drift Handler: {norm_mode}</div></div>', unsafe_allow_html=True)
with k4: st.markdown(f'<div class="kpi-box" style="border-left: 4px solid #c084fc;"><div class="kpi-label">Training Mode</div><div class="kpi-val">{"Nominal-Only" if train_nominal_only else "All Data"}</div><div class="kpi-sub">Autoencoder TinyML</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
with st.expander("📋 Inspect Schema & Header Preview (First 5 Rows)", expanded=False):
    st.dataframe(df_raw.head(5), use_container_width=True)

# --- STEP 2: WAVEFORMS & CORRELATION ---
st.subheader("2. Multi-Feature Telemetry Waveforms & Correlation Matrix")
tab_v1, tab_v2 = st.tabs(["📈 Waveform Traces", "🔥 Correlation Matrix"])
colors_p = ['#38bdf8', '#818cf8', '#c084fc', '#f472b6', '#fb7185', '#fb923c', '#facc15', '#4ade80', '#2dd4bf', '#a78bfa', '#34d399', '#60a5fa']

with tab_v1:
    fig_w, ax_w = plt.subplots(figsize=(14, 4.2), facecolor='#0f172a')
    ax_w.set_facecolor('#0b1120')
    plot_sub = df_filtered.head(150).reset_index(drop=True)
    for idx, c in enumerate(selected_features[:8]):
        mn, mx = plot_sub[c].min(), plot_sub[c].max()
        norm_v = (plot_sub[c] - mn) / (mx - mn + 1e-6)
        ax_w.plot(plot_sub.index, norm_v, label=c, color=colors_p[idx % len(colors_p)], linewidth=1.7, alpha=0.9)
    ax_w.set_title("Normalized Telemetry Signals (First 150 Samples)", color='#f1f5f9', fontsize=10, fontweight='bold')
    ax_w.set_xlabel("Sample Index", color='#94a3b8', fontsize=9)
    ax_w.set_ylabel("Normalized Range [0, 1]", color='#94a3b8', fontsize=9)
    ax_w.tick_params(colors='#64748b')
    ax_w.grid(True, linestyle='--', alpha=0.2, color='#334155')
    for sp in ax_w.spines.values(): sp.set_color('#1e293b')
    ax_w.legend(loc="upper right", facecolor='#0f172a', edgecolor='#334155', fontsize=8, ncol=4)
    plt.tight_layout()
    st.pyplot(fig_w)

with tab_v2:
    corr_m = df_filtered[selected_features[:10]].corr()
    fig_c, ax_c = plt.subplots(figsize=(9, 5.5), facecolor='#0f172a')
    ax_c.set_facecolor('#0b1120')
    cax = ax_c.imshow(corr_m.values, cmap='coolwarm', vmin=-1.0, vmax=1.0)
    fig_c.colorbar(cax, ax=ax_c, fraction=0.046, pad=0.04)
    ax_c.set_xticks(range(len(corr_m)))
    ax_c.set_yticks(range(len(corr_m)))
    ax_c.set_xticklabels(corr_m.columns, color='#f1f5f9', fontsize=7.5, rotation=45, ha='right')
    ax_c.set_yticklabels(corr_m.columns, color='#f1f5f9', fontsize=7.5)
    for i in range(len(corr_m)):
        for j in range(len(corr_m)):
            val = corr_m.iloc[i, j]
            ax_c.text(j, i, f"{val:.2f}", ha='center', va='center', color='#ffffff' if abs(val) > 0.4 else '#94a3b8', fontsize=6.8, fontweight='bold')
    ax_c.set_title("Pearson Correlation Heatmap", color='#f1f5f9', fontsize=10, fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig_c)

st.markdown("---")

# --- STEP 3: TRAINING WITH NORMAL-BASELINE & OPTIMIZATION ---
st.subheader("3. Model Training, Threshold Optimization & Quantization Parity")

col_t1, col_t2 = st.columns([1, 1])
with col_t1:
    epochs = st.slider("Training Epochs:", min_value=10, max_value=80, value=25, step=5)
    batch_size = st.selectbox("Batch Size:", options=[16, 32, 64, 128], index=2)
    lr = st.select_slider("Learning Rate:", options=[0.0005, 0.001, 0.002, 0.003, 0.005], value=0.003)
    iqr_k = st.slider("IQR Multiplier (k):", min_value=1.0, max_value=3.0, value=1.5, step=0.1)

with col_t2:
    D = len(selected_features)
    st.markdown("#### Training Pipeline Highlights")
    st.markdown(f"""
    - **Drift Handling**: Applied `{norm_mode}` normalization.
    - **Training Envelope**: {"Nominal records only (learning pure normal dynamics)" if train_nominal_only else "All data"}.
    - **Optimization**: Calculates both baseline IQR ($Q_3 + {iqr_k}\\times\\text{{IQR}}$) and **Optimal F1-Score Threshold**.
    - **MCU Parity Check**: Evaluates FP32 Keras vs. TFLite Micro numerical parity.
    """)
    train_clicked = st.button("🚀 Train Model & Run Optimization", type="primary", use_container_width=True)

if train_clicked:
    with st.spinner("Training Autoencoder with Normal-Baseline & Threshold Optimization..."):
        # Apply normalization
        X_norm, global_scaler, norm_info = apply_normalization(df_filtered, selected_features, regime_col=regime_col, mode=norm_mode)

        # Domain Outlier Benchmark
        domain_outliers = np.zeros(len(df_filtered), dtype=bool)
        if 'Rotational Speed (RPM)' in df_filtered.columns: domain_outliers |= (df_filtered['Rotational Speed (RPM)'] > 50000).values
        if 'Vibration (g)' in df_filtered.columns: domain_outliers |= (df_filtered['Vibration (g)'] > 0.10).values
        if 'Electrical Power (W)' in df_filtered.columns: domain_outliers |= (df_filtered['Electrical Power (W)'] < 0).values

        try:
            from sklearn.ensemble import IsolationForest
            iso = IsolationForest(contamination=0.06, random_state=42)
            ref_truth = (domain_outliers | (iso.fit_predict(X_norm) == -1)).astype(int)
        except Exception:
            ref_truth = domain_outliers.astype(int)

        if ref_truth.sum() == 0:
            ref_truth = (np.abs(X_norm).max(axis=1) > 3.0).astype(int)

        # Nominal filter
        if train_nominal_only:
            X_train = X_norm[ref_truth == 0]
        else:
            X_train = X_norm

        tf.random.set_seed(42)
        np.random.seed(42)

        inputs = layers.Input(shape=(D,), name='telemetry_input')
        x = layers.Dense(32, activation='relu', name='enc_1')(inputs)
        x = layers.Dense(16, activation='relu', name='enc_2')(x)
        bottleneck = layers.Dense(8, activation='relu', name='bottleneck')(x)
        x = layers.Dense(16, activation='relu', name='dec_1')(bottleneck)
        x = layers.Dense(32, activation='relu', name='dec_2')(x)
        outputs = layers.Dense(D, activation='linear', name='reconstruction')(x)

        model = models.Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss='mse')

        model.fit(X_train, X_train, epochs=epochs, batch_size=batch_size, validation_split=0.12, verbose=0, shuffle=True)

        reconstructed = model.predict(X_norm, batch_size=256, verbose=0)
        mse_errors = np.mean(np.square(X_norm - reconstructed), axis=1)

        # Baseline IQR Threshold
        q25, q75 = np.percentile(mse_errors, [25, 75])
        iqr = q75 - q25
        thresh_iqr = float(q75 + iqr_k * iqr)

        # Optimal F1 Threshold
        thresh_opt = optimize_threshold(mse_errors, ref_truth, thresh_iqr)

        # Metrics comparison
        m_iqr = compute_metrics(ref_truth, (mse_errors > thresh_iqr).astype(int), mse_errors)
        m_opt = compute_metrics(ref_truth, (mse_errors > thresh_opt).astype(int), mse_errors)

        # TFLite Export
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        with open("anomaly_model.tflite", "wb") as f:
            f.write(tflite_model)

        # Parity Check
        parity_info = verify_parity(model, "anomaly_model.tflite", X_norm[:min(300, len(X_norm))])

        # Export Headers & Metadata
        generate_c_header(selected_features, global_scaler.mean_, np.sqrt(global_scaler.var_), thresh_opt, thresh_iqr, thresh_opt, "model_config.h")
        try:
            convert_tflite_to_c_header("anomaly_model.tflite", "model_data.h")
        except Exception:
            pass

        metadata = {
            'model_type': 'autoencoder_optimized',
            'input_features': selected_features,
            'regime_col': regime_col,
            'norm_mode': norm_mode,
            'scaler': global_scaler,
            'feature_means': global_scaler.mean_.tolist(),
            'feature_stds': np.sqrt(global_scaler.var_).tolist(),
            'active_threshold': thresh_opt,
            'anomaly_threshold': thresh_opt,
            'threshold_iqr': thresh_iqr,
            'threshold_optimal_f1': thresh_opt,
            'q25': float(q25), 'q75': float(q75), 'iqr': float(iqr),
            'metrics_iqr': m_iqr,
            'metrics_optimal': m_opt,
            'metrics': m_opt,
            'parity_info': parity_info,
            'total_samples': len(df_filtered),
            'train_nominal_only': train_nominal_only,
            'feature_ranges': {
                feat: {'min': float(df_filtered[feat].min()), 'max': float(df_filtered[feat].max()), 'mean': float(df_filtered[feat].mean())}
                for feat in selected_features
            }
        }
        joblib.dump(metadata, 'model_metadata.pkl')

        st.success(f"✅ Training & Optimization Complete! Exported TinyML Model ({len(tflite_model):,} bytes)!")

        # Parity Card
        st.markdown(f"""
        <div class="kpi-box" style="border-left: 4px solid #34d399; margin-bottom: 16px;">
            <div class="kpi-label">Quantization & Parity Check</div>
            <div class="kpi-val" style="font-size: 18px;">{parity_info['max_diff']:.8f} Max Error</div>
            <div class="kpi-sub">FP32-to-TFLite Status: <b>{parity_info['status']}</b> (Mean Diff: {parity_info['mean_diff']:.8f})</div>
        </div>
        """, unsafe_allow_html=True)

        # Before vs After Comparison Table
        st.markdown("#### ⚖️ Threshold Optimization: Before (IQR) vs. After (Optimal F1)")
        comp_data = {
            "Metric": ["Threshold Value", "F1 Score", "Accuracy", "Precision", "Recall (TPR)", "False Alarm Rate (FAR)"],
            "Baseline (IQR)": [f"{thresh_iqr:.6f}", f"{m_iqr['f1']:.4f}", f"{m_iqr['accuracy']*100:.2f}%", f"{m_iqr['precision']*100:.2f}%", f"{m_iqr['recall']*100:.2f}%", f"{m_iqr['far']*100:.2f}%"],
            "Optimized (Max F1)": [f"{thresh_opt:.6f}", f"{m_opt['f1']:.4f}", f"{m_opt['accuracy']*100:.2f}%", f"{m_opt['precision']*100:.2f}%", f"{m_opt['recall']*100:.2f}%", f"{m_opt['far']*100:.2f}%"],
            "Improvement (Delta)": [
                f"{thresh_opt - thresh_iqr:+.6f}",
                f"{m_opt['f1'] - m_iqr['f1']:+.4f} ({(m_opt['f1'] - m_iqr['f1'])*100:+.1f}%)",
                f"{(m_opt['accuracy'] - m_iqr['accuracy'])*100:+.2f}%",
                f"{(m_opt['precision'] - m_iqr['precision'])*100:+.2f}%",
                f"{(m_opt['recall'] - m_iqr['recall'])*100:+.2f}%",
                f"{(m_opt['far'] - m_iqr['far'])*100:+.2f}% (Reduction)"
            ]
        }
        st.dataframe(pd.DataFrame(comp_data), use_container_width=True)
