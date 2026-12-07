"""
Retrain TinyML Anomaly Detection Neural Network on Telemetry Dataset
====================================================================
v3 — Multi-dataset generalization fix
  - Uses 12 common core features shared across ATOMBERG and DYSL rigs.
  - Trains on combined nominal data from all available telemetry files.
  - Regime-aware normalization per Throttle (%) group.
  - Rolling MSE smoothing (window=3) during threshold optimization.
  - Single optimized threshold (max F1-Score).
  - FP32-to-TFLite parity check.

Exports:
  - anomaly_model.tflite       (TFLite for edge MCU inference)
  - model_metadata.pkl         (scaler + thresholds + metrics + parity)
  - model_weights.json         (weights for JS/serverless inference)
  - api/model_weights.json     (Vercel API copy)
  - public/model_weights.json  (browser-side JS copy)
  - model_config.h             (C header for STM32/Arduino firmware)
  - model_data.h               (C byte array for TFLM micro firmware)
"""

import argparse
import os
if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = os.path.abspath("./.keras")
os.makedirs(os.environ["KERAS_HOME"], exist_ok=True)
import re
import json
import joblib
import sys
import glob

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score, roc_curve)
from convert_model import convert_tflite_to_c_header

# -------------------------------------------------------------------------
# CORE FEATURES: 12 columns present in EVERY telemetry rig (ATOMBERG & DYSL)
# Vibration (g) only in ATOMBERG; Humidity (RH) only in DYSL → both excluded.
# Ambient Temperature (°C) has very low variance cross-rig → excluded.
# -------------------------------------------------------------------------
CORE_FEATURES = [
    'Throttle (%)',
    'Rotational Speed (RPM)',
    'Voltage (V)',
    'Current (A)',
    'Electrical Power (W)',
    'Thrust (kgf)',
    'Torque (N·m)',
    'Mechanical Power (W)',
    'Propeller Efficiency (gf/W)',
    'Motor Efficiency (%)',
    'Temperature 1 (°C)',
    'Max Temperature (°C)',
]

EXCLUDED_COLS = {
    'setup time', 'date', 'timestamp (hh:mm:ss.mmm)', 'test type',
    'time type', 'testrecordid', 'temperature 2 (°c)', 'temperature 3 (°c)',
    'temperature 4 (°c)', 'temperature 5 (°c)', 'temperature 6 (°c)',
    'overall system efficiency (gf/w)', 'ambient temperature (°c)',
    'vibration (g)', 'humidity (rh)',
}

ROLLING_WINDOW = 3   # MSE smoothing window


def load_dataset_smart(path_or_df):
    """Loads CSV or Excel dataset, auto-detecting leading metadata rows."""
    if isinstance(path_or_df, pd.DataFrame):
        return path_or_df.copy()

    if not isinstance(path_or_df, str) or not os.path.exists(path_or_df):
        raise FileNotFoundError(f"Dataset not found: {path_or_df}")

    if path_or_df.endswith('.csv'):
        with open(path_or_df, 'r', errors='ignore') as f:
            lines = [f.readline() for _ in range(15)]
        skip = 0
        for i, l in enumerate(lines):
            l_low = l.lower()
            if any(k in l_low for k in ['throttle', 'current', 'voltage', 'speed',
                                         'vibration', 'temperature', 'thrust', 'power']):
                skip = i
                break
        return pd.read_csv(path_or_df, skiprows=skip)

    elif path_or_df.endswith(('.xlsx', '.xls')):
        xls = pd.ExcelFile(path_or_df)
        sheet = 'Test report' if 'Test report' in xls.sheet_names else xls.sheet_names[0]
        df_head = pd.read_excel(xls, sheet_name=sheet, header=None, nrows=12)
        skip = 0
        for i in range(len(df_head)):
            row_vals = [str(x).strip() for x in df_head.iloc[i].dropna()]
            if ('TestrecordId' in row_vals
                    or any('Throttle' in v for v in row_vals)
                    or any('Thrust' in v for v in row_vals)):
                skip = i
                break
        return pd.read_excel(xls, sheet_name=sheet, skiprows=skip)

    raise ValueError(f"Unsupported file format: {path_or_df}")


def identify_telemetry_features(df):
    """Returns CORE_FEATURES that exist in df, in canonical order."""
    present = [c for c in CORE_FEATURES if c in df.columns]
    if not present:
        # Fallback: any numeric col with significant variance
        numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
        present = [c for c in numeric_cols
                   if c.strip().lower() not in EXCLUDED_COLS
                   and 'unnamed' not in c.lower()
                   and df[c].std() > 1e-4]
    return present


def detect_regime_column(df):
    """Detects operating-condition column (e.g. Throttle (%))."""
    for candidate in ['Throttle (%)', 'throttle', 'throttle_%', 'Throttle',
                      'TestrecordId', 'regime', 'mode']:
        if candidate in df.columns:
            return candidate
    return None


def apply_regime_normalization(df, features, regime_col=None,
                               mode='regime_aware', window_size=50):
    """Regime-aware or rolling window normalization; returns (X_norm, global_scaler, info)."""
    df_feat = df[features].copy()

    if mode == 'regime_aware' and regime_col and regime_col in df.columns:
        regime_means = df.groupby(regime_col)[features].transform('mean')
        regime_stds = (df.groupby(regime_col)[features]
                       .transform('std').replace(0, 1.0).fillna(1.0))
        X_norm = ((df_feat - regime_means) / regime_stds).values.astype(np.float32)
        global_scaler = StandardScaler()
        global_scaler.fit(df_feat.values.astype(np.float32))
        return X_norm, global_scaler, {'mode': 'regime_aware', 'regime_col': regime_col}

    elif mode == 'rolling':
        roll_mean = df_feat.rolling(window_size, min_periods=1).mean()
        roll_std = (df_feat.rolling(window_size, min_periods=1)
                    .std().replace(0, 1.0).fillna(1.0))
        X_norm = ((df_feat - roll_mean) / roll_std).values.astype(np.float32)
        global_scaler = StandardScaler()
        global_scaler.fit(df_feat.values.astype(np.float32))
        return X_norm, global_scaler, {'mode': 'rolling', 'window_size': window_size}

    else:
        global_scaler = StandardScaler()
        X_norm = global_scaler.fit_transform(df_feat.values.astype(np.float32))
        return X_norm, global_scaler, {'mode': 'global'}


def smooth_mse(mse_errors, window=ROLLING_WINDOW):
    """Applies a centred moving-average to suppress isolated spikes."""
    return np.convolve(mse_errors, np.ones(window) / window, mode='same')


def compute_metrics(y_true, y_pred, mse_errors=None):
    """Calculates all key evaluation metrics."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    acc  = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec  = float(recall_score(y_true, y_pred, zero_division=0))
    f1   = float(f1_score(y_true, y_pred, zero_division=0))
    tpr  = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    far  = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    auc_val = 0.5
    if mse_errors is not None:
        try:
            auc_val = float(roc_auc_score(y_true, mse_errors))
        except Exception:
            pass

    return {
        'accuracy': acc, 'precision': prec, 'recall': rec,
        'f1': f1, 'tpr': tpr, 'far': far, 'roc_auc': auc_val,
        'confusion_matrix': cm.tolist(),
        'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn)
    }


def optimize_threshold(mse_errors, y_true, iqr_threshold):
    """Grid-searches optimal threshold maximising F1; returns before/after comparison."""
    quantiles = np.linspace(40, 99.8, 300)
    candidate_thresholds = np.unique(np.percentile(mse_errors, quantiles))

    best_f1, best_t_f1 = -1.0, iqr_threshold
    best_pr_diff, best_t_pr = 999.0, iqr_threshold

    for t in candidate_thresholds:
        pred = (mse_errors > t).astype(int)
        p = precision_score(y_true, pred, zero_division=0)
        r = recall_score(y_true, pred, zero_division=0)
        f = f1_score(y_true, pred, zero_division=0)

        if f > best_f1:
            best_f1, best_t_f1 = f, float(t)

        pr_diff = abs(p - r)
        if pr_diff < best_pr_diff and f > 0.4:
            best_pr_diff, best_t_pr = pr_diff, float(t)

    pred_iqr = (mse_errors > iqr_threshold).astype(int)
    pred_opt = (mse_errors > best_t_f1).astype(int)
    pred_pr  = (mse_errors > best_t_pr).astype(int)

    metrics_iqr = compute_metrics(y_true, pred_iqr, mse_errors)
    metrics_opt = compute_metrics(y_true, pred_opt, mse_errors)
    metrics_pr  = compute_metrics(y_true, pred_pr,  mse_errors)

    deltas = {
        'delta_accuracy':  metrics_opt['accuracy']  - metrics_iqr['accuracy'],
        'delta_precision': metrics_opt['precision'] - metrics_iqr['precision'],
        'delta_recall':    metrics_opt['recall']    - metrics_iqr['recall'],
        'delta_f1':        metrics_opt['f1']        - metrics_iqr['f1'],
        'delta_far':       metrics_opt['far']        - metrics_iqr['far'],
    }

    return {
        'threshold_iqr':          float(iqr_threshold),
        'threshold_optimal_f1':   float(best_t_f1),
        'threshold_pr_balanced':  float(best_t_pr),
        'metrics_iqr':            metrics_iqr,
        'metrics_optimal':        metrics_opt,
        'metrics_pr_balanced':    metrics_pr,
        'deltas':                 deltas,
    }


def verify_tflite_parity(keras_model, tflite_path, test_samples):
    """Verifies FP32 Keras vs TFLite Micro numerical parity."""
    y_keras = keras_model.predict(test_samples, verbose=0)

    interp = tf.lite.Interpreter(model_path=tflite_path)
    in_idx  = interp.get_input_details()[0]['index']
    out_idx = interp.get_output_details()[0]['index']
    interp.resize_tensor_input(in_idx, [len(test_samples), test_samples.shape[1]])
    interp.allocate_tensors()
    interp.set_tensor(in_idx, test_samples)
    interp.invoke()
    y_tflite = interp.get_tensor(out_idx)

    abs_diff  = np.abs(y_keras - y_tflite)
    max_err   = float(np.max(abs_diff))
    mean_err  = float(np.mean(abs_diff))
    parity_ok = bool(max_err < 1e-4)

    return {
        'max_abs_error':  max_err,
        'mean_abs_error': mean_err,
        'parity_ok':      parity_ok,
        'status':         "✅ PERFECT FP32-TFLITE PARITY" if max_err < 1e-4
                          else "⚠️ PARITY DRIFT DETECTED",
    }


def generate_c_header(feature_names, means, stds, active_threshold,
                      thresh_iqr, thresh_opt, filepath="model_config.h"):
    """Generates C header with active + reference thresholds."""
    num_inputs = len(feature_names)
    in_means_str   = ", ".join([f"{m:.6f}f" for m in means])
    in_stds_str    = ", ".join([f"{s:.6f}f" for s in stds])
    feature_str    = ",\n    ".join([f'"{n}"' for n in feature_names])

    content = f"""/*
 * Auto-Generated TinyML Anomaly Detection Model Configuration Header
 * Target: STM32 Microcontroller / ARM Cortex-M Firmware / Arduino
 * Architecture: Autoencoder | 12-feature cross-dataset core | MSE + Max-F1 Threshold
 * Common features: ATOMBERG & DYSL rigs
 */

#ifndef MODEL_CONFIG_H
#define MODEL_CONFIG_H

#define NUM_INPUTS  {num_inputs}
#define NUM_OUTPUTS {num_inputs}

/* Threshold Configuration */
#define ANOMALY_THRESHOLD     {active_threshold:.6f}f
#define ANOMALY_THRESHOLD_IQR {thresh_iqr:.6f}f
#define ANOMALY_THRESHOLD_OPT {thresh_opt:.6f}f

/* Feature Normalization Parameters (StandardScaler fit on combined nominal data) */
static const float INPUT_MEANS[{num_inputs}] = {{ {in_means_str} }};
static const float INPUT_STDS[{num_inputs}]  = {{ {in_stds_str} }};

/* Telemetry Feature Names ({num_inputs}): */
static const char* const FEATURE_NAMES[{num_inputs}] = {{
    {feature_str}
}};

#endif /* MODEL_CONFIG_H */
"""
    with open(filepath, "w") as f:
        f.write(content)
    return content


def _get_nominal_truth(df_clean, features):
    """
    Returns IsolationForest-based ground-truth anomaly labels (0=normal,1=anomaly).
    Domain hard rules applied first; IF fills in the rest.
    """
    domain_outliers = np.zeros(len(df_clean), dtype=bool)
    if 'Rotational Speed (RPM)' in df_clean.columns:
        domain_outliers |= (df_clean['Rotational Speed (RPM)'] > 50000).values
    if 'Electrical Power (W)' in df_clean.columns:
        domain_outliers |= (df_clean['Electrical Power (W)'] < 0).values
    if 'Thrust (kgf)' in df_clean.columns:
        domain_outliers |= (df_clean['Thrust (kgf)'] < 0).values

    try:
        tmp_scaler = StandardScaler()
        X_tmp = tmp_scaler.fit_transform(df_clean[features].values.astype(np.float32))
        iso = IsolationForest(contamination=0.06, random_state=42)
        iso_out = (iso.fit_predict(X_tmp) == -1)
        ref_truth = (domain_outliers | iso_out).astype(int)
    except Exception:
        ref_truth = domain_outliers.astype(int)

    if ref_truth.sum() == 0:
        # Fallback: flag 3-sigma outliers
        tmp_scaler2 = StandardScaler()
        X2 = tmp_scaler2.fit_transform(df_clean[features].values.astype(np.float32))
        ref_truth = (np.abs(X2).max(axis=1) > 3.0).astype(int)

    return ref_truth


def _discover_telemetry_files(primary_dataset):
    """
    Returns a list of all RD_*.xlsx telemetry files in the workspace,
    with the primary dataset first.
    """
    workspace = os.path.dirname(os.path.abspath(primary_dataset)) \
                if os.path.isabs(primary_dataset) else '.'
    xlsx_files = sorted(glob.glob(os.path.join(workspace, 'RD_*.xlsx')))
    # Ensure primary is first; skip lock files
    result = [primary_dataset]
    for f in xlsx_files:
        base = os.path.basename(f)
        if not base.startswith('~$') and os.path.abspath(f) != os.path.abspath(primary_dataset):
            result.append(f)
    return result


# =========================================================================
# MAIN TRAIN FUNCTION
# =========================================================================
def train(dataset_source="RD_ATOMBERG01_TC1.xlsx",
          epochs=30, batch_size=64, lr=0.003, iqr_k=1.5,
          norm_mode="regime_aware", train_nominal_only=True, verbose=1):
    """
    Multi-dataset Autoencoder training pipeline.
    - Discovers all RD_*.xlsx files and trains on their combined nominal records.
    - Uses 12 core features common to all rigs (no Vibration/Humidity).
    - Regime-aware normalization per Throttle group.
    - Rolling MSE smoothing (window=3) for robust threshold search.
    - Exports TFLite + C headers + parity report.
    """
    features = CORE_FEATURES
    D = len(features)
    regime_col = 'Throttle (%)'
    norm_info  = {'mode': norm_mode, 'regime_col': regime_col}

    # ------------------------------------------------------------------
    # 1. Discover & load all telemetry files
    # ------------------------------------------------------------------
    all_files = _discover_telemetry_files(dataset_source)
    print(f"\n📂 Multi-dataset training: {len(all_files)} file(s) found")

    all_nominal_X   = []   # regime-normalised nominal rows (for training)
    all_full_X      = []   # regime-normalised ALL rows (for threshold opt)
    all_full_truth  = []   # ground-truth labels for threshold opt

    combined_df_clean = None   # keep one df for feature ranges

    for fpath in all_files:
        try:
            df = load_dataset_smart(fpath)
        except Exception as e:
            print(f"  ⚠️  Skipping {fpath}: {e}")
            continue

        present = [c for c in features if c in df.columns]
        if len(present) < 8:
            print(f"  ⚠️  Skipping {fpath}: only {len(present)} core features present")
            continue

        # Fill missing core features with 0 (shouldn't happen with 12 common cols)
        for c in features:
            if c not in df.columns:
                df[c] = 0.0

        df_clean = df[features + ([regime_col] if regime_col not in features else [])].dropna().copy()
        if combined_df_clean is None:
            combined_df_clean = df_clean.copy()

        # Regime-aware normalisation per file
        if norm_mode == 'regime_aware' and regime_col in df_clean.columns:
            reg_means = df_clean.groupby(regime_col)[features].transform('mean')
            reg_stds  = (df_clean.groupby(regime_col)[features]
                         .transform('std').replace(0, 1.0).fillna(1.0))
            X_norm = ((df_clean[features] - reg_means) / reg_stds).values.astype(np.float32)
        else:
            tmp_sc = StandardScaler()
            X_norm = tmp_sc.fit_transform(df_clean[features].values.astype(np.float32))

        # Ground-truth labels for this file
        ref_truth = _get_nominal_truth(df_clean, features)

        nominal_mask = (ref_truth == 0)
        n_nom = int(nominal_mask.sum())
        print(f"  ✅ {os.path.basename(fpath)}: {len(df_clean):,} rows | "
              f"{n_nom:,} nominal | {ref_truth.sum():,} anomalies")

        all_full_X.append(X_norm)
        all_full_truth.append(ref_truth)

        if train_nominal_only:
            all_nominal_X.append(X_norm[nominal_mask])
        else:
            all_nominal_X.append(X_norm)

    if not all_nominal_X:
        raise RuntimeError("No usable telemetry files found.")

    X_train    = np.vstack(all_nominal_X).astype(np.float32)
    X_full     = np.vstack(all_full_X).astype(np.float32)
    truth_full = np.concatenate(all_full_truth).astype(int)

    print(f"\n🏋️  Training on {len(X_train):,} nominal records "
          f"({int(train_nominal_only)} nominal-only flag) across {len(all_files)} file(s)")

    # ------------------------------------------------------------------
    # 2. Fit global scaler on combined nominal data (for C-header & fallback)
    # ------------------------------------------------------------------
    global_scaler = StandardScaler()
    global_scaler.fit(X_train)

    # ------------------------------------------------------------------
    # 3. Build & train Autoencoder
    # ------------------------------------------------------------------
    tf.random.set_seed(42)
    np.random.seed(42)

    inp       = layers.Input(shape=(D,), name='telemetry_input')
    x         = layers.Dense(32, activation='relu', name='enc_1')(inp)
    x         = layers.Dense(16, activation='relu', name='enc_2')(x)
    bottleneck= layers.Dense(8,  activation='relu', name='bottleneck')(x)
    x         = layers.Dense(16, activation='relu', name='dec_1')(bottleneck)
    x         = layers.Dense(32, activation='relu', name='dec_2')(x)
    out       = layers.Dense(D,  activation='linear', name='reconstruction')(x)

    model = models.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss='mse')
    model.fit(X_train, X_train, epochs=epochs, batch_size=batch_size,
              validation_split=0.12, verbose=verbose, shuffle=True)

    # ------------------------------------------------------------------
    # 4. Reconstruct full dataset & smooth MSE
    # ------------------------------------------------------------------
    reconstructed  = model.predict(X_full, batch_size=256, verbose=0)
    mse_errors_raw = np.mean(np.square(X_full - reconstructed), axis=1)
    mse_errors     = smooth_mse(mse_errors_raw, ROLLING_WINDOW)

    # ------------------------------------------------------------------
    # 5. Threshold optimisation (IQR baseline + Max-F1)
    # ------------------------------------------------------------------
    q25, q75  = np.percentile(mse_errors, [25, 75])
    iqr_val   = q75 - q25
    thresh_iqr = float(q75 + iqr_k * iqr_val)

    thresh_report  = optimize_threshold(mse_errors, truth_full, thresh_iqr)
    thresh_opt     = thresh_report['threshold_optimal_f1']
    active_threshold = thresh_opt

    print(f"\n--- Threshold Optimisation ---")
    print(f"IQR Baseline : {thresh_iqr:.6f} | "
          f"F1={thresh_report['metrics_iqr']['f1']:.4f} | "
          f"FAR={thresh_report['metrics_iqr']['far']*100:.2f}%")
    print(f"Optimal (F1) : {thresh_opt:.6f} | "
          f"F1={thresh_report['metrics_optimal']['f1']:.4f} | "
          f"FAR={thresh_report['metrics_optimal']['far']*100:.2f}%")
    print(f"Δ F1={thresh_report['deltas']['delta_f1']:+.4f} | "
          f"Δ FAR={thresh_report['deltas']['delta_far']*100:+.2f}%")

    # ------------------------------------------------------------------
    # 6. Export TFLite
    # ------------------------------------------------------------------
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    with open("anomaly_model.tflite", "wb") as f:
        f.write(tflite_model)

    # ------------------------------------------------------------------
    # 7. FP32 vs TFLite parity check
    # ------------------------------------------------------------------
    parity_info = verify_tflite_parity(
        model, "anomaly_model.tflite",
        X_full[:min(300, len(X_full))]
    )
    print(f"\nParity: {parity_info['status']} (Max diff: {parity_info['max_abs_error']:.8f})")

    # ------------------------------------------------------------------
    # 8. C headers
    # ------------------------------------------------------------------
    generate_c_header(features, global_scaler.mean_, np.sqrt(global_scaler.var_),
                      active_threshold, thresh_iqr, thresh_opt, "model_config.h")
    try:
        convert_tflite_to_c_header("anomaly_model.tflite", "model_data.h")
    except Exception:
        pass

    # ------------------------------------------------------------------
    # 9. Save metadata
    # ------------------------------------------------------------------
    feature_ranges = {}
    if combined_df_clean is not None:
        for feat in features:
            if feat in combined_df_clean.columns:
                feature_ranges[feat] = {
                    'min':  float(combined_df_clean[feat].min()),
                    'max':  float(combined_df_clean[feat].max()),
                    'mean': float(combined_df_clean[feat].mean()),
                }

    metadata = {
        'model_type':              'autoencoder_multidataset_v3',
        'input_features':          features,
        'regime_col':              regime_col,
        'norm_mode':               norm_mode,
        'norm_info':               norm_info,
        'scaler':                  global_scaler,
        'feature_means':           global_scaler.mean_.tolist(),
        'feature_stds':            np.sqrt(global_scaler.var_).tolist(),
        'active_threshold':        active_threshold,
        'anomaly_threshold':       active_threshold,
        'threshold_iqr':           thresh_iqr,
        'threshold_optimal_f1':    thresh_opt,
        'threshold_pr_balanced':   thresh_report['threshold_pr_balanced'],
        'threshold_report':        thresh_report,
        'q25':                     float(q25),
        'q75':                     float(q75),
        'iqr':                     float(iqr_val),
        'rolling_window':          ROLLING_WINDOW,
        'metrics':                 thresh_report['metrics_optimal'],
        'parity_info':             parity_info,
        'total_samples':           len(X_full),
        'nominal_trained_samples': len(X_train),
        'train_nominal_only':      train_nominal_only,
        'trained_on_files':        [os.path.basename(f) for f in all_files],
        'feature_ranges':          feature_ranges,
    }
    joblib.dump(metadata, 'model_metadata.pkl')

    # ------------------------------------------------------------------
    # 10. model_weights.json (for JS / Vercel)
    # ------------------------------------------------------------------
    try:
        w_names = ['enc_1', 'enc_2', 'bottleneck', 'dec_1', 'dec_2', 'reconstruction']
        weights_dict = {}
        for n in w_names:
            w, b = model.get_layer(n).get_weights()
            key = n.replace('reconstruction', 'recon')
            weights_dict[f"w_{key}"] = w.tolist()
            weights_dict[f"b_{key}"] = b.tolist()

        vercel_model = {
            "metadata": {
                "num_inputs":       D,
                "features":         features,
                "active_threshold": active_threshold,
                "threshold_iqr":    thresh_iqr,
                "threshold_opt":    thresh_opt,
                "metrics":          thresh_report['metrics_optimal'],
                "parity_info":      parity_info,
            },
            "weights": weights_dict,
        }
        os.makedirs("api", exist_ok=True)
        os.makedirs("public", exist_ok=True)
        for target in ["model_weights.json", "api/model_weights.json",
                       "public/model_weights.json"]:
            with open(target, "w") as f:
                json.dump(vercel_model, f)
    except Exception:
        pass

    print(f"\n✅ Multi-dataset Training Complete! "
          f"Model feature-set: {len(features)} core features | "
          f"Active threshold (Max-F1): {active_threshold:.6f}")
    return metadata


# =========================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train TinyML Anomaly Detector — Multi-dataset v3")
    parser.add_argument("--dataset", type=str, default="RD_ATOMBERG01_TC1.xlsx",
                        help="Primary dataset (others auto-discovered)")
    parser.add_argument("--epochs",     type=int,   default=30)
    parser.add_argument("--batch-size", type=int,   default=64)
    parser.add_argument("--lr",         type=float, default=0.003)
    parser.add_argument("--norm-mode",  type=str,   default="regime_aware",
                        choices=["regime_aware", "rolling", "global"])
    parser.add_argument("--nominal-only", action="store_true", default=True)
    args = parser.parse_args()

    train(
        dataset_source=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        norm_mode=args.norm_mode,
        train_nominal_only=args.nominal_only,
    )
