"""
MCU Catalog & Hardware Fit Analysis Engine
==========================================
Provides:
  1. Ingestion & validation of MCU_Boards_Spec_Catalog.xlsx (sheet MCU_Specs)
  2. Usable memory computation (Total - Reserved) & custom MCU creation
  3. Dynamic column & derived feature generation (ratios, products, rolling, custom formulas)
  4. Per-column storage contribution analysis (buffers, scalers, layer 1 weights, window SRAM)
  5. Live MCU storage, compute & latency recalculation
  6. Ranked Board Fit Recommendation engine
  7. Dynamic training, quantization & C-header generation for selected columns
"""

import os
import re
import io
import math
import joblib
import numpy as np
import pandas as pd

# Ensure keras home is inside local workspace for sandboxed execution
if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = os.path.abspath("./.keras")
os.makedirs(os.environ["KERAS_HOME"], exist_ok=True)

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score, roc_curve)

from convert_model import convert_tflite_to_c_header

# Exact column schema defined by MCU_Specs in MCU_Boards_Spec_Catalog.xlsx
MCU_SPECS_COLUMNS = [
    'Board_ID', 'Board_Name', 'MCU_Part_Number', 'Family',
    'Core_Architecture', 'Core_FPU_DSP_Notes', 'Clock_MHz',
    'Total_Flash_KB', 'Total_SRAM_KB', 'Reserved_Flash_Overhead_KB',
    'Reserved_SRAM_Overhead_KB', 'Usable_Flash_KB', 'Usable_SRAM_KB',
    'ADC_Resolution_Bits', 'Max_ADC_Channels', 'Supported_Interfaces',
    'Recommended_Use_Case'
]

NUMERIC_MCU_COLS = [
    'Clock_MHz', 'Total_Flash_KB', 'Total_SRAM_KB',
    'Reserved_Flash_Overhead_KB', 'Reserved_SRAM_Overhead_KB',
    'ADC_Resolution_Bits', 'Max_ADC_Channels'
]


# =========================================================================
# 1. CATALOG INGESTION & VALIDATION
# =========================================================================
def load_mcu_catalog(catalog_source="MCU_Boards_Spec_Catalog.xlsx", sheet_name="MCU_Specs"):
    """
    Loads and validates the MCU board catalog from MCU_Boards_Spec_Catalog.xlsx (sheet MCU_Specs).
    Guarantees:
      - Usable_Flash_KB = Total_Flash_KB - Reserved_Flash_Overhead_KB
      - Usable_SRAM_KB  = Total_SRAM_KB  - Reserved_SRAM_Overhead_KB
      - Non-board / summary rows are safely excluded.
    """
    if isinstance(catalog_source, str) and not os.path.exists(catalog_source):
        raise FileNotFoundError(f"Catalog file not found: {catalog_source}")

    df_raw = pd.read_excel(catalog_source, sheet_name=sheet_name)

    # Ensure required columns exist
    missing_cols = [c for c in MCU_SPECS_COLUMNS if c not in df_raw.columns]
    if missing_cols:
        raise ValueError(f"MCU catalog sheet is missing required columns: {missing_cols}")

    df = df_raw[MCU_SPECS_COLUMNS].copy()

    # Filter out empty or SUMMARY rows
    df = df.dropna(subset=['Board_ID', 'Board_Name'])
    df = df[~df['Board_ID'].astype(str).str.upper().str.startswith('SUMMARY')]
    df = df[~df['Board_Name'].astype(str).str.upper().str.startswith('SUMMARY')]

    # Convert numeric fields
    for col in NUMERIC_MCU_COLS:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

    # Clean text columns
    for col in ['Board_ID', 'Board_Name', 'MCU_Part_Number', 'Family',
                'Core_Architecture', 'Core_FPU_DSP_Notes', 'Supported_Interfaces',
                'Recommended_Use_Case']:
        df[col] = df[col].astype(str).str.strip()

    # Recalculate and strictly enforce Usable Flash and SRAM
    df['Usable_Flash_KB'] = (df['Total_Flash_KB'] - df['Reserved_Flash_Overhead_KB']).clip(lower=0.0)
    df['Usable_SRAM_KB'] = (df['Total_SRAM_KB'] - df['Reserved_SRAM_Overhead_KB']).clip(lower=0.0)

    return df.reset_index(drop=True)


def create_custom_mcu_record(
    board_id="MCU-CUSTOM",
    board_name="User Custom Target MCU",
    part_number="CUSTOM-PART-01",
    family="Custom",
    core_arch="ARM Cortex-M4F / M33",
    fpu_dsp_notes="Hardware FPU, DSP SIMD",
    clock_mhz=168.0,
    total_flash_kb=512.0,
    total_sram_kb=128.0,
    reserved_flash_kb=100.0,
    reserved_sram_kb=24.0,
    adc_resolution_bits=12,
    max_adc_channels=16,
    supported_interfaces="UART, SPI, I2C, CAN",
    recommended_use_case="User Custom Spec"
):
    """Creates a validated custom MCU board dictionary with computed usable memory."""
    clock_mhz = float(clock_mhz)
    total_flash_kb = float(total_flash_kb)
    total_sram_kb = float(total_sram_kb)
    reserved_flash_kb = float(reserved_flash_kb)
    reserved_sram_kb = float(reserved_sram_kb)

    usable_flash_kb = max(0.0, total_flash_kb - reserved_flash_kb)
    usable_sram_kb = max(0.0, total_sram_kb - reserved_sram_kb)

    return {
        'Board_ID': str(board_id).strip(),
        'Board_Name': str(board_name).strip(),
        'MCU_Part_Number': str(part_number).strip(),
        'Family': str(family).strip(),
        'Core_Architecture': str(core_arch).strip(),
        'Core_FPU_DSP_Notes': str(fpu_dsp_notes).strip(),
        'Clock_MHz': clock_mhz,
        'Total_Flash_KB': total_flash_kb,
        'Total_SRAM_KB': total_sram_kb,
        'Reserved_Flash_Overhead_KB': reserved_flash_kb,
        'Reserved_SRAM_Overhead_KB': reserved_sram_kb,
        'Usable_Flash_KB': usable_flash_kb,
        'Usable_SRAM_KB': usable_sram_kb,
        'ADC_Resolution_Bits': int(adc_resolution_bits),
        'Max_ADC_Channels': int(max_adc_channels),
        'Supported_Interfaces': str(supported_interfaces).strip(),
        'Recommended_Use_Case': str(recommended_use_case).strip()
    }


# =========================================================================
# 2. DERIVED FEATURES ENGINE
# =========================================================================
def calculate_derived_feature(df, feature_type, col_a, col_b=None, param=50, custom_formula=None):
    """
    Computes a derived numeric column with safe zero, null, and inf handling.
    Supported types:
      - 'ratio': col_a / (col_b + epsilon)
      - 'product': col_a * col_b
      - 'difference': col_a - col_b
      - 'rolling_mean': col_a.rolling(param).mean()
      - 'rolling_std': col_a.rolling(param).std()
      - 'rate_of_change': col_a.diff() / dt
      - 'custom': evaluates safe expression from df columns
    """
    series_a = pd.to_numeric(df[col_a], errors='coerce').fillna(0.0) if col_a in df.columns else None

    if feature_type in ['ratio', 'product', 'difference'] and col_b:
        series_b = pd.to_numeric(df[col_b], errors='coerce').fillna(0.0) if col_b in df.columns else None
    else:
        series_b = None

    if feature_type == 'ratio':
        if series_a is None or series_b is None:
            return pd.Series(0.0, index=df.index)
        eps = 1e-5
        denom = series_b.replace(0, eps).fillna(eps)
        # Avoid division by values extremely close to zero
        denom = denom.apply(lambda x: eps if abs(x) < eps else x)
        res = series_a / denom
        res = res.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return res.clip(lower=-1e5, upper=1e5)

    elif feature_type == 'product':
        if series_a is None or series_b is None:
            return pd.Series(0.0, index=df.index)
        return (series_a * series_b).fillna(0.0)

    elif feature_type == 'difference':
        if series_a is None or series_b is None:
            return pd.Series(0.0, index=df.index)
        return (series_a - series_b).fillna(0.0)

    elif feature_type == 'rolling_mean':
        if series_a is None:
            return pd.Series(0.0, index=df.index)
        w = max(2, int(param))
        return series_a.rolling(window=w, min_periods=1).mean().bfill().fillna(0.0)

    elif feature_type == 'rolling_std':
        if series_a is None:
            return pd.Series(0.0, index=df.index)
        w = max(2, int(param))
        return series_a.rolling(window=w, min_periods=1).std().bfill().fillna(0.0)

    elif feature_type == 'rate_of_change':
        if series_a is None:
            return pd.Series(0.0, index=df.index)
        return series_a.diff().fillna(0.0)

    elif feature_type == 'custom' and custom_formula:
        # Safe evaluation of mathematical expressions referencing df columns
        safe_env = {
            'abs': np.abs,
            'sqrt': np.sqrt,
            'log': lambda x: np.log(np.maximum(1e-7, x)),
            'exp': np.exp,
            'sin': np.sin,
            'cos': np.cos,
            'min': np.minimum,
            'max': np.maximum
        }
        for c in df.select_dtypes(include=[np.number]).columns:
            # Clean identifier
            safe_name = re.sub(r'[^a-zA-Z0-9_]', '_', c)
            safe_env[safe_name] = pd.to_numeric(df[c], errors='coerce').fillna(0.0).values
            safe_env[c] = pd.to_numeric(df[c], errors='coerce').fillna(0.0).values

        # Replace operators safely
        try:
            val = eval(custom_formula, {"__builtins__": {}}, safe_env)
            if isinstance(val, (int, float)):
                res = pd.Series(float(val), index=df.index)
            else:
                res = pd.Series(val, index=df.index)
            res = res.replace([np.inf, -np.inf], np.nan).fillna(0.0)
            return res
        except Exception as e:
            return pd.Series(0.0, index=df.index)

    return pd.Series(0.0, index=df.index)


# =========================================================================
# 3. PER-COLUMN STORAGE CONTRIBUTION
# =========================================================================
def compute_column_storage_contributions(columns, is_derived_map=None, window_size=50, first_layer_neurons=32):
    """
    Computes per-column memory contribution:
      - Raw/derived input buffer bytes (Single sample Float32 = 4 bytes, INT8 = 1 byte)
      - Scaler mean & std bytes (2 x Float32 = 8 bytes)
      - First-layer neural network weight contribution (neurons * 1 byte for INT8, neurons * 4 bytes for FP32)
      - Sliding-window SRAM contribution (window_size * 4 bytes)
    """
    if is_derived_map is None:
        is_derived_map = {}

    rows = []
    total_in_buf = 0
    total_scaler = 0
    total_l1_int8 = 0
    total_l1_fp32 = 0
    total_win_sram = 0

    for col in columns:
        is_der = is_derived_map.get(col, False)
        in_buf_bytes = 4  # 1 sample float32 input register
        scaler_bytes = 8  # 4 bytes mean + 4 bytes std (Float32)
        l1_weights_int8 = first_layer_neurons * 1  # 32 weights in INT8
        l1_weights_fp32 = first_layer_neurons * 4  # 32 weights in FP32
        win_sram_bytes = window_size * 4           # ring buffer in SRAM (float32)

        total_bytes_col = in_buf_bytes + scaler_bytes + l1_weights_int8 + win_sram_bytes

        total_in_buf += in_buf_bytes
        total_scaler += scaler_bytes
        total_l1_int8 += l1_weights_int8
        total_l1_fp32 += l1_weights_fp32
        total_win_sram += win_sram_bytes

        rows.append({
            'Column_Name': col,
            'Feature_Type': 'Derived Feature' if is_der else 'Raw Telemetry',
            'Input_Buffer_Bytes': in_buf_bytes,
            'Scaler_Param_Bytes': scaler_bytes,
            'Layer1_Weights_INT8_Bytes': l1_weights_int8,
            'Layer1_Weights_FP32_Bytes': l1_weights_fp32,
            'Sliding_Window_SRAM_Bytes': win_sram_bytes,
            'Total_Column_Bytes': total_bytes_col
        })

    summary = {
        'total_columns': len(columns),
        'total_input_buffer_bytes': total_in_buf,
        'total_scaler_param_bytes': total_scaler,
        'total_layer1_weights_int8_bytes': total_l1_int8,
        'total_layer1_weights_fp32_bytes': total_l1_fp32,
        'total_sliding_window_sram_bytes': total_win_sram,
        'total_storage_bytes': sum(r['Total_Column_Bytes'] for r in rows),
        'total_storage_kb': sum(r['Total_Column_Bytes'] for r in rows) / 1024.0
    }

    return pd.DataFrame(rows), summary


# =========================================================================
# 4. LIVE BOARD STORAGE & PERFORMANCE RECALCULATION
# =========================================================================
def calculate_network_specs(num_inputs, num_outputs=None):
    """
    Computes parameter count and MACs for standard TinyML autoencoder architecture:
      Input(num_inputs) -> Dense(32) -> Dense(16) -> Dense(8) -> Dense(16) -> Dense(32) -> Dense(num_outputs)
    """
    if num_outputs is None:
        num_outputs = num_inputs

    # Layer dimensions
    # Layer 1: num_inputs -> 32
    # Layer 2: 32 -> 16
    # Layer 3: 16 -> 8
    # Layer 4: 8 -> 16
    # Layer 5: 16 -> 32
    # Layer 6: 32 -> num_outputs

    params_l1 = num_inputs * 32 + 32
    macs_l1   = num_inputs * 32

    params_l2 = 32 * 16 + 16      # 528
    macs_l2   = 32 * 16           # 512

    params_l3 = 16 * 8 + 8        # 136
    macs_l3   = 16 * 8            # 128

    params_l4 = 8 * 16 + 16       # 144
    macs_l4   = 8 * 16            # 128

    params_l5 = 16 * 32 + 32      # 544
    macs_l5   = 16 * 32           # 512

    params_l6 = 32 * num_outputs + num_outputs
    macs_l6   = 32 * num_outputs

    total_params = params_l1 + params_l2 + params_l3 + params_l4 + params_l5 + params_l6
    total_macs = macs_l1 + macs_l2 + macs_l3 + macs_l4 + macs_l5 + macs_l6

    return {
        'num_inputs': num_inputs,
        'num_outputs': num_outputs,
        'total_params': total_params,
        'total_macs': total_macs,
        'layer_breakdown': [
            {'layer': 'Dense_1 (Encoder)', 'shape': f'({num_inputs}, 32)', 'params': params_l1, 'macs': macs_l1},
            {'layer': 'Dense_2 (Encoder)', 'shape': '(32, 16)', 'params': params_l2, 'macs': macs_l2},
            {'layer': 'Bottleneck', 'shape': '(16, 8)', 'params': params_l3, 'macs': macs_l3},
            {'layer': 'Dense_3 (Decoder)', 'shape': '(8, 16)', 'params': params_l4, 'macs': macs_l4},
            {'layer': 'Dense_4 (Decoder)', 'shape': '(16, 32)', 'params': params_l5, 'macs': macs_l5},
            {'layer': 'Output Reconstruction', 'shape': f'(32, {num_outputs})', 'params': params_l6, 'macs': macs_l6},
        ]
    }


def estimate_latency_ms(clock_mhz, core_architecture, core_fpu_dsp_notes, total_macs):
    """
    Calculates estimated inference latency in ms based on CPU clock, architecture, FPU & DSP SIMD capability.
    """
    clock_mhz = max(1.0, float(clock_mhz))
    core_str = str(core_architecture).lower() + " " + str(core_fpu_dsp_notes).lower()

    # Cycles per INT8 MAC operation based on hardware core instruction set
    if "cortex-m7" in core_str or "superscalar" in core_str:
        cycles_per_mac = 1.1   # Dual-issue superscalar pipeline
    elif "m33" in core_str and "dsp" in core_str:
        cycles_per_mac = 1.3   # Cortex-M33 with DSP extensions
    elif "cortex-m4" in core_str or "simd" in core_str or "vector" in core_str:
        cycles_per_mac = 1.4   # CMSIS-NN SIMD instruction SMLAD
    elif "esp32-s3" in core_str or "lx7" in core_str:
        cycles_per_mac = 1.2   # ESP32-S3 AI vector SIMD instructions
    elif "esp32" in core_str or "xtensa" in core_str:
        cycles_per_mac = 2.0   # Xtensa dual-core standard ALU
    elif "no hardware fpu" in core_str or "cortex-m3" in core_str or "cortex-m0" in core_str:
        cycles_per_mac = 6.5   # Pure integer ALU without DSP SIMD
    else:
        cycles_per_mac = 2.0

    # Layer invocation & activation overhead (TFLite Micro op dispatch)
    tflm_overhead_cycles = 1800.0

    total_cycles = (total_macs * cycles_per_mac) + tflm_overhead_cycles
    latency_ms = (total_cycles / (clock_mhz * 1e6)) * 1000.0
    return max(0.005, latency_ms)


def evaluate_board_fit(
    board_row,
    num_inputs,
    num_outputs=None,
    num_raw_analog_inputs=None,
    window_size=50,
    exact_tflite_bytes=None,
    exact_tensor_arena_bytes=None,
    safety_margin_pct=0.20
):
    """
    Evaluates how the active model and feature configuration fits onto a target MCU board.
    Matches the exact formulas in MCU_Boards_Spec_Catalog.xlsx (Board_Fit_Calculator sheet):
      - Flash_Usage_% = Model_Flash_Size_KB / Usable_Flash_KB
      - SRAM_Usage_%  = (Model_Tensor_Arena_SRAM_KB + Input_Window_Buffer_SRAM_KB) / Usable_SRAM_KB
      - Status = IF(OR(Flash>1, SRAM>1), "EXCEEDS MEMORY", IF(OR(Flash>(1-Safety), SRAM>(1-Safety)), "TIGHT FIT", "COMFORTABLE FIT"))
    """
    if num_outputs is None:
        num_outputs = num_inputs
    if num_raw_analog_inputs is None:
        num_raw_analog_inputs = num_inputs

    net_specs = calculate_network_specs(num_inputs, num_outputs)

    # 1. Flash memory estimation or exact measurement
    if exact_tflite_bytes is not None and exact_tflite_bytes > 0:
        model_flash_kb = (exact_tflite_bytes + (num_inputs * 8) + 1024) / 1024.0
        model_source = "Exact Measured .tflite"
    else:
        # Quantized INT8 weights (~1 byte/param) + TFLite flatbuffer schema/metadata (~4.5 KB) + scaler metadata
        est_tflite_bytes = (net_specs['total_params'] * 1) + 4600 + (num_inputs * 8)
        model_flash_kb = est_tflite_bytes / 1024.0
        model_source = "Estimated Architecture"

    # 2. SRAM memory estimation or exact measurement
    if exact_tensor_arena_bytes is not None and exact_tensor_arena_bytes > 0:
        tensor_arena_kb = exact_tensor_arena_bytes / 1024.0
    else:
        # Static scratchpad arena for activation buffers + runtime structures
        tensor_arena_kb = 12.0  # Standard TFLite Micro arena benchmark for this topology

    input_window_buffer_kb = (num_inputs * window_size * 4) / 1024.0
    total_model_sram_kb = tensor_arena_kb + input_window_buffer_kb

    # Board Specs
    total_flash_kb = float(board_row['Total_Flash_KB'])
    total_sram_kb = float(board_row['Total_SRAM_KB'])
    reserved_flash_kb = float(board_row['Reserved_Flash_Overhead_KB'])
    reserved_sram_kb = float(board_row['Reserved_SRAM_Overhead_KB'])
    usable_flash_kb = max(0.001, float(board_row['Usable_Flash_KB']))
    usable_sram_kb = max(0.001, float(board_row['Usable_SRAM_KB']))
    clock_mhz = float(board_row['Clock_MHz'])
    max_adc_channels = int(board_row['Max_ADC_Channels'])

    total_flash_used_kb = reserved_flash_kb + model_flash_kb
    total_sram_used_kb = reserved_sram_kb + total_model_sram_kb

    flash_usage_pct_usable = (model_flash_kb / usable_flash_kb) * 100.0
    sram_usage_pct_usable = (total_model_sram_kb / usable_sram_kb) * 100.0

    flash_usage_pct_total = (total_flash_used_kb / total_flash_kb) * 100.0
    sram_usage_pct_total = (total_sram_used_kb / total_sram_kb) * 100.0

    # Remaining Usable Headroom
    remaining_usable_flash_kb = usable_flash_kb - model_flash_kb
    remaining_usable_sram_kb = usable_sram_kb - total_model_sram_kb

    # Fit Status logic matching spreadsheet
    f_ratio = model_flash_kb / usable_flash_kb
    s_ratio = total_model_sram_kb / usable_sram_kb
    tight_threshold = 1.0 - safety_margin_pct

    if f_ratio > 1.0 or s_ratio > 1.0:
        fit_status = "EXCEEDS MEMORY"
        status_color = "#ef4444"  # Red
        status_badge = "🔴 EXCEEDS MEMORY"
    elif f_ratio > tight_threshold or s_ratio > tight_threshold:
        fit_status = "TIGHT FIT"
        status_color = "#f59e0b"  # Amber
        status_badge = "🟡 TIGHT FIT"
    else:
        fit_status = "COMFORTABLE FIT"
        status_color = "#10b981"  # Emerald Green
        status_badge = "🟢 COMFORTABLE FIT"

    # Compute Latency
    latency_ms = estimate_latency_ms(
        clock_mhz,
        board_row['Core_Architecture'],
        board_row['Core_FPU_DSP_Notes'],
        net_specs['total_macs']
    )

    # ADC Channel Check
    adc_ok = (num_raw_analog_inputs <= max_adc_channels)
    if adc_ok:
        adc_status = f"✅ OK ({num_raw_analog_inputs}/{max_adc_channels} Channels)"
    else:
        adc_status = f"⚠️ EXCEEDED ({num_raw_analog_inputs} > {max_adc_channels} Max ADC Channels)"

    return {
        'board_id': board_row['Board_ID'],
        'board_name': board_row['Board_Name'],
        'part_number': board_row['MCU_Part_Number'],
        'family': board_row['Family'],
        'core_arch': board_row['Core_Architecture'],
        'fpu_notes': board_row['Core_FPU_DSP_Notes'],
        'clock_mhz': clock_mhz,
        'total_flash_kb': total_flash_kb,
        'total_sram_kb': total_sram_kb,
        'reserved_flash_kb': reserved_flash_kb,
        'reserved_sram_kb': reserved_sram_kb,
        'usable_flash_kb': usable_flash_kb,
        'usable_sram_kb': usable_sram_kb,
        'model_flash_kb': model_flash_kb,
        'tensor_arena_kb': tensor_arena_kb,
        'input_window_buffer_kb': input_window_buffer_kb,
        'total_model_sram_kb': total_model_sram_kb,
        'total_flash_used_kb': total_flash_used_kb,
        'total_sram_used_kb': total_sram_used_kb,
        'flash_usage_pct_usable': flash_usage_pct_usable,
        'sram_usage_pct_usable': sram_usage_pct_usable,
        'flash_usage_pct_total': flash_usage_pct_total,
        'sram_usage_pct_total': sram_usage_pct_total,
        'remaining_usable_flash_kb': remaining_usable_flash_kb,
        'remaining_usable_sram_kb': remaining_usable_sram_kb,
        'fit_status': fit_status,
        'status_color': status_color,
        'status_badge': status_badge,
        'safety_margin_pct': safety_margin_pct,
        'total_params': net_specs['total_params'],
        'total_macs': net_specs['total_macs'],
        'estimated_latency_ms': latency_ms,
        'adc_channels_required': num_raw_analog_inputs,
        'max_adc_channels': max_adc_channels,
        'adc_status': adc_status,
        'adc_ok': adc_ok,
        'supported_interfaces': board_row['Supported_Interfaces'],
        'recommended_use_case': board_row['Recommended_Use_Case'],
        'model_source': model_source
    }


# =========================================================================
# 5. RANKED BOARD RECOMMENDATIONS ENGINE
# =========================================================================
def rank_mcu_boards(
    catalog_df,
    num_inputs,
    num_outputs=None,
    num_raw_analog_inputs=None,
    window_size=50,
    exact_tflite_bytes=None,
    exact_tensor_arena_bytes=None,
    safety_margin_pct=0.20
):
    """
    Evaluates and ranks all boards in the catalog.
    Ranking criteria:
      1. Fit Status: COMFORTABLE FIT > TIGHT FIT > EXCEEDS MEMORY
      2. ADC Compatibility (ADC Passed preferred)
      3. Available SRAM & Flash Headroom (Balanced % available)
      4. Estimated Latency (lower is faster)
    """
    results = []
    for _, row in catalog_df.iterrows():
        eval_res = evaluate_board_fit(
            row,
            num_inputs=num_inputs,
            num_outputs=num_outputs,
            num_raw_analog_inputs=num_raw_analog_inputs,
            window_size=window_size,
            exact_tflite_bytes=exact_tflite_bytes,
            exact_tensor_arena_bytes=exact_tensor_arena_bytes,
            safety_margin_pct=safety_margin_pct
        )
        results.append(eval_res)

    df_eval = pd.DataFrame(results)

    # Sort score:
    # Status priority: COMFORTABLE = 3, TIGHT = 2, EXCEEDS = 1
    status_weights = {'COMFORTABLE FIT': 3, 'TIGHT FIT': 2, 'EXCEEDS MEMORY': 1}
    df_eval['status_score'] = df_eval['fit_status'].map(status_weights)
    df_eval['adc_score'] = df_eval['adc_ok'].astype(int)

    # Combined headroom metric: min(free_flash_pct, free_sram_pct)
    df_eval['free_flash_pct'] = (100.0 - df_eval['flash_usage_pct_usable']).clip(lower=0.0)
    df_eval['free_sram_pct']  = (100.0 - df_eval['sram_usage_pct_usable']).clip(lower=0.0)
    df_eval['min_headroom_pct'] = np.minimum(df_eval['free_flash_pct'], df_eval['free_sram_pct'])

    df_eval = df_eval.sort_values(
        by=['status_score', 'adc_score', 'min_headroom_pct', 'estimated_latency_ms'],
        ascending=[False, False, False, True]
    ).reset_index(drop=True)

    df_eval['Rank'] = [f"#{i+1}" for i in range(len(df_eval))]
    return df_eval


# =========================================================================
# 6. DYNAMIC TRAINING, QUANTIZATION & EXPORT
# =========================================================================
def train_and_quantize_columns(
    df,
    input_features,
    output_features=None,
    epochs=25,
    batch_size=64,
    lr=0.003,
    iqr_k=1.5,
    norm_mode="regime_aware",
    regime_col="Throttle (%)",
    train_nominal_only=True
):
    """
    Trains Autoencoder strictly on the user-selected input and output/target columns.
    Quantizes model to INT8/Float TFLite flatbuffer, evaluates parity, and exports:
      - anomaly_model.tflite
      - model_metadata.pkl
      - model_config.h
      - model_data.h
    Returns training results dictionary with exact byte sizes and validation metrics.
    """
    if not input_features:
        raise ValueError("At least one input feature must be selected for training.")

    if output_features is None:
        output_features = list(input_features)

    num_inputs = len(input_features)
    num_outputs = len(output_features)

    # Ensure all selected features exist in df
    for col in input_features + output_features:
        if col not in df.columns:
            df[col] = 0.0

    clean_df = df[input_features + ([regime_col] if regime_col and regime_col in df.columns and regime_col not in input_features else [])].dropna().copy()

    # Normalization
    if norm_mode == "regime_aware" and regime_col and regime_col in clean_df.columns:
        reg_means = clean_df.groupby(regime_col)[input_features].transform('mean')
        reg_stds  = clean_df.groupby(regime_col)[input_features].transform('std').replace(0, 1.0).fillna(1.0)
        X_norm = ((clean_df[input_features] - reg_means) / reg_stds).values.astype(np.float32)
        global_scaler = StandardScaler().fit(clean_df[input_features].values.astype(np.float32))
    elif norm_mode == "rolling":
        r_mean = clean_df[input_features].rolling(50, min_periods=1).mean()
        r_std = clean_df[input_features].rolling(50, min_periods=1).std().replace(0, 1.0).fillna(1.0)
        X_norm = ((clean_df[input_features] - r_mean) / r_std).values.astype(np.float32)
        global_scaler = StandardScaler().fit(clean_df[input_features].values.astype(np.float32))
    else:
        global_scaler = StandardScaler()
        X_norm = global_scaler.fit_transform(clean_df[input_features].values.astype(np.float32))

    # Reference Ground Truth for Anomaly Benchmark
    domain_outliers = np.zeros(len(clean_df), dtype=bool)
    if 'Rotational Speed (RPM)' in clean_df.columns:
        domain_outliers |= (clean_df['Rotational Speed (RPM)'] > 50000).values
    if 'Electrical Power (W)' in clean_df.columns:
        domain_outliers |= (clean_df['Electrical Power (W)'] < 0).values
    if 'Thrust (kgf)' in clean_df.columns:
        domain_outliers |= (clean_df['Thrust (kgf)'] < 0).values

    try:
        iso = IsolationForest(contamination=0.06, random_state=42)
        ref_truth = (domain_outliers | (iso.fit_predict(X_norm) == -1)).astype(int)
    except Exception:
        ref_truth = domain_outliers.astype(int)

    if ref_truth.sum() == 0:
        ref_truth = (np.abs(X_norm).max(axis=1) > 3.0).astype(int)

    # Train on nominal data if requested
    if train_nominal_only and (ref_truth == 0).sum() > 50:
        X_train = X_norm[ref_truth == 0]
    else:
        X_train = X_norm

    # Build Keras Autoencoder Model
    import tensorflow as tf
    from tensorflow.keras import layers, models
    tf.random.set_seed(42)
    np.random.seed(42)

    inputs = layers.Input(shape=(num_inputs,), name='telemetry_input')
    x = layers.Dense(32, activation='relu', name='enc_1')(inputs)
    x = layers.Dense(16, activation='relu', name='enc_2')(x)
    bottleneck = layers.Dense(8, activation='relu', name='bottleneck')(x)
    x = layers.Dense(16, activation='relu', name='dec_1')(bottleneck)
    x = layers.Dense(32, activation='relu', name='dec_2')(x)
    outputs = layers.Dense(num_outputs, activation='linear', name='reconstruction')(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss='mse')

    # Train model
    model.fit(
        X_train, X_train if num_outputs == num_inputs else clean_df[output_features].values[:len(X_train)],
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.12,
        verbose=0,
        shuffle=True
    )

    # Compute reconstruction errors
    reconstructed = model.predict(X_norm, batch_size=256, verbose=0)
    target_comp = X_norm if num_outputs == num_inputs else clean_df[output_features].values
    mse_errors = np.mean(np.square(target_comp - reconstructed), axis=1)

    # Threshold optimization
    q25, q75 = np.percentile(mse_errors, [25, 75])
    iqr = q75 - q25
    thresh_iqr = float(q75 + iqr_k * iqr)

    candidate_thresholds = np.unique(np.percentile(mse_errors, np.linspace(40, 99.8, 250)))
    best_f1 = -1.0
    thresh_opt = thresh_iqr
    for t in candidate_thresholds:
        pred = (mse_errors > t).astype(int)
        score = f1_score(ref_truth, pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            thresh_opt = float(t)

    # Compute validation metrics
    pred_opt = (mse_errors > thresh_opt).astype(int)
    cm = confusion_matrix(ref_truth, pred_opt, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    acc = float(accuracy_score(ref_truth, pred_opt))
    prec = float(precision_score(ref_truth, pred_opt, zero_division=0))
    rec = float(recall_score(ref_truth, pred_opt, zero_division=0))
    f1_val = float(f1_score(ref_truth, pred_opt, zero_division=0))
    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    far = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    try:
        fpr, tpr_a, _ = roc_curve(ref_truth, mse_errors)
        auc_val = float(roc_auc_score(ref_truth, mse_errors))
    except Exception:
        auc_val = 0.5
        fpr, tpr_a = np.array([0, 1]), np.array([0, 1])

    # Convert to TFLite (Quantized)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model_bytes = converter.convert()

    tflite_path = "anomaly_model.tflite"
    with open(tflite_path, "wb") as f:
        f.write(tflite_model_bytes)

    exact_tflite_size_bytes = len(tflite_model_bytes)

    # Verify Numerical Parity on TFLite Micro runtime
    interp = tf.lite.Interpreter(model_content=tflite_model_bytes)
    in_idx = interp.get_input_details()[0]['index']
    out_idx = interp.get_output_details()[0]['index']
    test_sub = X_norm[:min(200, len(X_norm))]
    interp.resize_tensor_input(in_idx, [len(test_sub), num_inputs])
    interp.allocate_tensors()
    interp.set_tensor(in_idx, test_sub)
    interp.invoke()
    tflite_out = interp.get_tensor(out_idx)

    keras_out = model.predict(test_sub, verbose=0)
    parity_diff = np.abs(keras_out - tflite_out)
    max_parity_err = float(np.max(parity_diff))
    mean_parity_err = float(np.mean(parity_diff))
    parity_status = "✅ PERFECT FP32-TFLITE PARITY" if max_parity_err < 1e-4 else "⚠️ PARITY DRIFT"

    # Generate C Header (model_config.h)
    means_str = ", ".join([f"{m:.6f}f" for m in global_scaler.mean_])
    stds_str = ", ".join([f"{s:.6f}f" for s in np.sqrt(global_scaler.var_)])
    feat_names_str = ",\n    ".join([f'"{f}"' for f in input_features])

    config_c_content = f"""/*
 * Auto-Generated TinyML Anomaly Detection Model Configuration Header
 * Dynamically generated for {num_inputs} selected features.
 */

#ifndef MODEL_CONFIG_H
#define MODEL_CONFIG_H

#define NUM_INPUTS {num_inputs}
#define NUM_OUTPUTS {num_outputs}

#define ANOMALY_THRESHOLD {thresh_opt:.6f}f
#define ANOMALY_THRESHOLD_IQR {thresh_iqr:.6f}f
#define ANOMALY_THRESHOLD_OPT {thresh_opt:.6f}f

static const float INPUT_MEANS[{num_inputs}] = {{ {means_str} }};
static const float INPUT_STDS[{num_inputs}] = {{ {stds_str} }};

static const char* const FEATURE_NAMES[{num_inputs}] = {{
    {feat_names_str}
}};

#endif /* MODEL_CONFIG_H */
"""
    with open("model_config.h", "w") as f:
        f.write(config_c_content)

    # Generate C byte array header (model_data.h)
    convert_tflite_to_c_header(tflite_path, "model_data.h")

    # Save model metadata
    metadata = {
        'model_type': 'autoencoder_dynamic_columns',
        'input_features': input_features,
        'output_features': output_features,
        'regime_col': regime_col,
        'norm_mode': norm_mode,
        'scaler': global_scaler,
        'feature_means': global_scaler.mean_.tolist(),
        'feature_stds': np.sqrt(global_scaler.var_).tolist(),
        'active_threshold': thresh_opt,
        'anomaly_threshold': thresh_opt,
        'threshold_iqr': thresh_iqr,
        'threshold_optimal_f1': thresh_opt,
        'q25': float(q25),
        'q75': float(q75),
        'iqr': float(iqr),
        'exact_tflite_bytes': exact_tflite_size_bytes,
        'metrics': {
            'accuracy': acc, 'precision': prec, 'recall': rec,
            'f1': f1_val, 'tpr': tpr, 'far': far, 'roc_auc': auc_val, 'cm': cm
        },
        'parity_info': {
            'max_abs_error': max_parity_err,
            'mean_abs_error': mean_parity_err,
            'status': parity_status
        },
        'total_samples': len(clean_df),
        'train_nominal_only': train_nominal_only,
        'feature_ranges': {
            feat: {'min': float(clean_df[feat].min()), 'max': float(clean_df[feat].max()), 'mean': float(clean_df[feat].mean())}
            for feat in input_features if feat in clean_df.columns
        }
    }
    joblib.dump(metadata, 'model_metadata.pkl')

    return {
        'success': True,
        'num_inputs': num_inputs,
        'num_outputs': num_outputs,
        'exact_tflite_bytes': exact_tflite_size_bytes,
        'exact_tflite_kb': exact_tflite_size_bytes / 1024.0,
        'active_threshold': thresh_opt,
        'thresh_iqr': thresh_iqr,
        'metrics': metadata['metrics'],
        'parity_info': metadata['parity_info'],
        'metadata': metadata
    }
