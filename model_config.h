/*
 * Auto-Generated TinyML Anomaly Detection Model Configuration Header
 * Target: STM32 Microcontroller / ARM Cortex-M Firmware / Arduino
 * Architecture: Autoencoder | 12-feature cross-dataset core | MSE + Max-F1 Threshold
 * Common features: ATOMBERG & DYSL rigs
 */

#ifndef MODEL_CONFIG_H
#define MODEL_CONFIG_H

#define NUM_INPUTS  12
#define NUM_OUTPUTS 12

/* Threshold Configuration */
#define ANOMALY_THRESHOLD     0.015186f
#define ANOMALY_THRESHOLD_IQR 0.008210f
#define ANOMALY_THRESHOLD_OPT 0.015186f

/* Feature Normalization Parameters (StandardScaler fit on combined nominal data) */
static const float INPUT_MEANS[12] = { 0.000000f, -0.046323f, -0.009457f, -0.003474f, -0.003525f, 0.048572f, -0.022169f, -0.063975f, 0.037784f, -0.057617f, 0.000668f, 0.000000f };
static const float INPUT_STDS[12]  = { 0.000000f, 0.312816f, 0.926076f, 0.763525f, 0.762370f, 0.801497f, 0.689954f, 0.233527f, 0.449627f, 0.203017f, 0.891251f, 0.000000f };

/* Telemetry Feature Names (12): */
static const char* const FEATURE_NAMES[12] = {
    "Throttle (%)",
    "Rotational Speed (RPM)",
    "Voltage (V)",
    "Current (A)",
    "Electrical Power (W)",
    "Thrust (kgf)",
    "Torque (N·m)",
    "Mechanical Power (W)",
    "Propeller Efficiency (gf/W)",
    "Motor Efficiency (%)",
    "Temperature 1 (°C)",
    "Max Temperature (°C)"
};

#endif /* MODEL_CONFIG_H */
