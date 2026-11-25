import os
import zipfile
import io

def generate_arduino_sketch():
    return """/*
 * TinyML Anomaly Detection - Arduino Sketch
 * Architecture: Autoencoder Reconstruction Error (MSE) & IQR Threshold
 * Compatibility: Arduino Nano 33 BLE / ESP32 / Teensy 4.0 / STM32 (via STM32Core)
 */

#include "model_config.h"
#include "model_data.h"

// Note: Ensure TensorFlowLite_ESP32 or Harvard_TFLiteMicro library is installed in Arduino IDE
#include <TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

constexpr int kTensorArenaSize = 16 * 1024;
alignas(16) static uint8_t tensor_arena[kTensorArenaSize];

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

void setup() {
    Serial.begin(115200);
    while (!Serial && millis() < 3000);

    Serial.println("=========================================");
    Serial.println("🚀 TinyML Telemetry Anomaly Detector");
    Serial.println("=========================================");

    model = tflite::GetModel(g_model);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("❌ Model schema mismatch error!");
        return;
    }

    static tflite::AllOpsResolver resolver;
    static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, kTensorArenaSize);
    interpreter = &static_interpreter;

    TfLiteStatus allocate_status = interpreter->AllocateTensors();
    if (allocate_status != kTfLiteOk) {
        Serial.println("❌ AllocateTensors() failed!");
        return;
    }

    input = interpreter->input(0);
    output = interpreter->output(0);
    Serial.println("✅ TinyML Autoencoder initialized successfully!");
}

unsigned long sample_count = 0;

void loop() {
    sample_count++;
    float current_telemetry[NUM_INPUTS];

    // Read or simulate telemetry values
    bool inject_anomaly = (sample_count % 12 == 0);
    for (int i = 0; i < NUM_INPUTS; i++) {
        current_telemetry[i] = INPUT_MEANS[i] + ((float)random(-50, 50) / 100.0f) * INPUT_STDS[i] * 0.4f;
        if (inject_anomaly && (i == 1 || i == 3 || i == 4)) {
            // Simulated spike
            current_telemetry[i] += 4.0f * INPUT_STDS[i];
        }
    }

    // Normalize inputs
    for (int i = 0; i < NUM_INPUTS; i++) {
        float std_val = (INPUT_STDS[i] == 0.0f) ? 1.0f : INPUT_STDS[i];
        input->data.f[i] = (current_telemetry[i] - INPUT_MEANS[i]) / std_val;
    }

    // Invoke Inference
    TfLiteStatus invoke_status = interpreter->Invoke();
    if (invoke_status != kTfLiteOk) {
        Serial.println("❌ Inference Invoke failed!");
        delay(1000);
        return;
    }

    // Compute Reconstruction Error (MSE)
    float mse = 0.0f;
    for (int i = 0; i < NUM_INPUTS; i++) {
        float diff = input->data.f[i] - output->data.f[i];
        mse += diff * diff;
    }
    mse /= (float)NUM_INPUTS;

    bool is_anomaly = (mse > ANOMALY_THRESHOLD);
    float anomaly_score = mse / (ANOMALY_THRESHOLD > 0.0f ? ANOMALY_THRESHOLD : 1.0f);

    // Structured Serial Telemetry Output
    Serial.print("[MCU_TELEMETRY] SAMPLE=");
    Serial.print(sample_count);
    Serial.print(", STATUS=");
    Serial.print(is_anomaly ? "ANOMALY" : "NORMAL");
    Serial.print(", MSE=");
    Serial.print(mse, 5);
    Serial.print(", THRESHOLD=");
    Serial.print(ANOMALY_THRESHOLD, 5);
    Serial.print(", SCORE=");
    Serial.print(anomaly_score, 2);
    Serial.print(", CH0=");
    Serial.println(current_telemetry[0], 2);

    delay(300);
}
"""

def generate_platformio_ini():
    return """; PlatformIO Project Configuration File for TinyML Anomaly Detector
[platformio]
default_envs = stm32f407_discovery

[env:stm32f407_discovery]
platform = ststm32
board = discovery_f407vg
framework = stm32cube
build_flags =
    -O3
    -mfloat-abi=hard
    -mfpu=fpv4-sp-d16
lib_deps =
    tensorflow/TensorFlowLiteMicro

[env:esp32dev]
platform = espressif32
board = esp32dev
framework = arduino
monitor_speed = 115200
lib_deps =
    tanakamasayuki/TensorFlowLite_ESP32

[env:nano33ble]
platform = nordicnrf52
board = nano33ble
framework = arduino
monitor_speed = 115200
"""

def generate_makefile():
    return """# Makefile for ARM Cortex-M TinyML Compilation
CC = arm-none-eabi-gcc
CXX = arm-none-eabi-g++
OBJCOPY = arm-none-eabi-objcopy

MCU = -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard
CFLAGS = $(MCU) -O2 -Wall -I.
CXXFLAGS = $(CFLAGS) -std=c++17 -fno-rtti -fno-exceptions

SRCS = main_tflm.cpp
TARGET = firmware

all: $(TARGET).elf $(TARGET).bin

$(TARGET).elf: $(SRCS)
\t$(CXX) $(CXXFLAGS) $(SRCS) -o $@

$(TARGET).bin: $(TARGET).elf
\t$(OBJCOPY) -O binary $< $@

clean:
\trm -f *.o *.elf *.bin
"""

def generate_readme():
    return """# 🚀 TinyML Anomaly Detector Microcontroller Deployment Guide

This package contains everything needed to run your trained TensorFlow Lite Micro Anomaly Detector on a **Physical Microcontroller** or inside the **Renode Emulator**.

---

## 📁 Included Files:
1. `model_data.h` - C byte array representation of your trained Autoencoder `.tflite` model.
2. `model_config.h` - Feature scaling means, standard deviations, and IQR anomaly threshold.
3. `main_tflm.cpp` - C++ main application entry point with TFLite Micro interpreter runtime loop.
4. `Arduino_Sketch.ino` - Complete ready-to-flash sketch for Arduino IDE (ESP32 / Nano 33 BLE / Teensy).
5. `platformio.ini` - PlatformIO build settings for STM32, ESP32, and nRF52.
6. `Makefile` - GCC ARM Cortex-M cross-compilation Makefile.
7. `emulate_stm32.resc` - Renode simulation script for testing without physical hardware.

---

## 🔌 Deploying to Physical Microcontrollers

### Option A: Arduino IDE (ESP32 / Arduino Nano 33 BLE / STM32)
1. Open `Arduino_Sketch.ino` in Arduino IDE.
2. Copy `model_data.h` and `model_config.h` into the same folder as the sketch.
3. Install **TensorFlowLite_ESP32** or **Harvard_TFLiteMicro** from Library Manager.
4. Select your board and COM port.
5. Click **Upload** (Ctrl+U).
6. Open **Serial Monitor** at **115200 baud** to view live inference logs!

### Option B: PlatformIO (VS Code)
1. Open this folder in VS Code with PlatformIO extension installed.
2. Select your environment (`stm32f407_discovery`, `esp32dev`, or `nano33ble`).
3. Click **Build** and **Upload**.

---

## 📡 Connecting to Streamlit UI
Once flashed onto your physical microcontroller:
1. Plug the microcontroller into your computer via USB.
2. Open Streamlit App -> Go to **Tab 5: Firmware Export & Serial UART**.
3. Select your microcontroller's **COM Port** and **115200 Baud**.
4. Click **▶️ Read Serial Packets** to view live decoded status!
"""

def create_mcu_deployment_zip():
    """Builds an in-memory ZIP archive containing all microcontroller deployment artifacts."""
    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        if os.path.exists("model_data.h"):
            zip_file.write("model_data.h", arcname="model_data.h")
        if os.path.exists("model_config.h"):
            zip_file.write("model_config.h", arcname="model_config.h")
        if os.path.exists("main_tflm.cpp"):
            zip_file.write("main_tflm.cpp", arcname="main_tflm.cpp")
        if os.path.exists("emulate_stm32.resc"):
            zip_file.write("emulate_stm32.resc", arcname="emulate_stm32.resc")
        if os.path.exists("anomaly_model.tflite"):
            zip_file.write("anomaly_model.tflite", arcname="anomaly_model.tflite")

        zip_file.writestr("Arduino_Sketch/Arduino_Sketch.ino", generate_arduino_sketch())
        zip_file.writestr("platformio.ini", generate_platformio_ini())
        zip_file.writestr("Makefile", generate_makefile())
        zip_file.writestr("README_DEPLOYMENT.md", generate_readme())

    zip_buffer.seek(0)
    return zip_buffer.getvalue()

if __name__ == "__main__":
    content = create_mcu_deployment_zip()
    with open("mcu_deployment_package.zip", "wb") as f:
        f.write(content)
    print(f"Generated mcu_deployment_package.zip ({len(content)} bytes)")
