/*
 * TinyML Anomaly Detection Firmware Template for ARM Cortex-M / Renode / STM32
 * Architecture: Autoencoder Reconstruction Error (MSE) & IQR Anomaly Threshold
 * Continuous Emulation Stream with Structured Serial UART Output
 */

#include <stdio.h>
#include <stdlib.h>
#include "model_config.h"
#include "model_data.h"

// TensorFlow Lite for Microcontrollers Headers
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Allocate 16KB memory arena for tensor operations
constexpr int kTensorArenaSize = 16 * 1024;
alignas(16) static uint8_t tensor_arena[kTensorArenaSize];

// Simple LCG random float generator [0.0, 1.0] for embedded testing
static float rand_float() {
    static unsigned int seed = 12345;
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return (float)seed / (float)0x7fffffff;
}

int main() {
    printf("=== TinyML Telemetry Anomaly Detector Booting on ARM Cortex-M / Renode ===\n");
    printf("Configured NUM_INPUTS: %d | ANOMALY_THRESHOLD: %.6f\n", NUM_INPUTS, ANOMALY_THRESHOLD);

    // 1. Load TFLite Model from C Byte Array
    const tflite::Model* model = tflite::GetModel(g_model);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        printf("ERROR: Model schema version mismatch!\n");
        return -1;
    }

    // 2. Setup Op Resolver for Autoencoder
    tflite::MicroMutableOpResolver<5> micro_op_resolver;
    micro_op_resolver.AddFullyConnected();
    micro_op_resolver.AddRelu();
    micro_op_resolver.AddReshape();
    micro_op_resolver.AddQuantize();
    micro_op_resolver.AddDequantize();

    // 3. Build Micro Interpreter
    tflite::MicroInterpreter interpreter(model, micro_op_resolver, tensor_arena, kTensorArenaSize);

    TfLiteStatus allocate_status = interpreter.AllocateTensors();
    if (allocate_status != kTfLiteOk) {
        printf("ERROR: AllocateTensors() failed!\n");
        return -1;
    }

    TfLiteTensor* input = interpreter.input(0);
    TfLiteTensor* output = interpreter.output(0);

    printf(">>> STARTING REAL-TIME TELEMETRY ANOMALY INFERENCE LOOP <<<\n");

    float current_telemetry[NUM_INPUTS];
    int sample_count = 0;

    while (1) {
        sample_count++;

        // Simulate incoming telemetry readings
        // Occasionally inject an excursion to test anomaly trigger
        bool inject_anomaly = (sample_count % 15 == 0);

        for (int i = 0; i < NUM_INPUTS; i++) {
            float noise = (rand_float() - 0.5f) * 0.4f * INPUT_STDS[i];
            current_telemetry[i] = INPUT_MEANS[i] + noise;
            if (inject_anomaly && (i == 1 || i == 3 || i == 4)) {
                // Spike RPM or current or vibration
                current_telemetry[i] += 4.5f * INPUT_STDS[i];
            }
        }

        // 4. Preprocess Features (Normalize with INPUT_MEANS and INPUT_STDS)
        for (int i = 0; i < NUM_INPUTS; i++) {
            float std_val = (INPUT_STDS[i] == 0.0f) ? 1.0f : INPUT_STDS[i];
            input->data.f[i] = (current_telemetry[i] - INPUT_MEANS[i]) / std_val;
        }

        // 5. Run Model Inference (Autoencoder Reconstruction)
        TfLiteStatus invoke_status = interpreter.Invoke();
        if (invoke_status != kTfLiteOk) {
            printf("ERROR: Inference Invoke failed!\n");
            break;
        }

        // 6. Compute Reconstruction Mean Squared Error (MSE)
        float mse = 0.0f;
        for (int i = 0; i < NUM_INPUTS; i++) {
            float diff = input->data.f[i] - output->data.f[i];
            mse += diff * diff;
        }
        mse /= (float)NUM_INPUTS;

        bool is_anomaly = (mse > ANOMALY_THRESHOLD);
        float anomaly_score = mse / (ANOMALY_THRESHOLD > 0.0f ? ANOMALY_THRESHOLD : 1.0f);

        // 7. Structured Serial UART Telemetry Log
        printf("[MCU_TELEMETRY] SAMPLE=%d, STATUS=%s, MSE=%.5f, THRESHOLD=%.5f, SCORE=%.2f, CH0=%.2f\n",
               sample_count,
               is_anomaly ? "ANOMALY" : "NORMAL",
               mse,
               ANOMALY_THRESHOLD,
               anomaly_score,
               current_telemetry[0]);

        // Embedded delay simulation
        for (volatile int d = 0; d < 800000; d++);
    }

    return 0;
}
