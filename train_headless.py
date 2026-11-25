"""
Headless Training Script for TinyML Anomaly Detection
=====================================================
Wrapper around retrain_on_telemetry.train for quick headless execution.
"""

import sys
import os

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

from retrain_on_telemetry import train

def main():
    dataset_file = "RD_ATOMBERG01_TC1.xlsx"
    if not os.path.exists(dataset_file):
        # Fallback to any excel or csv in directory
        for f in os.listdir('.'):
            if f.endswith(('.xlsx', '.csv')) and not f.startswith('~$'):
                dataset_file = f
                break

    print(f"🚀 Running Headless Anomaly Detection Training on {dataset_file}...")
    train(dataset_source=dataset_file, epochs=25, batch_size=64, lr=0.003, iqr_k=1.5, verbose=1)

if __name__ == "__main__":
    main()
