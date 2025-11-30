"""
Script to generate scatter plots by training LSTM_TRANSFORMER model only
"""
import sys
from pathlib import Path

# Import from model.py
from model import (
    run_calibration_pipeline,
    generate_scatter_plots
)

if __name__ == "__main__":
    data_path = Path('./data/afriset_12_months_data.xlsx')
    sensors = ["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"]

    print("="*100)
    print("GENERATING SCATTER PLOTS - TRAINING LSTM_TRANSFORMER ONLY")
    print("="*100)

    all_results = {}
    all_predictions = {}

    for sensor in sensors:
        sensor_label = sensor.replace('_PM2.5', '')
        print(f"\nTraining LSTM_TRANSFORMER for {sensor_label}...")

        model, history, metrics, predictions = run_calibration_pipeline(
            data_path,
            sensor,
            model_type='lstm_transformer'
        )

        all_results[sensor] = {'lstm_transformer': metrics}
        all_predictions[sensor] = {'lstm_transformer': predictions}

        print(f"✅ {sensor_label} Test: R²={metrics['test'][0]:.4f}, RMSE={metrics['test'][1]:.4f}, MAE={metrics['test'][2]:.4f}")

    # Generate scatter plots
    print("\n" + "="*100)
    generate_scatter_plots(all_results, all_predictions)

    print("\n" + "="*100)
    print("✅ COMPLETE!")
    print("="*100)