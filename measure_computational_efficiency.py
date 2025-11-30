#!/usr/bin/env python3
"""
Measure computational efficiency metrics for LSTM, Transformer, and Hybrid models.

Metrics:
- Training time (minutes)
- Inference time (ms/sample)
- GPU memory usage (MB)
- Number of parameters
"""

import time
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from saved_final_model import (
    build_lstm_model,
    build_transformer_model,
    build_hybrid_lstm_transformer_model,
    load_and_clean,
    create_features,
    sequence_builder
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
import psutil
import os

# Configuration
SEED = 42
SEQ_LENGTH = 24
BATCH_SIZE = 32
EPOCHS = 50  # Reduced for quick measurement
SENSOR = "AVO_001_PM2.5"
DATA_PATH = Path("data/afriset_12_months_data.xlsx")

np.random.seed(SEED)
tf.random.set_seed(SEED)

def get_model_params(model):
    """Count total trainable parameters"""
    return model.count_params()

def get_gpu_memory_usage():
    """Get GPU memory usage in MB"""
    try:
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            # Get memory info from TensorFlow
            return tf.config.experimental.get_memory_info('GPU:0')['current'] / (1024**2)
        else:
            return 0.0  # CPU only
    except:
        return 0.0

def measure_inference_time(model, X_test, num_runs=100):
    """Measure average inference time per sample in milliseconds"""
    # Warm up
    _ = model.predict(X_test[:10], verbose=0)

    # Measure
    times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        _ = model.predict(X_test[:BATCH_SIZE], verbose=0)
        elapsed = time.perf_counter() - start
        times.append(elapsed * 1000 / BATCH_SIZE)  # ms per sample

    return np.mean(times)

def prepare_data():
    """Load and prepare data for training"""
    print("Loading and preparing data...")
    df = load_and_clean(DATA_PATH)
    dfc, features = create_features(df, SENSOR)

    X = dfc[features].values
    y = dfc["FEM_T640_PM2.5"].values

    # Split
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # Simple train/val split
    split_idx = int(len(X_train_raw) * 0.8)
    X_train = X_train_raw[:split_idx]
    X_val = X_train_raw[split_idx:]
    y_train = y_train_raw[:split_idx]
    y_val = y_train_raw[split_idx:]

    # Scale
    scaler_X = RobustScaler().fit(X_train)
    scaler_y = RobustScaler().fit(y_train.reshape(-1, 1))

    X_train_scaled = scaler_X.transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test_raw)

    y_train_scaled = scaler_y.transform(y_train.reshape(-1, 1))
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1))

    # Build sequences
    X_train_seq = sequence_builder(X_train_scaled, SEQ_LENGTH)
    X_val_seq = sequence_builder(X_val_scaled, SEQ_LENGTH)
    X_test_seq = sequence_builder(X_test_scaled, SEQ_LENGTH)

    return X_train_seq, y_train_scaled, X_val_seq, y_val_scaled, X_test_seq

def measure_model_efficiency(model_name, model_builder):
    """Measure all efficiency metrics for a model"""
    print(f"\n{'='*80}")
    print(f"MEASURING: {model_name}")
    print(f"{'='*80}")

    # Prepare data
    X_train, y_train, X_val, y_val, X_test = prepare_data()
    input_shape = X_train.shape[1:]

    print(f"Input shape: {input_shape}")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")

    # Build model
    print("\nBuilding model...")
    model = model_builder(input_shape)

    # Count parameters
    params = get_model_params(model)
    print(f"Parameters: {params:,}")

    # Measure training time
    print(f"\nTraining model for {EPOCHS} epochs...")

    # Get initial memory
    process = psutil.Process(os.getpid())
    initial_memory_mb = process.memory_info().rss / (1024**2)

    start_time = time.time()

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                patience=10,
                restore_best_weights=True,
                monitor="val_loss"
            )
        ]
    )

    training_time_sec = time.time() - start_time
    training_time_min = training_time_sec / 60

    # Get peak memory
    peak_memory_mb = process.memory_info().rss / (1024**2)
    memory_used_mb = peak_memory_mb - initial_memory_mb

    print(f"Training time: {training_time_min:.2f} minutes")
    print(f"Memory used: {memory_used_mb:.2f} MB")

    # Measure inference time
    print("\nMeasuring inference time...")
    inference_time_ms = measure_inference_time(model, X_test, num_runs=100)
    print(f"Inference time: {inference_time_ms:.3f} ms/sample")

    # GPU memory (if available)
    gpu_memory_mb = get_gpu_memory_usage()
    print(f"GPU memory: {gpu_memory_mb:.2f} MB")

    return {
        "Model": model_name,
        "Training Time (min)": round(training_time_min, 1),
        "Inference Time (ms/sample)": round(inference_time_ms, 3),
        "Memory (MB)": round(memory_used_mb, 0),
        "Parameters": params
    }

def main():
    print("="*80)
    print("COMPUTATIONAL EFFICIENCY MEASUREMENT")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Dataset: {DATA_PATH}")
    print(f"  Sensor: {SENSOR}")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Sequence length: {SEQ_LENGTH}")

    # Check for GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"\n✓ GPU available: {len(gpus)} device(s)")
        for gpu in gpus:
            print(f"  - {gpu.name}")
    else:
        print(f"\n⚠ No GPU detected - using CPU")

    results = []

    # Measure LSTM
    try:
        result = measure_model_efficiency("LSTM", build_lstm_model)
        results.append(result)
    except Exception as e:
        print(f"\nError measuring LSTM: {e}")

    # Measure Transformer
    try:
        result = measure_model_efficiency("Transformer", build_transformer_model)
        results.append(result)
    except Exception as e:
        print(f"\nError measuring Transformer: {e}")

    # Measure Hybrid
    try:
        result = measure_model_efficiency(
            "Hybrid (LSTM+Transformer)",
            build_hybrid_lstm_transformer_model
        )
        results.append(result)
    except Exception as e:
        print(f"\nError measuring Hybrid: {e}")

    # Create summary table
    if results:
        df = pd.DataFrame(results)

        print("\n" + "="*80)
        print("COMPUTATIONAL EFFICIENCY COMPARISON")
        print("="*80)
        print(df.to_string(index=False))

        # Save to CSV
        output_file = "computational_efficiency.csv"
        df.to_csv(output_file, index=False)
        print(f"\n✓ Results saved to {output_file}")

        # Additional analysis
        print("\n" + "="*80)
        print("EFFICIENCY ANALYSIS")
        print("="*80)

        # Compare to LSTM baseline
        lstm_data = df[df['Model'] == 'LSTM'].iloc[0]

        for _, row in df.iterrows():
            if row['Model'] != 'LSTM':
                print(f"\n{row['Model']} vs LSTM:")

                train_overhead = ((row['Training Time (min)'] / lstm_data['Training Time (min)']) - 1) * 100
                print(f"  Training time: {train_overhead:+.1f}% ({row['Training Time (min)']:.1f} vs {lstm_data['Training Time (min)']:.1f} min)")

                infer_overhead = ((row['Inference Time (ms/sample)'] / lstm_data['Inference Time (ms/sample)']) - 1) * 100
                print(f"  Inference time: {infer_overhead:+.1f}% ({row['Inference Time (ms/sample)']:.3f} vs {lstm_data['Inference Time (ms/sample)']:.3f} ms)")

                param_overhead = ((row['Parameters'] / lstm_data['Parameters']) - 1) * 100
                print(f"  Parameters: {param_overhead:+.1f}% ({row['Parameters']:,} vs {lstm_data['Parameters']:,})")
    else:
        print("\n✗ No results generated")

if __name__ == "__main__":
    main()
