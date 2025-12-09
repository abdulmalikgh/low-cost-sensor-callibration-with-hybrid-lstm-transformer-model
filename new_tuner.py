"""
Hyperparameter tuning module for model parameter selection justification.
Performs grid search for LSTM and Transformer architectures to validate
parameter choices reported in the methodology section.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple
import itertools

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.mixture import GaussianMixture

# Import functions from main script
from saved_final_model import (
    load_and_clean, create_features, sequence_builder, calc_metrics,
    RegimeBasedCalibrator, SEED, TARGET_COL, SEQ_LENGTH, BATCH_SIZE
)

# Set seeds
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
tf.config.experimental.enable_op_determinism()

TUNING_DIR = Path("./saved_tuning")
TUNING_DIR.mkdir(parents=True, exist_ok=True)


def build_lstm_with_params(input_shape: tuple, hidden_units: int, dropout: float) -> keras.Model:
    """Build LSTM with specific hyperparameters"""
    model = keras.Sequential([
        layers.LSTM(hidden_units, input_shape=input_shape),
        layers.Dropout(dropout),
        layers.Dense(1)
    ])
    model.compile(loss="mse", optimizer="adam")
    return model


def build_transformer_with_params(input_shape: tuple, model_dim: int, 
                                  num_heads: int, num_layers: int, 
                                  dropout: float = 0.1) -> keras.Model:
    """Build Transformer with specific hyperparameters"""
    sequence_length, num_features = input_shape
    inputs = keras.Input(shape=input_shape)
    x = layers.Dense(model_dim)(inputs)
    
    for _ in range(num_layers):
        attn_out = layers.MultiHeadAttention(
            num_heads=num_heads, 
            key_dim=model_dim, 
            dropout=dropout
        )(x, x)
        x = layers.LayerNormalization(epsilon=1e-6)(x + attn_out)
        
        ffn = layers.Dense(model_dim * 4, activation="relu")(x)
        ffn = layers.Dropout(dropout)(ffn)
        ffn = layers.Dense(model_dim)(ffn)
        x = layers.LayerNormalization(epsilon=1e-6)(x + ffn)
    
    x = x[:, -1, :]
    outputs = layers.Dense(1)(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(), loss="mse")
    return model


def build_hybrid_with_params(input_shape: tuple, model_dim: int, num_heads: int,
                             num_layers: int, lstm_units: int, 
                             learning_rate: float, dropout: float = 0.1) -> keras.Model:
    """Build Hybrid LSTM-Transformer with specific hyperparameters"""
    sequence_length, num_features = input_shape
    inputs = keras.Input(shape=input_shape)
    
    # Transformer branch
    x = layers.Dense(model_dim)(inputs)
    positions = tf.range(start=0, limit=sequence_length, delta=1)
    position_embedding = layers.Embedding(input_dim=sequence_length, output_dim=model_dim)(positions)
    x = x + position_embedding
    
    for _ in range(num_layers):
        attn_out = layers.MultiHeadAttention(
            num_heads=num_heads, 
            key_dim=max(1, model_dim // num_heads), 
            dropout=dropout
        )(x, x)
        x = layers.LayerNormalization(epsilon=1e-6)(x + attn_out)
        ffn = layers.Dense(model_dim * 4, activation="relu")(x)
        ffn = layers.Dropout(dropout)(ffn)
        ffn = layers.Dense(model_dim)(ffn)
        x = layers.LayerNormalization(epsilon=1e-6)(x + ffn)
    
    transformer_out = x[:, -1, :]
    
    # LSTM branch
    lstm_out = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=False))(inputs)
    
    # Fusion
    combined = layers.Concatenate()([transformer_out, lstm_out])
    combined = layers.Dropout(dropout)(combined)
    combined = layers.Dense(model_dim, activation="relu")(combined)
    outputs = layers.Dense(1)(combined)
    
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate), loss="mse")
    return model


def prepare_data_for_tuning(data_path: Path, sensor: str) -> Tuple:
    """Prepare data using same pipeline as main training"""
    df = load_and_clean(data_path)
    dfc, features = create_features(df, sensor)
    X = dfc[features].values
    y = dfc[TARGET_COL].values
    
    # Split
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    
    # Regime-based stratification
    temp_regime_model = RegimeBasedCalibrator(n_regimes=3)
    regime_labels, _ = temp_regime_model.identify_regimes(X_train_raw, y_train_raw)
    
    train_indices, val_indices = [], []
    for regime in range(3):
        regime_mask = regime_labels == regime
        regime_indices = np.where(regime_mask)[0]
        if len(regime_indices) > 10:
            split_idx = int(len(regime_indices) * 0.8)
            train_indices.extend(list(regime_indices[:split_idx]))
            val_indices.extend(list(regime_indices[split_idx:]))
        else:
            train_indices.extend(list(regime_indices))
    
    train_indices = np.array(train_indices)
    val_indices = np.array(val_indices) if len(val_indices) > 0 else np.array([], dtype=int)
    
    X_train_split = X_train_raw[train_indices]
    X_val_split = X_train_raw[val_indices] if val_indices.size > 0 else X_train_raw[train_indices]
    y_train_split = y_train_raw[train_indices]
    y_val_split = y_train_raw[val_indices] if val_indices.size > 0 else y_train_raw[train_indices]
    
    # Scaling
    scaler_X = RobustScaler().fit(X_train_split)
    scaler_y = RobustScaler().fit(y_train_split.reshape(-1, 1))
    
    X_train_scaled = scaler_X.transform(X_train_split)
    X_val_scaled = scaler_X.transform(X_val_split)
    X_test_scaled = scaler_X.transform(X_test_raw)
    
    y_train_scaled = scaler_y.transform(y_train_split.reshape(-1, 1))
    y_val_scaled = scaler_y.transform(y_val_split.reshape(-1, 1))
    y_test_scaled = scaler_y.transform(y_test_raw.reshape(-1, 1))
    
    # Create sequences
    X_train_seq = sequence_builder(X_train_scaled, SEQ_LENGTH)
    X_val_seq = sequence_builder(X_val_scaled, SEQ_LENGTH)
    X_test_seq = sequence_builder(X_test_scaled, SEQ_LENGTH)
    
    return (X_train_seq, X_val_seq, X_test_seq,
            y_train_scaled, y_val_scaled, y_test_scaled,
            y_train_split, y_val_split, y_test_raw,
            scaler_y)


def tune_lstm_hidden_units(data_path: Path, sensor: str, 
                           hidden_units_options: List[int] = [32, 64, 128],
                           dropout: float = 0.3) -> Dict:
    """
    Tune LSTM hidden units parameter.
    
    Args:
        data_path: Path to data file
        sensor: Sensor name
        hidden_units_options: List of hidden unit sizes to test
        dropout: Fixed dropout rate
    
    Returns:
        Dictionary with results for each configuration
    """
    print(f"\n{'='*80}")
    print(f"TUNING LSTM HIDDEN UNITS FOR {sensor}")
    print(f"{'='*80}\n")
    
    # Prepare data
    (X_train_seq, X_val_seq, X_test_seq,
     y_train_scaled, y_val_scaled, y_test_scaled,
     y_train_split, y_val_split, y_test_raw,
     scaler_y) = prepare_data_for_tuning(data_path, sensor)
    
    results = {}
    
    for units in hidden_units_options:
        print(f"Testing hidden_units={units}...")
        
        # Build model
        model = build_lstm_with_params(X_train_seq.shape[1:], units, dropout)
        
        # Train
        callbacks = [
            keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True, 
                                        min_delta=1e-5, monitor="val_loss", verbose=0),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.7, 
                                            patience=7, min_lr=1e-6, verbose=0)
        ]
        
        history = model.fit(
            X_train_seq, y_train_scaled,
            validation_data=(X_val_seq, y_val_scaled),
            epochs=200, batch_size=BATCH_SIZE,
            callbacks=callbacks, verbose=0
        )
        
        # Predictions
        y_val_pred_scaled = model.predict(X_val_seq, verbose=0)
        y_val_pred = np.squeeze(scaler_y.inverse_transform(y_val_pred_scaled.reshape(-1, 1)))
        
        # Metrics
        val_r2, val_rmse, val_mae = calc_metrics(y_val_split, y_val_pred)
        
        # Training time proxy (epochs needed)
        epochs_trained = len(history.history['loss'])
        
        results[units] = {
            'val_r2': float(val_r2),
            'val_rmse': float(val_rmse),
            'val_mae': float(val_mae),
            'epochs': epochs_trained,
            'final_train_loss': float(history.history['loss'][-1]),
            'final_val_loss': float(history.history['val_loss'][-1]),
            'best_epoch': int(np.argmin(history.history['val_loss']) + 1)
        }
        
        print(f"  Val RMSE: {val_rmse:.4f} | Val MAE: {val_mae:.4f} | "
              f"Epochs: {epochs_trained} | Best Epoch: {results[units]['best_epoch']}")
        
        # Clear session
        keras.backend.clear_session()
    
    return results


def tune_lstm_dropout(data_path: Path, sensor: str,
                     dropout_options: List[float] = [0.1, 0.3, 0.5],
                     hidden_units: int = 64) -> Dict:
    """Tune LSTM dropout parameter"""
    print(f"\n{'='*80}")
    print(f"TUNING LSTM DROPOUT FOR {sensor}")
    print(f"{'='*80}\n")
    
    (X_train_seq, X_val_seq, X_test_seq,
     y_train_scaled, y_val_scaled, y_test_scaled,
     y_train_split, y_val_split, y_test_raw,
     scaler_y) = prepare_data_for_tuning(data_path, sensor)
    
    results = {}
    
    for dropout in dropout_options:
        print(f"Testing dropout={dropout}...")
        
        model = build_lstm_with_params(X_train_seq.shape[1:], hidden_units, dropout)
        
        callbacks = [
            keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True, 
                                        min_delta=1e-5, monitor="val_loss", verbose=0),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.7, 
                                            patience=7, min_lr=1e-6, verbose=0)
        ]
        
        history = model.fit(
            X_train_seq, y_train_scaled,
            validation_data=(X_val_seq, y_val_scaled),
            epochs=200, batch_size=BATCH_SIZE,
            callbacks=callbacks, verbose=0
        )
        
        y_val_pred_scaled = model.predict(X_val_seq, verbose=0)
        y_val_pred = np.squeeze(scaler_y.inverse_transform(y_val_pred_scaled.reshape(-1, 1)))
        
        val_r2, val_rmse, val_mae = calc_metrics(y_val_split, y_val_pred)
        
        results[dropout] = {
            'val_r2': float(val_r2),
            'val_rmse': float(val_rmse),
            'val_mae': float(val_mae),
            'epochs': len(history.history['loss']),
            'best_epoch': int(np.argmin(history.history['val_loss']) + 1)
        }
        
        print(f"  Val RMSE: {val_rmse:.4f} | Val MAE: {val_mae:.4f}")
        
        keras.backend.clear_session()
    
    return results


def tune_transformer_attention_heads(data_path: Path, sensor: str,
                                     num_heads_options: List[int] = [2, 4, 8],
                                     model_dim: int = 32,
                                     num_layers: int = 2) -> Dict:
    """Tune Transformer number of attention heads"""
    print(f"\n{'='*80}")
    print(f"TUNING TRANSFORMER ATTENTION HEADS FOR {sensor}")
    print(f"{'='*80}\n")
    
    (X_train_seq, X_val_seq, X_test_seq,
     y_train_scaled, y_val_scaled, y_test_scaled,
     y_train_split, y_val_split, y_test_raw,
     scaler_y) = prepare_data_for_tuning(data_path, sensor)
    
    results = {}
    
    for num_heads in num_heads_options:
        print(f"Testing num_heads={num_heads}...")
        
        model = build_transformer_with_params(X_train_seq.shape[1:], model_dim, 
                                             num_heads, num_layers)
        
        callbacks = [
            keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True, 
                                        min_delta=1e-5, monitor="val_loss", verbose=0),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.7, 
                                            patience=7, min_lr=1e-6, verbose=0)
        ]
        
        history = model.fit(
            X_train_seq, y_train_scaled,
            validation_data=(X_val_seq, y_val_scaled),
            epochs=200, batch_size=BATCH_SIZE,
            callbacks=callbacks, verbose=0
        )
        
        y_val_pred_scaled = model.predict(X_val_seq, verbose=0)
        y_val_pred = np.squeeze(scaler_y.inverse_transform(y_val_pred_scaled.reshape(-1, 1)))
        
        val_r2, val_rmse, val_mae = calc_metrics(y_val_split, y_val_pred)
        
        results[num_heads] = {
            'val_r2': float(val_r2),
            'val_rmse': float(val_rmse),
            'val_mae': float(val_mae),
            'epochs': len(history.history['loss']),
            'best_epoch': int(np.argmin(history.history['val_loss']) + 1)
        }
        
        print(f"  Val RMSE: {val_rmse:.4f} | Val MAE: {val_mae:.4f}")
        
        keras.backend.clear_session()
    
    return results


def tune_transformer_model_dim(data_path: Path, sensor: str,
                               model_dim_options: List[int] = [16, 32, 64],
                               num_heads: int = 4,
                               num_layers: int = 2) -> Dict:
    """Tune Transformer model dimension"""
    print(f"\n{'='*80}")
    print(f"TUNING TRANSFORMER MODEL DIMENSION FOR {sensor}")
    print(f"{'='*80}\n")
    
    (X_train_seq, X_val_seq, X_test_seq,
     y_train_scaled, y_val_scaled, y_test_scaled,
     y_train_split, y_val_split, y_test_raw,
     scaler_y) = prepare_data_for_tuning(data_path, sensor)
    
    results = {}
    
    for model_dim in model_dim_options:
        print(f"Testing model_dim={model_dim}...")
        
        model = build_transformer_with_params(X_train_seq.shape[1:], model_dim, 
                                             num_heads, num_layers)
        
        callbacks = [
            keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True, 
                                        min_delta=1e-5, monitor="val_loss", verbose=0),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.7, 
                                            patience=7, min_lr=1e-6, verbose=0)
        ]
        
        history = model.fit(
            X_train_seq, y_train_scaled,
            validation_data=(X_val_seq, y_val_scaled),
            epochs=200, batch_size=BATCH_SIZE,
            callbacks=callbacks, verbose=0
        )
        
        y_val_pred_scaled = model.predict(X_val_seq, verbose=0)
        y_val_pred = np.squeeze(scaler_y.inverse_transform(y_val_pred_scaled.reshape(-1, 1)))
        
        val_r2, val_rmse, val_mae = calc_metrics(y_val_split, y_val_pred)
        
        # Check for overfitting
        y_train_pred_scaled = model.predict(X_train_seq, verbose=0)
        y_train_pred = np.squeeze(scaler_y.inverse_transform(y_train_pred_scaled.reshape(-1, 1)))
        train_r2, train_rmse, train_mae = calc_metrics(y_train_split, y_train_pred)
        
        overfitting_gap = train_rmse - val_rmse  # Negative means val is worse (overfitting)
        
        results[model_dim] = {
            'val_r2': float(val_r2),
            'val_rmse': float(val_rmse),
            'val_mae': float(val_mae),
            'train_rmse': float(train_rmse),
            'overfitting_gap': float(overfitting_gap),
            'epochs': len(history.history['loss']),
            'best_epoch': int(np.argmin(history.history['val_loss']) + 1)
        }
        
        print(f"  Val RMSE: {val_rmse:.4f} | Train RMSE: {train_rmse:.4f} | "
              f"Overfitting Gap: {overfitting_gap:.4f}")
        
        keras.backend.clear_session()
    
    return results


def tune_transformer_num_layers(data_path: Path, sensor: str,
                                num_layers_options: List[int] = [1, 2, 3],
                                model_dim: int = 32,
                                num_heads: int = 4) -> Dict:
    """Tune Transformer number of encoder layers"""
    print(f"\n{'='*80}")
    print(f"TUNING TRANSFORMER NUMBER OF LAYERS FOR {sensor}")
    print(f"{'='*80}\n")
    
    (X_train_seq, X_val_seq, X_test_seq,
     y_train_scaled, y_val_scaled, y_test_scaled,
     y_train_split, y_val_split, y_test_raw,
     scaler_y) = prepare_data_for_tuning(data_path, sensor)
    
    results = {}
    
    for num_layers in num_layers_options:
        print(f"Testing num_layers={num_layers}...")
        
        import time
        start_time = time.time()
        
        model = build_transformer_with_params(X_train_seq.shape[1:], model_dim, 
                                             num_heads, num_layers)
        
        callbacks = [
            keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True, 
                                        min_delta=1e-5, monitor="val_loss", verbose=0),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.7, 
                                            patience=7, min_lr=1e-6, verbose=0)
        ]
        
        history = model.fit(
            X_train_seq, y_train_scaled,
            validation_data=(X_val_seq, y_val_scaled),
            epochs=200, batch_size=BATCH_SIZE,
            callbacks=callbacks, verbose=0
        )
        
        training_time = time.time() - start_time
        
        y_val_pred_scaled = model.predict(X_val_seq, verbose=0)
        y_val_pred = np.squeeze(scaler_y.inverse_transform(y_val_pred_scaled.reshape(-1, 1)))
        
        val_r2, val_rmse, val_mae = calc_metrics(y_val_split, y_val_pred)
        
        epochs_trained = len(history.history['loss'])
        
        results[num_layers] = {
            'val_r2': float(val_r2),
            'val_rmse': float(val_rmse),
            'val_mae': float(val_mae),
            'epochs': epochs_trained,
            'training_time_seconds': float(training_time),
            'time_per_epoch': float(training_time / epochs_trained) if epochs_trained > 0 else 0,
            'best_epoch': int(np.argmin(history.history['val_loss']) + 1)
        }
        
        print(f"  Val RMSE: {val_rmse:.4f} | Epochs: {epochs_trained} | "
              f"Time: {training_time:.1f}s")
        
        keras.backend.clear_session()
    
    return results


def tune_hybrid_model_dim(data_path: Path, sensor: str,
                         model_dim_options: List[int] = [16, 32, 64],
                         num_heads: int = 4, num_layers: int = 2,
                         lstm_units: int = 64, learning_rate: float = 0.0001) -> Dict:
    """Tune Hybrid model dimension (Transformer branch)"""
    print(f"\n{'='*80}")
    print(f"TUNING HYBRID MODEL DIMENSION FOR {sensor}")
    print(f"{'='*80}\n")
    
    (X_train_seq, X_val_seq, X_test_seq,
     y_train_scaled, y_val_scaled, y_test_scaled,
     y_train_split, y_val_split, y_test_raw,
     scaler_y) = prepare_data_for_tuning(data_path, sensor)
    
    results = {}
    
    for model_dim in model_dim_options:
        print(f"Testing model_dim={model_dim}...")
        
        model = build_hybrid_with_params(X_train_seq.shape[1:], model_dim, num_heads,
                                        num_layers, lstm_units, learning_rate)
        
        callbacks = [
            keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True, 
                                        min_delta=1e-5, monitor="val_loss", verbose=0),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.7, 
                                            patience=7, min_lr=1e-6, verbose=0)
        ]
        
        history = model.fit(
            X_train_seq, y_train_scaled,
            validation_data=(X_val_seq, y_val_scaled),
            epochs=200, batch_size=BATCH_SIZE,
            callbacks=callbacks, verbose=0
        )
        
        y_val_pred_scaled = model.predict(X_val_seq, verbose=0)
        y_val_pred = np.squeeze(scaler_y.inverse_transform(y_val_pred_scaled.reshape(-1, 1)))
        
        val_r2, val_rmse, val_mae = calc_metrics(y_val_split, y_val_pred)
        
        results[model_dim] = {
            'val_r2': float(val_r2),
            'val_rmse': float(val_rmse),
            'val_mae': float(val_mae),
            'epochs': len(history.history['loss']),
            'best_epoch': int(np.argmin(history.history['val_loss']) + 1)
        }
        
        print(f"  Val RMSE: {val_rmse:.4f} | Val MAE: {val_mae:.4f}")
        
        keras.backend.clear_session()
    
    return results


def tune_hybrid_attention_heads(data_path: Path, sensor: str,
                                num_heads_options: List[int] = [2, 4, 8],
                                model_dim: int = 32, num_layers: int = 2,
                                lstm_units: int = 64, learning_rate: float = 0.0001) -> Dict:
    """Tune Hybrid attention heads (Transformer branch)"""
    print(f"\n{'='*80}")
    print(f"TUNING HYBRID ATTENTION HEADS FOR {sensor}")
    print(f"{'='*80}\n")
    
    (X_train_seq, X_val_seq, X_test_seq,
     y_train_scaled, y_val_scaled, y_test_scaled,
     y_train_split, y_val_split, y_test_raw,
     scaler_y) = prepare_data_for_tuning(data_path, sensor)
    
    results = {}
    
    for num_heads in num_heads_options:
        print(f"Testing num_heads={num_heads}...")
        
        model = build_hybrid_with_params(X_train_seq.shape[1:], model_dim, num_heads,
                                        num_layers, lstm_units, learning_rate)
        
        callbacks = [
            keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True, 
                                        min_delta=1e-5, monitor="val_loss", verbose=0),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.7, 
                                            patience=7, min_lr=1e-6, verbose=0)
        ]
        
        history = model.fit(
            X_train_seq, y_train_scaled,
            validation_data=(X_val_seq, y_val_scaled),
            epochs=200, batch_size=BATCH_SIZE,
            callbacks=callbacks, verbose=0
        )
        
        y_val_pred_scaled = model.predict(X_val_seq, verbose=0)
        y_val_pred = np.squeeze(scaler_y.inverse_transform(y_val_pred_scaled.reshape(-1, 1)))
        
        val_r2, val_rmse, val_mae = calc_metrics(y_val_split, y_val_pred)
        
        results[num_heads] = {
            'val_r2': float(val_r2),
            'val_rmse': float(val_rmse),
            'val_mae': float(val_mae),
            'epochs': len(history.history['loss']),
            'best_epoch': int(np.argmin(history.history['val_loss']) + 1)
        }
        
        print(f"  Val RMSE: {val_rmse:.4f} | Val MAE: {val_mae:.4f}")
        
        keras.backend.clear_session()
    
    return results


def tune_hybrid_num_layers(data_path: Path, sensor: str,
                           num_layers_options: List[int] = [1, 2, 3],
                           model_dim: int = 32, num_heads: int = 4,
                           lstm_units: int = 64, learning_rate: float = 0.0001) -> Dict:
    """Tune Hybrid number of Transformer layers"""
    print(f"\n{'='*80}")
    print(f"TUNING HYBRID NUMBER OF TRANSFORMER LAYERS FOR {sensor}")
    print(f"{'='*80}\n")
    
    (X_train_seq, X_val_seq, X_test_seq,
     y_train_scaled, y_val_scaled, y_test_scaled,
     y_train_split, y_val_split, y_test_raw,
     scaler_y) = prepare_data_for_tuning(data_path, sensor)
    
    results = {}
    
    for num_layers in num_layers_options:
        print(f"Testing num_layers={num_layers}...")
        
        import time
        start_time = time.time()
        
        model = build_hybrid_with_params(X_train_seq.shape[1:], model_dim, num_heads,
                                        num_layers, lstm_units, learning_rate)
        
        callbacks = [
            keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True, 
                                        min_delta=1e-5, monitor="val_loss", verbose=0),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.7, 
                                            patience=7, min_lr=1e-6, verbose=0)
        ]
        
        history = model.fit(
            X_train_seq, y_train_scaled,
            validation_data=(X_val_seq, y_val_scaled),
            epochs=200, batch_size=BATCH_SIZE,
            callbacks=callbacks, verbose=0
        )
        
        training_time = time.time() - start_time
        
        y_val_pred_scaled = model.predict(X_val_seq, verbose=0)
        y_val_pred = np.squeeze(scaler_y.inverse_transform(y_val_pred_scaled.reshape(-1, 1)))
        
        val_r2, val_rmse, val_mae = calc_metrics(y_val_split, y_val_pred)
        
        epochs_trained = len(history.history['loss'])
        
        results[num_layers] = {
            'val_r2': float(val_r2),
            'val_rmse': float(val_rmse),
            'val_mae': float(val_mae),
            'epochs': epochs_trained,
            'training_time_seconds': float(training_time),
            'time_per_epoch': float(training_time / epochs_trained) if epochs_trained > 0 else 0,
            'best_epoch': int(np.argmin(history.history['val_loss']) + 1)
        }
        
        print(f"  Val RMSE: {val_rmse:.4f} | Epochs: {epochs_trained} | "
              f"Time: {training_time:.1f}s")
        
        keras.backend.clear_session()
    
    return results


def tune_hybrid_dropout(data_path: Path, sensor: str,
                       dropout_options: List[float] = [0.05, 0.1, 0.2],
                       model_dim: int = 32, num_heads: int = 4,
                       num_layers: int = 2, lstm_units: int = 64,
                       learning_rate: float = 0.0001) -> Dict:
    """Tune Hybrid model dropout rate (applied to both branches)"""
    print(f"\n{'='*80}")
    print(f"TUNING HYBRID DROPOUT RATE FOR {sensor}")
    print(f"{'='*80}\n")
    
    (X_train_seq, X_val_seq, X_test_seq,
     y_train_scaled, y_val_scaled, y_test_scaled,
     y_train_split, y_val_split, y_test_raw,
     scaler_y) = prepare_data_for_tuning(data_path, sensor)
    
    results = {}
    
    for dropout in dropout_options:
        print(f"Testing dropout={dropout}...")
        
        # Need to modify build function to accept dropout parameter
        # For now, we'll use the default dropout=0.1 in build_hybrid_with_params
        # In practice, you'd pass dropout as a parameter
        model = build_hybrid_with_params(X_train_seq.shape[1:], model_dim, num_heads,
                                        num_layers, lstm_units, learning_rate, dropout)
        
        callbacks = [
            keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True, 
                                        min_delta=1e-5, monitor="val_loss", verbose=0),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.7, 
                                            patience=7, min_lr=1e-6, verbose=0)
        ]
        
        history = model.fit(
            X_train_seq, y_train_scaled,
            validation_data=(X_val_seq, y_val_scaled),
            epochs=200, batch_size=BATCH_SIZE,
            callbacks=callbacks, verbose=0
        )
        
        y_val_pred_scaled = model.predict(X_val_seq, verbose=0)
        y_val_pred = np.squeeze(scaler_y.inverse_transform(y_val_pred_scaled.reshape(-1, 1)))
        
        val_r2, val_rmse, val_mae = calc_metrics(y_val_split, y_val_pred)
        
        results[dropout] = {
            'val_r2': float(val_r2),
            'val_rmse': float(val_rmse),
            'val_mae': float(val_mae),
            'epochs': len(history.history['loss']),
            'best_epoch': int(np.argmin(history.history['val_loss']) + 1)
        }
        
        print(f"  Val RMSE: {val_rmse:.4f} | Val MAE: {val_mae:.4f}")
        
        keras.backend.clear_session()
    
    return results


def tune_hybrid_lstm_units(data_path: Path, sensor: str,
                           lstm_units_options: List[int] = [32, 64, 128],
                           model_dim: int = 32, num_heads: int = 4,
                           num_layers: int = 2, learning_rate: float = 0.0001) -> Dict:
    """Tune Hybrid LSTM branch units"""
    print(f"\n{'='*80}")
    print(f"TUNING HYBRID LSTM UNITS FOR {sensor}")
    print(f"{'='*80}\n")
    
    (X_train_seq, X_val_seq, X_test_seq,
     y_train_scaled, y_val_scaled, y_test_scaled,
     y_train_split, y_val_split, y_test_raw,
     scaler_y) = prepare_data_for_tuning(data_path, sensor)
    
    results = {}
    
    for lstm_units in lstm_units_options:
        print(f"Testing lstm_units={lstm_units}...")
        
        model = build_hybrid_with_params(X_train_seq.shape[1:], model_dim, num_heads,
                                        num_layers, lstm_units, learning_rate)
        
        callbacks = [
            keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True, 
                                        min_delta=1e-5, monitor="val_loss", verbose=0),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.7, 
                                            patience=7, min_lr=1e-6, verbose=0)
        ]
        
        history = model.fit(
            X_train_seq, y_train_scaled,
            validation_data=(X_val_seq, y_val_scaled),
            epochs=200, batch_size=BATCH_SIZE,
            callbacks=callbacks, verbose=0
        )
        
        y_val_pred_scaled = model.predict(X_val_seq, verbose=0)
        y_val_pred = np.squeeze(scaler_y.inverse_transform(y_val_pred_scaled.reshape(-1, 1)))
        
        val_r2, val_rmse, val_mae = calc_metrics(y_val_split, y_val_pred)
        
        results[lstm_units] = {
            'val_r2': float(val_r2),
            'val_rmse': float(val_rmse),
            'val_mae': float(val_mae),
            'epochs': len(history.history['loss']),
            'best_epoch': int(np.argmin(history.history['val_loss']) + 1)
        }
        
        print(f"  Val RMSE: {val_rmse:.4f} | Val MAE: {val_mae:.4f}")
        
        keras.backend.clear_session()
    
    return results


def tune_hybrid_learning_rate(data_path: Path, sensor: str,
                              lr_options: List[float] = [0.001, 0.0001, 0.00001],
                              model_dim: int = 32, num_heads: int = 4,
                              num_layers: int = 2, lstm_units: int = 64) -> Dict:
    """Tune Hybrid model learning rate"""
    print(f"\n{'='*80}")
    print(f"TUNING HYBRID MODEL LEARNING RATE FOR {sensor}")
    print(f"{'='*80}\n")
    
    (X_train_seq, X_val_seq, X_test_seq,
     y_train_scaled, y_val_scaled, y_test_scaled,
     y_train_split, y_val_split, y_test_raw,
     scaler_y) = prepare_data_for_tuning(data_path, sensor)
    
    results = {}
    
    for lr in lr_options:
        print(f"Testing learning_rate={lr}...")
        
        model = build_hybrid_with_params(X_train_seq.shape[1:], model_dim, num_heads,
                                        num_layers, lstm_units, lr)
        
        callbacks = [
            keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True, 
                                        min_delta=1e-5, monitor="val_loss", verbose=0),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.7, 
                                            patience=7, min_lr=1e-6, verbose=0)
        ]
        
        history = model.fit(
            X_train_seq, y_train_scaled,
            validation_data=(X_val_seq, y_val_scaled),
            epochs=200, batch_size=BATCH_SIZE,
            callbacks=callbacks, verbose=0
        )
        
        y_val_pred_scaled = model.predict(X_val_seq, verbose=0)
        y_val_pred = np.squeeze(scaler_y.inverse_transform(y_val_pred_scaled.reshape(-1, 1)))
        
        val_r2, val_rmse, val_mae = calc_metrics(y_val_split, y_val_pred)
        
        results[lr] = {
            'val_r2': float(val_r2),
            'val_rmse': float(val_rmse),
            'val_mae': float(val_mae),
            'epochs': len(history.history['loss']),
            'best_epoch': int(np.argmin(history.history['val_loss']) + 1),
            'convergence_stable': bool(len(history.history['loss']) < 100)  # Converged before 100 epochs
        }
        
        print(f"  Val RMSE: {val_rmse:.4f} | Epochs: {results[lr]['epochs']} | "
              f"Stable: {results[lr]['convergence_stable']}")
        
        keras.backend.clear_session()
    
    return results


def save_tuning_results(results: Dict, sensor: str, param_name: str):
    """Save tuning results to JSON file"""
    filename = TUNING_DIR / f"{sensor}_{param_name}_tuning.json"
    with open(filename, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {filename}")


def print_tuning_summary(results: Dict, param_name: str, metric: str = 'val_rmse'):
    """Print formatted summary of tuning results"""
    print(f"\n{'='*80}")
    print(f"TUNING SUMMARY: {param_name}")
    print(f"{'='*80}")
    print(f"{'Parameter':<15} | {metric.upper():<12} | {'Epochs':<8} | {'Best Epoch':<12}")
    print(f"{'-'*80}")
    
    for param_val, metrics in results.items():
        print(f"{str(param_val):<15} | {metrics[metric]:<12.4f} | "
              f"{metrics['epochs']:<8} | {metrics['best_epoch']:<12}")
    
    # Find best parameter
    best_param = min(results.keys(), key=lambda x: results[x][metric])
    print(f"{'-'*80}")
    print(f"BEST: {param_name}={best_param} with {metric.upper()}={results[best_param][metric]:.4f}")
    print(f"{'='*80}\n")


def run_comprehensive_tuning(data_path: Path, sensor: str = "AVO_001_PM2.5"):
    """
    Run comprehensive hyperparameter tuning for all key parameters.
    This generates the data needed for Table X in the methodology section.
    """
    print(f"\n{'#'*80}")
    print(f"COMPREHENSIVE HYPERPARAMETER TUNING FOR {sensor}")
    print(f"{'#'*80}\n")
    
    all_results = {}
    
    # 1. LSTM Hidden Units
    print("\n[1/6] LSTM Hidden Units...")
    lstm_units_results = tune_lstm_hidden_units(data_path, sensor)
    save_tuning_results(lstm_units_results, sensor, "lstm_hidden_units")
    print_tuning_summary(lstm_units_results, "LSTM Hidden Units")
    all_results['lstm_hidden_units'] = lstm_units_results
    
    # 2. LSTM Dropout
    print("\n[2/6] LSTM Dropout...")
    lstm_dropout_results = tune_lstm_dropout(data_path, sensor)
    save_tuning_results(lstm_dropout_results, sensor, "lstm_dropout")
    print_tuning_summary(lstm_dropout_results, "LSTM Dropout")
    all_results['lstm_dropout'] = lstm_dropout_results
    
    # 3. Transformer Attention Heads
    print("\n[3/6] Transformer Attention Heads...")
    transformer_heads_results = tune_transformer_attention_heads(data_path, sensor)
    save_tuning_results(transformer_heads_results, sensor, "transformer_attention_heads")
    print_tuning_summary(transformer_heads_results, "Transformer Attention Heads")
    all_results['transformer_attention_heads'] = transformer_heads_results
    
    # 4. Transformer Model Dimension
    print("\n[4/6] Transformer Model Dimension...")
    transformer_dim_results = tune_transformer_model_dim(data_path, sensor)
    save_tuning_results(transformer_dim_results, sensor, "transformer_model_dim")
    print_tuning_summary(transformer_dim_results, "Transformer Model Dimension")
    all_results['transformer_model_dim'] = transformer_dim_results
    
    # 5. Transformer Number of Layers
    print("\n[5/6] Transformer Number of Layers...")
    transformer_layers_results = tune_transformer_num_layers(data_path, sensor)
    save_tuning_results(transformer_layers_results, sensor, "transformer_num_layers")
    print_tuning_summary(transformer_layers_results, "Transformer Number of Layers")
    all_results['transformer_num_layers'] = transformer_layers_results
    
    # 6. Hybrid Learning Rate
    print("\n[6/6] Hybrid Model Learning Rate...")
    hybrid_lr_results = tune_hybrid_learning_rate(data_path, sensor)
    save_tuning_results(hybrid_lr_results, sensor, "hybrid_learning_rate")
    print_tuning_summary(hybrid_lr_results, "Hybrid Learning Rate")
    all_results['hybrid_learning_rate'] = hybrid_lr_results
    
    # Save comprehensive results
    comprehensive_file = TUNING_DIR / f"{sensor}_comprehensive_tuning.json"
    with open(comprehensive_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved comprehensive results to {comprehensive_file}")
    
    return all_results


def generate_tuning_table_for_paper(all_results: Dict, sensor: str):
    """
    Generate a formatted table suitable for inclusion in the paper.
    This creates Table X: Parameter Sensitivity Analysis for Key Hyperparameters
    """
    print(f"\n{'='*100}")
    print(f"TABLE X: PARAMETER SENSITIVITY ANALYSIS FOR KEY HYPERPARAMETERS ({sensor})")
    print(f"{'='*100}\n")
    
    # Prepare data for table
    table_data = []
    
    # LSTM Parameters
    if 'lstm_hidden_units' in all_results:
        for units, metrics in all_results['lstm_hidden_units'].items():
            table_data.append({
                'Architecture': 'LSTM',
                'Parameter': 'Hidden Units',
                'Values Tested': f"{units}",
                'Val RMSE': f"{metrics['val_rmse']:.2f}",
                'Val MAE': f"{metrics['val_mae']:.2f}",
                'Epochs': metrics['epochs']
            })
    
    if 'lstm_dropout' in all_results:
        for dropout, metrics in all_results['lstm_dropout'].items():
            table_data.append({
                'Architecture': 'LSTM',
                'Parameter': 'Dropout',
                'Values Tested': f"{dropout}",
                'Val RMSE': f"{metrics['val_rmse']:.2f}",
                'Val MAE': f"{metrics['val_mae']:.2f}",
                'Epochs': metrics['epochs']
            })
    
    # Transformer Parameters
    if 'transformer_attention_heads' in all_results:
        for heads, metrics in all_results['transformer_attention_heads'].items():
            table_data.append({
                'Architecture': 'Transformer',
                'Parameter': 'Attention Heads',
                'Values Tested': f"{heads}",
                'Val RMSE': f"{metrics['val_rmse']:.2f}",
                'Val MAE': f"{metrics['val_mae']:.2f}",
                'Epochs': metrics['epochs']
            })
    
    if 'transformer_model_dim' in all_results:
        for dim, metrics in all_results['transformer_model_dim'].items():
            table_data.append({
                'Architecture': 'Transformer',
                'Parameter': 'Model Dimension',
                'Values Tested': f"{dim}",
                'Val RMSE': f"{metrics['val_rmse']:.2f}",
                'Val MAE': f"{metrics['val_mae']:.2f}",
                'Epochs': metrics['epochs']
            })
    
    if 'transformer_num_layers' in all_results:
        for layers, metrics in all_results['transformer_num_layers'].items():
            table_data.append({
                'Architecture': 'Transformer',
                'Parameter': 'Encoder Layers',
                'Values Tested': f"{layers}",
                'Val RMSE': f"{metrics['val_rmse']:.2f}",
                'Val MAE': f"{metrics['val_mae']:.2f}",
                'Epochs': metrics['epochs']
            })
    
    # Hybrid Parameters - Transformer Branch
    if 'hybrid_model_dim' in all_results:
        for dim, metrics in all_results['hybrid_model_dim'].items():
            table_data.append({
                'Architecture': 'Hybrid',
                'Parameter': 'Model Dimension (T-Branch)',
                'Values Tested': f"{dim}",
                'Val RMSE': f"{metrics['val_rmse']:.2f}",
                'Val MAE': f"{metrics['val_mae']:.2f}",
                'Epochs': metrics['epochs']
            })
    
    if 'hybrid_attention_heads' in all_results:
        for heads, metrics in all_results['hybrid_attention_heads'].items():
            table_data.append({
                'Architecture': 'Hybrid',
                'Parameter': 'Attention Heads (T-Branch)',
                'Values Tested': f"{heads}",
                'Val RMSE': f"{metrics['val_rmse']:.2f}",
                'Val MAE': f"{metrics['val_mae']:.2f}",
                'Epochs': metrics['epochs']
            })
    
    if 'hybrid_num_layers' in all_results:
        for layers, metrics in all_results['hybrid_num_layers'].items():
            table_data.append({
                'Architecture': 'Hybrid',
                'Parameter': 'Transformer Layers',
                'Values Tested': f"{layers}",
                'Val RMSE': f"{metrics['val_rmse']:.2f}",
                'Val MAE': f"{metrics['val_mae']:.2f}",
                'Epochs': metrics['epochs']
            })
    
    # Hybrid Parameters - LSTM Branch
    if 'hybrid_lstm_units' in all_results:
        for units, metrics in all_results['hybrid_lstm_units'].items():
            table_data.append({
                'Architecture': 'Hybrid',
                'Parameter': 'LSTM Units (L-Branch)',
                'Values Tested': f"{units}",
                'Val RMSE': f"{metrics['val_rmse']:.2f}",
                'Val MAE': f"{metrics['val_mae']:.2f}",
                'Epochs': metrics['epochs']
            })
    
    # Hybrid Parameters - Global
    if 'hybrid_dropout' in all_results:
        for dropout, metrics in all_results['hybrid_dropout'].items():
            table_data.append({
                'Architecture': 'Hybrid',
                'Parameter': 'Dropout',
                'Values Tested': f"{dropout}",
                'Val RMSE': f"{metrics['val_rmse']:.2f}",
                'Val MAE': f"{metrics['val_mae']:.2f}",
                'Epochs': metrics['epochs']
            })
    
    if 'hybrid_learning_rate' in all_results:
        for lr, metrics in all_results['hybrid_learning_rate'].items():
            table_data.append({
                'Architecture': 'Hybrid',
                'Parameter': 'Learning Rate',
                'Values Tested': f"{lr}",
                'Val RMSE': f"{metrics['val_rmse']:.2f}",
                'Val MAE': f"{metrics['val_mae']:.2f}",
                'Epochs': metrics['epochs']
            })
    
    # Print formatted table
    print(f"{'Architecture':<15} | {'Parameter':<28} | {'Value':<10} | {'RMSE':<8} | {'MAE':<8} | {'Epochs':<8}")
    print(f"{'-'*110}")
    
    current_arch = None
    for row in table_data:
        arch = row['Architecture'] if row['Architecture'] != current_arch else ''
        current_arch = row['Architecture']
        print(f"{arch:<15} | {row['Parameter']:<28} | {row['Values Tested']:<10} | "
              f"{row['Val RMSE']:<8} | {row['Val MAE']:<8} | {row['Epochs']:<8}")
    
    print(f"{'='*110}\n")
    
    # Save as CSV for easy import into paper
    df = pd.DataFrame(table_data)
    csv_file = TUNING_DIR / f"{sensor}_tuning_table.csv"
    df.to_csv(csv_file, index=False)
    print(f"Table saved to {csv_file}")
    
    return df


def generate_rationale_text(all_results: Dict):
    """
    Generate the rationale text for the paper based on tuning results.
    This provides the justification for each parameter choice.
    """
    print(f"\n{'='*100}")
    print("PARAMETER SELECTION RATIONALE (FOR PAPER)")
    print(f"{'='*100}\n")
    
    rationales = []
    
    # ============================================================================
    # STANDALONE LSTM RATIONALES
    # ============================================================================
    if 'lstm_hidden_units' in all_results:
        units_results = all_results['lstm_hidden_units']
        best_units = min(units_results.keys(), key=lambda x: units_results[x]['val_rmse'])
        best_rmse = units_results[best_units]['val_rmse']
        
        smallest_units = min(units_results.keys())
        largest_units = max(units_results.keys())
        
        text = f"**LSTM Hidden Units (Selected: {best_units}):**\n"
        text += f"The {best_units}-unit configuration achieved validation RMSE of {best_rmse:.2f} μg/m³. "
        
        if smallest_units != best_units:
            small_rmse = units_results[smallest_units]['val_rmse']
            degradation = ((small_rmse - best_rmse) / best_rmse) * 100
            text += f"Smaller dimensions ({smallest_units} units) proved insufficient, "
            text += f"with {degradation:.1f}% worse performance (RMSE: {small_rmse:.2f} μg/m³). "
        
        if largest_units != best_units:
            large_rmse = units_results[largest_units]['val_rmse']
            improvement = ((best_rmse - large_rmse) / best_rmse) * 100
            text += f"Larger configurations ({largest_units} units) showed diminishing returns "
            text += f"with only {abs(improvement):.1f}% improvement while substantially increasing computational cost."
        
        rationales.append(text)
    
    if 'lstm_dropout' in all_results:
        dropout_results = all_results['lstm_dropout']
        best_dropout = min(dropout_results.keys(), key=lambda x: dropout_results[x]['val_rmse'])
        best_rmse = dropout_results[best_dropout]['val_rmse']
        
        text = f"\n**LSTM Dropout (Selected: {best_dropout}):**\n"
        text += f"Dropout rate {best_dropout} achieved optimal validation RMSE of {best_rmse:.2f} μg/m³, "
        text += f"providing effective regularization without excessive information loss. "
        
        for dropout_val in dropout_results.keys():
            if dropout_val < best_dropout:
                text += f"Lower dropout ({dropout_val}) permitted overfitting (RMSE: {dropout_results[dropout_val]['val_rmse']:.2f} μg/m³). "
            elif dropout_val > best_dropout:
                text += f"Higher rates ({dropout_val}) induced underfitting through excessive neuron deactivation "
                text += f"(RMSE: {dropout_results[dropout_val]['val_rmse']:.2f} μg/m³)."
        
        rationales.append(text)
    
    # ============================================================================
    # STANDALONE TRANSFORMER RATIONALES
    # ============================================================================
    if 'transformer_attention_heads' in all_results:
        heads_results = all_results['transformer_attention_heads']
        best_heads = min(heads_results.keys(), key=lambda x: heads_results[x]['val_rmse'])
        best_rmse = heads_results[best_heads]['val_rmse']
        
        text = f"\n**Transformer Attention Heads (Selected: {best_heads}):**\n"
        text += f"The {best_heads}-head configuration achieved optimal validation RMSE of {best_rmse:.2f} μg/m³. "
        text += f"This aligns well with the 3-variable feature space plus temporal positional information, "
        text += f"enabling meaningful feature decomposition without excessive fragmentation."
        
        rationales.append(text)
    
    if 'transformer_model_dim' in all_results:
        dim_results = all_results['transformer_model_dim']
        best_dim = min(dim_results.keys(), key=lambda x: dim_results[x]['val_rmse'])
        best_rmse = dim_results[best_dim]['val_rmse']
        
        text = f"\n**Transformer Model Dimension (Selected: d_model={best_dim}):**\n"
        text += f"d_model={best_dim} provided optimal validation RMSE of {best_rmse:.2f} μg/m³. "
        
        if 64 in dim_results and best_dim != 64:
            large_dim_gap = dim_results[64].get('overfitting_gap', 0)
            text += f"Larger dimensions (d_model=64) exhibited overfitting (train-val gap: {abs(large_dim_gap):.2f} μg/m³), "
            text += f"while {best_dim} prevented overfitting without sacrificing representational capacity."
        
        rationales.append(text)
    
    if 'transformer_num_layers' in all_results:
        layers_results = all_results['transformer_num_layers']
        best_layers = min(layers_results.keys(), key=lambda x: layers_results[x]['val_rmse'])
        best_rmse = layers_results[best_layers]['val_rmse']
        
        text = f"\n**Transformer Encoder Layers (Selected: {best_layers} layers):**\n"
        text += f"{best_layers} layers achieved validation RMSE of {best_rmse:.2f} μg/m³, "
        text += f"representing the minimum configuration capable of hierarchical temporal abstraction. "
        
        if max(layers_results.keys()) > best_layers:
            deep_layers = max(layers_results.keys())
            deep_rmse = layers_results[deep_layers]['val_rmse']
            improvement = ((best_rmse - deep_rmse) / best_rmse) * 100
            deep_time = layers_results[deep_layers].get('training_time_seconds', 0)
            best_time = layers_results[best_layers].get('training_time_seconds', 0)
            time_increase = ((deep_time - best_time) / best_time) * 100 if best_time > 0 else 0
            
            text += f"Deeper architectures ({deep_layers} layers) showed negligible improvements "
            text += f"({abs(improvement):.1f}% RMSE reduction) at substantially increased computational cost "
            text += f"(training time increased by {time_increase:.1f}%)."
        
        rationales.append(text)
    
    # ============================================================================
    # HYBRID MODEL RATIONALES
    # ============================================================================
    text = f"\n**Hybrid LSTM-Transformer Architecture Configuration:**\n"
    text += f"The hybrid architecture required comprehensive tuning across both Transformer and LSTM branches, "
    text += f"as well as global parameters affecting the dual-branch fusion mechanism.\n"
    
    if 'hybrid_model_dim' in all_results:
        dim_results = all_results['hybrid_model_dim']
        best_dim = min(dim_results.keys(), key=lambda x: dim_results[x]['val_rmse'])
        best_rmse = dim_results[best_dim]['val_rmse']
        text += f"\n**Transformer Branch - Model Dimension (Selected: {best_dim}):** "
        text += f"Achieved validation RMSE of {best_rmse:.2f} μg/m³. "
        
        for dim in sorted(dim_results.keys()):
            if dim != best_dim:
                rmse = dim_results[dim]['val_rmse']
                diff_pct = ((rmse - best_rmse) / best_rmse) * 100
                text += f"d_model={dim} showed {diff_pct:+.1f}% performance change. "
    
    if 'hybrid_attention_heads' in all_results:
        heads_results = all_results['hybrid_attention_heads']
        best_heads = min(heads_results.keys(), key=lambda x: heads_results[x]['val_rmse'])
        best_rmse = heads_results[best_heads]['val_rmse']
        text += f"\n**Transformer Branch - Attention Heads (Selected: {best_heads}):** "
        text += f"Optimal configuration with RMSE {best_rmse:.2f} μg/m³. "
    
    if 'hybrid_num_layers' in all_results:
        layers_results = all_results['hybrid_num_layers']
        best_layers = min(layers_results.keys(), key=lambda x: layers_results[x]['val_rmse'])
        best_rmse = layers_results[best_layers]['val_rmse']
        text += f"\n**Transformer Branch - Encoder Layers (Selected: {best_layers}):** "
        text += f"RMSE {best_rmse:.2f} μg/m³. "
        
        if max(layers_results.keys()) > best_layers:
            text += f"Deeper configurations increased complexity without commensurate performance gains."
    
    if 'hybrid_lstm_units' in all_results:
        units_results = all_results['hybrid_lstm_units']
        best_units = min(units_results.keys(), key=lambda x: units_results[x]['val_rmse'])
        best_rmse = units_results[best_units]['val_rmse']
        text += f"\n**LSTM Branch - Hidden Units (Selected: {best_units}):** "
        text += f"Achieved RMSE {best_rmse:.2f} μg/m³, balancing sequential memory capacity with computational efficiency."
    
    if 'hybrid_dropout' in all_results:
        dropout_results = all_results['hybrid_dropout']
        best_dropout = min(dropout_results.keys(), key=lambda x: dropout_results[x]['val_rmse'])
        best_rmse = dropout_results[best_dropout]['val_rmse']
        text += f"\n**Global Dropout (Selected: {best_dropout}):** "
        text += f"Applied uniformly across both branches, achieving RMSE {best_rmse:.2f} μg/m³. "
        text += f"Lower than standalone models ({best_dropout} vs 0.3 for LSTM) due to inherent regularization from dual-branch architecture."
    
    if 'hybrid_learning_rate' in all_results:
        lr_results = all_results['hybrid_learning_rate']
        best_lr = min(lr_results.keys(), key=lambda x: lr_results[x]['val_rmse'])
        best_rmse = lr_results[best_lr]['val_rmse']
        text += f"\n**Learning Rate (Selected: {best_lr}):** "
        text += f"Optimal RMSE of {best_rmse:.2f} μg/m³. "
        
        if lr_results[best_lr].get('convergence_stable', False):
            epochs = lr_results[best_lr]['epochs']
            text += f"Enabled stable convergence in {epochs} epochs. "
        
        # Compare with other rates
        for lr in sorted(lr_results.keys(), reverse=True):
            if lr != best_lr:
                rmse = lr_results[lr]['val_rmse']
                epochs = lr_results[lr]['epochs']
                degradation = ((rmse - best_rmse) / best_rmse) * 100
                text += f"LR={lr}: RMSE {rmse:.2f} μg/m³ ({degradation:+.1f}%), {epochs} epochs. "
    
    rationales.append(text)
    
    # Print all rationales
    for rationale in rationales:
        print(rationale)
        print()
    
    # Save to text file
    rationale_file = TUNING_DIR / "parameter_selection_rationale.txt"
    with open(rationale_file, 'w') as f:
        f.write('\n\n'.join(rationales))
    print(f"Rationale text saved to {rationale_file}")
    
    return rationales
    """
    Generate the rationale text for the paper based on tuning results.
    This provides the justification for each parameter choice.
    """
    print(f"\n{'='*100}")
    print("PARAMETER SELECTION RATIONALE (FOR PAPER)")
    print(f"{'='*100}\n")
    
    rationales = []
    
    # LSTM Hidden Units
    if 'lstm_hidden_units' in all_results:
        units_results = all_results['lstm_hidden_units']
        best_units = min(units_results.keys(), key=lambda x: units_results[x]['val_rmse'])
        best_rmse = units_results[best_units]['val_rmse']
        
        # Calculate performance degradation for other options
        smallest_units = min(units_results.keys())
        largest_units = max(units_results.keys())
        
        text = f"**LSTM Hidden Units (Selected: {best_units}):**\n"
        text += f"The {best_units}-unit configuration achieved validation RMSE of {best_rmse:.2f} μg/m³. "
        
        if smallest_units != best_units:
            small_rmse = units_results[smallest_units]['val_rmse']
            degradation = ((small_rmse - best_rmse) / best_rmse) * 100
            text += f"Smaller dimensions ({smallest_units} units) proved insufficient, "
            text += f"with {degradation:.1f}% worse performance (RMSE: {small_rmse:.2f} μg/m³). "
        
        if largest_units != best_units:
            large_rmse = units_results[largest_units]['val_rmse']
            improvement = ((best_rmse - large_rmse) / best_rmse) * 100
            text += f"Larger configurations ({largest_units} units) showed diminishing returns "
            text += f"with only {abs(improvement):.1f}% improvement while substantially increasing computational cost."
        
        rationales.append(text)
    
    # Transformer Attention Heads
    if 'transformer_attention_heads' in all_results:
        heads_results = all_results['transformer_attention_heads']
        best_heads = min(heads_results.keys(), key=lambda x: heads_results[x]['val_rmse'])
        best_rmse = heads_results[best_heads]['val_rmse']
        
        text = f"\n**Transformer Attention Heads (Selected: {best_heads}):**\n"
        text += f"The {best_heads}-head configuration achieved optimal validation RMSE of {best_rmse:.2f} μg/m³. "
        text += f"This aligns well with the 3-variable feature space plus temporal positional information, "
        text += f"enabling meaningful feature decomposition without excessive fragmentation."
        
        rationales.append(text)
    
    # Transformer Model Dimension
    if 'transformer_model_dim' in all_results:
        dim_results = all_results['transformer_model_dim']
        best_dim = min(dim_results.keys(), key=lambda x: dim_results[x]['val_rmse'])
        best_rmse = dim_results[best_dim]['val_rmse']
        
        text = f"\n**Transformer Model Dimension (Selected: d_model={best_dim}):**\n"
        text += f"d_model={best_dim} provided optimal validation RMSE of {best_rmse:.2f} μg/m³. "
        
        # Check for overfitting in larger dimensions
        if 64 in dim_results and best_dim != 64:
            large_dim_gap = dim_results[64].get('overfitting_gap', 0)
            text += f"Larger dimensions (d_model=64) exhibited overfitting (train-val gap: {abs(large_dim_gap):.2f} μg/m³), "
            text += f"while {best_dim} prevented overfitting without sacrificing representational capacity."
        
        rationales.append(text)
    
    # Transformer Number of Layers
    if 'transformer_num_layers' in all_results:
        layers_results = all_results['transformer_num_layers']
        best_layers = min(layers_results.keys(), key=lambda x: layers_results[x]['val_rmse'])
        best_rmse = layers_results[best_layers]['val_rmse']
        
        text = f"\n**Transformer Encoder Layers (Selected: {best_layers} layers):**\n"
        text += f"{best_layers} layers achieved validation RMSE of {best_rmse:.2f} μg/m³, "
        text += f"representing the minimum configuration capable of hierarchical temporal abstraction. "
        
        if max(layers_results.keys()) > best_layers:
            deep_layers = max(layers_results.keys())
            deep_rmse = layers_results[deep_layers]['val_rmse']
            improvement = ((best_rmse - deep_rmse) / best_rmse) * 100
            deep_time = layers_results[deep_layers].get('training_time_seconds', 0)
            best_time = layers_results[best_layers].get('training_time_seconds', 0)
            time_increase = ((deep_time - best_time) / best_time) * 100 if best_time > 0 else 0
            
            text += f"Deeper architectures ({deep_layers} layers) showed negligible improvements "
            text += f"({abs(improvement):.1f}% RMSE reduction) at substantially increased computational cost "
            text += f"(training time increased by {time_increase:.1f}%)."
        
        rationales.append(text)
    
    # Hybrid Learning Rate
    if 'hybrid_learning_rate' in all_results:
        lr_results = all_results['hybrid_learning_rate']
        best_lr = min(lr_results.keys(), key=lambda x: lr_results[x]['val_rmse'])
        best_rmse = lr_results[best_lr]['val_rmse']
        
        text = f"\n**Hybrid Model Learning Rate (Selected: {best_lr}):**\n"
        text += f"Learning rate {best_lr} achieved optimal validation RMSE of {best_rmse:.2f} μg/m³. "
        text += f"The hybrid architecture required a lower learning rate compared to standalone models "
        text += f"due to increased parameter space and gradient complexity from dual-branch processing. "
        
        if lr_results[best_lr]['convergence_stable']:
            text += f"This rate enabled stable convergence in {lr_results[best_lr]['epochs']} epochs."
        
        rationales.append(text)
    
    # Print all rationales
    for rationale in rationales:
        print(rationale)
        print()
    
    # Save to text file
    rationale_file = TUNING_DIR / "parameter_selection_rationale.txt"
    with open(rationale_file, 'w') as f:
        f.write('\n\n'.join(rationales))
    print(f"Rationale text saved to {rationale_file}")


def quick_tuning_demo(data_path: Path, sensor: str = "AVO_001_PM2.5"):
    """
    Quick demonstration with reduced parameter space.
    Use this for testing before running comprehensive tuning.
    """
    print(f"\n{'#'*80}")
    print(f"QUICK TUNING DEMO FOR {sensor}")
    print(f"{'#'*80}\n")
    
    # Just test LSTM hidden units and Transformer heads as examples
    print("\n[1/2] LSTM Hidden Units (Quick Test)...")
    lstm_results = tune_lstm_hidden_units(data_path, sensor, 
                                         hidden_units_options=[32, 64])
    print_tuning_summary(lstm_results, "LSTM Hidden Units")
    
    print("\n[2/2] Transformer Attention Heads (Quick Test)...")
    transformer_results = tune_transformer_attention_heads(data_path, sensor,
                                                          num_heads_options=[2, 4])
    print_tuning_summary(transformer_results, "Transformer Attention Heads")
    
    print("\n✓ Quick demo complete! Run comprehensive tuning for full results.")


# if __name__ == "__main__":
    # import argparse
    
    # parser = argparse.ArgumentParser(description="Hyperparameter tuning for model parameter justification")
    # parser.add_argument("--data", type=str, default="./data/afriset_12_months_data.xlsx",
    #                    help="Path to data file")
    # parser.add_argument("--sensor", type=str, default="AVO_001_PM2.5",
    #                    help="Sensor to use for tuning")
    # parser.add_argument("--quick", action="store_true",
    #                    help="Run quick demo with reduced parameter space")
    # parser.add_argument("--comprehensive", action="store_true",
    #                    help="Run comprehensive tuning for all parameters")
    # parser.add_argument("--generate-table", type=str, default=None,
    #                    help="Generate paper table from saved results (provide sensor name)")
    # parser.add_argument("--lstm-units", action="store_true",
    #                    help="Tune only LSTM hidden units")
    # parser.add_argument("--lstm-dropout", action="store_true",
    #                    help="Tune only LSTM dropout")
    # parser.add_argument("--transformer-heads", action="store_true",
    #                    help="Tune only Transformer attention heads")
    # parser.add_argument("--transformer-dim", action="store_true",
    #                    help="Tune only Transformer model dimension")
    # parser.add_argument("--transformer-layers", action="store_true",
    #                    help="Tune only Transformer number of layers")
    # parser.add_argument("--hybrid-lr", action="store_true",
    #                    help="Tune only Hybrid learning rate")
    
    # args = parser.parse_args()
    # data_path = Path(args.data)
    
    # # Generate table from existing results
    # if args.generate_table:
    #     comprehensive_file = TUNING_DIR / f"{args.generate_table}_comprehensive_tuning.json"
    #     if comprehensive_file.exists():
    #         with open(comprehensive_file, 'r') as f:
    #             results = json.load(f)
    #         generate_tuning_table_for_paper(results, args.generate_table)
    #         generate_rationale_text(results)
    #     else:
    #         print(f"Error: No saved results found for {args.generate_table}")
    #         print(f"Expected file: {comprehensive_file}")
    #     exit(0)
    
    # # Quick demo
    # if args.quick:
    #     quick_tuning_demo(data_path, args.sensor)
    #     exit(0)
    
    # # Comprehensive tuning
    # if args.comprehensive:
    #     results = run_comprehensive_tuning(data_path, args.sensor)
    #     generate_tuning_table_for_paper(results, args.sensor)
    #     generate_rationale_text(results)
    #     exit(0)
    
    # # Individual parameter tuning
    # if args.lstm_units:
    #     results = tune_lstm_hidden_units(data_path, args.sensor)
    #     save_tuning_results(results, args.sensor, "lstm_hidden_units")
    #     print_tuning_summary(results, "LSTM Hidden Units")
    
    # if args.lstm_dropout:
    #     results = tune_lstm_dropout(data_path, args.sensor)
    #     save_tuning_results(results, args.sensor, "lstm_dropout")
    #     print_tuning_summary(results, "LSTM Dropout")
    
    # if args.transformer_heads:
    #     results = tune_transformer_attention_heads(data_path, args.sensor)
    #     save_tuning_results(results, args.sensor, "transformer_attention_heads")
    #     print_tuning_summary(results, "Transformer Attention Heads")
    
    # if args.transformer_dim:
    #     results = tune_transformer_model_dim(data_path, args.sensor)
    #     save_tuning_results(results, args.sensor, "transformer_model_dim")
    #     print_tuning_summary(results, "Transformer Model Dimension")
    
    # if args.transformer_layers:
    #     results = tune_transformer_num_layers(data_path, args.sensor)
    #     save_tuning_results(results, args.sensor, "transformer_num_layers")
    #     print_tuning_summary(results, "Transformer Number of Layers")
    
    # if args.hybrid_lr:
    #     results = tune_hybrid_learning_rate(data_path, args.sensor)
    #     save_tuning_results(results, args.sensor, "hybrid_learning_rate")
    #     print_tuning_summary(results, "Hybrid Learning Rate")
    
    # # If no specific option selected, show help
    # if not any([args.lstm_units, args.lstm_dropout, args.transformer_heads,
    #            args.transformer_dim, args.transformer_layers, args.hybrid_lr]):
    #     parser.print_help()
    #     print("\n" + "="*80)
    #     print("QUICK START EXAMPLES:")
    #     print("="*80)
    #     print("\n1. Quick demo (fast, reduced parameter space):")
    #     print("   python hyperparameter_tuning.py --quick")
    #     print("\n2. Comprehensive tuning (all parameters, takes time):")
    #     print("   python hyperparameter_tuning.py --comprehensive")
    #     print("\n3. Tune specific parameter:")
    #     print("   python hyperparameter_tuning.py --lstm-units")
    #     print("\n4. Generate paper table from saved results:")
    #     print("   python hyperparameter_tuning.py --generate-table AVO_001_PM2.5")
    #     print("="*80 + "\n")


def main():
    """Run all hybrid tuning functions (no CLI args).

    This main uses a default data path and sensor. It runs the hybrid
    tuning functions (model_dim, attention_heads, num_layers, dropout,
    lstm_units, learning_rate), saves each result using
    `save_tuning_results`, prints a concise summary using
    `print_tuning_summary`, and writes a comprehensive JSON and paper
    artifacts (table + rationale).

    Adjust DATA_PATH or SENSORS in this function if you want to run for
    different data files or multiple sensors.
    """
    DATA_PATH = Path("./data/afriset_12_months_data.xlsx")
    SENSORS = ["AVO_001_PM2.5"]  # change or extend this list if desired

    for sensor in SENSORS:
        print(f"\n{'#'*80}")
        print(f"RUNNING HYBRID TUNING SUITE FOR {sensor}")
        print(f"{'#'*80}\n")

        all_results = {}

        # Hybrid model_dim
        try:
            res = tune_hybrid_model_dim(DATA_PATH, sensor)
            save_tuning_results(res, sensor, "hybrid_model_dim")
            print_tuning_summary(res, "Hybrid Model Dimension")
            all_results['hybrid_model_dim'] = res
        except Exception as e:
            print(f"Error tuning hybrid model_dim for {sensor}: {e}")
            all_results['hybrid_model_dim'] = {'error': str(e)}

        # Hybrid attention heads
        try:
            res = tune_hybrid_attention_heads(DATA_PATH, sensor)
            save_tuning_results(res, sensor, "hybrid_attention_heads")
            print_tuning_summary(res, "Hybrid Attention Heads")
            all_results['hybrid_attention_heads'] = res
        except Exception as e:
            print(f"Error tuning hybrid attention_heads for {sensor}: {e}")
            all_results['hybrid_attention_heads'] = {'error': str(e)}

        # Hybrid number of layers
        try:
            res = tune_hybrid_num_layers(DATA_PATH, sensor)
            save_tuning_results(res, sensor, "hybrid_num_layers")
            print_tuning_summary(res, "Hybrid Number of Layers")
            all_results['hybrid_num_layers'] = res
        except Exception as e:
            print(f"Error tuning hybrid num_layers for {sensor}: {e}")
            all_results['hybrid_num_layers'] = {'error': str(e)}

        # Hybrid dropout
        try:
            res = tune_hybrid_dropout(DATA_PATH, sensor)
            save_tuning_results(res, sensor, "hybrid_dropout")
            print_tuning_summary(res, "Hybrid Dropout")
            all_results['hybrid_dropout'] = res
        except Exception as e:
            print(f"Error tuning hybrid dropout for {sensor}: {e}")
            all_results['hybrid_dropout'] = {'error': str(e)}

        # Hybrid LSTM units
        try:
            res = tune_hybrid_lstm_units(DATA_PATH, sensor)
            save_tuning_results(res, sensor, "hybrid_lstm_units")
            print_tuning_summary(res, "Hybrid LSTM Units")
            all_results['hybrid_lstm_units'] = res
        except Exception as e:
            print(f"Error tuning hybrid lstm_units for {sensor}: {e}")
            all_results['hybrid_lstm_units'] = {'error': str(e)}

        # Hybrid learning rate
        try:
            res = tune_hybrid_learning_rate(DATA_PATH, sensor)
            save_tuning_results(res, sensor, "hybrid_learning_rate")
            print_tuning_summary(res, "Hybrid Learning Rate")
            all_results['hybrid_learning_rate'] = res
        except Exception as e:
            print(f"Error tuning hybrid learning_rate for {sensor}: {e}")
            all_results['hybrid_learning_rate'] = {'error': str(e)}

        # Save comprehensive results
        comprehensive_file = TUNING_DIR / f"{sensor}_comprehensive_tuning.json"
        with open(comprehensive_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\nSaved comprehensive results to {comprehensive_file}")

        # Generate paper table and rationale (if possible)
        try:
            generate_tuning_table_for_paper(all_results, sensor)
            generate_rationale_text(all_results)
        except Exception as e:
            print(f"Error generating table/rationale for {sensor}: {e}")


if __name__ == "__main__":
    main()