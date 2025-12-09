import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Literal
import random
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.mixture import GaussianMixture
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression as MLR
import xgboost as xgb

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Sequential
import keras_tuner as kt

import warnings
warnings.filterwarnings('ignore')

SEED = 42

# Set seeds for reproducibility
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

tf.config.experimental.enable_op_determinism()

def positional_encoding(sequence_length: int, model_dim: int) -> tf.Tensor:
    """Generate sinusoidal positional encoding (fixed, non-trainable)."""
    pos = tf.range(sequence_length, dtype=tf.float32)[:, tf.newaxis]
    i = tf.range(model_dim, dtype=tf.float32)[tf.newaxis, :]
    angle_rates = 1 / tf.pow(10000.0, (2 * (i // 2)) / tf.cast(model_dim, tf.float32))

    angle_rads = pos * angle_rates
    sines = tf.sin(angle_rads[:, 0::2])
    cosines = tf.cos(angle_rads[:, 1::2])

    pos_encoding = tf.concat([sines, cosines], axis=-1)
    return tf.cast(pos_encoding, tf.float32)
# ============================================================================
# REGIME-BASED CALIBRATOR
# ============================================================================
class RegimeBasedCalibrator:
    """Different models for different pollution/seasonal regimes"""

    def __init__(self, n_regimes=3):
        self.n_regimes = n_regimes
        self.regime_models = {}
        self.regime_classifier = None
        self.regime_thresholds = None

    def identify_regimes(self, X, y):
        """Identify regimes using GMM"""
        gmm = GaussianMixture(n_components=self.n_regimes, random_state=SEED)
        data_for_clustering = np.column_stack([X[:, 0], y])
        regime_labels = gmm.fit_predict(data_for_clustering)

        regime_stats = {}
        for regime in range(self.n_regimes):
            mask = regime_labels == regime
            regime_stats[regime] = {
                'mean_pm25': y[mask].mean(),
                'std_pm25': y[mask].std(),
                'count': mask.sum(),
                'label': self._get_regime_name(y[mask].mean())
            }

        return regime_labels, regime_stats

    def _get_regime_name(self, mean_pm25):
        if mean_pm25 < 15:
            return "Clean"
        elif mean_pm25 < 35:
            return "Moderate"
        else:
            return "Polluted"

    def fit(self, X, y):
        regime_labels, self.regime_stats = self.identify_regimes(X, y)
        print(f"\nIdentified {self.n_regimes} regimes:")
        for regime, stats in self.regime_stats.items():
            print(f"  Regime {regime} ({stats['label']}): Mean PM2.5={stats['mean_pm25']:.1f}, Samples={stats['count']}")

        self.regime_classifier = RandomForestClassifier(n_estimators=50, random_state=SEED)
        self.regime_classifier.fit(X, regime_labels)

        for regime in range(self.n_regimes):
            mask = regime_labels == regime
            if mask.sum() > 10:
                X_regime = X[mask]
                y_regime = y[mask]
                model = LinearRegression() if self.regime_stats[regime]['label'] == "Clean" else RandomForestRegressor(
                    n_estimators=100, max_depth=10, random_state=SEED
                )
                model.fit(X_regime, y_regime)
                self.regime_models[regime] = model
        return self

    def predict(self, X):
        regimes = self.regime_classifier.predict(X)
        predictions = np.zeros(len(X))
        for regime in self.regime_models.keys():
            mask = regimes == regime
            if mask.sum() > 0:
                predictions[mask] = self.regime_models[regime].predict(X[mask])
        return predictions

# ============================================================================
# DATA LOADING & FEATURE CREATION
# ============================================================================
TARGET_COL = "FEM_T640_PM2.5"
DATETIME_COL = "datetime"
BATCH_SIZE = 32

def load_and_clean(data_path: Path) -> pd.DataFrame:
    df = pd.read_excel(data_path)
    required = [TARGET_COL, "RH", "Temp", DATETIME_COL]
    for c in required:
        if c not in df.columns:
            raise KeyError(f"Required column '{c}' missing from input file")
    df = df.dropna(subset=[TARGET_COL]).copy()
    df["RH"] = df["RH"].clip(upper=100)
    df[DATETIME_COL] = pd.to_datetime(df[DATETIME_COL])
    df = df.sort_values(DATETIME_COL).reset_index(drop=True)
    print(f"Loaded {len(df)} rows after dropping missing targets.")
    return df

def create_features(df: pd.DataFrame, sensor: str) -> Tuple[pd.DataFrame, List[str]]:
    cols_to_keep = [sensor, TARGET_COL, "Temp", "RH", DATETIME_COL]
    for c in cols_to_keep:
        if c not in df.columns:
            raise KeyError(f"Column '{c}' missing for create_features")
    df = df[cols_to_keep].copy()

    missing_before = int(df[sensor].isnull().sum())
    if sensor == 'AVO_002_PM2.5':
        df = df.dropna(subset=[sensor]).reset_index(drop=True)
        print(f"Dropped {missing_before} missing values for {sensor}")
    else:
        df[sensor] = df[sensor].interpolate(method="linear").fillna(df[sensor].median())
        print(f"Imputed {missing_before} missing values for {sensor}")
    df = df.bfill().ffill()

    selected_features = [sensor, 'RH', "Temp"]
    print(f"Created {len(selected_features)} basic features (the winning approach!).")
    return df, selected_features

# ============================================================================
# MODEL BUILDING
# ============================================================================
def build_lstm_model(input_shape: tuple) -> keras.Model:
    model = keras.Sequential([
        layers.LSTM(128, input_shape=input_shape),
        layers.Dropout(0.4),
        layers.Dense(1)
    ])
    model.compile(loss="mse", optimizer="adam")
    return model

def build_transformer_model(input_shape: tuple, model_dim: int = 32, num_heads: int = 4, num_layers: int = 2, dropout: float = 0.1) -> keras.Model:
    sequence_length, num_features = input_shape
    inputs = keras.Input(shape=input_shape)
    x = layers.Dense(model_dim)(inputs)
    for _ in range(num_layers):
        attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=model_dim, dropout=dropout)(x, x)
        x = layers.LayerNormalization(epsilon=1e-2)(x + attn_out)
        ffn = layers.Dense(model_dim * 4, activation="relu")(x)
        ffn = layers.Dropout(dropout)(ffn)
        ffn = layers.Dense(model_dim)(ffn)
        x = layers.LayerNormalization(epsilon=1e-3)(x + ffn)
    x = x[:, -1, :]
    outputs = layers.Dense(1)(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(), loss="mse")
    return model

def build_hybrid_lstm_transformer_default(input_shape: tuple) -> keras.Model:
    """Default version without hyperparameter tuning."""
    sequence_length, num_features = input_shape
    inputs = keras.Input(shape=input_shape)

    # Transformer Branch
    model_dim = 64
    num_heads = 4
    num_layers = 2
    dropout = 0.2

    x = layers.Dense(model_dim)(inputs)
    positions = tf.range(start=0, limit=sequence_length, delta=1)
    position_embedding = layers.Embedding(input_dim=sequence_length, output_dim=model_dim)(positions)
    x = x + position_embedding

    for _ in range(num_layers):
        attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=model_dim // num_heads, dropout=dropout)(x, x)
        x = layers.LayerNormalization(epsilon=1e-6)(x + attn_out)
        ffn = layers.Dense(model_dim * 4, activation="relu")(x)
        ffn = layers.Dropout(dropout)(ffn)
        ffn = layers.Dense(model_dim)(ffn)
        x = layers.LayerNormalization(epsilon=1e-6)(x + ffn)

    transformer_out = x[:, -1, :]

    # LSTM Branch
    lstm_units = 64
    lstm_out = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=False))(inputs)

    # Concatenate Transformer and LSTM outputs
    combined = layers.Concatenate()([transformer_out, lstm_out])
    combined = layers.Dropout(dropout)(combined)
    combined = layers.Dense(model_dim, activation="relu")(combined)

    # Final dense layer for regression
    outputs = layers.Dense(1)(combined)

    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0001), loss="mse", metrics=["mae"])
    return model

def build_hybrid_lstm_transformer_model(hp, input_shape: tuple) -> keras.Model:
    sequence_length, num_features = input_shape
    inputs = keras.Input(shape=input_shape)

    # Transformer Branch
    model_dim = hp.Choice("model_dim", [32, 64, 128])
    num_heads = hp.Choice("num_heads", [2, 4, 8])
    num_layers = hp.Choice("num_layers", [1, 2, 3])
    dropout = hp.Choice("dropout", [0.1, 0.2, 0.3, 0.5])

    x = layers.Dense(model_dim)(inputs)
    positions = tf.range(start=0, limit=sequence_length, delta=1)
    position_embedding = layers.Embedding(input_dim=sequence_length, output_dim=model_dim)(positions)
    x = x + position_embedding

    for _ in range(num_layers):
        attn_out = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=model_dim // num_heads, dropout=dropout
        )(x, x)
        x = layers.LayerNormalization(epsilon=1e-6)(x + attn_out)
        ffn = layers.Dense(model_dim * 4, activation="relu")(x)
        ffn = layers.Dropout(dropout)(ffn)
        ffn = layers.Dense(model_dim)(ffn)
        x = layers.LayerNormalization(epsilon=1e-6)(x + ffn)

    transformer_out = x[:, -1, :]

    # LSTM Branch
    lstm_units = hp.Choice("lstm_units", [32, 64, 128])
    lstm_out = layers.Bidirectional(
        layers.LSTM(lstm_units, return_sequences=False,
                    kernel_regularizer=keras.regularizers.l2(
                        hp.Choice("l2_reg", [0.0, 1e-5, 1e-4]))
        )
    )(inputs)

    # Concatenate Transformer and LSTM outputs
    combined = layers.Concatenate()([transformer_out, lstm_out])
    combined = layers.Dropout(dropout)(combined)
    combined = layers.Dense(model_dim, activation="relu")(combined)

    # Final regression output
    outputs = layers.Dense(1)(combined)

    # Optimizer
    optimizer_choice = hp.Choice("optimizer", ["adam", "adamw", "rmsprop"])
    if optimizer_choice == "adam":
        optimizer = keras.optimizers.Adam(
            learning_rate=hp.Choice("learning_rate", [1e-2, 5e-3, 1e-3, 5e-4, 1e-4]),
            clipnorm=hp.Choice("clipnorm", [0.5, 1.0, 2.0])
        )
    elif optimizer_choice == "adamw":
        optimizer = keras.optimizers.AdamW(
            learning_rate=hp.Choice("learning_rate", [1e-3, 5e-4, 1e-4]),
            weight_decay=hp.Choice("weight_decay", [1e-4, 1e-5])
        )
    else:
        optimizer = keras.optimizers.RMSprop(
            learning_rate=hp.Choice("learning_rate", [1e-3, 5e-4, 1e-4]),
            clipnorm=hp.Choice("clipnorm", [0.5, 1.0, 2.0])
        )

    # Loss function
    loss_choice = hp.Choice("loss", ["mse", "huber"])
    if loss_choice == "huber":
        loss = keras.losses.Huber()
    else:
        loss = "mse"

    model = keras.Model(inputs, outputs)
    model.compile(optimizer=optimizer, loss=loss, metrics=["mae"])

    return model

def build_cnn_model(input_shape: tuple) -> tf.keras.Model:
    model = Sequential([
        layers.Input(shape=input_shape),
        layers.Permute((2, 1)),
        layers.Conv1D(filters=64, kernel_size=2),
        layers.ReLU(),
        layers.Flatten(),
        layers.Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

def build_cnn_lstm_hybrid_model(input_shape: tuple, model_dim: int = 32, num_heads: int = 4, num_layers: int = 1, dropout: float = 0.1) -> keras.Model:
    sequence_length, num_features = input_shape
    inputs = keras.Input(shape=input_shape)
    t = layers.Dense(model_dim)(inputs)
    positions = tf.range(start=0, limit=sequence_length, delta=1)
    position_embedding = layers.Embedding(input_dim=sequence_length, output_dim=model_dim)(positions)
    t = t + position_embedding
    for _ in range(num_layers):
        attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=model_dim // num_heads, dropout=dropout)(t, t)
        t = layers.LayerNormalization(epsilon=1e-6)(t + attn_out)
        ffn = layers.Dense(model_dim * 4, activation="relu")(t)
        ffn = layers.Dropout(dropout)(ffn)
        ffn = layers.Dense(model_dim)(ffn)
        t = layers.LayerNormalization(epsilon=1e-6)(t + ffn)
    t = layers.GlobalAveragePooling1D()(t)
    l = layers.LSTM(64, return_sequences=True)(inputs)
    l = layers.LSTM(32)(l)
    combined = layers.concatenate([t, l])
    x = layers.Dense(32, activation="relu")(combined)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1)(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=0.001, weight_decay=0.01), loss="mse", metrics=['mae'])
    return model

# ============================================================================
# TRADITIONAL ML MODELS
# ============================================================================
def build_random_forest_model():
    return RandomForestRegressor(n_estimators=100, max_depth=15, random_state=SEED, n_jobs=1)

def build_svm_model():
    return SVR(kernel='rbf', C=1.0, gamma='scale')

def build_mlr_model():
    return MLR()

def build_xgboost_model():
    return xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.4, random_state=SEED, n_jobs=1)

def run_calibration_pipeline(
    data_path: Path,
    sensor: str,
    model_type: Literal[
        "lstm", "transformer", "lstm_transformer",
        "cnn", "cnn_lstm", "rf", "svm", "mlr", "xgboost", "lstm_xgb"
    ] = "lstm_transformer",
    use_tuner: bool = False,
    max_trials: int = 20
):
    df = load_and_clean(data_path)
    dfc, features = create_features(df, sensor)

    X = dfc[features].values
    y = dfc[TARGET_COL].values

    # === Split BEFORE scaling to avoid data leakage ===
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(X, y, test_size=0.2, shuffle=False)

    # === Identify regimes in training data ===
    temp_regime_model = RegimeBasedCalibrator(n_regimes=3)
    regime_labels, regime_stats = temp_regime_model.identify_regimes(X_train_raw, y_train_raw)

    print(f"\nRegime-based splitting for {model_type.upper()} model:")
    for regime, stats in regime_stats.items():
        print(f"  Regime {regime} ({stats['label']}): Mean PM2.5={stats['mean_pm25']:.1f}, Samples={stats['count']}")

    # === Stratified regime-based split ===
    train_indices, val_indices = [], []
    for regime in range(3):
        regime_mask = regime_labels == regime
        regime_indices = np.where(regime_mask)[0]
        if len(regime_indices) > 10:
            split_idx = int(len(regime_indices) * 0.8)
            train_indices.extend(regime_indices[:split_idx])
            val_indices.extend(regime_indices[split_idx:])
        else:
            train_indices.extend(regime_indices)

    train_indices = np.array(train_indices)
    val_indices = np.array(val_indices)

    X_train_split, X_val_split = X_train_raw[train_indices], X_train_raw[val_indices]
    y_train_split, y_val_split = y_train_raw[train_indices], y_train_raw[val_indices]

    print(f"Regime-based split: Train={len(train_indices)}, Val={len(val_indices)}")

    # === Scaling ===
    scaler_X = RobustScaler().fit(X_train_split)
    scaler_y = RobustScaler().fit(y_train_split.reshape(-1, 1))

    X_train_scaled = scaler_X.transform(X_train_split)
    X_val_scaled = scaler_X.transform(X_val_split)
    X_test_scaled = scaler_X.transform(X_test_raw)

    y_train_scaled = scaler_y.transform(y_train_split.reshape(-1, 1))
    y_val_scaled = scaler_y.transform(y_val_split.reshape(-1, 1))
    y_test_scaled = scaler_y.transform(y_test_raw.reshape(-1, 1))

    is_traditional_ml = model_type in ["rf", "svm", "mlr", "xgboost"]
    is_lstm_xgb_hybrid = model_type == "lstm_xgb"

    # === Traditional ML models ===
    if is_traditional_ml:
        X_train_final, X_val_final, X_test_final = X_train_scaled, X_val_scaled, X_test_scaled
        y_train_final, y_val_final, y_test_final = y_train_split, y_val_split, y_test_raw

        if model_type == "rf":
            model = build_random_forest_model()
        elif model_type == "svm":
            model = build_svm_model()
        elif model_type == "mlr":
            model = build_mlr_model()
        elif model_type == "xgboost":
            model = build_xgboost_model()

        model.fit(X_train_final, y_train_final)

        y_train_pred = model.predict(X_train_final)
        y_val_pred = model.predict(X_val_final)
        y_test_pred = model.predict(X_test_final)

        y_train_true, y_val_true, y_test_true = y_train_final, y_val_final, y_test_final
        history = None

    # === LSTM + XGBoost hybrid ===
    elif is_lstm_xgb_hybrid:
        seq_length = 24

        def create_sequences(X, seq_length):
            seqs = []
            for i in range(len(X)):
                if i < seq_length:
                    seq = np.repeat(X[0:1], seq_length, axis=0)
                    seq[-i-1:] = X[:i+1]
                else:
                    seq = X[i-seq_length+1:i+1]
                seqs.append(seq)
            return np.array(seqs)

        X_train_3d = create_sequences(X_train_scaled, seq_length)
        X_val_3d = create_sequences(X_val_scaled, seq_length)
        X_test_3d = create_sequences(X_test_scaled, seq_length)

        X_train_2d, X_val_2d, X_test_2d = X_train_scaled, X_val_scaled, X_test_scaled

        model = LSTMXGBoostHybrid(X_train_3d.shape[1:])
        model.fit(X_train_3d, X_train_2d, y_train_split, X_val_3d, X_val_2d, y_val_split)

        y_train_pred = model.predict(X_train_3d, X_train_2d)
        y_val_pred = model.predict(X_val_3d, X_val_2d)
        y_test_pred = model.predict(X_test_3d, X_test_2d)

        y_train_true, y_val_true, y_test_true = y_train_split, y_val_split, y_test_raw
        history = None

    # === Deep learning models ===
    else:
        seq_length = 24

        def create_sequences(X, seq_length):
            seqs = []
            for i in range(len(X)):
                if i < seq_length:
                    seq = np.repeat(X[0:1], seq_length, axis=0)
                    seq[-i-1:] = X[:i+1]
                else:
                    seq = X[i-seq_length+1:i+1]
                seqs.append(seq)
            return np.array(seqs)

        X_train_final = create_sequences(X_train_scaled, seq_length)
        X_val_final = create_sequences(X_val_scaled, seq_length)
        X_test_final = create_sequences(X_test_scaled, seq_length)

        if model_type == "lstm":
            model = build_lstm_model(X_train_final.shape[1:])
        elif model_type == "transformer":
            model = build_transformer_model(X_train_final.shape[1:])
        elif model_type == "cnn":
            model = build_cnn_model(X_train_final.shape[1:])
        elif model_type == "cnn_lstm":
            model = build_cnn_lstm_hybrid_model(X_train_final.shape[1:])
        elif model_type == "lstm_transformer":
            if use_tuner:
                # Use Keras Tuner
                tuner = kt.BayesianOptimization(
                    lambda hp: build_hybrid_lstm_transformer_model(hp, X_train_final.shape[1:]),
                    objective='val_loss',
                    max_trials=max_trials,
                    directory='tuner_results',
                    project_name=f'{sensor}_{model_type}',
                    overwrite=True
                )

                callbacks = [
                    keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True, min_delta=1e-5, monitor="val_loss")
                ]

                print(f"Starting hyperparameter tuning with {max_trials} trials...")
                tuner.search(
                    X_train_final, y_train_scaled,
                    validation_data=(X_val_final, y_val_scaled),
                    epochs=100,
                    batch_size=BATCH_SIZE,
                    callbacks=callbacks,
                    verbose=0
                )

                print("\nBest hyperparameters:")
                best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
                print(best_hps.values)

                model = tuner.get_best_models(num_models=1)[0]
                history = model.history
            else:
                # Use default non-tunable version (need to create one)
                model = build_hybrid_lstm_transformer_default(X_train_final.shape[1:])

        if not use_tuner or model_type != "lstm_transformer":
            callbacks = [
                keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True, min_delta=1e-5, monitor="val_loss"),
                keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.7, patience=7, min_lr=1e-6)
            ]

            history = model.fit(
                X_train_final, y_train_scaled,
                validation_data=(X_val_final, y_val_scaled),
                epochs=200,
                batch_size=BATCH_SIZE,
                callbacks=callbacks,
                verbose=0
            )

        y_train_pred = scaler_y.inverse_transform(model.predict(X_train_final))
        y_val_pred = scaler_y.inverse_transform(model.predict(X_val_final))
        y_test_pred = scaler_y.inverse_transform(model.predict(X_test_final))

        y_train_true = scaler_y.inverse_transform(y_train_scaled)
        y_val_true = scaler_y.inverse_transform(y_val_scaled)
        y_test_true = scaler_y.inverse_transform(y_test_scaled)

    # === Metrics ===
    def calc(y_true, y_pred):
        return (
            r2_score(y_true, y_pred),
            np.sqrt(mean_squared_error(y_true, y_pred)),
            mean_absolute_error(y_true, y_pred)
        )

    metrics = {
        'train': calc(y_train_true, y_train_pred),
        'val': calc(y_val_true, y_val_pred),
        'test': calc(y_test_true, y_test_pred)
    }

    return model, history, metrics


# =======================================================================================
# MAIN: Test all sensors and models (no saving/loading)
# =======================================================================================
if __name__ == "__main__":
    data_path = Path('./data/afriset_12_months_data.xlsx')
    sensors = ["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"]
    model_types = [ 'lstm_transformer']  # You can add more models here
    #"rf", 'svm', 'mlr', 'xgboost', 'transformer', 'lstm', 'lstm_transformer'
    print("🚀 Training and evaluating models (no saving or loading)...")

    all_results = {}

    for sensor in sensors:
        print(f"\n{'='*100}\nTESTING SENSOR: {sensor}\n{'='*100}")
        sensor_results = {}

        for model_type in model_types:
            print(f"\n--- Training {model_type.upper()} Model for {sensor} ---")
            # Set use_tuner=True to enable hyperparameter tuning, max_trials for number of trials
            model, history, metrics = run_calibration_pipeline(
                data_path, sensor, model_type=model_type,
                use_tuner=True,  # Set to True to enable tuning
                max_trials=20
            )

            print(f"✅ TRAIN: R²={metrics['train'][0]:.4f}, RMSE={metrics['train'][1]:.4f}, MAE={metrics['train'][2]:.4f}")
            print(f"✅ VAL:   R²={metrics['val'][0]:.4f}, RMSE={metrics['val'][1]:.4f}, MAE={metrics['val'][2]:.4f}")
            print(f"✅ TEST:  R²={metrics['test'][0]:.4f}, RMSE={metrics['test'][1]:.4f}, MAE={metrics['test'][2]:.4f}")

            sensor_results[model_type] = metrics

        all_results[sensor] = sensor_results

    # === Print Summary ===
    print("\n" + "="*120)
    print("FINAL SUMMARY - ALL SENSORS AND MODELS")
    print("="*120)
    print(f"{'Sensor':<15} {'Model':<15} {'Set':<10} {'R²':<8} {'RMSE':<8} {'MAE':<8}")
    print("-"*120)

    for sensor, sensor_results in all_results.items():
        for model_name, metrics in sensor_results.items():
            for set_name, (r2, rmse, mae) in metrics.items():
                print(f"{sensor:<15} {model_name.upper():<15} {set_name.capitalize():<10} {r2:<8.4f} {rmse:<8.4f} {mae:<8.4f}")
        print("-"*60)

    # === Best Models ===
    print("\nBEST MODELS BY SENSOR (Test R²):")
    print("-"*50)
    for sensor, sensor_results in all_results.items():
        best_model = max(sensor_results.items(), key=lambda x: x[1]['test'][0])
        print(f"{sensor}: {best_model[0].upper()} (R² = {best_model[1]['test'][0]:.4f})")

    print("\n🎯 OVERALL BEST MODEL:")
    best_overall = None
    best_r2 = -float('inf')
    for sensor, results in all_results.items():
        for model_name, metrics in results.items():
            if metrics['test'][0] > best_r2:
                best_overall = (sensor, model_name)
                best_r2 = metrics['test'][0]
    print(f"{best_overall[1].upper()} on {best_overall[0]} (R² = {best_r2:.4f})")


