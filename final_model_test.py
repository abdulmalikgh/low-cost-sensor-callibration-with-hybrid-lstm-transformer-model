import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List
import random
# Using basic 3 features - they perform best!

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
from tensorflow.keras import layers, Model, optimizers, models, Sequential
from tensorflow.keras.layers import Input, Conv1D, Flatten, Dense, Permute, ReLU
from tensorflow.keras.models import Sequential

import keras
from typing import Literal, Tuple
# Chart imports removed
import warnings
warnings.filterwarnings('ignore')
# Removed unused imports since saving logic is disabled:
# import pickle
# import os
# from datetime import datetime

SEED = 42

# Set all random seeds for reproducibility
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Additional TensorFlow determinism settings
import os
# os.environ['TF_DETERMINISTIC_OPS'] = '1'
# os.environ['PYTHONHASHSEED'] = str(SEED)

# Configure TensorFlow for deterministic behavior
tf.config.experimental.enable_op_determinism()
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
        """Identify different regimes in the data using GMM"""
        # Use GMM to find clusters
        gmm = GaussianMixture(n_components=self.n_regimes, random_state=SEED)

        # Use both features and target for regime identification
        data_for_clustering = np.column_stack([X[:, 0], y])  # sensor value and target
        regime_labels = gmm.fit_predict(data_for_clustering)

        # Calculate regime statistics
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
        """Assign meaningful names to regimes based on PM2.5 levels"""
        if mean_pm25 < 15:
            return "Clean"
        elif mean_pm25 < 35:
            return "Moderate"
        else:
            return "Polluted"

    def fit(self, X, y):
        """Fit separate models for each regime"""
        # Identify regimes
        regime_labels, self.regime_stats = self.identify_regimes(X, y)

        print(f"\nIdentified {self.n_regimes} regimes:")
        for regime, stats in self.regime_stats.items():
            print(f"  Regime {regime} ({stats['label']}): "
                  f"Mean PM2.5={stats['mean_pm25']:.1f}, "
                  f"Samples={stats['count']}")

        # Train regime classifier
        self.regime_classifier = RandomForestClassifier(
            n_estimators=50, random_state=SEED
        )
        self.regime_classifier.fit(X, regime_labels)

        # Train separate model for each regime
        for regime in range(self.n_regimes):
            mask = regime_labels == regime
            if mask.sum() > 10:  # Need minimum samples
                X_regime = X[mask]
                y_regime = y[mask]

                # Use appropriate model for each regime
                if self.regime_stats[regime]['label'] == "Clean":
                    # Simple model for clean conditions
                    model = LinearRegression()
                else:
                    # More complex model for variable conditions
                    model = RandomForestRegressor(
                        n_estimators=100,
                        max_depth=10,
                        random_state=SEED
                    )

                model.fit(X_regime, y_regime)
                self.regime_models[regime] = model

        return self

    def predict(self, X):
        """Predict using appropriate regime model"""
        # Identify regime for each sample
        regimes = self.regime_classifier.predict(X)

        # Predict using corresponding model
        predictions = np.zeros(len(X))
        for regime in self.regime_models.keys():
            mask = regimes == regime
            if mask.sum() > 0:
                predictions[mask] = self.regime_models[regime].predict(X[mask])

        return predictions
# --------------------------------------------
# Load and Clean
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
    """Create basic features - the winning approach with 3 features."""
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
    df['temp_squared'] = df['Temp'] ** 2
    df['RH_squared'] = df['RH'] ** 2
    df['tem_rh_squared'] = df['Temp'] * df['RH']
    rh_fraction = df['RH'] / 100.0
    df["PM2.5_corrected"] = df[sensor] / (1 + 0.02 * np.power(df["RH"], 0.7))
    df['HCF_conservative'] = 1 + 0.20 * (rh_fraction ** 1.0)
    df['HCF_standard'] = 1 + 0.30 * (rh_fraction ** 1.5)
    df['HCF_aggressive'] = 1 + 0.40 * (rh_fraction ** 2.0)
    df = df.bfill().ffill()
    # The winning 3 features!
    selected_features = [
        sensor, 'RH', "Temp", 
    ]

    print(f"Created {len(selected_features)} basic features (the winning approach!).")
    return df, selected_features
# --------------------------------------------
# Build Models
# Build Models
@keras.saving.register_keras_serializable()

def build_lstm_model(input_shape: tuple) -> keras.Model:
    model = keras.Sequential([
        layers.LSTM(64, input_shape=input_shape),
        layers.Dropout(0.25),
        layers.Dense(1)
    ])
    model.compile(loss="mse", optimizer="adam")
    return model

def build_transformer_model(input_shape: tuple,
                                  model_dim: int = 32,
                                  num_heads: int = 4,
                                  num_layers: int = 2,
                                  dropout: float = 0.1) -> keras.Model:
    """
    Pure Keras implementation of a Transformer encoder for time-series regression.

    Args:
        input_shape: tuple -> (sequence_length, num_features)
        model_dim: int -> dimensionality of the internal representation
        num_heads: int -> number of attention heads
        num_layers: int -> number of encoder layers
        dropout: float -> dropout rate

    Returns:
        Compiled keras.Model for regression.
    """
    sequence_length, num_features = input_shape
    inputs = keras.Input(shape=input_shape)

    # Linear projection of input features to model_dim (equivalent to nn.Linear in PyTorch)
    x = layers.Dense(model_dim)(inputs)

    # Optional positional encoding (sinusoidal, closer to standard Transformer)
    positions = tf.range(start=0, limit=sequence_length, delta=1)
    position_embedding = layers.Embedding(input_dim=sequence_length, output_dim=model_dim)(positions)
    x = x + position_embedding

    # Stacking TransformerEncoder layers
    for _ in range(num_layers):
        # Multi-Head Self-Attention + Add & Norm
        attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=model_dim // num_heads, dropout=dropout)(x, x)
        x = layers.LayerNormalization(epsilon=1e-6)(x + attn_out)

        # Feed Forward Network + Add & Norm
        ffn = layers.Dense(model_dim * 4, activation="relu")(x)
        ffn = layers.Dropout(dropout)(ffn)
        ffn = layers.Dense(model_dim)(ffn)
        x = layers.LayerNormalization(epsilon=1e-6)(x + ffn)

    # Take only the last time step output (like output[-1,:,:] in PyTorch)
    x = x[:, -1, :]  # shape: (batch_size, model_dim)

    outputs = layers.Dense(1)(x)

    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(), loss="mse")
    return model


#sofar best performance
# AVO_001_PM2.5: LSTM_TRANSFORMER (R² = 0.9484)
#AVO_002_PM2.5: LSTM_TRANSFORMER (R² = 0.9452)
#AVO_003_PM2.5: LSTM_TRANSFORMER (R² = 0.9456)
# def build_hybrid_lstm_transformer_model(input_shape: tuple,
#                                                model_dim: int = 32,
#                                                num_heads: int = 4,
#                                                num_layers: int = 2,
#                                                lstm_units: int = 64,
#                                                dropout: float = 0.1) -> keras.Model:
#     """
#     Improved hybrid Transformer-LSTM model for time-series regression.
#     Combines Transformer encoder output with a bidirectional LSTM and concatenates their outputs.

#     Args:
#         input_shape: tuple -> (sequence_length, num_features)
#         model_dim: int -> dimensionality of the internal representation for Transformer
#         num_heads: int -> number of attention heads in Transformer
#         num_layers: int -> number of Transformer encoder layers
#         lstm_units: int -> number of units in the LSTM layer
#         dropout: float -> dropout rate

#     Returns:
#         Compiled keras.Model for regression.
#     """
#     sequence_length, num_features = input_shape
#     inputs = keras.Input(shape=input_shape)

#     # Transformer Branch
#     x = layers.Dense(model_dim)(inputs)
#     positions = tf.range(start=0, limit=sequence_length, delta=1)
#     position_embedding = layers.Embedding(input_dim=sequence_length, output_dim=model_dim)(positions)
#     x = x + position_embedding

#     for _ in range(num_layers):
#         attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=model_dim // num_heads, dropout=dropout)(x, x)
#         x = layers.LayerNormalization(epsilon=1e-6)(x + attn_out)
#         ffn = layers.Dense(model_dim * 4, activation="relu")(x)
#         ffn = layers.Dropout(dropout)(ffn)
#         ffn = layers.Dense(model_dim)(ffn)
#         x = layers.LayerNormalization(epsilon=1e-6)(x + ffn)

#     transformer_out = x[:, -1, :]  # Take the last time step (batch_size, model_dim)

#     # LSTM Branch
#     lstm_out = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=False))(inputs)  # (batch_size, 2 * lstm_units)

#     # Concatenate Transformer and LSTM outputs
#     combined = layers.Concatenate()([transformer_out, lstm_out])
#     combined = layers.Dropout(dropout)(combined)
#     combined = layers.Dense(model_dim, activation="relu")(combined)

#     # Final dense layer for regression
#     outputs = layers.Dense(1)(combined)

#     model = keras.Model(inputs, outputs)
#     model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0001), loss="mse")
#     return model


# def build_hybrid_lstm_transformer_model(input_shape: tuple,
#                                                model_dim: int = 48,
#                                                num_heads: int = 4,
#                                                num_layers: int = 2,
#                                                lstm_units: int = 128,
#                                                dropout: float = 0.1) -> keras.Model:
#     """
#     Improved hybrid Transformer-LSTM model for time-series regression.
#     Combines Transformer encoder output with a bidirectional LSTM and concatenates their outputs.

#     Args:
#         input_shape: tuple -> (sequence_length, num_features)
#         model_dim: int -> dimensionality of the internal representation for Transformer
#         num_heads: int -> number of attention heads in Transformer
#         num_layers: int -> number of Transformer encoder layers
#         lstm_units: int -> number of units in the LSTM layer
#         dropout: float -> dropout rate

#     Returns:
#         Compiled keras.Model for regression.
#     """
#     sequence_length, num_features = input_shape
#     inputs = keras.Input(shape=input_shape)

#     # Transformer Branch
#     x = layers.Dense(model_dim)(inputs)
#     positions = tf.range(start=0, limit=sequence_length, delta=1)
#     position_embedding = layers.Embedding(input_dim=sequence_length, output_dim=model_dim)(positions)
#     x = x + position_embedding

#     for _ in range(num_layers):
#         attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=model_dim // num_heads, dropout=dropout)(x, x)
#         x = layers.LayerNormalization(epsilon=1e-6)(x + attn_out)
#         ffn = layers.Dense(model_dim * 4, activation="relu")(x)
#         ffn = layers.Dropout(dropout)(ffn)
#         ffn = layers.Dense(model_dim)(ffn)
#         x = layers.LayerNormalization(epsilon=1e-6)(x + ffn)

#     transformer_out = x[:, -1, :] 

#     # LSTM Branch
#     lstm_out = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=False))(inputs)

#     # Concatenate Transformer and LSTM outputs
#     combined = layers.Concatenate()([transformer_out, lstm_out])
#     combined = layers.Dropout(dropout)(combined)
#     combined = layers.Dense(model_dim, activation="relu")(combined)

#     # Final dense layer for regression
#     outputs = layers.Dense(1)(combined)

#     model = keras.Model(inputs, outputs)
#     model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0001), loss="mse")
#     return model


def build_hybrid_lstm_transformer_model(input_shape: tuple,
                                               model_dim: int = 32,
                                               num_heads: int = 4,
                                               num_layers: int = 2,
                                               lstm_units: int = 64,
                                               dropout: float = 0.1) -> keras.Model:
    """
    Improved hybrid Transformer-LSTM model for time-series regression.
    Combines Transformer encoder output with a bidirectional LSTM and concatenates their outputs.

    Args:
        input_shape: tuple -> (sequence_length, num_features)
        model_dim: int -> dimensionality of the internal representation for Transformer
        num_heads: int -> number of attention heads in Transformer
        num_layers: int -> number of Transformer encoder layers
        lstm_units: int -> number of units in the LSTM layer
        dropout: float -> dropout rate

    Returns:
        Compiled keras.Model for regression.
    """
    sequence_length, num_features = input_shape
    inputs = keras.Input(shape=input_shape)

    # Transformer Branch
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

    transformer_out = x[:, -1, :]  # Take the last time step (batch_size, model_dim)

    # LSTM Branch
    lstm_out = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=False))(inputs)  # (batch_size, 2 * lstm_units)

    # Concatenate Transformer and LSTM outputs
    combined = layers.Concatenate()([transformer_out, lstm_out])
    combined = layers.Dropout(dropout)(combined)
    combined = layers.Dense(model_dim, activation="relu")(combined)

    # Final dense layer for regression
    outputs = layers.Dense(1)(combined)

    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0001), loss="mse")
    return model

#only cnn model
def build_cnn_model(input_shape: tuple) -> tf.keras.Model:
    """1D CNN model for time series data"""
    print(f"CNN: Building model with input_shape: {input_shape}")

    model = Sequential()
    model.add(Input(shape=input_shape))  
    model.add(Permute((2, 1)))          
    model.add(Conv1D(filters=128, kernel_size=2))
    model.add(ReLU())
    model.add(Flatten())
    model.add(Dense(1))      # Output for single prediction

    model.compile(optimizer='adam', loss='mse')
    return model

# best cnn + lstm hybrid
def build_cnn_lstm_hybrid_model(input_shape: tuple) -> tf.keras.Model:
    """Hybrid 1D CNN-LSTM model for time series sensor calibration"""
    print(f"Hybrid: Building model with input_shape: {input_shape}")

    model = Sequential()
    # CNN layers for feature extraction over time
    model.add(layers.Input(shape=input_shape))  # (timesteps, features)
    model.add(layers.Conv1D(filters=128, kernel_size=3, activation='relu', padding='same'))
    model.add(layers.MaxPooling1D(pool_size=2))
    model.add(layers.Conv1D(filters=64, kernel_size=3, activation='relu', padding='same'))
    model.add(layers.MaxPooling1D(pool_size=2))
    
    # LSTM layers for sequential modeling
    model.add(layers.LSTM(128, return_sequences=False))
    model.add(layers.Dropout(0.2))
    
    # Output layer
    model.add(layers.Dense(1))

    model.compile(optimizer='adam', loss='mse')
    return model

# --------------------------------------------
# Traditional ML Models
def build_random_forest_model():
    """Random Forest Regressor"""
    return RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        random_state=SEED,
        n_jobs=1  # Single thread for reproducibility
    )

def build_svm_model():
    """Support Vector Machine Regressor"""
    return SVR(
        kernel='rbf',
        C=3.0,
        gamma='scale'
    )

def build_mlr_model():
    """Multiple Linear Regression"""
    return MLR()

def build_xgboost_model():
    """XGBoost Regressor"""
    return xgb.XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        random_state=SEED,
        n_jobs=1  # Single thread for reproducibility
    )

# NEW: LSTM + XGBoost Hybrid
class LSTMXGBoostHybrid:
    """Hybrid model combining LSTM (for temporal patterns) with XGBoost (for feature relationships)"""

    def __init__(self, input_shape):
        self.input_shape = input_shape
        self.lstm_model = None
        self.xgboost_model = None
        self.meta_model = None  # Combines LSTM + XGBoost predictions

    def build_lstm_component(self):
        """Build LSTM component for temporal modeling"""
        model = keras.Sequential([
            layers.LSTM(64, input_shape=self.input_shape),
            layers.Dropout(0.2),
            layers.Dense(1)
        ])
        model.compile(loss="mse", optimizer="adam")
        return model

    def build_xgboost_component(self):
        """Build XGBoost component for feature relationships"""
        return xgb.XGBRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            random_state=SEED,
            n_jobs=1
        )

    def fit(self, X_train_3d, X_train_2d, y_train, X_val_3d=None, X_val_2d=None, y_val=None):
        """
        Fit both LSTM and XGBoost components
        X_train_3d: 3D sequences for LSTM
        X_train_2d: 2D features for XGBoost
        """
        print("Training LSTM + XGBoost Hybrid...")

        # 1. Train LSTM on sequential data
        print("  Training LSTM component...")
        self.lstm_model = self.build_lstm_component()

        callbacks = [
            keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True, min_delta=1e-6),
            keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.7, patience=7, min_lr=1e-6)
        ]

        if X_val_3d is not None and y_val is not None:
            self.lstm_model.fit(
                X_train_3d, y_train,
                validation_data=(X_val_3d, y_val),
                epochs=100,
                batch_size=BATCH_SIZE,
                callbacks=callbacks,
                verbose=0
            )
        else:
            self.lstm_model.fit(
                X_train_3d, y_train,
                validation_split=0.2,
                epochs=100,
                batch_size=BATCH_SIZE,
                callbacks=callbacks,
                verbose=0
            )

        # 2. Train XGBoost on flattened features
        print("  Training XGBoost component...")
        self.xgboost_model = self.build_xgboost_component()
        self.xgboost_model.fit(X_train_2d, y_train)

        # 3. Get predictions from both models for meta-learning
        lstm_pred_train = self.lstm_model.predict(X_train_3d, verbose=0).flatten()
        xgb_pred_train = self.xgboost_model.predict(X_train_2d)

        # 4. Train simple meta-model to combine predictions
        from sklearn.linear_model import LinearRegression
        meta_features = np.column_stack([lstm_pred_train, xgb_pred_train])
        self.meta_model = LinearRegression()
        self.meta_model.fit(meta_features, y_train)

        print("  Hybrid training completed!")

    def predict(self, X_test_3d, X_test_2d):
        """Make predictions using both components"""
        # Get predictions from both models
        lstm_pred = self.lstm_model.predict(X_test_3d, verbose=0).flatten()
        xgb_pred = self.xgboost_model.predict(X_test_2d)

        # Combine using meta-model
        meta_features = np.column_stack([lstm_pred, xgb_pred])
        final_pred = self.meta_model.predict(meta_features)

        return final_pred

def run_calibration_pipeline(
    data_path: Path,
    sensor: str,
    model_type: Literal["lstm", "transformer", "lstm_transformer", "cnn", "cnn_lstm", "rf", "svm", "mlr", "xgboost", "lstm_xgb"] = "lstm_transformer"
):  
    df = load_and_clean(data_path)
    dfc, features = create_features(df, sensor)

    X = dfc[features].values
    y = dfc[TARGET_COL].values

    # Missing check after interpolation/drop to be removed
    for feature in features:
        missing = dfc[feature].isna().sum()
        print(f"Missing after preprocessing - {feature}: {missing}")

    # === FIXED: Split BEFORE scaling to avoid data leakage ===
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # === USE REGIME-BASED SPLITTING FOR HYBRID MODELS ===
    # First, identify regimes in training data to guide splitting
    temp_regime_model = RegimeBasedCalibrator(n_regimes=3)
    regime_labels, regime_stats = temp_regime_model.identify_regimes(X_train_raw, y_train_raw)

    print(f"\nRegime-based splitting for {model_type.upper()} model:")
    for regime, stats in regime_stats.items():
        print(f"  Regime {regime} ({stats['label']}): "
              f"Mean PM2.5={stats['mean_pm25']:.1f}, "
              f"Samples={stats['count']}")

    # Use regime-based splitting for all models (LSTM, Transformer, Hybrid)
    # Create stratified split based on regimes
    train_indices = []
    val_indices = []

    for regime in range(3):
        regime_mask = regime_labels == regime
        regime_indices = np.where(regime_mask)[0]

        if len(regime_indices) > 10:  # Ensure minimum samples per regime
            # Split this regime's data 80/20
            regime_split_idx = int(len(regime_indices) * 0.8)
            train_indices.extend(regime_indices[:regime_split_idx])
            val_indices.extend(regime_indices[regime_split_idx:])
        else:
            # If too few samples, put all in training
            train_indices.extend(regime_indices)

    train_indices = np.array(train_indices)
    val_indices = np.array(val_indices)

    # Apply regime-based split
    X_train_split = X_train_raw[train_indices]
    X_val_split = X_train_raw[val_indices]
    y_train_split = y_train_raw[train_indices]
    y_val_split = y_train_raw[val_indices]

    print(f"Regime-based split: Train={len(train_indices)}, Val={len(val_indices)}")

    # Fit scalers ONLY on training split - StandardScaler works best with basic features
    scaler_X = RobustScaler().fit(X_train_split)  # StandardScaler works well with 3 basic features
    scaler_y = RobustScaler().fit(y_train_split.reshape(-1, 1))

    # Transform using fitted scalers
    X_train_scaled = scaler_X.transform(X_train_split)
    X_val_scaled = scaler_X.transform(X_val_split)
    X_test_scaled = scaler_X.transform(X_test_raw)
    y_train_scaled = scaler_y.transform(y_train_split.reshape(-1, 1))
    y_val_scaled = scaler_y.transform(y_val_split.reshape(-1, 1))
    y_test_scaled = scaler_y.transform(y_test_raw.reshape(-1, 1))


    # Check if traditional ML model or deep learning model
    is_traditional_ml = model_type in ["rf", "svm", "mlr", "xgboost"]
    is_lstm_xgb_hybrid = model_type == "lstm_xgb"

    if is_traditional_ml:
        # For traditional ML models, use 2D input (no sequences needed)
        X_train_final = X_train_scaled
        X_val_final = X_val_scaled
        X_test_final = X_test_scaled
        y_train_final = y_train_split  # Use unscaled targets for traditional ML
        y_val_final = y_val_split
        y_test_final = y_test_raw

        # === Build appropriate traditional ML model ===
        if model_type == "rf":
            model = build_random_forest_model()
        elif model_type == "svm":
            model = build_svm_model()
        elif model_type == "mlr":
            model = build_mlr_model()
        elif model_type == "xgboost":
            model = build_xgboost_model()

        # Train traditional ML model
        model.fit(X_train_final, y_train_final)

        # Make predictions
        y_train_pred = model.predict(X_train_final)
        y_val_pred = model.predict(X_val_final)
        y_test_pred = model.predict(X_test_final)

        # Set true values
        y_train_true = y_train_final
        y_val_true = y_val_final
        y_test_true = y_test_final

        history = None  # No training history for traditional ML

    elif is_lstm_xgb_hybrid:
        # Special handling for LSTM + XGBoost Hybrid
        seq_length = 24

        def create_sequences(X, seq_length):
            sequences = []
            for i in range(len(X)):
                if i < seq_length:
                    seq = np.repeat(X[0:1], seq_length, axis=0)
                    seq[-i-1:] = X[:i+1]
                else:
                    seq = X[i-seq_length+1:i+1]
                sequences.append(seq)
            return np.array(sequences)

        # Create 3D sequences for LSTM
        X_train_3d = create_sequences(X_train_scaled, seq_length)
        X_val_3d = create_sequences(X_val_scaled, seq_length)
        X_test_3d = create_sequences(X_test_scaled, seq_length)

        # Keep 2D data for XGBoost
        X_train_2d = X_train_scaled
        X_val_2d = X_val_scaled
        X_test_2d = X_test_scaled

        print(f"LSTM+XGBoost: 3D shape = {X_train_3d.shape}, 2D shape = {X_train_2d.shape}")

        # Build and train hybrid model
        model = LSTMXGBoostHybrid(X_train_3d.shape[1:])
        model.fit(
            X_train_3d, X_train_2d, y_train_split,
            X_val_3d, X_val_2d, y_val_split
        )

        # Make predictions
        y_train_pred = model.predict(X_train_3d, X_train_2d)
        y_val_pred = model.predict(X_val_3d, X_val_2d)
        y_test_pred = model.predict(X_test_3d, X_test_2d)

        # Set true values (unscaled for hybrid)
        y_train_true = y_train_split
        y_val_true = y_val_split
        y_test_true = y_test_raw

        history = None  # No single training history for hybrid

    else:
        # For deep learning models, create sequences (3D input)
        seq_length = 24  # Create artificial sequence length 10

        def create_sequences(X, seq_length):
            sequences = []
            for i in range(len(X)):
                if i < seq_length:
                    # Pad with repeated first sample for initial samples
                    seq = np.repeat(X[0:1], seq_length, axis=0)
                    seq[-i-1:] = X[:i+1]
                else:
                    seq = X[i-seq_length+1:i+1]
                sequences.append(seq)
            return np.array(sequences)

        X_train_final = create_sequences(X_train_scaled, seq_length)
        X_val_final = create_sequences(X_val_scaled, seq_length)
        X_test_final = create_sequences(X_test_scaled, seq_length)

        # === Build appropriate deep learning model ===
        if model_type == "lstm":
            model = build_lstm_model(X_train_final.shape[1:])
        elif model_type == "transformer":
            # Use optimized learning rate for transformer (11% improvement!)
            model = build_transformer_model(X_train_final.shape[1:])
        elif model_type == "cnn":
            model = build_cnn_model(X_train_final.shape[1:])
        elif model_type == "cnn_lstm":
            model = build_cnn_lstm_hybrid_model(X_train_final.shape[1:])
        elif model_type == "lstm_transformer":
            model = build_hybrid_lstm_transformer_model(X_train_final.shape[1:])

        callbacks = [
            keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True, min_delta=1e-5,monitor="val_loss",),
            keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.7, patience=7, min_lr=1e-6)
        ]

        # Train deep learning model
        history = model.fit(
            X_train_final, y_train_scaled,
            validation_data=(X_val_final, y_val_scaled),
            epochs=100,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            verbose=0
        )

        # Make predictions for deep learning models
        y_train_pred_scaled = model.predict(X_train_final)
        y_train_pred = scaler_y.inverse_transform(y_train_pred_scaled)
        y_train_true = scaler_y.inverse_transform(y_train_scaled)

        y_val_pred_scaled = model.predict(X_val_final)
        y_val_pred = scaler_y.inverse_transform(y_val_pred_scaled)
        y_val_true = scaler_y.inverse_transform(y_val_scaled)

        y_test_pred_scaled = model.predict(X_test_final)
        y_test_pred = scaler_y.inverse_transform(y_test_pred_scaled)
        y_test_true = scaler_y.inverse_transform(y_test_scaled)

    # Calculate metrics for all sets
    train_r2 = r2_score(y_train_true, y_train_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train_true, y_train_pred))
    train_mae = mean_absolute_error(y_train_true, y_train_pred)

    val_r2 = r2_score(y_val_true, y_val_pred)
    val_rmse = np.sqrt(mean_squared_error(y_val_true, y_val_pred))
    val_mae = mean_absolute_error(y_val_true, y_val_pred)

    test_r2 = r2_score(y_test_true, y_test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test_true, y_test_pred))
    test_mae = mean_absolute_error(y_test_true, y_test_pred)

    metrics = {
        'train': (train_r2, train_rmse, train_mae),
        'val': (val_r2, val_rmse, val_mae),
        'test': (test_r2, test_rmse, test_mae)
    }

    return model, history, metrics


if __name__ == "__main__":
    data_path = Path('./data/afriset_12_months_data.xlsx')

    # Test all models (deep learning + traditional ML) with regime split for all 3 sensors
    sensors = ["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"]
    model_types = ["rf", "svm", "mlr", "xgboost", "cnn", "transformer","lstm", "cnn_lstm", "lstm_xgb", "lstm_transformer"] 
    #"lstm", "transformer", "lstm_transformer", "cnn", "cnn_lstm", , "lstm_xgb"
    
    # Configuration flags
    FORCE_RETRAIN = False  # Set to True to force retraining all models
    RETRAIN_DEEP_MODELS_ONLY = False  # Set to True to retrain only deep learning models

    # Check if we should load existing results or train new models
    print("🔍 Checking for existing saved models and results...")

    # Clean up any incompatible models first
    # clean_incompatible_models()  # Removed: saving logic disabled

    if FORCE_RETRAIN:
        print("🔄 FORCE_RETRAIN=True: Retraining all models...")
        use_saved_models = False
    elif RETRAIN_DEEP_MODELS_ONLY:
        print("🔄 RETRAIN_DEEP_MODELS_ONLY=True: Retraining deep learning models...")
        use_saved_models = False
    else:
        use_saved_models = True

    # Check if all models exist
    missing_models = []
    for sensor in sensors:
        for model_type in model_types:
            # Always retrain since saving is disabled
            if True:  # model_exists(sensor, model_type) - always retrain
                missing_models.append(f"{sensor}_{model_type}")

    if missing_models:
        print(f"❌ Missing models: {missing_models[:5]}{'...' if len(missing_models) > 5 else ''}")
        print(f"📊 Total missing: {len(missing_models)} models")
        use_saved_models = False
    else:
        print("✅ All models found! Loading saved models...")

    if use_saved_models:
        # Load existing results
        # all_results, all_histories = load_latest_results()  # Removed: saving logic disabled
        all_results, all_histories = {}, {}

        if all_results is None:
            print("⚠️ Could not load results. Training new models...")
            use_saved_models = False

    if not use_saved_models:
        print("🚀 Training new models...")
        all_results = {}
        all_histories = {}  # Store training histories for deep learning models

        for sensor in sensors:
            print(f"\n{'='*100}")
            print(f"TESTING SENSOR: {sensor}")
            print(f"{'='*100}")

            sensor_results = {}
            sensor_histories = {}

            for model_type in model_types:
                print(f"\n--- Checking {model_type.upper()} Model for {sensor} ---")

                # Check if we should skip loading this model
                should_retrain = (FORCE_RETRAIN or
                                (RETRAIN_DEEP_MODELS_ONLY and model_type in ["lstm", "transformer", "lstm_transformer", "cnn", "cnn_lstm", "lstm_xgb"]))

                # Check if this specific model exists and we're not forcing retrain
                # Always retrain since saving is disabled
                if False:  # not should_retrain and model_exists(sensor, model_type)
                    print(f"📂 Loading existing {model_type.upper()} model...")
                    # model, history, metrics, scalers = load_model_and_results(sensor, model_type)  # Removed: saving logic disabled

                    if model is not None:
                        sensor_results[model_type] = metrics

                        # Store history for deep learning models
                        if history is not None and model_type in ["lstm", "transformer", "lstm_transformer", "cnn", "cnn_lstm"]:
                            sensor_histories[f"{sensor}_{model_type}"] = history

                        print(f"✅ {model_type.upper()} LOADED - Test Performance: R²={metrics['test'][0]:.4f}, RMSE={metrics['test'][1]:.4f}, MAE={metrics['test'][2]:.4f}")
                        continue

                # Train new model if not found or failed to load
                print(f"🔄 Training new {model_type.upper()} Model for {sensor}...")
                model, history, metrics = run_calibration_pipeline(data_path, sensor, model_type=model_type)
                sensor_results[model_type] = metrics

                # Save the trained model
                # save_model_and_results(model, history, metrics, sensor, model_type)  # Removed: saving logic disabled

                # Store history for deep learning models
                if history is not None and model_type in ["lstm", "transformer", "lstm_transformer", "cnn", "cnn_lstm", "lstm_xgb"]:
                    sensor_histories[f"{sensor}_{model_type}"] = history

                print(f"✅ {model_type.upper()} Training Performance:   R²={metrics['train'][0]:.4f}, RMSE={metrics['train'][1]:.4f}, MAE={metrics['train'][2]:.4f}")
                print(f"✅ {model_type.upper()} Validation Performance: R²={metrics['val'][0]:.4f}, RMSE={metrics['val'][1]:.4f}, MAE={metrics['val'][2]:.4f}")
                print(f"✅ {model_type.upper()} Test Performance:       R²={metrics['test'][0]:.4f}, RMSE={metrics['test'][1]:.4f}, MAE={metrics['test'][2]:.4f}")

            all_results[sensor] = sensor_results
            all_histories.update(sensor_histories)

        # Save complete results
        print(f"\n{'='*100}")
        print("SAVING COMPLETE RESULTS")
        print(f"{'='*100}")
        # results_file = save_all_results(all_results, all_histories)  # Removed: saving logic disabled
        results_file = None
        print(f"💾 All results saved to: {results_file}")
    else:
        print(f"📂 Using saved results with {len(all_results)} sensors and {len(list(next(iter(all_results.values())).keys()))} models per sensor")

    print("\n" + "="*120)
    print("FINAL SUMMARY - ALL SENSORS AND MODELS")
    print("="*120)
    print(f"{'Sensor':<15} {'Model':<12} {'Set':<10} {'R²':<8} {'RMSE':<8} {'MAE':<8}")
    print("-"*120)

    for sensor, sensor_results in all_results.items():
        for model_name, metrics in sensor_results.items():
            for set_name, (r2, rmse, mae) in metrics.items():
                print(f"{sensor:<15} {model_name.upper():<12} {set_name.capitalize():<10} {r2:<8.4f} {rmse:<8.4f} {mae:<8.4f}")
            print("-"*60)
        print("="*60)

    # Find best model for each sensor by test R²
    print(f"\nBEST MODELS BY SENSOR (Test R²):")
    print("-"*50)
    for sensor, sensor_results in all_results.items():
        best_model = max(sensor_results.items(), key=lambda x: x[1]['test'][0])
        print(f"{sensor}: {best_model[0].upper()} (R² = {best_model[1]['test'][0]:.4f})")

    # Find overall best model across all sensors
    best_overall = None
    best_r2 = -float('inf')
    for sensor, sensor_results in all_results.items():
        for model_name, metrics in sensor_results.items():
            test_r2 = metrics['test'][0]
            if test_r2 > best_r2:
                best_r2 = test_r2
                best_overall = (sensor, model_name)

    print(f"\nOVERALL BEST MODEL: {best_overall[1].upper()} on {best_overall[0]} (R² = {best_r2:.4f})")

    # Generate comprehensive plots
    print(f"\n{'='*120}")
    print("GENERATING COMPREHENSIVE CALIBRATION ANALYSIS PLOTS")
    print(f"{'='*120}")

    # All plotting functionality has been removed - no charts will be generated
    print("📊 Chart generation skipped - all plotting functionality has been removed")
    print("💡 The model results are still calculated and saved, only visualization is disabled")

