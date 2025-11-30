import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Set style for professional thesis defense charts
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9

# Constants
TARGET_COL = "FEM_T640_PM2.5"
DATETIME_COL = "datetime"

def load_and_prepare_data(data_path: Path, sensor: str):
    """Load and prepare data for a specific sensor"""
    # Load data
    df = pd.read_excel(data_path)
    df = df.dropna(subset=[TARGET_COL]).copy()
    df["RH"] = df["RH"].clip(upper=100)
    df[DATETIME_COL] = pd.to_datetime(df[DATETIME_COL])
    df = df.sort_values(DATETIME_COL).reset_index(drop=True)

    # Handle missing values in sensor data
    if sensor == 'AVO_002_PM2.5':
        df = df.dropna(subset=[sensor]).reset_index(drop=True)
    else:
        df[sensor] = df[sensor].interpolate(method="linear").fillna(df[sensor].median())

    # Define seasons - Harmattan (Nov-Mar) and Rainy (Apr-Oct)
    df['month'] = df[DATETIME_COL].dt.month
    df['season'] = df['month'].apply(lambda m: 'Harmattan' if m in [11, 12, 1, 2, 3] else 'Rainy')

    return df


def generate_raw_vs_reference_charts(data_path, sensors):
    """
    Create scatter plots showing Raw vs Reference for each sensor in both seasons
    NO MODEL LOADING REQUIRED - just raw data comparison
    """
    print("\n📊 Generating Raw vs Reference Charts...")
    print("="*80)

    n_sensors = len(sensors)
    fig, axes = plt.subplots(n_sensors, 2, figsize=(12, 4*n_sensors))

    if n_sensors == 1:
        axes = axes.reshape(1, -1)

    for idx, sensor in enumerate(sensors):
        print(f"\n Processing {sensor}...")
        df = load_and_prepare_data(data_path, sensor)

        # Get features for this sensor
        features = [sensor, 'RH', 'Temp']
        X = df[features].values
        y = df[TARGET_COL].values

        # Split data (same as training - 80/20 split, no shuffle to preserve time order)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )

        # Get raw sensor readings from test set
        raw_values = X_test[:, 0]  # First column is the sensor reading
        reference_values = y_test

        # Get corresponding seasons for test set
        test_indices = df.index[-len(y_test):]
        test_seasons = df.loc[test_indices, 'season'].values

        # Separate by season
        harmattan_mask = test_seasons == 'Harmattan'
        rainy_mask = test_seasons == 'Rainy'

        # Plot Harmattan season
        ax1 = axes[idx, 0]
        raw_harm = raw_values[harmattan_mask]
        ref_harm = reference_values[harmattan_mask]

        ax1.scatter(ref_harm, raw_harm, alpha=0.5, s=20, color='steelblue', edgecolors='navy', linewidth=0.5)

        # Add 1:1 line
        min_val = min(ref_harm.min(), raw_harm.min())
        max_val = max(ref_harm.max(), raw_harm.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='1:1 Line')

        # Add regression line
        z = np.polyfit(ref_harm, raw_harm, 1)
        p = np.poly1d(z)
        ax1.plot(ref_harm, p(ref_harm), "g-", lw=2, alpha=0.7, label=f'Fit: y={z[0]:.2f}x+{z[1]:.2f}')

        # Calculate metrics
        r2 = r2_score(ref_harm, raw_harm)
        rmse = np.sqrt(mean_squared_error(ref_harm, raw_harm))
        mae = mean_absolute_error(ref_harm, raw_harm)

        ax1.set_xlabel('Reference PM2.5 (µg/m³)', fontweight='bold')
        ax1.set_ylabel('Raw PM2.5 (µg/m³)', fontweight='bold')
        ax1.set_title(f'{sensor} - Harmattan Season\nR²={r2:.3f}, RMSE={rmse:.2f}, MAE={mae:.2f}',
                     fontweight='bold', pad=10)
        ax1.legend(loc='upper left', framealpha=0.9)
        ax1.grid(True, alpha=0.3)

        print(f"   Harmattan: R²={r2:.3f}, RMSE={rmse:.2f}, MAE={mae:.2f}")

        # Plot Rainy season
        ax2 = axes[idx, 1]
        raw_rainy = raw_values[rainy_mask]
        ref_rainy = reference_values[rainy_mask]

        ax2.scatter(ref_rainy, raw_rainy, alpha=0.5, s=20, color='coral', edgecolors='darkred', linewidth=0.5)

        # Add 1:1 line
        min_val = min(ref_rainy.min(), raw_rainy.min())
        max_val = max(ref_rainy.max(), raw_rainy.max())
        ax2.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='1:1 Line')

        # Add regression line
        z = np.polyfit(ref_rainy, raw_rainy, 1)
        p = np.poly1d(z)
        ax2.plot(ref_rainy, p(ref_rainy), "g-", lw=2, alpha=0.7, label=f'Fit: y={z[0]:.2f}x+{z[1]:.2f}')

        # Calculate metrics
        r2 = r2_score(ref_rainy, raw_rainy)
        rmse = np.sqrt(mean_squared_error(ref_rainy, raw_rainy))
        mae = mean_absolute_error(ref_rainy, raw_rainy)

        ax2.set_xlabel('Reference PM2.5 (µg/m³)', fontweight='bold')
        ax2.set_ylabel('Raw PM2.5 (µg/m³)', fontweight='bold')
        ax2.set_title(f'{sensor} - Rainy Season\nR²={r2:.3f}, RMSE={rmse:.2f}, MAE={mae:.2f}',
                     fontweight='bold', pad=10)
        ax2.legend(loc='upper left', framealpha=0.9)
        ax2.grid(True, alpha=0.3)

        print(f"   Rainy:     R²={r2:.3f}, RMSE={rmse:.2f}, MAE={mae:.2f}")

    plt.tight_layout()
    output_file = Path('./charts/raw_vs_reference_per_sensor.png')
    output_file.parent.mkdir(exist_ok=True)
    plt.savefig(output_file, bbox_inches='tight', dpi=300)
    print(f"\n✅ Saved: {output_file}")
    plt.close()


if __name__ == "__main__":
    data_path = Path('./data/afriset_12_months_data.xlsx')
    sensors = ["AVO_001_PM2.5", "AVO_002_PM2.5", "AVO_003_PM2.5"]

    print("\n" + "="*80)
    print("GENERATING RAW VS REFERENCE CHARTS (NO MODEL REQUIRED)")
    print("="*80)
    print(f"Sensors: {', '.join(sensors)}")
    print("="*80)

    generate_raw_vs_reference_charts(data_path, sensors)

    print("\n" + "="*80)
    print("✅ CHART GENERATION COMPLETE!")
    print("="*80)
    print("📁 Check the './charts' directory for:")
    print("   - raw_vs_reference_per_sensor.png")
    print("="*80)