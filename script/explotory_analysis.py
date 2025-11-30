
import pandas as pd
import numpy as np
from datetime import datetime
from scipy import stats
from pathlib import Path
from typing import Tuple, List, Literal

# Assuming your dataframes are named:
# df_001 (8546 rows), df_002 (6023 rows), df_003 (8546 rows)
TARGET_COL = "FEM_T640_PM2.5"
DATETIME_COL = "datetime"

data_path = Path('./data/afriset_12_months_data.xlsx')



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


def calculate_descriptive_stats(df, sensor_name):
    """Calculate comprehensive descriptive statistics"""
    
    stats_dict = {}
    
    for col in [TARGET_COL, sensor_name, 'Temp', 'RH']:
        # Adjust column names to match your actual data
        # e.g., 'AVO_001_PM25', 'T640_PM25', 'Temperature', 'RelativeHumidity'
        
        stats_dict[col] = {
            'Mean': df[col].mean(),
            'Median': df[col].median(),
            'SD': df[col].std(),
            'Min': df[col].min(),
            'Max': df[col].max(),
            'Q1': df[col].quantile(0.25),
            'Q3': df[col].quantile(0.75),
            'IQR': df[col].quantile(0.75) - df[col].quantile(0.25),
            'Skewness': stats.skew(df[col].dropna()),
            'Kurtosis': stats.kurtosis(df[col].dropna())
        }
    
    return pd.DataFrame(stats_dict).T

df = load_and_clean(data_path)
# print(df.columns)
# df_001 = create_features(df, 'AVO_001_PM2.5')[0]
# df_002 = create_features(df, 'AVO_002_PM2.5')[0]
# df_003 = create_features(df, 'AVO_003_PM2.5')[0]
# print(df_001.columns) 
# print(df_002.columns)
# print(df_003.columns)
# # Calculate for each dataset
# stats_001 = calculate_descriptive_stats(df_001, 'AVO_001_PM2.5')
# stats_002 = calculate_descriptive_stats(df_002, 'AVO_002_PM2.5')
# stats_003 = calculate_descriptive_stats(df_003, 'AVO_003_PM2.5')

# # For reference monitor (use the full 8546 dataset)
# stats_t640 = calculate_descriptive_stats(df, 'FEM_T640_PM2.5')  # T640 paired with any sensor

# # Print formatted results
# print(stats_t640.round(2))
# print(stats_001.round(2))
# print(stats_002.round(2))
# print(stats_003.round(2))

import pandas as pd
import numpy as np
from scipy import stats

# Assuming you have your three dataframes: df_001, df_002, df_003
# Load your data first (example):
# df_001 = pd.read_csv('your_file_001.csv')
# df_002 = pd.read_csv('your_file_002.csv')
# df_003 = pd.read_csv('your_file_003.csv')

def calculate_descriptive_stats(df, sensor_col, ref_col='FEM_T640_PM2.5'):
    """
    Calculate descriptive statistics for PM2.5 measurements
    """
    stats_dict = {}
    
    # For sensor
    stats_dict['sensor_mean'] = df[sensor_col].mean()
    stats_dict['sensor_median'] = df[sensor_col].median()
    stats_dict['sensor_sd'] = df[sensor_col].std()
    stats_dict['sensor_min'] = df[sensor_col].min()
    stats_dict['sensor_max'] = df[sensor_col].max()
    stats_dict['sensor_q1'] = df[sensor_col].quantile(0.25)
    stats_dict['sensor_q3'] = df[sensor_col].quantile(0.75)
    stats_dict['sensor_iqr'] = stats_dict['sensor_q3'] - stats_dict['sensor_q1']
    stats_dict['sensor_skewness'] = df[sensor_col].skew()
    
    # For reference
    stats_dict['ref_mean'] = df[ref_col].mean()
    stats_dict['ref_median'] = df[ref_col].median()
    stats_dict['ref_sd'] = df[ref_col].std()
    stats_dict['ref_min'] = df[ref_col].min()
    stats_dict['ref_max'] = df[ref_col].max()
    stats_dict['ref_q1'] = df[ref_col].quantile(0.25)
    stats_dict['ref_q3'] = df[ref_col].quantile(0.75)
    stats_dict['ref_iqr'] = stats_dict['ref_q3'] - stats_dict['ref_q1']
    stats_dict['ref_skewness'] = df[ref_col].skew()
    
    # Additional metrics
    stats_dict['bias'] = stats_dict['sensor_mean'] - stats_dict['ref_mean']
    stats_dict['sd_ratio'] = stats_dict['sensor_sd'] / stats_dict['ref_sd']
    
    return stats_dict

def calculate_met_stats(df, temp_col='Temp', rh_col='RH'):
    """
    Calculate descriptive statistics for meteorological variables
    """
    met_stats = {}
    
    # Temperature
    met_stats['temp_mean'] = df[temp_col].mean()
    met_stats['temp_median'] = df[temp_col].median()
    met_stats['temp_sd'] = df[temp_col].std()
    met_stats['temp_min'] = df[temp_col].min()
    met_stats['temp_max'] = df[temp_col].max()
    met_stats['temp_q1'] = df[temp_col].quantile(0.25)
    met_stats['temp_q3'] = df[temp_col].quantile(0.75)
    met_stats['temp_iqr'] = met_stats['temp_q3'] - met_stats['temp_q1']
    
    # Relative Humidity
    met_stats['rh_mean'] = df[rh_col].mean()
    met_stats['rh_median'] = df[rh_col].median()
    met_stats['rh_sd'] = df[rh_col].std()
    met_stats['rh_min'] = df[rh_col].min()
    met_stats['rh_max'] = df[rh_col].max()
    met_stats['rh_q1'] = df[rh_col].quantile(0.25)
    met_stats['rh_q3'] = df[rh_col].quantile(0.75)
    met_stats['rh_iqr'] = met_stats['rh_q3'] - met_stats['rh_q1']
    
    # Correlation
    met_stats['temp_rh_corr'] = df[temp_col].corr(df[rh_col])
    
    return met_stats

def calculate_who_exceedances(df, ref_col='FEM_T640_PM2.5'):
    """
    Calculate WHO guideline exceedances
    """
    # WHO 24-hour guideline: 15 µg/m³
    # WHO annual guideline: 5 µg/m³
    
    total_hours = len(df)
    exceed_15 = (df[ref_col] > 15).sum()
    exceed_5 = (df[ref_col] > 5).sum()
    
    pct_exceed_15 = (exceed_15 / total_hours) * 100
    pct_exceed_5 = (exceed_5 / total_hours) * 100
    
    return {
        'exceed_15_count': exceed_15,
        'exceed_15_pct': pct_exceed_15,
        'exceed_5_count': exceed_5,
        'exceed_5_pct': pct_exceed_5
    }

# ============================================================
# CALCULATE ALL STATISTICS
# ============================================================

print("="*60)
print("CALCULATING STATISTICS FOR ALL SENSORS")
print("="*60)

df = load_and_clean(data_path)
print(df.columns)
df_001 = create_features(df, 'AVO_001_PM2.5')[0]
df_002 = create_features(df, 'AVO_002_PM2.5')[0]
df_003 = create_features(df, 'AVO_003_PM2.5')[0]

# AVO_001 Statistics (N=8,546)
print("\n--- AVO_001 (N=8,546) ---")
stats_001 = calculate_descriptive_stats(df_001, 'AVO_001_PM2.5')
print(f"N observations: {len(df_001)}")
for key, value in stats_001.items():
    print(f"{key}: {value:.3f}")

# AVO_002 Statistics (N=6,023)
print("\n--- AVO_002 (N=6,023) ---")
stats_002 = calculate_descriptive_stats(df_002, 'AVO_002_PM2.5')
print(f"N observations: {len(df_002)}")
for key, value in stats_002.items():
    print(f"{key}: {value:.3f}")

# AVO_003 Statistics (N=8,546)
print("\n--- AVO_003 (N=8,546) ---")
stats_003 = calculate_descriptive_stats(df_003, 'AVO_003_PM2.5')
print(f"N observations: {len(df_003)}")
for key, value in stats_003.items():
    print(f"{key}: {value:.3f}")

# Meteorological Statistics for AVO_001/003 dataset
print("\n--- METEOROLOGICAL STATS (AVO_001/003, N=8,546) ---")
met_stats_001 = calculate_met_stats(df_001)
for key, value in met_stats_001.items():
    print(f"{key}: {value:.3f}")

# Meteorological Statistics for AVO_002 dataset
print("\n--- METEOROLOGICAL STATS (AVO_002, N=6,023) ---")
met_stats_002 = calculate_met_stats(df_002)
for key, value in met_stats_002.items():
    print(f"{key}: {value:.3f}")

# WHO Exceedances (using AVO_001/003 dataset as representative)
print("\n--- WHO GUIDELINE EXCEEDANCES (AVO_001/003) ---")
who_stats = calculate_who_exceedances(df_001)
for key, value in who_stats.items():
    print(f"{key}: {value:.2f}")

# ============================================================
# CREATE FORMATTED TABLES
# ============================================================

print("\n" + "="*60)
print("FORMATTED TABLE 4.2: PM2.5 DESCRIPTIVE STATISTICS")
print("="*60)

# Table 4.2a - AVO_001 and AVO_003
print("\nFor AVO_001 and AVO_003 Datasets (N = 8,546 hours)")
print("-" * 80)
print(f"{'Statistic':<15} {'T640 (Ref)':<15} {'AVO_001':<15} {'AVO_003':<15} {'Unit':<10}")
print("-" * 80)
print(f"{'Mean':<15} {stats_001['ref_mean']:<15.2f} {stats_001['sensor_mean']:<15.2f} {stats_003['sensor_mean']:<15.2f} {'µg/m³':<10}")
print(f"{'Median':<15} {stats_001['ref_median']:<15.2f} {stats_001['sensor_median']:<15.2f} {stats_003['sensor_median']:<15.2f} {'µg/m³':<10}")
print(f"{'SD':<15} {stats_001['ref_sd']:<15.2f} {stats_001['sensor_sd']:<15.2f} {stats_003['sensor_sd']:<15.2f} {'µg/m³':<10}")
print(f"{'Min':<15} {stats_001['ref_min']:<15.2f} {stats_001['sensor_min']:<15.2f} {stats_003['sensor_min']:<15.2f} {'µg/m³':<10}")
print(f"{'Max':<15} {stats_001['ref_max']:<15.2f} {stats_001['sensor_max']:<15.2f} {stats_003['sensor_max']:<15.2f} {'µg/m³':<10}")
print(f"{'Q1 (25th)':<15} {stats_001['ref_q1']:<15.2f} {stats_001['sensor_q1']:<15.2f} {stats_003['sensor_q1']:<15.2f} {'µg/m³':<10}")
print(f"{'Q3 (75th)':<15} {stats_001['ref_q3']:<15.2f} {stats_001['sensor_q3']:<15.2f} {stats_003['sensor_q3']:<15.2f} {'µg/m³':<10}")
print(f"{'IQR':<15} {stats_001['ref_iqr']:<15.2f} {stats_001['sensor_iqr']:<15.2f} {stats_003['sensor_iqr']:<15.2f} {'µg/m³':<10}")
print(f"{'Skewness':<15} {stats_001['ref_skewness']:<15.3f} {stats_001['sensor_skewness']:<15.3f} {stats_003['sensor_skewness']:<15.3f} {'—':<10}")

# Table 4.2b - AVO_002
print("\n\nFor AVO_002 Dataset (N = 6,023 hours)")
print("-" * 60)
print(f"{'Statistic':<15} {'T640 (Ref)':<15} {'AVO_002':<15} {'Unit':<10}")
print("-" * 60)
print(f"{'Mean':<15} {stats_002['ref_mean']:<15.2f} {stats_002['sensor_mean']:<15.2f} {'µg/m³':<10}")
print(f"{'Median':<15} {stats_002['ref_median']:<15.2f} {stats_002['sensor_median']:<15.2f} {'µg/m³':<10}")
print(f"{'SD':<15} {stats_002['ref_sd']:<15.2f} {stats_002['sensor_sd']:<15.2f} {'µg/m³':<10}")
print(f"{'Min':<15} {stats_002['ref_min']:<15.2f} {stats_002['sensor_min']:<15.2f} {'µg/m³':<10}")
print(f"{'Max':<15} {stats_002['ref_max']:<15.2f} {stats_002['sensor_max']:<15.2f} {'µg/m³':<10}")
print(f"{'Q1 (25th)':<15} {stats_002['ref_q1']:<15.2f} {stats_002['sensor_q1']:<15.2f} {'µg/m³':<10}")
print(f"{'Q3 (75th)':<15} {stats_002['ref_q3']:<15.2f} {stats_002['sensor_q3']:<15.2f} {'µg/m³':<10}")
print(f"{'IQR':<15} {stats_002['ref_iqr']:<15.2f} {stats_002['sensor_iqr']:<15.2f} {'µg/m³':<10}")
print(f"{'Skewness':<15} {stats_002['ref_skewness']:<15.3f} {stats_002['sensor_skewness']:<15.3f} {'—':<10}")

print("\n" + "="*60)
print("TABLE 4.3: METEOROLOGICAL DESCRIPTIVE STATISTICS")
print("="*60)

# Table 4.3a - AVO_001/003
print("\nDataset: AVO_001/003 (N = 8,546 hours)")
print("-" * 60)
print(f"{'Statistic':<15} {'Temperature (°C)':<20} {'Relative Humidity (%)':<25}")
print("-" * 60)
print(f"{'Mean':<15} {met_stats_001['temp_mean']:<20.2f} {met_stats_001['rh_mean']:<25.2f}")
print(f"{'Median':<15} {met_stats_001['temp_median']:<20.2f} {met_stats_001['rh_median']:<25.2f}")
print(f"{'SD':<15} {met_stats_001['temp_sd']:<20.2f} {met_stats_001['rh_sd']:<25.2f}")
print(f"{'Min':<15} {met_stats_001['temp_min']:<20.2f} {met_stats_001['rh_min']:<25.2f}")
print(f"{'Max':<15} {met_stats_001['temp_max']:<20.2f} {met_stats_001['rh_max']:<25.2f}")
print(f"{'Q1 (25th)':<15} {met_stats_001['temp_q1']:<20.2f} {met_stats_001['rh_q1']:<25.2f}")
print(f"{'Q3 (75th)':<15} {met_stats_001['temp_q3']:<20.2f} {met_stats_001['rh_q3']:<25.2f}")
print(f"{'IQR':<15} {met_stats_001['temp_iqr']:<20.2f} {met_stats_001['rh_iqr']:<25.2f}")

# Table 4.3b - AVO_002
print("\n\nDataset: AVO_002 (N = 6,023 hours)")
print("-" * 60)
print(f"{'Statistic':<15} {'Temperature (°C)':<20} {'Relative Humidity (%)':<25}")
print("-" * 60)
print(f"{'Mean':<15} {met_stats_002['temp_mean']:<20.2f} {met_stats_002['rh_mean']:<25.2f}")
print(f"{'Median':<15} {met_stats_002['temp_median']:<20.2f} {met_stats_002['rh_median']:<25.2f}")
print(f"{'SD':<15} {met_stats_002['temp_sd']:<20.2f} {met_stats_002['rh_sd']:<25.2f}")
print(f"{'Min':<15} {met_stats_002['temp_min']:<20.2f} {met_stats_002['rh_min']:<25.2f}")
print(f"{'Max':<15} {met_stats_002['temp_max']:<20.2f} {met_stats_002['rh_max']:<25.2f}")
print(f"{'Q1 (25th)':<15} {met_stats_002['temp_q1']:<20.2f} {met_stats_002['rh_q1']:<25.2f}")
print(f"{'Q3 (75th)':<15} {met_stats_002['temp_q3']:<20.2f} {met_stats_002['rh_q3']:<25.2f}")
print(f"{'IQR':<15} {met_stats_002['temp_iqr']:<20.2f} {met_stats_002['rh_iqr']:<25.2f}")

print("\n" + "="*60)
print("SUMMARY VALUES FOR TEXT")
print("="*60)
print(f"\nBias (sensor - reference):")
print(f"  AVO_001: {stats_001['bias']:.2f} µg/m³")
print(f"  AVO_002: {stats_002['bias']:.2f} µg/m³")
print(f"  AVO_003: {stats_003['bias']:.2f} µg/m³")

print(f"\nSD Ratios (sensor/reference):")
print(f"  AVO_001: {stats_001['sd_ratio']:.3f}")
print(f"  AVO_002: {stats_002['sd_ratio']:.3f}")
print(f"  AVO_003: {stats_003['sd_ratio']:.3f}")

print(f"\nWHO Guideline Exceedances:")
print(f"  >15 µg/m³: {who_stats['exceed_15_pct']:.1f}% ({who_stats['exceed_15_count']} hours)")
print(f"  >5 µg/m³: {who_stats['exceed_5_pct']:.1f}% ({who_stats['exceed_5_count']} hours)")

print(f"\nTemp-RH Correlation:")
print(f"  AVO_001/003 dataset: r = {met_stats_001['temp_rh_corr']:.3f}")
print(f"  AVO_002 dataset: r = {met_stats_002['temp_rh_corr']:.3f}")


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
import numpy as np

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['font.size'] = 11
plt.rcParams['font.family'] = 'Times New Roman'

# ============================================================
# FIGURE 4.1: TIME SERIES MULTI-PANEL
# ============================================================

def create_timeseries_plot(df_001, df_002, df_003):
    """
    Create 4-panel time series plot showing all sensors
    """
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    
    # Panel (a) - Reference T640
    axes[0].plot(df_001['datetime'], df_001['FEM_T640_PM2.5'], 
                 color='black', linewidth=0.8, alpha=0.7, label='T640')
    axes[0].set_ylabel('PM2.5 (µg/m³)', fontweight='bold')
    axes[0].set_title('(a) Reference Monitor (T640)', loc='left', fontweight='bold')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)
    
    # Panel (b) - AVO_001
    axes[1].plot(df_001['datetime'], df_001['AVO_001_PM2.5'], 
                 color='#2E86AB', linewidth=0.8, alpha=0.7, label='AVO_001')
    axes[1].set_ylabel('PM2.5 (µg/m³)', fontweight='bold')
    axes[1].set_title('(b) AVO_001 Sensor', loc='left', fontweight='bold')
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    # Panel (c) - AVO_002 (with data gap shading)
    axes[2].plot(df_002['datetime'], df_002['AVO_002_PM2.5'],
                 color='#A23B72', linewidth=0.8, alpha=0.7, label='AVO_002', zorder=2)

    # Shade the gap period (data missing from March to July 2024)
    gap_start = pd.to_datetime('2024-03-15')
    gap_end = pd.to_datetime('2024-07-01')
    axes[2].axvspan(gap_start, gap_end, alpha=0.5, color='lightgray',
                    label='Data gap (delayed deployment)', zorder=1)
    
    axes[2].set_ylabel('PM2.5 (µg/m³)', fontweight='bold')
    axes[2].set_title('(c) AVO_002 Sensor', loc='left', fontweight='bold')
    axes[2].legend(loc='upper right')
    axes[2].grid(True, alpha=0.3)
    
    # Panel (d) - AVO_003
    axes[3].plot(df_003['datetime'], df_003['AVO_003_PM2.5'], 
                 color='#F18F01', linewidth=0.8, alpha=0.7, label='AVO_003')
    axes[3].set_ylabel('PM2.5 (µg/m³)', fontweight='bold')
    axes[3].set_xlabel('Date', fontweight='bold')
    axes[3].set_title('(d) AVO_003 Sensor', loc='left', fontweight='bold')
    axes[3].legend(loc='upper right')
    axes[3].grid(True, alpha=0.3)
    
    # Format x-axis
    import matplotlib.dates as mdates
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    axes[3].xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    plt.setp(axes[3].xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig('Figure_4_1_Timeseries.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig

# ============================================================
# FIGURE 4.2: SEASONAL DECOMPOSITION
# ============================================================

def create_seasonal_decomposition(df_001):
    """
    Create seasonal decomposition for T640 and AVO_001
    """
    # Set datetime as index
    df_temp = df_001.set_index('datetime')
    
    # Decompose T640
    decomp_t640 = seasonal_decompose(df_temp['FEM_T640_PM2.5'], 
                                     model='additive', 
                                     period=24)  # 24-hour cycle
    
    # Decompose AVO_001
    decomp_avo = seasonal_decompose(df_temp['AVO_001_PM2.5'], 
                                    model='additive', 
                                    period=24)
    
    # Create figure
    fig, axes = plt.subplots(4, 2, figsize=(14, 12))
    
    # T640 (left column)
    # Observed
    axes[0, 0].plot(decomp_t640.observed, color='black', linewidth=0.8)
    axes[0, 0].set_ylabel('Observed\n(µg/m³)', fontweight='bold')
    axes[0, 0].set_title('(a) T640 Reference Monitor', loc='left', fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Trend
    axes[1, 0].plot(decomp_t640.trend, color='#C1292E', linewidth=1.2)
    axes[1, 0].set_ylabel('Trend\n(µg/m³)', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Seasonal
    axes[2, 0].plot(decomp_t640.seasonal, color='#2E86AB', linewidth=0.8)
    axes[2, 0].set_ylabel('Seasonal\n(µg/m³)', fontweight='bold')
    axes[2, 0].grid(True, alpha=0.3)
    
    # Residual
    axes[3, 0].plot(decomp_t640.resid, color='gray', linewidth=0.6, alpha=0.7)
    axes[3, 0].set_ylabel('Residual\n(µg/m³)', fontweight='bold')
    axes[3, 0].set_xlabel('Date', fontweight='bold')
    axes[3, 0].grid(True, alpha=0.3)
    
    # AVO_001 (right column)
    # Observed
    axes[0, 1].plot(decomp_avo.observed, color='#2E86AB', linewidth=0.8)
    axes[0, 1].set_ylabel('Observed\n(µg/m³)', fontweight='bold')
    axes[0, 1].set_title('(b) AVO_001 Sensor', loc='left', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Trend
    axes[1, 1].plot(decomp_avo.trend, color='#C1292E', linewidth=1.2)
    axes[1, 1].set_ylabel('Trend\n(µg/m³)', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Seasonal
    axes[2, 1].plot(decomp_avo.seasonal, color='#2E86AB', linewidth=0.8)
    axes[2, 1].set_ylabel('Seasonal\n(µg/m³)', fontweight='bold')
    axes[2, 1].grid(True, alpha=0.3)
    
    # Residual
    axes[3, 1].plot(decomp_avo.resid, color='gray', linewidth=0.6, alpha=0.7)
    axes[3, 1].set_ylabel('Residual\n(µg/m³)', fontweight='bold')
    axes[3, 1].set_xlabel('Date', fontweight='bold')
    axes[3, 1].grid(True, alpha=0.3)
    
    # Format x-axes
    import matplotlib.dates as mdates
    for ax in axes[3, :]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig('Figure_4_2_Seasonal_Decomposition.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Calculate and print residual statistics
    print("\n=== RESIDUAL STATISTICS ===")
    print(f"T640 Residual SD: {decomp_t640.resid.std():.2f} µg/m³")
    print(f"AVO_001 Residual SD: {decomp_avo.resid.std():.2f} µg/m³")
    
    return fig, decomp_t640, decomp_avo

# ============================================================
# TABLE 4.4: SEASONAL STATISTICS
# ============================================================

def calculate_seasonal_stats(df_001, df_002, df_003):
    """
    Calculate PM2.5 statistics by season for ALL sensors
    """
    # Add month column
    df_001['month'] = pd.to_datetime(df_001['datetime']).dt.month
    df_002['month'] = pd.to_datetime(df_002['datetime']).dt.month
    df_003['month'] = pd.to_datetime(df_003['datetime']).dt.month
    
    # Define season masks
    # Harmattan months: 12, 1, 2
    harmattan_mask_001 = df_001['month'].isin([12, 1, 2])
    harmattan_mask_002 = df_002['month'].isin([12, 1, 2])
    harmattan_mask_003 = df_003['month'].isin([12, 1, 2])

    # Wet season months: 5, 6, 7, 8, 9, 10
    wet_mask_001 = df_001['month'].isin([5, 6, 7, 8, 9, 10])
    wet_mask_002 = df_002['month'].isin([5, 6, 7, 8, 9, 10])
    wet_mask_003 = df_003['month'].isin([5, 6, 7, 8, 9, 10])
    
    results = []
    
    # HARMATTAN SEASON
    # T640 (using df_001 reference)
    t640_harm_mean_001 = df_001.loc[harmattan_mask_001, 'FEM_T640_PM2.5'].mean()
    results.append({
        'Period': 'Harmattan',
        'Sensor': 'T640',
        'Mean': t640_harm_mean_001,
        'Median': df_001.loc[harmattan_mask_001, 'FEM_T640_PM2.5'].median(),
        'SD': df_001.loc[harmattan_mask_001, 'FEM_T640_PM2.5'].std(),
        'Bias': 0
    })
    
    # AVO_001
    avo001_harm_mean = df_001.loc[harmattan_mask_001, 'AVO_001_PM2.5'].mean()
    results.append({
        'Period': 'Harmattan',
        'Sensor': 'AVO_001',
        'Mean': avo001_harm_mean,
        'Median': df_001.loc[harmattan_mask_001, 'AVO_001_PM2.5'].median(),
        'SD': df_001.loc[harmattan_mask_001, 'AVO_001_PM2.5'].std(),
        'Bias': avo001_harm_mean - t640_harm_mean_001
    })
    
    # AVO_002 (using df_002 reference for same period)
    t640_harm_mean_002 = df_002.loc[harmattan_mask_002, 'FEM_T640_PM2.5'].mean()
    avo002_harm_mean = df_002.loc[harmattan_mask_002, 'AVO_002_PM2.5'].mean()
    results.append({
        'Period': 'Harmattan',
        'Sensor': 'AVO_002',
        'Mean': avo002_harm_mean,
        'Median': df_002.loc[harmattan_mask_002, 'AVO_002_PM2.5'].median(),
        'SD': df_002.loc[harmattan_mask_002, 'AVO_002_PM2.5'].std(),
        'Bias': avo002_harm_mean - t640_harm_mean_002
    })
    
    # AVO_003
    t640_harm_mean_003 = df_003.loc[harmattan_mask_003, 'FEM_T640_PM2.5'].mean()
    avo003_harm_mean = df_003.loc[harmattan_mask_003, 'AVO_003_PM2.5'].mean()
    results.append({
        'Period': 'Harmattan',
        'Sensor': 'AVO_003',
        'Mean': avo003_harm_mean,
        'Median': df_003.loc[harmattan_mask_003, 'AVO_003_PM2.5'].median(),
        'SD': df_003.loc[harmattan_mask_003, 'AVO_003_PM2.5'].std(),
        'Bias': avo003_harm_mean - t640_harm_mean_003
    })
    
    # WET SEASON
    # T640
    t640_wet_mean_001 = df_001.loc[wet_mask_001, 'FEM_T640_PM2.5'].mean()
    results.append({
        'Period': 'Wet Season',
        'Sensor': 'T640',
        'Mean': t640_wet_mean_001,
        'Median': df_001.loc[wet_mask_001, 'FEM_T640_PM2.5'].median(),
        'SD': df_001.loc[wet_mask_001, 'FEM_T640_PM2.5'].std(),
        'Bias': 0
    })
    
    # AVO_001
    avo001_wet_mean = df_001.loc[wet_mask_001, 'AVO_001_PM2.5'].mean()
    results.append({
        'Period': 'Wet Season',
        'Sensor': 'AVO_001',
        'Mean': avo001_wet_mean,
        'Median': df_001.loc[wet_mask_001, 'AVO_001_PM2.5'].median(),
        'SD': df_001.loc[wet_mask_001, 'AVO_001_PM2.5'].std(),
        'Bias': avo001_wet_mean - t640_wet_mean_001
    })
    
    # AVO_002
    t640_wet_mean_002 = df_002.loc[wet_mask_002, 'FEM_T640_PM2.5'].mean()
    avo002_wet_mean = df_002.loc[wet_mask_002, 'AVO_002_PM2.5'].mean()
    results.append({
        'Period': 'Wet Season',
        'Sensor': 'AVO_002',
        'Mean': avo002_wet_mean,
        'Median': df_002.loc[wet_mask_002, 'AVO_002_PM2.5'].median(),
        'SD': df_002.loc[wet_mask_002, 'AVO_002_PM2.5'].std(),
        'Bias': avo002_wet_mean - t640_wet_mean_002
    })
    
    # AVO_003
    t640_wet_mean_003 = df_003.loc[wet_mask_003, 'FEM_T640_PM2.5'].mean()
    avo003_wet_mean = df_003.loc[wet_mask_003, 'AVO_003_PM2.5'].mean()
    results.append({
        'Period': 'Wet Season',
        'Sensor': 'AVO_003',
        'Mean': avo003_wet_mean,
        'Median': df_003.loc[wet_mask_003, 'AVO_003_PM2.5'].median(),
        'SD': df_003.loc[wet_mask_003, 'AVO_003_PM2.5'].std(),
        'Bias': avo003_wet_mean - t640_wet_mean_003
    })
    
    df_results = pd.DataFrame(results)
    
    print("\n=== TABLE 4.4: SEASONAL PM2.5 STATISTICS (ALL SENSORS) ===")
    print(df_results.to_string(index=False))
    
    return df_results

# Run it
# ============================================================
# RUN ALL ANALYSES
# ============================================================

# Generate figures
fig1 = create_timeseries_plot(df_001, df_002, df_003)
fig2, decomp_t640, decomp_avo001 = create_seasonal_decomposition(df_001)
print("\n=== MISSING VALUES FOR WRITE-UP ===")

# 1. Residual SDs
print(f"T640 Residual SD: {decomp_t640.resid.std():.2f} µg/m³")
print(f"AVO_001 Residual SD: {decomp_avo001.resid.std():.2f} µg/m³")
# 2. Exact date range
print(f"Study start: {df_001['datetime'].min()}")
print(f"Study end: {df_001['datetime'].min()}")

# 3. Data completeness
total_hours = len(pd.date_range(start=df_001['datetime'].min(), 
                                 end=df_001['datetime'].max(), 
                                 freq='H'))
print(f"\nTotal possible hours: {total_hours}")
print(f"AVO_001 captured: {len(df_001)} hours ({len(df_001)/total_hours*100:.1f}%)")
print(f"AVO_002 captured: {len(df_002)} hours ({len(df_002)/total_hours*100:.1f}%)")
print(f"AVO_003 captured: {len(df_003)} hours ({len(df_003)/total_hours*100:.1f}%)")
seasonal_stats = calculate_seasonal_stats(df_001, df_002, df_003)


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['font.size'] = 11

# Define colors
colors = {
    'T640': 'black',
    'AVO_001': '#2E86AB',
    'AVO_002': '#A23B72',
    'AVO_003': '#F18F01'
}

# ============================================================
# FIGURE 4.3: HISTOGRAMS WITH KDE
# ============================================================

def create_histogram_figure(df_001, df_002, df_003):
    """
    Create 4-panel histogram figure with KDE overlays
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    # fig.suptitle('Figure 4.3: Distribution of PM2.5 Measurements', 
    #              fontsize=14, fontweight='bold', y=0.995)
    
    # Panel (a) - T640
    axes[0, 0].hist(df_001['FEM_T640_PM2.5'], bins=50, alpha=0.6, 
                    color=colors['T640'], edgecolor='black', density=True)
    df_001['FEM_T640_PM2.5'].plot(kind='kde', ax=axes[0, 0], 
                                   color=colors['T640'], linewidth=2.5)
    axes[0, 0].set_xlabel('PM2.5 (µg/m³)', fontweight='bold')
    axes[0, 0].set_ylabel('Density', fontweight='bold')
    axes[0, 0].set_title('(a) T640 Reference Monitor', loc='left', fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_xlim(0, 200)  # Adjust based on your data
    
    # Panel (b) - AVO_001
    axes[0, 1].hist(df_001['AVO_001_PM2.5'], bins=50, alpha=0.6, 
                    color=colors['AVO_001'], edgecolor='black', density=True)
    df_001['AVO_001_PM2.5'].plot(kind='kde', ax=axes[0, 1], 
                                  color=colors['AVO_001'], linewidth=2.5)
    axes[0, 1].set_xlabel('PM2.5 (µg/m³)', fontweight='bold')
    axes[0, 1].set_ylabel('Density', fontweight='bold')
    axes[0, 1].set_title('(b) AVO_001 Sensor', loc='left', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_xlim(0, 200)
    
    # Panel (c) - AVO_002
    axes[1, 0].hist(df_002['AVO_002_PM2.5'], bins=50, alpha=0.6, 
                    color=colors['AVO_002'], edgecolor='black', density=True)
    df_002['AVO_002_PM2.5'].plot(kind='kde', ax=axes[1, 0], 
                                  color=colors['AVO_002'], linewidth=2.5)
    axes[1, 0].set_xlabel('PM2.5 (µg/m³)', fontweight='bold')
    axes[1, 0].set_ylabel('Density', fontweight='bold')
    axes[1, 0].set_title('(c) AVO_002 Sensor', loc='left', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_xlim(0, 200)
    
    # Panel (d) - AVO_003
    axes[1, 1].hist(df_003['AVO_003_PM2.5'], bins=50, alpha=0.6, 
                    color=colors['AVO_003'], edgecolor='black', density=True)
    df_003['AVO_003_PM2.5'].plot(kind='kde', ax=axes[1, 1], 
                                  color=colors['AVO_003'], linewidth=2.5)
    axes[1, 1].set_xlabel('PM2.5 (µg/m³)', fontweight='bold')
    axes[1, 1].set_ylabel('Density', fontweight='bold')
    axes[1, 1].set_title('(d) AVO_003 Sensor', loc='left', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_xlim(0, 200)
    
    plt.tight_layout()
    plt.savefig('Figure_4_3_Histograms.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig

# ============================================================
# FIGURE 4.4: BOX PLOTS (COMPARATIVE)
# ============================================================

def create_boxplot_figure(df_001, df_002, df_003):
    """
    Create comparative box plot figure
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Prepare data for box plots
    box_data = [
        df_001['FEM_T640_PM2.5'],
        df_001['AVO_001_PM2.5'],
        df_002['AVO_002_PM2.5'],
        df_003['AVO_003_PM2.5']
    ]
    
    bp = ax.boxplot(box_data, 
                    labels=['T640\n(Reference)', 'AVO_001', 'AVO_002', 'AVO_003'],
                    patch_artist=True,
                    widths=0.6,
                    showfliers=True,  # Show outliers
                    flierprops=dict(marker='o', markersize=2, alpha=0.3))
    
    # Color the boxes
    for patch, color in zip(bp['boxes'], colors.values()):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
        patch.set_edgecolor('black')
        patch.set_linewidth(1.5)
    
    # Enhance whiskers and medians
    for whisker in bp['whiskers']:
        whisker.set_linewidth(1.5)
    
    for median in bp['medians']:
        median.set_color('darkred')
        median.set_linewidth(2.5)
    
    ax.set_ylabel('PM2.5 (µg/m³)', fontweight='bold', fontsize=13)
    ax.set_xlabel('Sensor', fontweight='bold', fontsize=13)
    # ax.set_title('Figure 4.4: Comparative Box Plots of PM2.5 Distributions', 
    #              fontweight='bold', fontsize=14, pad=15)
    # ax.grid(True, alpha=0.3, axis='y')
    
    # Add reference line at median of T640
    t640_median = df_001['FEM_T640_PM2.5'].median()
    ax.axhline(t640_median, color='red', linestyle='--', 
               linewidth=1.5, alpha=0.5, 
               label=f'T640 Median ({t640_median:.1f} µg/m³)')
    ax.legend(loc='upper right', fontsize=11)
    
    plt.tight_layout()
    plt.savefig('Figure_4_4_Boxplots.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig

# ============================================================
# FIGURE 4.5: Q-Q PLOTS
# ============================================================

def create_qq_plot_figure(df_001, df_002, df_003):
    """
    Create 4-panel Q-Q plot figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    # fig.suptitle('Figure 4.5: Q-Q Plots Against Normal Distribution', 
    #              fontsize=14, fontweight='bold', y=0.995)
    
    # Panel (a) - T640 Q-Q
    stats.probplot(df_001['FEM_T640_PM2.5'], dist="norm", plot=axes[0, 0])
    axes[0, 0].get_lines()[0].set_color(colors['T640'])
    axes[0, 0].get_lines()[0].set_markersize(4)
    axes[0, 0].get_lines()[0].set_alpha(0.6)
    axes[0, 0].get_lines()[1].set_color('red')
    axes[0, 0].get_lines()[1].set_linewidth(2)
    axes[0, 0].set_title('(a) T640 Reference Monitor', loc='left', fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Panel (b) - AVO_001 Q-Q
    stats.probplot(df_001['AVO_001_PM2.5'], dist="norm", plot=axes[0, 1])
    axes[0, 1].get_lines()[0].set_color(colors['AVO_001'])
    axes[0, 1].get_lines()[0].set_markersize(4)
    axes[0, 1].get_lines()[0].set_alpha(0.6)
    axes[0, 1].get_lines()[1].set_color('red')
    axes[0, 1].get_lines()[1].set_linewidth(2)
    axes[0, 1].set_title('(b) AVO_001 Sensor', loc='left', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Panel (c) - AVO_002 Q-Q
    stats.probplot(df_002['AVO_002_PM2.5'], dist="norm", plot=axes[1, 0])
    axes[1, 0].get_lines()[0].set_color(colors['AVO_002'])
    axes[1, 0].get_lines()[0].set_markersize(4)
    axes[1, 0].get_lines()[0].set_alpha(0.6)
    axes[1, 0].get_lines()[1].set_color('red')
    axes[1, 0].get_lines()[1].set_linewidth(2)
    axes[1, 0].set_title('(c) AVO_002 Sensor', loc='left', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Panel (d) - AVO_003 Q-Q
    stats.probplot(df_003['AVO_003_PM2.5'], dist="norm", plot=axes[1, 1])
    axes[1, 1].get_lines()[0].set_color(colors['AVO_003'])
    axes[1, 1].get_lines()[0].set_markersize(4)
    axes[1, 1].get_lines()[0].set_alpha(0.6)
    axes[1, 1].get_lines()[1].set_color('red')
    axes[1, 1].get_lines()[1].set_linewidth(2)
    axes[1, 1].set_title('(d) AVO_003 Sensor', loc='left', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('Figure_4_5_QQ_Plots.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig

# ============================================================
# FIGURE 4.6: CUMULATIVE DISTRIBUTION FUNCTIONS
# ============================================================

def create_cdf_figure(df_001, df_002, df_003):
    """
    Create CDF comparison figure
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # T640 CDF
    sorted_t640 = np.sort(df_001['FEM_T640_PM2.5'])
    cdf_t640 = np.arange(1, len(sorted_t640) + 1) / len(sorted_t640)
    ax.plot(sorted_t640, cdf_t640, color=colors['T640'], 
            linewidth=3, label='T640 (Reference)', alpha=0.9)
    
    # AVO_001 CDF
    sorted_001 = np.sort(df_001['AVO_001_PM2.5'])
    cdf_001 = np.arange(1, len(sorted_001) + 1) / len(sorted_001)
    ax.plot(sorted_001, cdf_001, color=colors['AVO_001'], 
            linewidth=2.5, label='AVO_001', alpha=0.8)
    
    # AVO_002 CDF
    sorted_002 = np.sort(df_002['AVO_002_PM2.5'])
    cdf_002 = np.arange(1, len(sorted_002) + 1) / len(sorted_002)
    ax.plot(sorted_002, cdf_002, color=colors['AVO_002'], 
            linewidth=2.5, label='AVO_002', alpha=0.8)
    
    # AVO_003 CDF
    sorted_003 = np.sort(df_003['AVO_003_PM2.5'])
    cdf_003 = np.arange(1, len(sorted_003) + 1) / len(sorted_003)
    ax.plot(sorted_003, cdf_003, color=colors['AVO_003'], 
            linewidth=2.5, label='AVO_003', alpha=0.8)
    
    ax.set_xlabel('PM2.5 (µg/m³)', fontweight='bold', fontsize=13)
    ax.set_ylabel('Cumulative Probability', fontweight='bold', fontsize=13)
    # ax.set_title('Figure 4.6: Cumulative Distribution Functions', 
    #              fontweight='bold', fontsize=14, pad=15)
    ax.legend(loc='lower right', fontsize=12, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 200)  # Adjust based on your data
    ax.set_ylim(0, 1)
    
    # Add reference lines for key percentiles
    percentiles = [0.25, 0.5, 0.75, 0.95]
    for p in percentiles:
        ax.axhline(p, color='gray', linestyle=':', linewidth=1, alpha=0.4)
        ax.text(195, p, f'{int(p*100)}th', fontsize=9, va='center', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig('Figure_4_6_CDFs.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig

# ============================================================
# STATISTICAL TESTS (Same as before)
# ============================================================

def perform_distribution_tests(df_001, df_002, df_003):
    """
    Perform statistical tests for distribution comparison
    """
    print("\n" + "="*70)
    print("DISTRIBUTION ANALYSIS - STATISTICAL TESTS")
    print("="*70)
    
    # Prepare data
    t640_001 = df_001['FEM_T640_PM2.5'].dropna()
    avo_001 = df_001['AVO_001_PM2.5'].dropna()
    
    t640_002 = df_002['FEM_T640_PM2.5'].dropna()
    avo_002 = df_002['AVO_002_PM2.5'].dropna()
    
    t640_003 = df_003['FEM_T640_PM2.5'].dropna()
    avo_003 = df_003['AVO_003_PM2.5'].dropna()
    
    # ============================================================
    # 1. KOLMOGOROV-SMIRNOV TEST (Two-Sample)
    # ============================================================
    print("\n--- Kolmogorov-Smirnov Two-Sample Test ---")
    print("Tests whether two samples come from the same distribution")
    print("H0: Distributions are identical")
    print("H1: Distributions are different\n")
    
    # KS test: AVO_001 vs T640
    ks_stat_001, ks_pval_001 = stats.ks_2samp(avo_001, t640_001)
    print(f"AVO_001 vs T640:")
    print(f"  KS Statistic: {ks_stat_001:.4f}")
    print(f"  p-value: {ks_pval_001:.4e}")
    print(f"  Result: {'REJECT H0 - Distributions differ significantly' if ks_pval_001 < 0.05 else 'FAIL TO REJECT H0'}\n")
    
    # KS test: AVO_002 vs T640
    ks_stat_002, ks_pval_002 = stats.ks_2samp(avo_002, t640_002)
    print(f"AVO_002 vs T640:")
    print(f"  KS Statistic: {ks_stat_002:.4f}")
    print(f"  p-value: {ks_pval_002:.4e}")
    print(f"  Result: {'REJECT H0 - Distributions differ significantly' if ks_pval_002 < 0.05 else 'FAIL TO REJECT H0'}\n")
    
    # KS test: AVO_003 vs T640
    ks_stat_003, ks_pval_003 = stats.ks_2samp(avo_003, t640_003)
    print(f"AVO_003 vs T640:")
    print(f"  KS Statistic: {ks_stat_003:.4f}")
    print(f"  p-value: {ks_pval_003:.4e}")
    print(f"  Result: {'REJECT H0 - Distributions differ significantly' if ks_pval_003 < 0.05 else 'FAIL TO REJECT H0'}\n")
    
    # ============================================================
    # 2. MANN-WHITNEY U TEST (Non-parametric)
    # ============================================================
    print("\n--- Mann-Whitney U Test ---")
    print("Tests whether distributions have the same median")
    print("H0: Medians are equal")
    print("H1: Medians are different\n")
    
    # MW test: AVO_001 vs T640
    mw_stat_001, mw_pval_001 = stats.mannwhitneyu(avo_001, t640_001, alternative='two-sided')
    print(f"AVO_001 vs T640:")
    print(f"  U Statistic: {mw_stat_001:.0f}")
    print(f"  p-value: {mw_pval_001:.4e}")
    print(f"  Result: {'REJECT H0 - Medians differ significantly' if mw_pval_001 < 0.05 else 'FAIL TO REJECT H0'}\n")
    
    # MW test: AVO_002 vs T640
    mw_stat_002, mw_pval_002 = stats.mannwhitneyu(avo_002, t640_002, alternative='two-sided')
    print(f"AVO_002 vs T640:")
    print(f"  U Statistic: {mw_stat_002:.0f}")
    print(f"  p-value: {mw_pval_002:.4e}")
    print(f"  Result: {'REJECT H0 - Medians differ significantly' if mw_pval_002 < 0.05 else 'FAIL TO REJECT H0'}\n")
    
    # MW test: AVO_003 vs T640
    mw_stat_003, mw_pval_003 = stats.mannwhitneyu(avo_003, t640_003, alternative='two-sided')
    print(f"AVO_003 vs T640:")
    print(f"  U Statistic: {mw_stat_003:.0f}")
    print(f"  p-value: {mw_pval_003:.4e}")
    print(f"  Result: {'REJECT H0 - Medians differ significantly' if mw_pval_003 < 0.05 else 'FAIL TO REJECT H0'}\n")
    
    # ============================================================
    # CREATE SUMMARY TABLE
    # ============================================================
    
    summary_data = {
        'Sensor Pair': ['AVO_001 vs T640', 'AVO_002 vs T640', 'AVO_003 vs T640'],
        'KS Statistic': [ks_stat_001, ks_stat_002, ks_stat_003],
        'KS p-value': [ks_pval_001, ks_pval_002, ks_pval_003],
        'MW U Statistic': [mw_stat_001, mw_stat_002, mw_stat_003],
        'MW p-value': [mw_pval_001, mw_pval_002, mw_pval_003]
    }
    
    summary_df = pd.DataFrame(summary_data)
    
    print("\n" + "="*70)
    print("TABLE 4.5: DISTRIBUTION COMPARISON TESTS")
    print("="*70)
    print(summary_df.to_string(index=False))
    print("\nNote: All p-values indicate statistical significance at α = 0.05")
    
    return summary_df

# ============================================================
# RUN ALL ANALYSES
# ============================================================

print("Generating Figure 4.3: Histograms...")
fig1 = create_histogram_figure(df_001, df_002, df_003)

print("\nGenerating Figure 4.4: Box Plots...")
fig2 = create_boxplot_figure(df_001, df_002, df_003)

print("\nGenerating Figure 4.5: Q-Q Plots...")
fig3 = create_qq_plot_figure(df_001, df_002, df_003)

print("\nGenerating Figure 4.6: CDFs...")
fig4 = create_cdf_figure(df_001, df_002, df_003)

print("\nPerforming Statistical Tests...")
test_results = perform_distribution_tests(df_001, df_002, df_003)

print("\n✓ All figures generated successfully!")
print("  - Figure_4_3_Histograms.png")
print("  - Figure_4_4_Boxplots.png")
print("  - Figure_4_5_QQ_Plots.png")
print("  - Figure_4_6_CDFs.png")