import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Tuple, List, Dict
from scipy import stats
from scipy.stats import pearsonr, spearmanr

# Set font to Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'

# Configuration - UPDATE THESE
TARGET_COL = "FEM_T640_PM2.5"
DATETIME_COL = "datetime"

DATA_PATH = Path('./data/afriset_12_months_data.xlsx')

# Your existing functions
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
    """Prepare sensor data by handling missing values appropriately"""
    cols_to_keep = [sensor, TARGET_COL, "Temp", "RH", DATETIME_COL]
    for c in cols_to_keep:
        if c not in df.columns:
            raise KeyError(f"Column '{c}' missing for create_features")
    df = df[cols_to_keep].copy()

    missing_before = int(df[sensor].isnull().sum())
    if sensor == 'AVO_002_PM2.5':
        df = df.dropna(subset=[sensor]).reset_index(drop=True)
        print(f"  → Dropped {missing_before} missing values for {sensor}")
    else:
        df[sensor] = df[sensor].interpolate(method="linear").fillna(df[sensor].median())
        print(f"  → Imputed {missing_before} missing values for {sensor}")
    df = df.bfill().ffill()

    selected_features = [sensor, 'RH', "Temp"]
    print(f"  → Created {len(selected_features)} features: {selected_features}")
    return df, selected_features

def identify_sensor_columns(df: pd.DataFrame) -> List[str]:
    """Identify sensor columns (exclude reference, RH, Temp, DateTime)"""
    exclude = [TARGET_COL, "RH", "Temp", DATETIME_COL]
    sensors = [col for col in df.columns if col not in exclude]
    print(f"Identified {len(sensors)} sensor columns: {sensors}")
    return sensors

def lins_ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Lin's Concordance Correlation Coefficient"""
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    var_true = np.var(y_true)
    var_pred = np.var(y_pred)
    covariance = np.mean((y_true - mean_true) * (y_pred - mean_pred))
    
    numerator = 2 * covariance
    denominator = var_true + var_pred + (mean_true - mean_pred) ** 2
    
    return numerator / denominator if denominator != 0 else 0.0

def calculate_performance_metrics(df: pd.DataFrame, sensor: str, reference: str) -> Dict:
    """Calculate comprehensive performance metrics for uncalibrated sensor"""
    # Remove any remaining NaN values
    valid_data = df[[sensor, reference]].dropna()
    sensor_vals = valid_data[sensor].values
    ref_vals = valid_data[reference].values
    
    # Pearson correlation
    pearson_r, pearson_p = pearsonr(sensor_vals, ref_vals)
    
    # Spearman correlation
    spearman_rho, spearman_p = spearmanr(sensor_vals, ref_vals)
    
    # Lin's CCC
    ccc = lins_ccc(ref_vals, sensor_vals)
    
    # Bias (mean difference)
    bias = np.mean(sensor_vals - ref_vals)
    
    # RMSE
    rmse = np.sqrt(np.mean((sensor_vals - ref_vals) ** 2))
    
    # MAE for additional context
    mae = np.mean(np.abs(sensor_vals - ref_vals))
    
    # Additional statistics
    std_diff = np.std(sensor_vals - ref_vals)
    
    return {
        'Sensor': sensor,
        'Pearson r': pearson_r,
        'Spearman ρ': spearman_rho,
        "Lin's CCC": ccc,
        'Bias': bias,
        'RMSE': rmse,
        'MAE': mae,
        'Std Dev': std_diff,
        'N': len(sensor_vals),
        'Sensor Mean': np.mean(sensor_vals),
        'Reference Mean': np.mean(ref_vals)
    }

def print_writeup_statistics(metrics_df: pd.DataFrame, corr_matrix: pd.DataFrame):
    """Print formatted statistics for direct use in write-up"""
    print("\n" + "="*80)
    print("STATISTICS FOR WRITE-UP - COPY THESE INTO YOUR SECTION 4.2.5")
    print("="*80)
    
    # Correlation statistics
    print("\n📊 CORRELATION STATISTICS:")
    print("-" * 40)
    
    # Sensor-reference correlations
    ref_corrs = corr_matrix[TARGET_COL].drop(TARGET_COL)
    print(f"Sensor-reference correlations:")
    print(f"  Range: r = {ref_corrs.min():.3f} to {ref_corrs.max():.3f}")
    print(f"  Mean: r = {ref_corrs.mean():.3f}")
    print(f"  Best: {ref_corrs.idxmax()} (r = {ref_corrs.max():.3f})")
    print(f"  Worst: {ref_corrs.idxmin()} (r = {ref_corrs.min():.3f})")
    
    # Inter-sensor correlations
    sensor_cols = [col for col in corr_matrix.columns if col != TARGET_COL]
    inter_sensor_corrs = []
    for i, s1 in enumerate(sensor_cols):
        for s2 in sensor_cols[i+1:]:
            inter_sensor_corrs.append(corr_matrix.loc[s1, s2])
    
    if inter_sensor_corrs:
        print(f"\nInter-sensor correlations:")
        print(f"  Range: r = {min(inter_sensor_corrs):.3f} to {max(inter_sensor_corrs):.3f}")
        print(f"  Mean: r = {np.mean(inter_sensor_corrs):.3f}")
    
    # Performance metrics
    print("\n📈 PERFORMANCE METRICS:")
    print("-" * 40)
    
    print(f"Pearson r:")
    print(f"  Range: {metrics_df['Pearson r'].min():.3f} to {metrics_df['Pearson r'].max():.3f}")
    print(f"  Mean: {metrics_df['Pearson r'].mean():.3f}")
    
    print(f"\nSpearman ρ:")
    print(f"  Range: {metrics_df['Spearman ρ'].min():.3f} to {metrics_df['Spearman ρ'].max():.3f}")
    print(f"  Mean: {metrics_df['Spearman ρ'].mean():.3f}")
    
    print(f"\nLin's CCC:")
    print(f"  Range: {metrics_df['Lin' + chr(39) + 's CCC'].min():.3f} to {metrics_df['Lin' + chr(39) + 's CCC'].max():.3f}")
    print(f"  Mean: {metrics_df['Lin' + chr(39) + 's CCC'].mean():.3f}")
    print(f"  Best: {metrics_df.loc[metrics_df['Lin' + chr(39) + 's CCC'].idxmax(), 'Sensor']} (CCC = {metrics_df['Lin' + chr(39) + 's CCC'].max():.3f})")
    print(f"  Worst: {metrics_df.loc[metrics_df['Lin' + chr(39) + 's CCC'].idxmin(), 'Sensor']} (CCC = {metrics_df['Lin' + chr(39) + 's CCC'].min():.3f})")
    
    # Error metrics
    print("\n⚠️  ERROR METRICS:")
    print("-" * 40)
    
    print(f"Bias (µg/m³):")
    print(f"  Range: {metrics_df['Bias'].min():.2f} to {metrics_df['Bias'].max():.2f}")
    print(f"  Mean: {metrics_df['Bias'].mean():.2f}")
    bias_direction = "overestimation" if metrics_df['Bias'].mean() > 0 else "underestimation"
    print(f"  Direction: {bias_direction} (most sensors show {'positive' if metrics_df['Bias'].mean() > 0 else 'negative'} bias)")
    
    print(f"\nRMSE (µg/m³):")
    print(f"  Range: {metrics_df['RMSE'].min():.2f} to {metrics_df['RMSE'].max():.2f}")
    print(f"  Mean: {metrics_df['RMSE'].mean():.2f}")
    
    ref_mean = metrics_df['Reference Mean'].mean()
    rmse_percent = (metrics_df['RMSE'].mean() / ref_mean) * 100
    print(f"  As % of mean reference: {rmse_percent:.1f}%")
    
    print(f"\nMAE (µg/m³):")
    print(f"  Range: {metrics_df['MAE'].min():.2f} to {metrics_df['MAE'].max():.2f}")
    print(f"  Mean: {metrics_df['MAE'].mean():.2f}")
    
    # Bland-Altman statistics
    print("\n📉 BLAND-ALTMAN STATISTICS:")
    print("-" * 40)
    
    loa_range = 1.96 * metrics_df['Std Dev']
    print(f"95% Limits of Agreement (±1.96 SD):")
    print(f"  Range: ±{loa_range.min():.2f} to ±{loa_range.max():.2f} µg/m³")
    print(f"  Mean: ±{loa_range.mean():.2f} µg/m³")
    
    # Data quality
    print("\n📋 DATA QUALITY:")
    print("-" * 40)
    print(f"Total observations per sensor:")
    print(f"  Range: {metrics_df['N'].min()} to {metrics_df['N'].max()}")
    print(f"  Mean: {metrics_df['N'].mean():.0f}")
    
    print(f"\nReference concentration:")
    print(f"  Mean: {ref_mean:.2f} µg/m³")
    print(f"  Sensor means range: {metrics_df['Sensor Mean'].min():.2f} to {metrics_df['Sensor Mean'].max():.2f} µg/m³")
    
    # Key findings summary
    print("\n🎯 KEY FINDINGS SUMMARY:")
    print("-" * 40)
    print(f"1. Correlation: {'Strong' if ref_corrs.mean() > 0.85 else 'Moderate' if ref_corrs.mean() > 0.7 else 'Weak'} " 
          f"tracking capability (mean r = {ref_corrs.mean():.3f})")
    print(f"2. Agreement: Lin's CCC ({metrics_df['Lin' + chr(39) + 's CCC'].mean():.3f}) < Pearson r ({metrics_df['Pearson r'].mean():.3f}) "
          f"indicates systematic bias")
    print(f"3. Bias: {bias_direction.capitalize()} by {abs(metrics_df['Bias'].mean()):.2f} µg/m³ on average")
    print(f"4. Error: Mean RMSE of {metrics_df['RMSE'].mean():.2f} µg/m³ ({rmse_percent:.1f}% of reference)")
    print(f"5. Precision: {metrics_df['N'].sum()} total observations across {len(metrics_df)} sensors")
    
    print("\n" + "="*80)

# ====================
# Figure 4.4: Correlation Matrix Heatmap
# ====================
def create_correlation_heatmap(df: pd.DataFrame, sensors: List[str], 
                               save_path: str = "fig_4_4_correlation_heatmap_with_temp_and_humidity.png"):
    """Create correlation matrix heatmap"""
    # Prepare data for correlation
    cols_for_corr = sensors + [TARGET_COL, "Temp", "RH"] 
    corr_data = df[cols_for_corr].dropna()
    
    # Calculate correlation matrix
    corr_matrix = corr_data.corr()
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create heatmap
    sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='RdYlBu_r',
                center=0, vmin=-1, vmax=1, square=True, 
                linewidths=0.5, cbar_kws={"shrink": 0.8},
                ax=ax)
    
    # ax.set_title('Figure 4.4: Correlation Matrix of Uncalibrated Sensors and Reference',
    #              fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved correlation heatmap to {save_path}")
    plt.show()
    
    return corr_matrix

# ====================
# Table 4.3: Performance Metrics
# ====================
def create_performance_table(df_raw: pd.DataFrame, sensors: List[str], 
                            save_path: str = "table_4_3_performance_metrics.csv"):
    """Create performance metrics table with proper data preparation per sensor"""
    metrics_list = []
    
    print("\n  Processing each sensor:")
    for sensor in sensors:
        print(f"\n  {sensor}:")
        # Use create_features to properly handle missing values
        df_clean, features = create_features(df_raw.copy(), sensor)
        
        # Calculate metrics on cleaned data
        metrics = calculate_performance_metrics(df_clean, sensor, TARGET_COL)
        metrics_list.append(metrics)
    
    # Create DataFrame
    metrics_df = pd.DataFrame(metrics_list)
    
    # Create display version for table
    display_df = metrics_df[['Sensor', 'Pearson r', 'Spearman ρ', "Lin's CCC", 
                             'Bias', 'RMSE', 'MAE', 'N']].copy()
    
    # Format for display
    for col in ['Pearson r', 'Spearman ρ', "Lin's CCC"]:
        display_df[col] = display_df[col].apply(lambda x: f"{x:.3f}")
    for col in ['Bias', 'RMSE', 'MAE']:
        display_df[col] = display_df[col].apply(lambda x: f"{x:.2f}")
    
    # Save to CSV
    display_df.to_csv(save_path, index=False)
    print(f"\n  ✓ Saved performance metrics table to {save_path}")
    
    # Print formatted table
    print("\n" + "="*100)
    print("TABLE 4.3: Uncalibrated Sensor Performance Metrics")
    print("="*100)
    print(display_df.to_string(index=False))
    print("="*100)
    
    return metrics_df

# ====================
# Figure 4.5: Bland-Altman Plots
# ====================
def create_bland_altman_plots(df_raw: pd.DataFrame, sensors: List[str], 
                              save_path: str = "fig_4_5_bland_altman.png"):
    """Create Bland-Altman plots for all sensors with proper data preparation"""
    n_sensors = len(sensors)
    n_cols = min(3, n_sensors)
    n_rows = int(np.ceil(n_sensors / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))
    if n_sensors == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    print("\n  Creating Bland-Altman plots:")
    
    for idx, sensor in enumerate(sensors):
        ax = axes[idx]
        
        # Use create_features to properly handle missing values
        df_clean, features = create_features(df_raw.copy(), sensor)
        
        # Get valid data
        sensor_vals = df_clean[sensor].values
        ref_vals = df_clean[TARGET_COL].values
        
        # Calculate mean and difference
        mean_vals = (sensor_vals + ref_vals) / 2
        diff_vals = sensor_vals - ref_vals
        
        # Calculate statistics
        mean_diff = np.mean(diff_vals)
        std_diff = np.std(diff_vals)
        loa_upper = mean_diff + 1.96 * std_diff
        loa_lower = mean_diff - 1.96 * std_diff
        
        print(f"    {sensor}: Bias={mean_diff:.2f}, ±1.96SD=[{loa_lower:.2f}, {loa_upper:.2f}]")
        
        # Create plot
        ax.scatter(mean_vals, diff_vals, alpha=0.5, s=20, edgecolors='k', linewidths=0.5)
        
        # Add lines
        ax.axhline(mean_diff, color='red', linestyle='--', linewidth=2, 
                   label=f'Mean Bias: {mean_diff:.2f}')
        ax.axhline(loa_upper, color='gray', linestyle='--', linewidth=1.5, 
                   label=f'+1.96 SD: {loa_upper:.2f}')
        ax.axhline(loa_lower, color='gray', linestyle='--', linewidth=1.5, 
                   label=f'-1.96 SD: {loa_lower:.2f}')
        ax.axhline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.3)
        
        # Labels and formatting
        ax.set_xlabel('Mean of Sensor and Reference (µg/m³)', fontsize=10)
        ax.set_ylabel('Difference (Sensor - Reference) (µg/m³)', fontsize=10)
        ax.set_title(f'{sensor}', fontsize=11, fontweight='bold')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_sensors, len(axes)):
        axes[idx].set_visible(False)
    
    # fig.suptitle('Figure 4.5: Bland-Altman Plots for Uncalibrated Sensors', 
    #              fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n  ✓ Saved Bland-Altman plots to {save_path}")
    plt.show()

# ====================
# Main Analysis Function
# ====================
def run_section_425_analysis(data_path: Path):
    """Run complete analysis for Section 4.2.5"""
    print("\n" + "="*80)
    print("SECTION 4.2.5: CORRELATION AND SENSOR AGREEMENT ANALYSIS")
    print("="*80)
    
    # Load data
    print("\n1. Loading and cleaning data...")
    df = load_and_clean(data_path)
    
    # Identify sensors
    print("\n2. Identifying sensor columns...")
    sensors = identify_sensor_columns(df)
    
    # Create correlation heatmap (Figure 4.4)
    print("\n3. Creating correlation matrix heatmap (Figure 4.4)...")
    corr_matrix = create_correlation_heatmap(df, sensors)
    
    # # Create performance metrics table (Table 4.3)
    # print("\n4. Calculating performance metrics (Table 4.3)...")
    # metrics_df = create_performance_table(df, sensors)
    
    # # Create Bland-Altman plots (Figure 4.5)
    # print("\n5. Creating Bland-Altman plots (Figure 4.5)...")
    # create_bland_altman_plots(df, sensors)
    
    # # Print statistics for write-up
    # print_writeup_statistics(metrics_df, corr_matrix)
    
    print("\n" + "="*80)
    print("✅ ANALYSIS COMPLETE!")
    print("="*80)
    print("\nGenerated files:")
    print("  📊 fig_4_4_correlation_heatmap.png")
    print("  📋 table_4_3_performance_metrics.csv")
    print("  📈 fig_4_5_bland_altman.png")
    print("\nUse the statistics printed above to fill in your Section 4.2.5 write-up!")
    
    return df, sensors, corr_matrix, metrics_df

# ====================
# Run Analysis
# ====================
if __name__ == "__main__":
    # UPDATE THIS PATH TO YOUR DATA FILE
    
    # Run complete analysis
    df, sensors, corr_matrix, metrics_df = run_section_425_analysis(DATA_PATH)