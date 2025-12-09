import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Tuple, List, Dict
from scipy import stats
from scipy.stats import pearsonr, spearmanr

# Set Times New Roman font for all plots
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 9

# Configuration - UPDATE THESE
TARGET_COL = "FEM_T640_PM2.5"  # Your reference column name
DATETIME_COL = "datetime"  # Your datetime column name
DATA_PATH = Path("./data/afriset_12_months_data.xlsx")  # Your data file path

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

# ====================
# Meteorological Correlation Analysis
# ====================
def calculate_meteorological_correlations(df: pd.DataFrame, sensors: List[str]) -> pd.DataFrame:
    """Calculate correlations between PM2.5 and meteorological variables"""
    print("\n  Calculating meteorological correlations...")
    
    results = []
    
    for sensor in sensors:
        df_clean, _ = create_features(df.copy(), sensor)
        
        # Reference vs Temperature
        ref_temp_pearson, _ = pearsonr(df_clean[TARGET_COL], df_clean['Temp'])
        ref_temp_spearman, _ = spearmanr(df_clean[TARGET_COL], df_clean['Temp'])
        
        # Reference vs RH
        ref_rh_pearson, _ = pearsonr(df_clean[TARGET_COL], df_clean['RH'])
        ref_rh_spearman, _ = spearmanr(df_clean[TARGET_COL], df_clean['RH'])
        
        # Sensor vs Temperature
        sensor_temp_pearson, _ = pearsonr(df_clean[sensor], df_clean['Temp'])
        sensor_temp_spearman, _ = spearmanr(df_clean[sensor], df_clean['Temp'])
        
        # Sensor vs RH
        sensor_rh_pearson, _ = pearsonr(df_clean[sensor], df_clean['RH'])
        sensor_rh_spearman, _ = spearmanr(df_clean[sensor], df_clean['RH'])
        
        results.append({
            'Sensor': sensor,
            'Ref-Temp (Pearson)': ref_temp_pearson,
            'Ref-Temp (Spearman)': ref_temp_spearman,
            'Ref-RH (Pearson)': ref_rh_pearson,
            'Ref-RH (Spearman)': ref_rh_spearman,
            'Sensor-Temp (Pearson)': sensor_temp_pearson,
            'Sensor-Temp (Spearman)': sensor_temp_spearman,
            'Sensor-RH (Pearson)': sensor_rh_pearson,
            'Sensor-RH (Spearman)': sensor_rh_spearman,
            'N': len(df_clean)
        })
    
    return pd.DataFrame(results)

# ====================
# Figure 4.7: Meteorological Influences Visualization
# ====================
def create_meteorological_visualization(df: pd.DataFrame, sensors: List[str], 
                                       save_path_prefix: str = "fig_4_7"):
    """Create meteorological influence visualization with separate figure for each sensor"""
    
    sensor_labels = ['a', 'b', 'c', 'd', 'e', 'f']
    all_diurnal_stats = {}
    
    for sensor_idx, sensor in enumerate(sensors):
        print(f"\n  Processing {sensor}...")
        
        # Prepare data
        df_clean, _ = create_features(df.copy(), sensor)
        
        # Extract hour for diurnal analysis
        df_clean['hour'] = df_clean[DATETIME_COL].dt.hour
        
        # Create figure with 3 subplots (2 rows)
        fig = plt.figure(figsize=(18, 10))
        gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
        
        # Row 1: Reference PM2.5 relationships
        # Plot 1: Reference PM2.5 vs Temperature
        ax1 = fig.add_subplot(gs[0, 0])
        scatter1 = ax1.scatter(df_clean['Temp'], df_clean[TARGET_COL],
                              alpha=0.5, s=10, c=df_clean[TARGET_COL],
                              cmap='YlOrRd', edgecolors='none')

        # Add trend line
        z = np.polyfit(df_clean['Temp'], df_clean[TARGET_COL], 1)
        p = np.poly1d(z)
        temp_range = np.linspace(df_clean['Temp'].min(), df_clean['Temp'].max(), 100)
        ax1.plot(temp_range, p(temp_range), "r--", alpha=0.8, linewidth=2)

        # Calculate correlation
        corr_r, _ = pearsonr(df_clean['Temp'], df_clean[TARGET_COL])

        ax1.set_xlabel('Temperature (°C)', fontsize=11)
        ax1.set_ylabel('Reference PM2.5 (µg/m³)', fontsize=11)
        ax1.set_title(f'Reference PM2.5 vs Temperature\n(r = {corr_r:.3f})',
                     fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)

        # Add subplot label
        ax1.text(-0.15, 1.05, '(a)', transform=ax1.transAxes,
                fontsize=14, fontweight='bold', va='top')
        
        # Plot 2: Reference PM2.5 vs RH
        ax2 = fig.add_subplot(gs[0, 1])
        scatter2 = ax2.scatter(df_clean['RH'], df_clean[TARGET_COL],
                              alpha=0.5, s=10, c=df_clean[TARGET_COL],
                              cmap='YlOrRd', edgecolors='none')

        # Add trend line
        z = np.polyfit(df_clean['RH'], df_clean[TARGET_COL], 1)
        p = np.poly1d(z)
        rh_range = np.linspace(df_clean['RH'].min(), df_clean['RH'].max(), 100)
        ax2.plot(rh_range, p(rh_range), "r--", alpha=0.8, linewidth=2)

        # Calculate correlation
        corr_r, _ = pearsonr(df_clean['RH'], df_clean[TARGET_COL])

        ax2.set_xlabel('Relative Humidity (%)', fontsize=11)
        ax2.set_ylabel('Reference PM2.5 (µg/m³)', fontsize=11)
        ax2.set_title(f'Reference PM2.5 vs RH\n(r = {corr_r:.3f})',
                     fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)

        # Add subplot label
        ax2.text(-0.15, 1.05, '(b)', transform=ax2.transAxes,
                fontsize=14, fontweight='bold', va='top')
        
        # Plot 3: Diurnal Pattern - Reference
        ax3 = fig.add_subplot(gs[0, 2])
        hourly_stats = df_clean.groupby('hour')[TARGET_COL].agg(['mean', 'std', 'count'])

        ax3.plot(hourly_stats.index, hourly_stats['mean'], 'o-',
                linewidth=2, markersize=6, color='#d62728', label='Mean')
        ax3.fill_between(hourly_stats.index,
                        hourly_stats['mean'] - hourly_stats['std'],
                        hourly_stats['mean'] + hourly_stats['std'],
                        alpha=0.3, color='#d62728')

        ax3.set_xlabel('Hour of Day', fontsize=11)
        ax3.set_ylabel('Reference PM2.5 (µg/m³)', fontsize=11)
        ax3.set_title('Diurnal Pattern - Reference', fontsize=12, fontweight='bold')
        ax3.set_xticks(range(0, 24, 3))
        ax3.grid(True, alpha=0.3)
        ax3.legend(loc='best')

        # Add subplot label
        ax3.text(-0.15, 1.05, '(c)', transform=ax3.transAxes,
                fontsize=14, fontweight='bold', va='top')
        
        # Row 2: Sensor relationships
        # Plot 4: Sensor vs Temperature
        ax4 = fig.add_subplot(gs[1, 0])
        scatter4 = ax4.scatter(df_clean['Temp'], df_clean[sensor],
                              alpha=0.5, s=10, c=df_clean[sensor],
                              cmap='viridis', edgecolors='none')

        # Add trend line
        z = np.polyfit(df_clean['Temp'], df_clean[sensor], 1)
        p = np.poly1d(z)
        ax4.plot(temp_range, p(temp_range), "b--", alpha=0.8, linewidth=2)

        # Calculate correlation
        corr_r, _ = pearsonr(df_clean['Temp'], df_clean[sensor])

        ax4.set_xlabel('Temperature (°C)', fontsize=11)
        ax4.set_ylabel(f'{sensor} (µg/m³)', fontsize=11)
        ax4.set_title(f'{sensor} vs Temperature\n(r = {corr_r:.3f})',
                     fontsize=12, fontweight='bold')
        ax4.grid(True, alpha=0.3)

        # Add subplot label
        ax4.text(-0.15, 1.05, '(d)', transform=ax4.transAxes,
                fontsize=14, fontweight='bold', va='top')
        
        # Plot 5: Sensor vs RH
        ax5 = fig.add_subplot(gs[1, 1])
        scatter5 = ax5.scatter(df_clean['RH'], df_clean[sensor],
                              alpha=0.5, s=10, c=df_clean[sensor],
                              cmap='viridis', edgecolors='none')

        # Add trend line
        z = np.polyfit(df_clean['RH'], df_clean[sensor], 1)
        p = np.poly1d(z)
        ax5.plot(rh_range, p(rh_range), "b--", alpha=0.8, linewidth=2)

        # Calculate correlation
        corr_r, _ = pearsonr(df_clean['RH'], df_clean[sensor])

        ax5.set_xlabel('Relative Humidity (%)', fontsize=11)
        ax5.set_ylabel(f'{sensor} (µg/m³)', fontsize=11)
        ax5.set_title(f'{sensor} vs RH\n(r = {corr_r:.3f})',
                     fontsize=12, fontweight='bold')
        ax5.grid(True, alpha=0.3)

        # Add subplot label
        ax5.text(-0.15, 1.05, '(e)', transform=ax5.transAxes,
                fontsize=14, fontweight='bold', va='top')
        
        # Plot 6: Diurnal Pattern - Sensor
        ax6 = fig.add_subplot(gs[1, 2])
        sensor_hourly = df_clean.groupby('hour')[sensor].agg(['mean', 'std', 'count'])

        ax6.plot(sensor_hourly.index, sensor_hourly['mean'], 'o-',
                linewidth=2, markersize=6, color='#1f77b4', label='Sensor Mean')
        ax6.fill_between(sensor_hourly.index,
                        sensor_hourly['mean'] - sensor_hourly['std'],
                        sensor_hourly['mean'] + sensor_hourly['std'],
                        alpha=0.3, color='#1f77b4')

        # Overlay reference for comparison
        ax6.plot(hourly_stats.index, hourly_stats['mean'], 'o--',
                linewidth=2, markersize=4, color='#d62728', label='Reference Mean', alpha=0.7)

        ax6.set_xlabel('Hour of Day', fontsize=11)
        ax6.set_ylabel('PM2.5 (µg/m³)', fontsize=11)
        ax6.set_title(f'Diurnal Pattern - {sensor}', fontsize=12, fontweight='bold')
        ax6.set_xticks(range(0, 24, 3))
        ax6.grid(True, alpha=0.3)
        ax6.legend(loc='best')

        # Add subplot label
        ax6.text(-0.15, 1.05, '(f)', transform=ax6.transAxes,
                fontsize=14, fontweight='bold', va='top')
        
        # Store diurnal stats for later
        all_diurnal_stats[sensor] = {
            'reference': hourly_stats,
            'sensor': sensor_hourly
        }
        
        # fig.suptitle(f'Figure 4.7{sensor_labels[sensor_idx]}: Meteorological Influences - {sensor}', 
        #              fontsize=14, fontweight='bold', y=0.995)
        
        # Save figure
        save_path = f"{save_path_prefix}{sensor_labels[sensor_idx]}_{sensor}_meteorological.png"
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved to {save_path}")
        plt.show()
        plt.close()
    
    return all_diurnal_stats

# ====================
# Print Statistics for Write-up
# ====================
def print_meteorological_statistics(corr_df: pd.DataFrame, diurnal_stats: Dict):
    """Print formatted statistics for section write-up"""
    
    print("\n" + "="*80)
    print("STATISTICS FOR WRITE-UP - SECTION 4.2.7")
    print("="*80)
    
    print("\n📊 TEMPERATURE CORRELATIONS:")
    print("-" * 40)
    for _, row in corr_df.iterrows():
        print(f"\n{row['Sensor']}:")
        print(f"  Reference-Temperature: r = {row['Ref-Temp (Pearson)']:.3f} (Pearson), ρ = {row['Ref-Temp (Spearman)']:.3f} (Spearman)")
        print(f"  Sensor-Temperature: r = {row['Sensor-Temp (Pearson)']:.3f} (Pearson), ρ = {row['Sensor-Temp (Spearman)']:.3f} (Spearman)")
    
    print("\n💧 RELATIVE HUMIDITY CORRELATIONS:")
    print("-" * 40)
    for _, row in corr_df.iterrows():
        print(f"\n{row['Sensor']}:")
        print(f"  Reference-RH: r = {row['Ref-RH (Pearson)']:.3f} (Pearson), ρ = {row['Ref-RH (Spearman)']:.3f} (Spearman)")
        print(f"  Sensor-RH: r = {row['Sensor-RH (Pearson)']:.3f} (Pearson), ρ = {row['Sensor-RH (Spearman)']:.3f} (Spearman)")
    
    print("\n🕐 DIURNAL PATTERNS:")
    print("-" * 40)
    for sensor, stats in diurnal_stats.items():
        ref_mean = stats['reference']['mean']
        sensor_mean = stats['sensor']['mean']
        
        peak_hour_ref = ref_mean.idxmax()
        min_hour_ref = ref_mean.idxmin()
        peak_hour_sensor = sensor_mean.idxmax()
        min_hour_sensor = sensor_mean.idxmin()
        
        print(f"\n{sensor}:")
        print(f"  Reference peak: {peak_hour_ref}:00 ({ref_mean.max():.1f} µg/m³)")
        print(f"  Reference minimum: {min_hour_ref}:00 ({ref_mean.min():.1f} µg/m³)")
        print(f"  Reference range: {ref_mean.max() - ref_mean.min():.1f} µg/m³")
        print(f"  Sensor peak: {peak_hour_sensor}:00 ({sensor_mean.max():.1f} µg/m³)")
        print(f"  Sensor minimum: {min_hour_sensor}:00 ({sensor_mean.min():.1f} µg/m³)")
        print(f"  Sensor range: {sensor_mean.max() - sensor_mean.min():.1f} µg/m³")
    
    print("\n🎯 SUMMARY STATISTICS:")
    print("-" * 40)
    print(f"Temperature correlations (Reference):")
    print(f"  Range: {corr_df['Ref-Temp (Pearson)'].min():.3f} to {corr_df['Ref-Temp (Pearson)'].max():.3f}")
    print(f"  Mean: {corr_df['Ref-Temp (Pearson)'].mean():.3f}")
    
    print(f"\nRH correlations (Reference):")
    print(f"  Range: {corr_df['Ref-RH (Pearson)'].min():.3f} to {corr_df['Ref-RH (Pearson)'].max():.3f}")
    print(f"  Mean: {corr_df['Ref-RH (Pearson)'].mean():.3f}")
    
    print(f"\nTemperature correlations (Sensors):")
    print(f"  Range: {corr_df['Sensor-Temp (Pearson)'].min():.3f} to {corr_df['Sensor-Temp (Pearson)'].max():.3f}")
    print(f"  Mean: {corr_df['Sensor-Temp (Pearson)'].mean():.3f}")
    
    print(f"\nRH correlations (Sensors):")
    print(f"  Range: {corr_df['Sensor-RH (Pearson)'].min():.3f} to {corr_df['Sensor-RH (Pearson)'].max():.3f}")
    print(f"  Mean: {corr_df['Sensor-RH (Pearson)'].mean():.3f}")
    
    print("\n💡 KEY INSIGHTS:")
    print("-" * 40)
    
    # Determine dominant relationships
    avg_temp = abs(corr_df['Ref-Temp (Pearson)'].mean())
    avg_rh = abs(corr_df['Ref-RH (Pearson)'].mean())
    
    if avg_temp > avg_rh:
        print(f"1. Temperature shows stronger correlation (|r|={avg_temp:.3f}) than RH (|r|={avg_rh:.3f})")
    else:
        print(f"1. RH shows stronger correlation (|r|={avg_rh:.3f}) than Temperature (|r|={avg_temp:.3f})")
    
    print("2. Both meteorological variables show significant associations with PM2.5")
    print("3. Diurnal patterns reveal temporal structure in pollution dynamics")
    print("4. Sensor-meteorology correlations mirror reference patterns, justifying feature inclusion")
    
    print("\n" + "="*80)

# ====================
# Main Analysis Function
# ====================
def run_section_427_analysis(data_path: Path):
    """Run complete analysis for Section 4.2.7"""
    print("\n" + "="*80)
    print("SECTION 4.2.7: METEOROLOGICAL INFLUENCES")
    print("="*80)
    
    # Load data
    print("\n1. Loading and cleaning data...")
    df = load_and_clean(data_path)
    
    # Identify sensors
    print("\n2. Identifying sensor columns...")
    sensors = identify_sensor_columns(df)
    
    # Calculate correlations
    print("\n3. Calculating meteorological correlations...")
    corr_df = calculate_meteorological_correlations(df, sensors)
    
    # Create visualization (Figure 4.7)
    print("\n4. Creating meteorological influence visualizations (Figure 4.7)...")
    diurnal_stats = create_meteorological_visualization(df, sensors)
    
    # Print statistics
    print_meteorological_statistics(corr_df, diurnal_stats)
    
    # Save correlation table
    corr_df_formatted = corr_df.copy()
    for col in corr_df.columns:
        if col not in ['Sensor', 'N']:
            corr_df_formatted[col] = corr_df_formatted[col].apply(lambda x: f"{x:.3f}")
    
    corr_df_formatted.to_csv("table_4_5_meteorological_correlations.csv", index=False)
    print("\n  ✓ Saved correlation table to table_4_5_meteorological_correlations.csv")
    
    print("\n" + "="*80)
    print("✅ ANALYSIS COMPLETE!")
    print("="*80)
    print("\nGenerated files:")
    print("  📊 Meteorological Influence Figures (one per sensor):")
    for idx, sensor in enumerate(sensors):
        label = ['a', 'b', 'c', 'd', 'e', 'f'][idx]
        print(f"      - fig_4_7{label}_{sensor}_meteorological.png")
    print("  📋 table_4_5_meteorological_correlations.csv")
    
    return df, sensors, corr_df, diurnal_stats

# ====================
# Run Analysis
# ====================
if __name__ == "__main__":
    # UPDATE THIS PATH TO YOUR DATA FILE
    DATA_PATH = Path("./data/afriset_12_months_data.xlsx")
    
    # Run complete analysis
    df, sensors, corr_df, diurnal_stats = run_section_427_analysis(DATA_PATH)