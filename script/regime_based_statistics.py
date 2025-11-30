import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Tuple, List, Dict
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split

# Set Times New Roman font for all plots
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['axes.titlesize'] = 10
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 8

# Configuration - UPDATE THESE
TARGET_COL = "FEM_T640_PM2.5"
DATETIME_COL = "datetime"  # Your data file path
SEED = 42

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
# Regime Identification Functions
# ====================
class RegimeIdentifier:
    """Identify pollution regimes using Gaussian Mixture Model"""
    
    def __init__(self, n_regimes: int = 3):
        self.n_regimes = n_regimes
        self.gmm = None
        self.regime_stats = {}
        self.regime_labels = None
        
    def _get_regime_name(self, mean_pm25: float) -> str:
        """Classify regime based on mean PM2.5 concentration"""
        if mean_pm25 < 15:
            return "Clean"
        elif mean_pm25 < 35:
            return "Moderate"
        else:
            return "Polluted"
    
    def fit(self, sensor_data: np.ndarray, reference_data: np.ndarray):
        """Identify regimes using GMM on sensor and reference data"""
        # Combine sensor and reference for clustering
        data_for_clustering = np.column_stack([sensor_data, reference_data])
        
        # Fit GMM
        self.gmm = GaussianMixture(n_components=self.n_regimes, random_state=SEED)
        self.regime_labels = self.gmm.fit_predict(data_for_clustering)
        
        # Calculate statistics for each regime
        for regime in range(self.n_regimes):
            mask = self.regime_labels == regime
            regime_ref = reference_data[mask]
            regime_sensor = sensor_data[mask]
            
            self.regime_stats[regime] = {
                'label': self._get_regime_name(regime_ref.mean()),
                'ref_mean': regime_ref.mean(),
                'ref_std': regime_ref.std(),
                'ref_min': regime_ref.min(),
                'ref_max': regime_ref.max(),
                'sensor_mean': regime_sensor.mean(),
                'sensor_std': regime_sensor.std(),
                'count': mask.sum(),
                'percentage': (mask.sum() / len(reference_data)) * 100
            }
        
        return self
    
    def get_regime_summary(self) -> pd.DataFrame:
        """Return regime statistics as DataFrame"""
        summary_data = []
        for regime_id, stats in self.regime_stats.items():
            summary_data.append({
                'Regime': regime_id,
                'Label': stats['label'],
                'Count': stats['count'],
                'Percentage': stats['percentage'],
                'Ref Mean (µg/m³)': stats['ref_mean'],
                'Ref Std (µg/m³)': stats['ref_std'],
                'Ref Range (µg/m³)': f"{stats['ref_min']:.1f}-{stats['ref_max']:.1f}",
                'Sensor Mean (µg/m³)': stats['sensor_mean'],
                'Sensor Std (µg/m³)': stats['sensor_std']
            })
        return pd.DataFrame(summary_data)

# ====================
# Figure 4.6: Regime Classification Visualization
# ====================
def create_regime_visualization(df: pd.DataFrame, sensors: List[str],
                               save_path: str = "fig_4_6_regime_classification"):
    """Create separate comprehensive regime visualization for each sensor"""

    regime_identifiers = {}

    for sensor in sensors:
        print(f"\n  Processing {sensor}...")

        # Prepare data
        df_clean, features = create_features(df.copy(), sensor)
        sensor_data = df_clean[sensor].values
        reference_data = df_clean[TARGET_COL].values
        datetime_data = df_clean[DATETIME_COL].values

        # Identify regimes
        identifier = RegimeIdentifier(n_regimes=3)
        identifier.fit(sensor_data, reference_data)
        regime_identifiers[sensor] = identifier

        # Define colors for regimes (based on pollution level)
        regime_colors = {}
        for regime_id, stats in identifier.regime_stats.items():
            if stats['label'] == 'Clean':
                regime_colors[regime_id] = '#2ecc71'  # Green
            elif stats['label'] == 'Moderate':
                regime_colors[regime_id] = '#f39c12'  # Orange
            else:  # Polluted
                regime_colors[regime_id] = '#e74c3c'  # Red

        # Create figure for this sensor
        fig = plt.figure(figsize=(18, 4.5))
        gs = fig.add_gridspec(1, 4, hspace=0.3, wspace=0.35,
                            left=0.06, right=0.98, top=0.88, bottom=0.12)

        # Plot 1: Scatter plot of sensor vs reference colored by regime
        ax1 = fig.add_subplot(gs[0, 0])
        for regime_id in range(3):
            mask = identifier.regime_labels == regime_id
            label = identifier.regime_stats[regime_id]['label']
            count = identifier.regime_stats[regime_id]['count']
            ax1.scatter(reference_data[mask], sensor_data[mask],
                       c=regime_colors[regime_id], alpha=0.6, s=10,
                       label=f"{label} (n={count})")

        # Add 1:1 line
        max_val = max(reference_data.max(), sensor_data.max())
        ax1.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, linewidth=1)

        ax1.set_xlabel('Reference PM₂.₅ (µg/m³)', fontsize=10)
        ax1.set_ylabel(f'{sensor} (µg/m³)', fontsize=10)
        ax1.set_title('Sensor vs Reference by Regime', fontsize=10, fontweight='bold', pad=10)
        ax1.legend(loc='upper left', fontsize=8)
        ax1.grid(True, alpha=0.3)

        # Plot 2: Time series colored by regime
        ax2 = fig.add_subplot(gs[0, 1])
        for regime_id in range(3):
            mask = identifier.regime_labels == regime_id
            label = identifier.regime_stats[regime_id]['label']
            ax2.scatter(datetime_data[mask], reference_data[mask],
                       c=regime_colors[regime_id], alpha=0.6, s=5, label=label)

        ax2.set_xlabel('Date', fontsize=10)
        ax2.set_ylabel('Reference PM₂.₅ (µg/m³)', fontsize=10)
        ax2.set_title('Temporal Distribution', fontsize=10, fontweight='bold', pad=10)
        ax2.legend(loc='upper right', fontsize=8)
        ax2.grid(True, alpha=0.3)
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')

        # Plot 3: Distribution histogram by regime
        ax3 = fig.add_subplot(gs[0, 2])
        for regime_id in range(3):
            mask = identifier.regime_labels == regime_id
            label = identifier.regime_stats[regime_id]['label']
            ax3.hist(reference_data[mask], bins=30, alpha=0.6,
                    color=regime_colors[regime_id], label=label)

        ax3.set_xlabel('Reference PM₂.₅ (µg/m³)', fontsize=10)
        ax3.set_ylabel('Frequency', fontsize=10)
        ax3.set_title('Concentration Distribution', fontsize=10, fontweight='bold', pad=10)
        ax3.legend(loc='upper right', fontsize=8)
        ax3.grid(True, alpha=0.3, axis='y')

        # Plot 4: Box plot by regime
        ax4 = fig.add_subplot(gs[0, 3])
        regime_data = []
        regime_labels_text = []
        regime_plot_colors = []

        for regime_id in sorted(identifier.regime_stats.keys(),
                               key=lambda x: identifier.regime_stats[x]['ref_mean']):
            mask = identifier.regime_labels == regime_id
            regime_data.append(reference_data[mask])
            label = identifier.regime_stats[regime_id]['label']
            regime_labels_text.append(label)
            regime_plot_colors.append(regime_colors[regime_id])

        bp = ax4.boxplot(regime_data, labels=regime_labels_text, patch_artist=True)
        for patch, color in zip(bp['boxes'], regime_plot_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)

        ax4.set_ylabel('Reference PM₂.₅ (µg/m³)', fontsize=10)
        ax4.set_title('Concentration Range', fontsize=10, fontweight='bold', pad=10)
        ax4.grid(True, alpha=0.3, axis='y')

        # Add overall title
        # fig.suptitle(f'{sensor}: Pollution Regime Classification',
        #              fontsize=12, fontweight='bold', y=0.98)

        # Save individual sensor figure
        sensor_save_path = f"{save_path}_{sensor}.png"
        plt.savefig(sensor_save_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved regime visualization to {sensor_save_path}")
        plt.show()
        plt.close()

    return regime_identifiers

# ====================
# Table 4.4: Regime Distribution Table
# ====================
def create_regime_distribution_table(regime_identifiers: Dict, 
                                    save_path: str = "table_4_4_regime_distribution.csv"):
    """Create table showing data distribution by regime for all sensors"""
    
    print("\n" + "="*100)
    print("TABLE 4.4: Data Distribution by Pollution Regime")
    print("="*100)
    
    all_tables = []
    
    for sensor, identifier in regime_identifiers.items():
        summary_df = identifier.get_regime_summary()
        summary_df['Sensor'] = sensor
        
        # Reorder columns
        summary_df = summary_df[['Sensor', 'Regime', 'Label', 'Count', 'Percentage',
                                 'Ref Mean (µg/m³)', 'Ref Std (µg/m³)', 'Ref Range (µg/m³)',
                                 'Sensor Mean (µg/m³)', 'Sensor Std (µg/m³)']]
        
        all_tables.append(summary_df)
        
        print(f"\n{sensor}:")
        print(summary_df.to_string(index=False))
    
    # Combine all sensors
    combined_df = pd.concat(all_tables, ignore_index=True)
    
    # Format for CSV
    formatted_df = combined_df.copy()
    for col in ['Percentage', 'Ref Mean (µg/m³)', 'Ref Std (µg/m³)', 
                'Sensor Mean (µg/m³)', 'Sensor Std (µg/m³)']:
        formatted_df[col] = formatted_df[col].apply(lambda x: f"{x:.2f}")
    
    formatted_df.to_csv(save_path, index=False)
    print(f"\n  ✓ Saved regime distribution table to {save_path}")
    print("="*100)
    
    return combined_df

# ====================
# Stratified Split Demonstration
# ====================
def demonstrate_stratified_split(regime_identifiers: Dict):
    """Show how regime-based stratification improves train/val split"""
    
    print("\n" + "="*100)
    print("REGIME-BASED STRATIFIED SPLIT ANALYSIS")
    print("="*100)
    
    for sensor, identifier in regime_identifiers.items():
        print(f"\n{sensor}:")
        print("-" * 50)
        
        # Simulate stratified split
        regime_labels = identifier.regime_labels
        n_total = len(regime_labels)
        
        print(f"Total samples: {n_total}")
        print(f"\nRegime distribution in full dataset:")
        
        for regime_id, stats in identifier.regime_stats.items():
            print(f"  {stats['label']:>10}: {stats['count']:>5} samples ({stats['percentage']:>5.1f}%)")
        
        # Perform stratified split
        train_indices, val_indices = [], []
        for regime_id in range(3):
            regime_mask = regime_labels == regime_id
            regime_indices = np.where(regime_mask)[0]
            
            if len(regime_indices) > 10:
                split_idx = int(len(regime_indices) * 0.8)
                train_indices.extend(regime_indices[:split_idx])
                val_indices.extend(regime_indices[split_idx:])
            else:
                train_indices.extend(regime_indices)
        
        train_indices = np.array(train_indices)
        val_indices = np.array(val_indices)
        
        print(f"\nStratified split result:")
        print(f"  Training set: {len(train_indices)} samples ({len(train_indices)/n_total*100:.1f}%)")
        print(f"  Validation set: {len(val_indices)} samples ({len(val_indices)/n_total*100:.1f}%)")
        
        # Check regime distribution in train/val
        print(f"\nRegime distribution in training set:")
        for regime_id, stats in identifier.regime_stats.items():
            train_count = np.sum(regime_labels[train_indices] == regime_id)
            train_pct = (train_count / len(train_indices)) * 100
            print(f"  {stats['label']:>10}: {train_count:>5} samples ({train_pct:>5.1f}%)")
        
        print(f"\nRegime distribution in validation set:")
        for regime_id, stats in identifier.regime_stats.items():
            val_count = np.sum(regime_labels[val_indices] == regime_id)
            val_pct = (val_count / len(val_indices)) * 100 if len(val_indices) > 0 else 0
            print(f"  {stats['label']:>10}: {val_count:>5} samples ({val_pct:>5.1f}%)")
    
    print("\n" + "="*100)

# ====================
# Print Statistics for Write-up
# ====================
def print_writeup_statistics(regime_identifiers: Dict):
    """Print formatted statistics for section write-up"""
    
    print("\n" + "="*80)
    print("STATISTICS FOR WRITE-UP - SECTION 4.2.6")
    print("="*80)
    
    # Overall statistics
    all_regime_counts = {'Clean': [], 'Moderate': [], 'Polluted': []}
    
    for sensor, identifier in regime_identifiers.items():
        print(f"\n📊 {sensor}:")
        print("-" * 40)
        
        for regime_id, stats in identifier.regime_stats.items():
            label = stats['label']
            all_regime_counts[label].append(stats['percentage'])
            
            print(f"{label} Regime:")
            print(f"  Count: {stats['count']} samples ({stats['percentage']:.1f}%)")
            print(f"  Reference PM₂.₅: {stats['ref_mean']:.2f} ± {stats['ref_std']:.2f} µg/m³")
            print(f"  Range: {stats['ref_min']:.1f} - {stats['ref_max']:.1f} µg/m³")
    
    print("\n🎯 OVERALL REGIME STATISTICS:")
    print("-" * 40)
    for label in ['Clean', 'Moderate', 'Polluted']:
        percentages = all_regime_counts[label]
        if percentages:
            print(f"{label} Regime:")
            print(f"  Across sensors: {min(percentages):.1f}% - {max(percentages):.1f}%")
            print(f"  Average: {np.mean(percentages):.1f}%")
    
    print("\n💡 KEY INSIGHTS:")
    print("-" * 40)
    print("1. Three distinct pollution regimes identified using GMM")
    print("2. Regime proportions vary across sensors due to data availability")
    print("3. Stratified splitting ensures balanced representation in train/val sets")
    print("4. This approach prevents model bias toward dominant regimes")
    
    print("\n" + "="*80)

# ====================
# Main Analysis Function
# ====================
def run_section_426_analysis(data_path: Path):
    """Run complete analysis for Section 4.2.6"""
    print("\n" + "="*80)
    print("SECTION 4.2.6: POLLUTION REGIME IDENTIFICATION")
    print("="*80)
    
    # Load data
    print("\n1. Loading and cleaning data...")
    df = load_and_clean(data_path)
    
    # Identify sensors
    print("\n2. Identifying sensor columns...")
    sensors = identify_sensor_columns(df)
    
    # Create regime visualization (Figure 4.6)
    print("\n3. Creating regime classification visualization (Figure 4.6)...")
    regime_identifiers = create_regime_visualization(df, sensors)
    
    # Create regime distribution table (Table 4.4)
    print("\n4. Creating regime distribution table (Table 4.4)...")
    regime_table = create_regime_distribution_table(regime_identifiers)
    
    # Demonstrate stratified split
    print("\n5. Demonstrating stratified split approach...")
    demonstrate_stratified_split(regime_identifiers)
    
    # Print statistics for write-up
    print_writeup_statistics(regime_identifiers)
    
    print("\n" + "="*80)
    print("✅ ANALYSIS COMPLETE!")
    print("="*80)
    print("\nGenerated files:")
    for sensor in sensors:
        print(f"  📊 fig_4_6_regime_classification_{sensor}.png")
    print("  📋 table_4_4_regime_distribution.csv")
    
    return df, sensors, regime_identifiers, regime_table

# ====================
# Run Analysis
# ====================
if __name__ == "__main__":
    # UPDATE THIS PATH TO YOUR DATA FILE
    DATA_PATH = Path("./data/afriset_12_months_data.xlsx") 
    
    # Run complete analysis
    df, sensors, regime_identifiers, regime_table = run_section_426_analysis(DATA_PATH)