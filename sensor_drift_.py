import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

DATETIME_COL = "datetime"      # ← Change if different
REF_COL = 'FEM_T640_PM2.5'    # ← Change if different
SENSOR_COLS = ['AVO_001_PM2.5', 'AVO_002_PM2.5', 'AVO_003_PM2.5']  


# Load your data (adjust path/columns)
df = pd.read_excel('./data/afriset_12_months_data.xlsx')
df[DATETIME_COL] = pd.to_datetime(df[DATETIME_COL])
df = df.sort_values(DATETIME_COL).reset_index(drop=True)
# Ensure a consistent 'timestamp' column exists for downstream code
df['timestamp'] = df[DATETIME_COL]

# Calculate rolling performance metrics (30-day windows)
def calculate_drift(df, sensor_col, ref_col='FEM_T640_PM2.5', window=30*24):
    """
    Detect sensor drift over time by comparing rolling MAE
    """
    df['error'] = df[sensor_col] - df[ref_col]
    df['abs_error'] = df['error'].abs()
    
    # Rolling MAE (30-day windows)
    df['rolling_mae'] = df['abs_error'].rolling(window=window, min_periods=24).mean()
    
    # Rolling bias
    df['rolling_bias'] = df['error'].rolling(window=window, min_periods=24).mean()
    
    # Drift rate (change in MAE per month)
    drift_rate = (df['rolling_mae'].iloc[-window] - df['rolling_mae'].iloc[window]) / 11  # 11 months
    
    return df, drift_rate

# Apply to each sensor
sensors = ['AVO_001_PM2.5', 'AVO_002_PM2.5', 'AVO_003_PM2.5']
drift_results = {}

fig, axes = plt.subplots(3, 1, figsize=(12, 10))

for idx, sensor in enumerate(sensors):
    df_drift, drift_rate = calculate_drift(df, sensor)
    drift_results[sensor] = {
        'drift_rate_monthly': drift_rate,
        'initial_mae': df_drift['rolling_mae'].iloc[30*24],
        'final_mae': df_drift['rolling_mae'].iloc[-1],
        'max_mae': df_drift['rolling_mae'].max(),
        'degradation_pct': ((df_drift['rolling_mae'].iloc[-1] / df_drift['rolling_mae'].iloc[30*24]) - 1) * 100
    }
    
    # Plot
    ax = axes[idx]
    ax.plot(df_drift['timestamp'], df_drift['rolling_mae'], label='30-day MAE', linewidth=2)
    ax.axhline(y=drift_results[sensor]['initial_mae'], color='green', linestyle='--', label='Initial MAE')
    ax.axhline(y=drift_results[sensor]['final_mae'], color='red', linestyle='--', label='Final MAE')
    ax.set_ylabel('MAE (μg/m³)', fontsize=12)
    ax.set_title(f'{sensor} - Drift Analysis', fontsize=14)
    ax.legend()
    ax.grid(alpha=0.3)

axes[-1].set_xlabel('Date', fontsize=12)
plt.tight_layout()
plt.savefig('sensor_drift_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Print summary
print("\n" + "="*60)
print("SENSOR DRIFT ANALYSIS (12-Month Deployment)")
print("="*60)
for sensor, results in drift_results.items():
    print(f"\n{sensor}:")
    print(f"  Initial MAE (Month 1): {results['initial_mae']:.2f} μg/m³")
    print(f"  Final MAE (Month 12): {results['final_mae']:.2f} μg/m³")
    print(f"  Peak MAE: {results['max_mae']:.2f} μg/m³")
    print(f"  Degradation: {results['degradation_pct']:.1f}%")
    print(f"  Drift rate: {results['drift_rate_monthly']:.3f} μg/m³/month")


#Analysis 2: Data Completeness & Reliability
def analyze_data_quality(df, sensors):
    """
    Quantify data loss, gaps, and reliability issues
    """
    results = {}
    
    # Expected hourly records
    date_range = pd.date_range(start=df['timestamp'].min(), 
                                end=df['timestamp'].max(), 
                                freq='H')
    expected_records = len(date_range)
    
    for sensor in sensors:
        # Missing data
        valid_records = df[sensor].notna().sum()
        missing_records = expected_records - valid_records
        completeness = (valid_records / expected_records) * 100
        
        # Consecutive gap analysis
        df['is_missing'] = df[sensor].isna()
        df['gap_group'] = (df['is_missing'] != df['is_missing'].shift()).cumsum()
        gaps = df[df['is_missing']].groupby('gap_group').size()
        
        max_gap_hours = gaps.max() if len(gaps) > 0 else 0
        num_gaps = len(gaps[gaps > 1])  # Gaps longer than 1 hour
        
        # Implausible values
        implausible = ((df[sensor] < 0) | (df[sensor] > 500)).sum()
        
        results[sensor] = {
            'completeness_pct': completeness,
            'missing_hours': missing_records,
            'max_consecutive_gap_hours': max_gap_hours,
            'num_significant_gaps': num_gaps,
            'implausible_values': implausible
        }
    
    return results, expected_records

# Run analysis
quality_results, total_hours = analyze_data_quality(df, sensors)

print("\n" + "="*60)
print("DATA QUALITY & RELIABILITY ANALYSIS")
print("="*60)
print(f"Deployment period: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"Expected hourly records: {total_hours}\n")

for sensor, metrics in quality_results.items():
    print(f"{sensor}:")
    print(f"  Data completeness: {metrics['completeness_pct']:.1f}%")
    print(f"  Missing hours: {metrics['missing_hours']} ({metrics['missing_hours']/24:.1f} days)")
    print(f"  Longest data gap: {metrics['max_consecutive_gap_hours']} hours ({metrics['max_consecutive_gap_hours']/24:.1f} days)")
    print(f"  Number of gaps >1hr: {metrics['num_significant_gaps']}")
    print(f"  Implausible values: {metrics['implausible_values']}")
    
    # Operational interpretation
    if metrics['max_consecutive_gap_hours'] > 72:
        print(f"  ⚠️  Extended outage detected - connectivity/power issue likely")
    if metrics['completeness_pct'] < 90:
        print(f"  ⚠️  Reliability concerns - frequent maintenance required")
    print()


    #Analysis 3: Seasonal Maintenance Needs
def seasonal_degradation_analysis(df, sensors):
    """
    Quantify how sensor performance varies by season
    """
    # Define seasons (adjust dates for your region)
    def assign_season(date):
        month = date.month
        if month in [12, 1, 2]:
            return 'Harmattan (Dec-Feb)'
        elif month in [3, 4]:
            return 'Transition (Mar-Apr)'
        elif month in [5, 6, 7]:
            return 'Major Wet (May-Jul)'
        elif month in [8, 9]:
            return 'Minor Dry (Aug-Sep)'
        else:
            return 'Minor Wet (Oct-Nov)'
    
    df['season'] = df['timestamp'].apply(assign_season)
    
    results = {}
    for sensor in sensors:
        seasonal_stats = df.groupby('season').apply(
            lambda x: pd.Series({
                'mean_error': (x[sensor] - x['FEM_T640_PM2.5']).mean(),
                'mae': (x[sensor] - x['FEM_T640_PM2.5']).abs().mean(),
                'rmse': np.sqrt(((x[sensor] - x['FEM_T640_PM2.5'])**2).mean()),
                'data_loss_pct': (x[sensor].isna().sum() / len(x)) * 100,
                'high_error_days': ((x[sensor] - x['FEM_T640_PM2.5']).abs() > 10).sum() / 24  # days with MAE > 10
            })
        ).round(2)
        
        results[sensor] = seasonal_stats
    
    return results

# Run analysis
seasonal_results = seasonal_degradation_analysis(df, sensors)

print("\n" + "="*60)
print("SEASONAL MAINTENANCE REQUIREMENTS")
print("="*60)

for sensor, stats in seasonal_results.items():
    print(f"\n{sensor}:")
    print(stats.to_string())
    
    # Identify high-maintenance seasons
    worst_season = stats['mae'].idxmax()
    worst_mae = stats['mae'].max()
    best_season = stats['mae'].idxmin()
    best_mae = stats['mae'].min()
    
    print(f"\n  Highest error: {worst_season} (MAE = {worst_mae:.2f} μg/m³)")
    print(f"  Lowest error: {best_season} (MAE = {best_mae:.2f} μg/m³)")
    print(f"  Seasonal variability: {(worst_mae/best_mae - 1)*100:.1f}% increase")
    
    # Maintenance recommendation
    if 'Harmattan' in worst_season:
        print(f"  💡 Recommendation: Increase cleaning frequency during Harmattan")
        print(f"      - Estimated: Weekly cleaning vs. monthly during wet season")


#Analysis 4: Recalibration Interval Estimation
def estimate_recalibration_intervals(df, sensors, threshold_mae=3.0):
    """
    Determine how often recalibration is needed to maintain MAE < threshold
    """
    results = {}
    
    for sensor in sensors:
        # Calculate cumulative error growth
        df['error'] = (df[sensor] - df['FEM_T640_PM2.5']).abs()
        df['days_since_start'] = (df['timestamp'] - df['timestamp'].min()).dt.total_seconds() / (24*3600)
        
        # Bin by month
        df['month'] = df['timestamp'].dt.to_period('M')
        monthly_mae = df.groupby('month')['error'].mean()
        
        # Find when MAE exceeds threshold
        exceeds_threshold = monthly_mae[monthly_mae > threshold_mae]
        
        if len(exceeds_threshold) > 0:
            first_exceedance_month = exceeds_threshold.index[0]
            months_to_exceedance = (pd.Timestamp(str(first_exceedance_month)) - 
                                   df['timestamp'].min()).days / 30
        else:
            months_to_exceedance = 12  # Did not exceed threshold
        
        results[sensor] = {
            'months_until_threshold': months_to_exceedance,
            'monthly_mae': monthly_mae.to_dict(),
            'recommended_recal_interval': max(3, int(months_to_exceedance * 0.75))  # 75% safety margin
        }
    
    return results

# Run analysis
recal_results = estimate_recalibration_intervals(df, sensors, threshold_mae=3.0)

print("\n" + "="*60)
print("RECALIBRATION INTERVAL RECOMMENDATIONS")
print(f"Target: Maintain MAE < 3.0 μg/m³ (WHO supplementary monitoring)")
print("="*60)

for sensor, data in recal_results.items():
    print(f"\n{sensor}:")
    print(f"  Months until MAE > 3.0 μg/m³: {data['months_until_threshold']:.1f}")
    print(f"  Recommended recalibration: Every {data['recommended_recal_interval']} months")
    print(f"  Monthly MAE trend:")
    for month, mae in list(data['monthly_mae'].items())[:6]:  # First 6 months
        print(f"    {month}: {mae:.2f} μg/m³")

#Analysis 5: Cost-Effectiveness Metrics
def calculate_operational_costs(drift_results, quality_results, recal_results):
    """
    Estimate total cost of ownership based on data patterns
    """
    # Cost assumptions (adjust based on literature)
    SENSOR_COST = 250  # USD
    ANNUAL_POWER_CONNECTIVITY = 50  # USD (data plan + power)
    CLEANING_COST_PER_VISIT = 20  # Labor cost
    RECALIBRATION_COST = 100  # Co-location setup + staff time
    
    costs_per_sensor = {}
    
    for sensor in sensors:
        # Maintenance frequency based on seasonal analysis
        # Harmattan: weekly (13 weeks), Others: monthly (39 weeks)
        harmattan_cleanings = 13  # Weekly
        other_cleanings = 39 / 4  # Monthly (≈10 times)
        annual_cleanings = harmattan_cleanings + other_cleanings
        
        # Recalibration frequency
        recal_interval = recal_results[sensor]['recommended_recal_interval']
        annual_recalibrations = 12 / recal_interval
        
        # Data loss impact (assume 10% premium for backup systems)
        data_loss_factor = 1.0 + (quality_results[sensor]['completeness_pct'] < 95) * 0.1
        
        annual_cost = (
            ANNUAL_POWER_CONNECTIVITY * data_loss_factor +
            CLEANING_COST_PER_VISIT * annual_cleanings +
            RECALIBRATION_COST * annual_recalibrations
        )
        
        costs_per_sensor[sensor] = {
            'annual_operating_cost': annual_cost,
            'cleanings_per_year': annual_cleanings,
            'recalibrations_per_year': annual_recalibrations,
            '5year_tco': SENSOR_COST + (annual_cost * 5)
        }
    
    return costs_per_sensor

# Calculate costs
cost_analysis = calculate_operational_costs(drift_results, quality_results, recal_results)

print("\n" + "="*60)
print("OPERATIONAL COST ANALYSIS (Per Sensor)")
print("="*60)

for sensor, costs in cost_analysis.items():
    print(f"\n{sensor}:")
    print(f"  Initial hardware: $250")
    print(f"  Annual operating cost: ${costs['annual_operating_cost']:.0f}")
    print(f"    - Cleanings/year: {costs['cleanings_per_year']:.0f} × $20 = ${costs['cleanings_per_year']*20:.0f}")
    print(f"    - Recalibrations/year: {costs['recalibrations_per_year']:.1f} × $100 = ${costs['recalibrations_per_year']*100:.0f}")
    print(f"    - Connectivity/power: $50-55")
    print(f"  5-year TCO: ${costs['5year_tco']:.0f}")

# Network-scale projection
num_sensors = 50
print(f"\n{'='*60}")
print(f"50-SENSOR NETWORK PROJECTION (Accra Coverage)")
print(f"{'='*60}")
avg_annual = np.mean([c['annual_operating_cost'] for c in cost_analysis.values()])
print(f"  Initial deployment: ${num_sensors * 250:,}")
print(f"  Annual operating cost: ${num_sensors * avg_annual:,.0f}")
print(f"  5-year total: ${num_sensors * (250 + 5*avg_annual):,.0f}")
print(f"\n  Cost per calibrated data point: ${(avg_annual / (365*24)):.4f}/hour")
print(f"  vs. Reference monitor ($30,000 + $3,000/year): ${(30000 + 5*3000) / (365*24*5):.4f}/hour")