import pandas as pd
import numpy as np
from datetime import datetime
from scipy import stats
from pathlib import Path
from typing import Tuple, List, Literal
# Load the data
df = pd.read_excel('data/afriset_12_months_data.xlsx')

# Convert timestamp to datetime
df['datetime'] = pd.to_datetime(df['datetime'])

# 1. Total Study Period
start_date = df['datetime'].min()
end_date = df['datetime'].max()
total_hours = len(df)

print("=" * 60)
print("DATA COMPLETENESS ANALYSIS")
print("=" * 60)
print("\n1. TOTAL STUDY PERIOD")
print(f"   Start date: {start_date}")
print(f"   End date: {end_date}")
print(f"   Total possible hours: {total_hours}")

# 2. Valid Hours for Each Device
print("\n2. VALID HOURS FOR EACH DEVICE")
print("-" * 60)

devices = {
    'T640 Reference Monitor': 'FEM_T640_PM2.5',
    'AVO_001': 'AVO_001_PM2.5',
    'AVO_002': 'AVO_002_PM2.5',
    'AVO_003': 'AVO_003_PM2.5'
}

device_stats = {}

for device_name, column in devices.items():
    valid_hours = df[column].notna().sum()
    completeness_pct = (valid_hours / total_hours) * 100
    device_stats[device_name] = {
        'valid_hours': valid_hours,
        'completeness': completeness_pct
    }

    print(f"\n{device_name}:")
    print(f"   Valid hours: {valid_hours:,}")
    print(f"   Completeness %: {completeness_pct:.2f}%")

# Concurrent valid hours (all devices valid simultaneously)
all_valid = df[['FEM_T640_PM2.5', 'AVO_001_PM2.5', 'AVO_002_PM2.5', 'AVO_003_PM2.5']].notna().all(axis=1)
concurrent_hours = all_valid.sum()
concurrent_completeness = (concurrent_hours / total_hours) * 100

print(f"\nConcurrent (all devices valid simultaneously):")
print(f"   Valid hours: {concurrent_hours:,}")
print(f"   Completeness %: {concurrent_completeness:.2f}%")

print("\n" + "=" * 60)

# Summary statistics
print("\n3. SUMMARY")
print("-" * 60)
print(f"Total hours in dataset: {total_hours:,}")
print(f"Hours with all devices valid: {concurrent_hours:,}")
print(f"Hours with at least one missing: {total_hours - concurrent_hours:,}")
print(f"Overall data quality: {concurrent_completeness:.2f}%")
print("=" * 60)

# 4. Monthly Missing Data Analysis
print("\n\n" + "=" * 80)
print("4. MONTHLY MISSING DATA ANALYSIS")
print("=" * 80)

# Extract month and year
df['month'] = df['datetime'].dt.to_period('M')

# Group by month
monthly_stats = []

for month in sorted(df['month'].unique()):
    month_data = df[df['month'] == month]
    total_hours_month = len(month_data)

    stats = {
        'Month': str(month),
        'Total Hours': total_hours_month
    }

    for device_name, column in devices.items():
        valid_hours = month_data[column].notna().sum()
        missing_hours = total_hours_month - valid_hours
        missing_pct = (missing_hours / total_hours_month) * 100

        stats[f'{device_name} Valid'] = valid_hours
        stats[f'{device_name} Missing'] = missing_hours
        stats[f'{device_name} Missing %'] = f'{missing_pct:.1f}%'

    # Concurrent valid hours
    all_valid_month = month_data[['FEM_T640_PM2.5', 'AVO_001_PM2.5', 'AVO_002_PM2.5', 'AVO_003_PM2.5']].notna().all(axis=1)
    concurrent_valid = all_valid_month.sum()
    concurrent_missing = total_hours_month - concurrent_valid
    concurrent_missing_pct = (concurrent_missing / total_hours_month) * 100

    stats['Concurrent Valid'] = concurrent_valid
    stats['Concurrent Missing'] = concurrent_missing
    stats['Concurrent Missing %'] = f'{concurrent_missing_pct:.1f}%'

    monthly_stats.append(stats)

# Create DataFrame
monthly_df = pd.DataFrame(monthly_stats)

# Print detailed report
print("\nDetailed Monthly Report:")
print("-" * 80)

for _, row in monthly_df.iterrows():
    print(f"\n{row['Month']} (Total Hours: {row['Total Hours']})")
    print("  " + "-" * 76)

    for device_name in devices.keys():
        print(f"  {device_name:25} Valid: {row[f'{device_name} Valid']:>5} | Missing: {row[f'{device_name} Missing']:>5} ({row[f'{device_name} Missing %']:>6})")

    print(f"  {'Concurrent (All devices)':25} Valid: {row['Concurrent Valid']:>5} | Missing: {row['Concurrent Missing']:>5} ({row['Concurrent Missing %']:>6})")

# Summary table
print("\n\nMonthly Missing Data Summary Table:")
print("-" * 80)
print(f"{'Month':<12} {'T640 Miss%':>12} {'AVO_001 Miss%':>15} {'AVO_002 Miss%':>15} {'AVO_003 Miss%':>15} {'Concurrent Miss%':>18}")
print("-" * 80)

for _, row in monthly_df.iterrows():
    print(f"{row['Month']:<12} {row['T640 Reference Monitor Missing %']:>12} {row['AVO_001 Missing %']:>15} {row['AVO_002 Missing %']:>15} {row['AVO_003 Missing %']:>15} {row['Concurrent Missing %']:>18}")

print("\n" + "=" * 80)

