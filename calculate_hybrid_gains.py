import pickle
import numpy as np
from pathlib import Path

# Load results
with open('saved_results/all_results_20250930_030400.pkl', 'rb') as f:
    data = pickle.load(f)

all_results = data['all_results']
sensors = list(all_results.keys())
model_types = list(all_results[sensors[0]].keys())

print('='*100)
print('PERCENTAGE IMPROVEMENT OF LSTM_TRANSFORMER OVER OTHER MODELS')
print('='*100)

for sensor in sensors:
    sensor_label = sensor.replace('_PM2.5', '')
    print(f'\n{sensor_label}:')
    print('-'*100)

    # Get LSTM_TRANSFORMER metrics
    hybrid_metrics = all_results[sensor]['lstm_transformer']['test']
    hybrid_r2, hybrid_rmse, hybrid_mae = hybrid_metrics[0], hybrid_metrics[1], hybrid_metrics[2]

    print(f'LSTM_TRANSFORMER: R²={hybrid_r2:.4f}, RMSE={hybrid_rmse:.2f}, MAE={hybrid_mae:.2f}')
    print('-'*100)
    print(f'{"Model":<20} {"R² Gain (%)":<15} {"RMSE Reduction (%)":<20} {"MAE Reduction (%)":<20}')
    print('-'*100)

    for model in model_types:
        if model == 'lstm_transformer':
            continue

        metrics = all_results[sensor][model]['test']
        r2, rmse, mae = metrics[0], metrics[1], metrics[2]

        # Calculate percentage improvements
        r2_gain = ((hybrid_r2 - r2) / r2) * 100 if r2 != 0 else 0
        rmse_reduction = ((rmse - hybrid_rmse) / rmse) * 100
        mae_reduction = ((mae - hybrid_mae) / mae) * 100

        print(f'{model.upper():<20} {r2_gain:>+13.2f}% {rmse_reduction:>+18.2f}% {mae_reduction:>+18.2f}%')

print('\n' + '='*100)
print('AVERAGE IMPROVEMENT ACROSS ALL SENSORS')
print('='*100)

# Calculate average improvements
for model in model_types:
    if model == 'lstm_transformer':
        continue

    r2_gains = []
    rmse_reductions = []
    mae_reductions = []

    for sensor in sensors:
        hybrid_metrics = all_results[sensor]['lstm_transformer']['test']
        hybrid_r2, hybrid_rmse, hybrid_mae = hybrid_metrics[0], hybrid_metrics[1], hybrid_metrics[2]

        metrics = all_results[sensor][model]['test']
        r2, rmse, mae = metrics[0], metrics[1], metrics[2]

        r2_gains.append(((hybrid_r2 - r2) / r2) * 100 if r2 != 0 else 0)
        rmse_reductions.append(((rmse - hybrid_rmse) / rmse) * 100)
        mae_reductions.append(((mae - hybrid_mae) / mae) * 100)

    avg_r2_gain = np.mean(r2_gains)
    avg_rmse_reduction = np.mean(rmse_reductions)
    avg_mae_reduction = np.mean(mae_reductions)

    print(f'{model.upper():<20} R² Gain: {avg_r2_gain:>+6.2f}%  |  RMSE Reduction: {avg_rmse_reduction:>+6.2f}%  |  MAE Reduction: {avg_mae_reduction:>+6.2f}%')

print('\n' + '='*100)
print('COMPARISON: LSTM_TRANSFORMER vs INDIVIDUAL COMPONENTS')
print('='*100)

# Special comparison: LSTM_TRANSFORMER vs LSTM and TRANSFORMER
for sensor in sensors:
    sensor_label = sensor.replace('_PM2.5', '')
    print(f'\n{sensor_label}:')
    print('-'*100)

    hybrid = all_results[sensor]['lstm_transformer']['test']
    lstm = all_results[sensor]['lstm']['test']
    transformer = all_results[sensor]['transformer']['test']

    print(f'{"Model":<20} {"R²":<10} {"RMSE":<10} {"MAE":<10}')
    print('-'*100)
    print(f'{"LSTM":<20} {lstm[0]:<10.4f} {lstm[1]:<10.2f} {lstm[2]:<10.2f}')
    print(f'{"TRANSFORMER":<20} {transformer[0]:<10.4f} {transformer[1]:<10.2f} {transformer[2]:<10.2f}')
    print(f'{"LSTM_TRANSFORMER":<20} {hybrid[0]:<10.4f} {hybrid[1]:<10.2f} {hybrid[2]:<10.2f}')

    # Improvement over LSTM
    lstm_r2_gain = ((hybrid[0] - lstm[0]) / lstm[0]) * 100
    lstm_rmse_reduction = ((lstm[1] - hybrid[1]) / lstm[1]) * 100
    lstm_mae_reduction = ((lstm[2] - hybrid[2]) / lstm[2]) * 100

    # Improvement over TRANSFORMER
    transformer_r2_gain = ((hybrid[0] - transformer[0]) / transformer[0]) * 100
    transformer_rmse_reduction = ((transformer[1] - hybrid[1]) / transformer[1]) * 100
    transformer_mae_reduction = ((transformer[2] - hybrid[2]) / transformer[2]) * 100

    print(f'\nHybrid vs LSTM:        R² gain: {lstm_r2_gain:>+6.2f}%  |  RMSE reduction: {lstm_rmse_reduction:>+6.2f}%  |  MAE reduction: {lstm_mae_reduction:>+6.2f}%')
    print(f'Hybrid vs TRANSFORMER: R² gain: {transformer_r2_gain:>+6.2f}%  |  RMSE reduction: {transformer_rmse_reduction:>+6.2f}%  |  MAE reduction: {transformer_mae_reduction:>+6.2f}%')