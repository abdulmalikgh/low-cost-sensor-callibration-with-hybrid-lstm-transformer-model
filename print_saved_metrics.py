#!/usr/bin/env python3
"""
Scan saved_models and print metrics.json and artifact test predictions summary.
"""
from pathlib import Path
import json
import joblib
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

SAVE_DIR = Path('saved_models')


def calc_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    if y_true.size == 0 or y_pred.size == 0:
        return None
    r2 = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {'r2': r2, 'rmse': rmse, 'mae': mae}


def print_metrics_for_sensor(sensor_dir: Path):
    print(f"\n=== SENSOR: {sensor_dir.name} ===")

    metrics_path = sensor_dir / 'metrics.json'
    if metrics_path.exists():
        with open(metrics_path, 'r') as fh:
            metrics = json.load(fh)
        print('\n-- metrics.json --')
        print(json.dumps(metrics, indent=2))
    else:
        print('No metrics.json found')

    # Find artifact files
    for p in sorted(sensor_dir.glob('*_artifacts.pkl')):
        print(f"\n-- Artifact: {p.name} --")
        try:
            art = joblib.load(p)
        except Exception as e:
            print('  Failed to load artifact:', e)
            continue
        if isinstance(art, dict):
            print('  keys:', list(art.keys()))
            preds = art.get('predictions', {})
            testp = preds.get('test') if preds else None
            if testp is None:
                print('  No test predictions in artifact')
            else:
                yt = testp.get('y_true')
                yp = testp.get('y_pred')
                print('  test y_true shape:', np.shape(yt), 'y_pred shape:', np.shape(yp))
                try:
                    print('  test y_true sample:', np.array(yt).flatten()[:5].tolist())
                    print('  test y_pred sample:', np.array(yp).flatten()[:5].tolist())
                except Exception:
                    pass
                m = calc_metrics(yt, yp)
                if m is not None:
                    print('  recomputed metrics:', m)
        else:
            print('  Artifact is not a dict; type =', type(art))


def main():
    if not SAVE_DIR.exists():
        print('No saved_models directory found')
        return
    for sensor_dir in sorted(SAVE_DIR.iterdir()):
        if not sensor_dir.is_dir():
            continue
        print_metrics_for_sensor(sensor_dir)

if __name__ == '__main__':
    main()
