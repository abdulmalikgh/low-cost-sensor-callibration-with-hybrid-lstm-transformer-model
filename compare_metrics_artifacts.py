#!/usr/bin/env python3
"""
Compare metrics.json stored metrics with recomputed metrics from artifacts.
"""
from pathlib import Path
import json
import joblib
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

SAVE_DIR = Path('saved_models')
TOL = 1e-8


def recompute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    if y_true.size == 0 or y_pred.size == 0:
        return None
    return {
        'r2': float(r2_score(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'mae': float(mean_absolute_error(y_true, y_pred))
    }


def close(a, b, tol=TOL):
    if a is None or b is None:
        return a == b
    return abs(a - b) <= tol


def compare_sensor(sensor_dir: Path):
    print(f"\n=== SENSOR: {sensor_dir.name} ===")
    metrics_path = sensor_dir / 'metrics.json'
    metrics = {}
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
    else:
        print('  No metrics.json for this sensor')

    # gather artifact files
    artifacts = {p.stem.replace('_artifacts',''): p for p in sensor_dir.glob('*_artifacts.pkl')}

    models = sorted(set(list(metrics.keys()) + list(artifacts.keys())))
    if not models:
        print('  No models found')
        return

    for model in models:
        print(f"\nModel: {model}")
        # metrics.json latest
        m_entry = None
        if model in metrics:
            hist = metrics[model].get('history', []) if isinstance(metrics[model], dict) else []
            if hist:
                m_entry = hist[-1].get('metrics')
        if m_entry is None:
            print('  No metrics.json entry (history) for this model')
        else:
            print('  metrics.json (latest):')
            for k in ('train','val','test'):
                vals = m_entry.get(k)
                if vals:
                    print(f"    {k}: r2={vals['r2']:.6f}, rmse={vals['rmse']:.6f}, mae={vals['mae']:.6f}")
                else:
                    print(f"    {k}: <missing>")

        # artifacts
        art_path = artifacts.get(model)
        if not art_path:
            print('  No artifact file found for this model')
            continue
        try:
            art = joblib.load(art_path)
        except Exception as e:
            print('  Failed to load artifact:', e)
            continue
        preds = art.get('predictions', {})
        testp = preds.get('test') if preds else None
        if not testp:
            print('  Artifact contains no predictions.test')
            continue
        yt = testp.get('y_true')
        yp = testp.get('y_pred')
        if yt is None or yp is None:
            print('  Artifact test predictions missing y_true or y_pred')
            continue
        recomputed = recompute_metrics(yt, yp)
        print('  recomputed from artifact:')
        print(f"    test: r2={recomputed['r2']:.6f}, rmse={recomputed['rmse']:.6f}, mae={recomputed['mae']:.6f}")

        # compare to metrics.json test if present
        if m_entry and 'test' in m_entry:
            stored = m_entry['test']
            print('  comparison (metrics.json vs artifact):')
            for k in ('r2','rmse','mae'):
                s = stored.get(k)
                r = recomputed.get(k)
                delta = (r - s) if (s is not None and r is not None) else None
                ok = close(s, r)
                status = 'OK' if ok else 'DIFF'
                print(f"    {k}: metrics.json={s:.6f} recomputed={r:.6f} delta={delta:.6f} -> {status}")
        else:
            print('  No stored test metrics to compare')


def main():
    if not SAVE_DIR.exists():
        print('No saved_models directory')
        return
    for sensor_dir in sorted(SAVE_DIR.iterdir()):
        if not sensor_dir.is_dir():
            continue
        compare_sensor(sensor_dir)

if __name__ == '__main__':
    main()
