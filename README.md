# Improving Low-Cost PM₂.₅ Sensor Accuracy Under Varying Meteorological Conditions in Ghana: A Deep Learning Approach Combining LSTM and Transformer Networks

## Overview

This thesis presents a deep learning approach to improve the accuracy of low-cost PM₂.₅ (fine particulate matter) sensors under varying meteorological conditions in Ghana. The work combines Long Short-Term Memory (LSTM) and Transformer neural networks in a hybrid architecture to calibrate and enhance sensor readings while accounting for complex weather patterns and sensor drift.

## Research Goals

- **Calibrate low-cost PM₂.₅ sensors** using machine learning techniques
- **Account for meteorological influences** on sensor accuracy (temperature, humidity, pressure, etc.)
- **Handle sensor drift** over extended deployment periods
- **Compare traditional ML models** (Random Forest, XGBoost) with deep learning approaches
- **Develop a hybrid LSTM-Transformer model** for improved predictive performance
- **Evaluate regime-specific performance** across different atmospheric conditions

## Project Structure

```
├── README.md                                      # This file
├── KEY_FINDINGS.md                               # Summary of key research findings
├── regime_performance_table.tex                   # LaTeX table of results
│
├── Model Training & Evaluation
├── final_model.py                                 # Final hybrid LSTM-Transformer model
├── final_hybrid_tuner.py                          # Hyperparameter tuning
├── final_model_test.py                            # Model testing pipeline
├── saved_final_model.py                           # Saved model inference script
├── without_regime_based.py                        # Model without regime segmentation
│
├── Data Analysis & Preprocessing
├── metheorogical_.py                              # Meteorological data analysis
├── sensor_drift_.py                               # Sensor drift analysis
├── data_completeness_analysis.py                  # Data quality assessment
├── explotory_analysis.py                          # Exploratory data analysis
│
├── Calibration & Metrics
├── calculate_raw_vs_calibrated.py                # Compare raw vs calibrated sensor readings
├── calculate_raw_metrics.py                       # Compute metrics on raw data
├── extract_computational_metrics.py              # Extract model efficiency metrics
├── measure_computational_efficiency.py            # Benchmark model performance
│
├── Visualization & Reporting
├── generate_hybrid_analysis_figures.py            # Generate analysis figures
├── generate_lstm_transformer_predictions.py       # Generate prediction plots
├── generate_figure_4_18.py                        # Generate specific figures
├── generate_regime_comparison.py                  # Compare regime-based performance
├── add_to_model_scatter_plot.py                   # Add scatter plots for model comparison
├── analyze_hybrid_component_contribution.py       # Analyze LSTM vs Transformer contributions
│
├── Statistical Analysis
├── run_statistical_tests.py                       # Statistical significance testing
├── compare_metrics_artifacts.py                   # Compare different metrics
├── extract_chart_data_summary.py                  # Extract summary statistics
├── extract_regime_specific_metrics.py             # Extract regime-specific performance
│
├── csv_files/                                     # Output data and results
│   ├── table_4_3_performance_metrics.csv          # Main performance table
│   ├── table_4_4_regime_distribution.csv          # Regime distribution
│   ├── table_4_5_meteorological_correlations.csv  # Meteorological correlations
│   ├── table_4_6_ml_performance.csv               # ML model comparison
│   ├── computational_efficiency_final.csv         # Model efficiency metrics
│   ├── regime_specific_metrics_summary.csv        # Regime-specific results
│   └── statistical_test_results.csv               # Statistical test outcomes
│
├── saved_models/                                  # Trained model weights
│   ├── AVO_001_PM2.5/
│   ├── AVO_002_PM2.5/
│   └── AVO_003_PM2.5/
│
├── saved_without_regime_models/                   # Models without regime segmentation
│   ├── AVO_001_PM2.5/
│   ├── AVO_002_PM2.5/
│   └── AVO_003_PM2.5/
│
├── saved_cv_models/                               # Cross-validation model checkpoints
│
├── images/                                        # Generated visualizations
│
└── script/                                        # Additional analysis scripts
```

## Methodology

### Hybrid LSTM-Transformer Architecture

The model combines two deep learning architectures:

- **LSTM Component**: Captures temporal dependencies and long-range patterns in time-series sensor data
- **Transformer Component**: Learns complex relationships through self-attention mechanisms

### Regime-Based Segmentation

The model segments data into different meteorological regimes (dry, wet, transition) and develops regime-specific models for improved performance under varying conditions.

### Calibration Approach

1. **Raw Sensor Input**: Uncalibrated PM₂.₅ measurements
2. **Meteorological Features**: Temperature, humidity, pressure, wind speed
3. **Hybrid Model Processing**: LSTM + Transformer processing
4. **Calibrated Output**: Improved PM₂.₅ estimates

## Key Features

- **Multi-sensor evaluation**: Three monitoring stations (AVO_001, AVO_002, AVO_003)
- **Comparative analysis**: Benchmarks against traditional ML models (Random Forest, XGBoost, MLP)
- **Computational efficiency**: Analyzes model size, inference time, and energy requirements
- **Sensor drift handling**: Detects and corrects drift over deployment periods
- **Statistical validation**: Rigorous testing of results (t-tests, Mann-Whitney U)

## Installation

### Prerequisites

- Python 3.8+
- TensorFlow 2.x
- scikit-learn
- pandas, numpy
- matplotlib, seaborn

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd final_year_thesis_

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Training the Hybrid Model

```bash
python final_hybrid_tuner.py
```

### Testing the Model

```bash
python final_model_test.py
```

### Generating Predictions

```bash
python generate_lstm_transformer_predictions.py
python generate_predictions_for_tests.py
```

### Analyzing Results

```bash
# Regime-specific analysis
python extract_regime_specific_metrics.py

# Computational efficiency
python measure_computational_efficiency.py

# Statistical testing
python run_statistical_tests.py
```

### Generating Visualizations

```bash
python generate_hybrid_analysis_figures.py
python analyze_hybrid_component_contribution.py
```

## Results

### Performance Metrics

The hybrid LSTM-Transformer model achieves superior performance compared to baseline approaches:

- **Mean R² Score**: 0.935+ across different monitoring stations
- **Mean Absolute Error (MAE)**: 2.75 μg/m³
- **Root Mean Squared Error (RMSE)**: 1.82 μg/m³

### Regime-Specific Performance

Performance varies across meteorological regimes, with the model showing improved accuracy during specific atmospheric conditions.

### Computational Efficiency

The model balances accuracy with computational constraints suitable for IoT deployment on resource-limited sensors.

## Data

The project uses data from three monitoring stations in Ghana:
- **AVO_001_PM2.5**
- **AVO_002_PM2.5**
- **AVO_003_PM2.5**

Data includes:
- PM₂.₅ measurements from low-cost sensors
- Reference PM₂.₅ measurements (from regulatory monitors)
- Meteorological variables (temperature, humidity, pressure, wind)
- Temporal information for drift detection

## Key Findings

See [KEY_FINDINGS.md](KEY_FINDINGS.md) for detailed research insights and conclusions.

## Output Files

- **CSV Reports**: Performance metrics, statistical test results, and regime analysis (in `csv_files/`)
- **Models**: Trained weights and checkpoints (in `saved_models/` and `saved_without_regime_models/`)
- **Visualizations**: Figures and plots (in `images/`)
- **LaTeX Tables**: Publication-ready tables (in root directory)

## Author

**Author**: Abdul Malik Musah  
**Thesis Type**: Master's Thesis  
**Institution**: [Your University]  
**Year**: 2026

## License

[Specify your license here - MIT, GPL, etc.]

## Citation

If you use this work in your research, please cite:

```bibtex
@mastersthesis{musah2026,
  title={Improving Low-Cost PM₂.₅ Sensor Accuracy Under Varying Meteorological Conditions in Ghana: A Deep Learning Approach Combining LSTM and Transformer Networks},
  author={Musah, Abdul Malik},
  year={2026},
  school={[Your University]}
}
```

## Acknowledgments

- [List advisors, collaborators, funding sources]
- Monitoring stations and data providers
- Open-source libraries: TensorFlow, scikit-learn, pandas

## Contact

For questions or inquiries, contact: [your-email@example.com]

---

**Last Updated**: August 2026
