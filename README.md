# Geological Anomaly Detection for Mineral Exploration

An end-to-end deep learning framework designed to detect mineral potential zones (anomalies) using various high-performance **Autoencoder (AE)** architectures. This project is specifically tailored for geochemical and geophysical data analysis, helping geologists identify high-probability zones for mineral deposits like Gold Porphyry.

---

## Key Features

- **Multi-Model Pipeline**: Supports over 10 different Autoencoder architectures.
- **Automated Processing**: One-click execution from training to anomaly heatmap generation.
- **Statistical Evaluation**: Robust comparison against ground truth shapefiles (mines index) using AUC-ROC metrics.
- **Advanced Visualization**: 
  - Color-mapped heatmaps (Jet/Rainbow scales) exported as GeoTIFFs and PNGs.
  - ROC curve comparison plots and AUC bar charts across all models.

---

## Project Structure

```text
├── models/             # Python source for all Autoencoder architectures
├── Au_Porphyry/        # Source Geological TIFF data (Geophysics/Geochemistry)
├── mines_Index/        # Ground Truth Shapefiles (.shp) of known deposits
├── output/             # Generated Anomaly Heatmaps (.tif) and model metrics
├── eval/               # Evaluation results (ROC curves, performance tables, AUC plots)
├── experiments/        # Experimental model variants (not part of main pipeline)
├── run_pipeline.py     # Main entry point to run all models sequentially
├── evaluate_results.py # Benchmarking script to compare model accuracy
├── pretty_maps.py      # Visualization script for color-normalized maps
├── verify.py           # Quick GeoTIFF georeferencing check
```

---

## Installation & Setup

1. **Clone the repository** (or navigate to the workspace).

2. **Install GDAL** (required for shapefile and GeoTIFF processing):

   **Ubuntu/Debian:**
   ```bash
   sudo apt-get install gdal-bin libgdal-dev python3-gdal
   ```
   **Conda (recommended):**
   ```bash
   conda install -c conda-forge gdal
   ```

3. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage Workflow

### Step 1: Run the Training Pipeline

Execute the main pipeline to train all models and generate anomaly heatmaps in the `output/` directory.

```bash
python run_pipeline.py
```

### Step 2: Evaluate Model Performance

Compare the generated heatmaps against known mine locations. This generates ROC Curves and AUC-ROC bar charts in the `eval/` folder.

```bash
python evaluate_results.py
```

### Step 3: Visualization & Mapping

Convert raw TIFF heatmaps into professional PNG visualizations or 3D surfaces:

```bash
# Generate high-quality PNG heatmaps
python pretty_maps.py
```

---

## Supported Architectures

The framework includes implementations for:

- **Simple Autoencoder**: Baseline reconstruction.
- **Convolutional AE (CAE)**: Spatial feature awareness.
- **Variational AE (VAE)**: Probabilistic latent space.
- **Beta-VAE**: Disentangled feature learning.
- **ResNet CAE (Pro)**: Deep residual connections for high-res data.
- **SSIM Autoencoder**: Perceptual-loss based detection.
- **Masked & Denoising AE**: Robustness against noise and missing data.
- **Contractive & Sparse AE**: Regularized manifold learning.

---

## Results

Benchmark evaluated against known gold mine locations (`Au_Index_B.shp`) using AUC-ROC.

| Rank | Model | AUC Score | MSE Loss |
|------|-------|-----------|----------|
| 1 | **Masked Autoencoder** | **0.9384** | 0.000942 |
| 2 | ResNet AE | 0.8637 | 0.003810 |
| 3 | Variational AE (VAE) | 0.8154 | 0.007907 |
| 4 | Simple AE | 0.8122 | 0.007819 |
| 5 | Beta-VAE | 0.8025 | 0.010971 |
| 6 | Sparse AE | 0.7807 | 0.012590 |
| 7 | Convolutional AE (CAE) | 0.7799 | 0.005507 |
| 8 | Contractive AE | 0.7624 | 0.000013 |
| 9 | Denoising AE | 0.7565 | 0.010707 |
| 10 | SSIM Autoencoder | 0.7533 | 0.003096 |

![ROC Curve Comparison](eval/final_comparison_roc.png)

![Model Performance Ranking](eval/final_comparison_auc.png)

---

## Outputs & Interpretation

- **Anomaly Heatmaps**: GeoTIFF files where higher values represent higher probability of mineral anomalies. Load in QGIS with a pseudocolor ramp (e.g. Viridis or Spectral) to visualize.
- **ROC Curve**: Visualizes the trade-off between sensitivity (true detections) and specificity (false alarms).
- **AUC Score**: A single ranking score (0.5 = random, 1.0 = perfect) indicating how well each model separates mine pixels from barren rock.

---

## License

MIT License. Geological input data is not redistributed — users must supply their own survey data.
