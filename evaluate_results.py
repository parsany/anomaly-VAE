import os
import json
import numpy as np
import pandas as pd
import rasterio
import textwrap
import rasterio.features
from osgeo import ogr, gdal
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# --- Configuration ---
MINES_SHP = "./mines_Index/Au_Index_B.shp"
OUTPUT_CSV = "./eval/final_comparison_table.csv"
OUTPUT_ROC_PLOT = "./eval/final_comparison_roc.png"
OUTPUT_BAR_PLOT = "./eval/final_comparison_auc.png"

# --- Models ---
MODELS = {
    "Simple AE": {
        "heatmap": "./output/anomaly_heatmap_simple_ae.tif",
        "metrics": "./output/results_simple_ae.json",
    },
    "Sparse AE": {
        "heatmap": "./output/anomaly_heatmap_sparse_ae.tif",
        "metrics": "./output/results_sparse_ae.json",
    },
    "Variational AE (VAE)": {
        "heatmap": "./output/anomaly_heatmap_vae.tif",
        "metrics": "./output/results_vae.json",
    },
    "Denoising AE": {
        "heatmap": "./output/anomaly_heatmap_denoising_ae.tif",
        "metrics": "./output/results_denoising_ae.json",
    },
    "Convolutional AE (CAE)": {
        "heatmap": "./output/anomaly_heatmap_cae.tif",
        "metrics": "./output/results_cae.json",
    },
    "ResNet AE (Pro)": {
        "heatmap": "./output/anomaly_heatmap_resnet.tif",
        "metrics": "./output/results_resnet.json",
    },
    "Beta-VAE": {
        "heatmap": "./output/anomaly_heatmap_beta_vae.tif",
        "metrics": "./output/results_beta_vae.json",
    },
    "Contractive AE": {
        "heatmap": "./output/anomaly_heatmap_contractive.tif",
        "metrics": "./output/results_contractive.json",
    },
    "SSIM Autoencoder": {
        "heatmap": "./output/anomaly_heatmap_ssim.tif",
        "metrics": "./output/results_ssim.json",
    },
    "Masked Autoencoder": {
        "heatmap": "./output/anomaly_heatmap_mae.tif",
        "metrics": "./output/results_mae.json",
    },
    # "Masked Variational Autoencoder": {
    # "heatmap": "anomaly_heatmap_masked_vae.tif",
    # "metrics": "results_masked_vae.json"
    # },
    # "Memory AE (SOTA)": {
    # "heatmap": "anomaly_heatmap_memae.tif",
    # "metrics": "results_memae.json"
    # },
}

# --- Helper Functions ---

def create_dir_if_not_exists():
    if not os.path.exists("./eval"):
        os.makedirs("./eval")


def load_ground_truth_mask(shp_path, reference_tif_path):
    """Creates a boolean mask from the shapefile aligned with reference TIFF dimensions."""
    print(f"Creating Ground Truth Mask from {shp_path}...")
    with rasterio.open(reference_tif_path) as src:
        height, width = src.height, src.width
        meta = src.profile

    try:
        mine_ds = ogr.Open(shp_path, 0)
        if mine_ds is None:
            raise FileNotFoundError(f"Shapefile not found: {shp_path}")

        mine_layer = mine_ds.GetLayer()

        target_ds = gdal.GetDriverByName("MEM").Create(
            "", width, height, 1, gdal.GDT_Byte
        )
        target_ds.SetGeoTransform(meta["transform"].to_gdal())
        target_ds.SetProjection(meta["crs"].to_wkt())

        gdal.RasterizeLayer(target_ds, [1], mine_layer, burn_values=[1])

        mask = target_ds.GetRasterBand(1).ReadAsArray()
        return mask.astype(bool)

    except Exception as e:
        print(f"Error creating ground truth mask: {e}")
        return None


def load_heatmap(tif_path):
    """Loads a heatmap and normalizes it to 0-1 range."""
    try:
        with rasterio.open(tif_path) as src:
            data = src.read(1)
            data = np.nan_to_num(data, nan=0.0)

            d_min, d_max = data.min(), data.max()
            if d_max > d_min:
                data = (data - d_min) / (d_max - d_min)

            return data
    except FileNotFoundError:
        print(f"Warning: File {tif_path} not found. Skipping.")
        return None


# --- Main ---
def main():
    print("--- Starting Final Evaluation ---")
    create_dir_if_not_exists()

    results_list = []
    roc_data = {}
    reference_tif = None
    for m in MODELS.values():
        if os.path.exists(m["heatmap"]):
            reference_tif = m["heatmap"]
            break

    if not reference_tif:
        print("Error: No heatmap files found. Run the training scripts first.")
        return

    gt_mask = load_ground_truth_mask(MINES_SHP, reference_tif)
    if gt_mask is None:
        return

    y_true = gt_mask.flatten()

    print("\nEvaluating Models...")
    for model_name, files in MODELS.items():
        print(f"  Processing {model_name}...")

        heatmap = load_heatmap(files["heatmap"])
        if heatmap is None:
            continue

        mse_val = 0.0
        if os.path.exists(files["metrics"]):
            with open(files["metrics"], "r") as f:
                d = json.load(f)
                mse_val = d.get("mse", 0.0)

        y_score = heatmap.flatten()

        if y_score.shape != y_true.shape:
            min_len = min(len(y_score), len(y_true))
            y_score = y_score[:min_len]
            y_true_curr = y_true[:min_len]
        else:
            y_true_curr = y_true

        fpr, tpr, thresholds = roc_curve(y_true_curr, y_score)
        auc_score = auc(fpr, tpr)
        roc_data[model_name] = (fpr, tpr, auc_score)

        results_list.append(
            {
                "Model": model_name,
                "AUC Score": round(auc_score, 4),
                "MSE Loss": round(mse_val, 6),
            }
        )

    df = pd.DataFrame(results_list)
    df = df.sort_values(by="AUC Score", ascending=False)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved Comparison Table to {OUTPUT_CSV}")
    print(df)

    plt.figure(figsize=(10, 8))
    for model_name, (fpr, tpr, score) in roc_data.items():
        plt.plot(fpr, tpr, lw=2, label=f"{model_name} (AUC = {score:.3f})")

    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random Guess")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison - Geological Anomaly Detection")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(OUTPUT_ROC_PLOT)
    print(f"Saved ROC Plot to {OUTPUT_ROC_PLOT}")
    plt.close()

    num_models = len(df)
    fig_width = max(10, 8 + num_models * 0.8)
    plt.figure(figsize=(fig_width, 6))

    models = df["Model"]
    wrapper = textwrap.TextWrapper(width=18, break_long_words=False, break_on_hyphens=False)
    models_wrapped = ["\n".join(wrapper.wrap(name)) for name in models]
    
    aucs = df["AUC Score"]
    bar_color = '#D32F2F'
    
    bars = plt.bar(models_wrapped, aucs, color=bar_color, width=0.6, zorder=3)
    
    plt.ylim(0.5, 1.0)
    plt.ylabel("AUC Score", fontsize=12, fontweight='bold')
    plt.title("Final Model Performance Ranking", fontsize=14, fontweight='bold', pad=20)
    
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            yval + 0.01,
            f"{yval:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight='bold',
            color='#333333'
        )

    plt.tight_layout()
    plt.savefig(OUTPUT_BAR_PLOT, dpi=300)
    print(f"Saved Bar Chart to {OUTPUT_BAR_PLOT}")
    plt.close()

    print("\n--- Evaluation Complete ---")


if __name__ == "__main__":
    main()
