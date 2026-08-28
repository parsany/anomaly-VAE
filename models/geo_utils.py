import os
import glob
import numpy as np
import rasterio
import rasterio.mask
import rasterio.features
import geopandas as gpd
from osgeo import ogr, gdal
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
import json
import matplotlib.pyplot as plt
import random

def create_dir_if_not_exists():
    if not os.path.exists("./output"):
        os.makedirs("./output")

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random Seed set to: {seed}")

def load_raster_data(raster_dir, fault_shp_path, in_channels=13):
    print("Loading and stacking raster data...")
    raster_files = sorted(glob.glob(os.path.join(raster_dir, "N_*.tif")))
    raster_files += sorted(glob.glob(os.path.join(raster_dir, "R*.tif")))

    if not raster_files:
        raise FileNotFoundError(f"No .tif files found in {raster_dir}")

    min_height, min_width = float("inf"), float("inf")
    raster_profiles = []

    for f in raster_files:
        with rasterio.open(f) as src:
            min_height = min(min_height, src.height)
            min_width = min(min_width, src.width)
            raster_profiles.append(src.profile)

    meta = raster_profiles[0]
    meta.update(height=min_height, width=min_width)

    stacked_data = np.zeros((in_channels, min_height, min_width), dtype=meta["dtype"])

    for i, f in enumerate(raster_files):
        if i >= 12:
            break
        with rasterio.open(f) as src:
            window = rasterio.windows.Window(0, 0, min_width, min_height)
            stacked_data[i] = src.read(1, window=window)

    print(f"Loaded {len(raster_files)} raster layers.")

    try:
        fault_ds = ogr.Open(fault_shp_path, 0)
        if fault_ds is None:
            raise Exception(f"Could not open fault shapefile {fault_shp_path}")
        fault_layer = fault_ds.GetLayer()

        target_ds = gdal.GetDriverByName("MEM").Create(
            "", min_width, min_height, 1, gdal.GDT_Byte
        )
        target_ds.SetGeoTransform(meta["transform"].to_gdal())
        target_ds.SetProjection(meta["crs"].to_wkt())
        gdal.RasterizeLayer(target_ds, [1], fault_layer, burn_values=[1])
        fault_raster = target_ds.GetRasterBand(1).ReadAsArray()
        stacked_data[12] = fault_raster
        print("Loaded and rasterized fault data.")
        target_ds = None
        fault_ds = None
    except Exception as e:
        print(f"Warning: Could not load fault data. Using 0s. Error: {e}")

    nodata_val = meta.get("nodata")
    if nodata_val is not None:
        stacked_data[stacked_data == nodata_val] = 0
    stacked_data = np.nan_to_num(stacked_data, nan=0.0)

    meta["count"] = in_channels
    return stacked_data, meta


def create_mine_mask(mine_shp_path, meta):
    print("Creating ground truth mask from mine shapefile...")
    try:
        mine_ds = ogr.Open(mine_shp_path, 0)
        if mine_ds is None:
            raise Exception(f"Could not open mine shapefile {mine_shp_path}")
        mine_layer = mine_ds.GetLayer()
        height, width = meta["height"], meta["width"]
        target_ds = gdal.GetDriverByName("MEM").Create(
            "", width, height, 1, gdal.GDT_Byte
        )
        target_ds.SetGeoTransform(meta["transform"].to_gdal())
        target_ds.SetProjection(meta["crs"].to_wkt())
        gdal.RasterizeLayer(target_ds, [1], mine_layer, burn_values=[1])
        mine_mask_array = target_ds.GetRasterBand(1).ReadAsArray()
        target_ds = None
        mine_ds = None
        return mine_mask_array.astype(bool)
    except Exception as e:
        print(f"Fatal: Could not load mine shapefile. Error: {e}")
        raise


def normalize_data(stacked_data, mine_mask):
    print("Normalizing data (fitting scaler on 'normal' pixels only)...")
    C, H, W = stacked_data.shape
    all_pixels = stacked_data.reshape(C, -1).T
    normal_mask_1d = ~mine_mask.flatten()
    normal_pixels = all_pixels[normal_mask_1d]

    scaler = MinMaxScaler()
    if len(normal_pixels) > 0:
        scaler.fit(normal_pixels)
    else:
        scaler.fit(all_pixels)

    scaled_pixels = scaler.transform(all_pixels)
    scaled_data = scaled_pixels.T.reshape(C, H, W)
    return scaled_data.astype(np.float32)


def create_patch_datasets(scaled_data, mine_mask, patch_size, stride, augment=False):
    """
    Filter for TRAINING data:
    Must NOT contain any mine pixels
    Must NOT be empty/flat (std dev check) to avoid training on padding
    augment: If True, adds rotated and flipped versions of valid patches
    """
    print(f"Extracting patches (Augment={augment})...")
    C, H, W = scaled_data.shape
    train_patches = []
    all_patches = []
    patch_coords = []

    skipped_mines = 0
    skipped_empty = 0

    for y in range(0, H - patch_size + 1, stride):
        for x in range(0, W - patch_size + 1, stride):
            data_patch = scaled_data[:, y : y + patch_size, x : x + patch_size]
            mask_patch = mine_mask[y : y + patch_size, x : x + patch_size]

            all_patches.append(data_patch)
            patch_coords.append((y, x))

            if np.sum(mask_patch) > 0:
                skipped_mines += 1
            elif np.std(data_patch) < 0.001:
                skipped_empty += 1
            else:
                train_patches.append(data_patch)
                if augment:
                    # Enrich training data with flips/rotations
                    # 90 deg rotation
                    p_rot90 = np.rot90(data_patch, k=1, axes=(1, 2))
                    train_patches.append(p_rot90)
                    
                    # 180 deg rotation
                    p_rot180 = np.rot90(data_patch, k=2, axes=(1, 2))
                    train_patches.append(p_rot180)
                    
                    # Flip (Create a copy to ensure negative strides are handled if needed, though usually fine in numpy)
                    p_flip = np.flip(data_patch, axis=2).copy()
                    train_patches.append(p_flip)


    print(f"Total patches scanned: {len(all_patches)}")
    print(f"  - Skipped (Mines): {skipped_mines}")
    print(f"  - Skipped (Empty/Padding): {skipped_empty}")
    print(f"Final Training Set Size: {len(train_patches)}")

    if len(train_patches) == 0:
        raise ValueError("No valid training patches found!")

    # Convert to contiguous arrays before tensor conversion to handle negative strides from flips/rot90
    train_data = torch.from_numpy(np.ascontiguousarray(np.array(train_patches))).float()
    all_data = torch.from_numpy(np.ascontiguousarray(np.array(all_patches))).float()

    train_dataset = TensorDataset(train_data, train_data)
    all_dataset = TensorDataset(all_data, all_data)
    return train_dataset, all_dataset, patch_coords


def save_heatmap_as_geotiff(heatmap, meta, output_path):
    print(f"Saving anomaly heatmap to {output_path}...")
    meta["count"] = 1
    meta["dtype"] = "float32"
    meta["nodata"] = 0.0
    with rasterio.open(output_path, "w", **meta) as dst:
        dst.write(heatmap, 1)
    print("Save complete.")


def save_results_and_images(
    model, loader, device, metrics_path, image_path, model_name, in_channels, patch_size
):
    model.eval()
    criterion_mse = nn.MSELoss()
    criterion_mae = nn.L1Loss()

    total_mse = 0.0
    total_mae = 0.0
    num_batches = 0

    # Metrics
    with torch.no_grad():
        for data, _ in loader:
            data = data.to(device)
            data_flat = data.view(data.size(0), -1)
            recon = model(data_flat)
            loss_mse = criterion_mse(recon, data_flat)
            loss_mae = criterion_mae(recon, data_flat)
            total_mse += loss_mse.item()
            total_mae += loss_mae.item()
            num_batches += 1

    avg_mse = total_mse / num_batches
    avg_mae = total_mae / num_batches
    accuracy = (1.0 - avg_mae) * 100

    results = {
        "model": model_name,
        "mse": avg_mse,
        "mae": avg_mae,
        "reconstruction_error": avg_mse,
        "accuracy": f"{accuracy:.2f}%",
    }

    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"Metrics saved to {metrics_path}")

    # Visualization
    good_inputs = []
    with torch.no_grad():
        for data, _ in loader:
            for i in range(data.size(0)):
                img = data[i]
                if img.std() > 0.05:
                    good_inputs.append(img.unsqueeze(0))
                if len(good_inputs) >= 5:
                    break
            if len(good_inputs) >= 5:
                break

    if len(good_inputs) < 5:
        good_inputs = [data[i].unsqueeze(0) for i in range(min(5, data.size(0)))]

    batch_input = torch.cat(good_inputs).to(device)
    data_flat = batch_input.view(batch_input.size(0), -1)
    recon_flat = model(data_flat)

    C, H, W = in_channels, patch_size, patch_size
    inputs = batch_input.cpu().numpy().reshape(-1, C, H, W)
    outputs = recon_flat.detach().cpu().numpy().reshape(-1, C, H, W)

    n = len(inputs)
    plt.figure(figsize=(10, 4))
    for i in range(n):
        ax = plt.subplot(2, n, i + 1)
        plt.imshow(inputs[i][0], cmap="viridis")
        plt.title("Original")
        plt.axis("off")

        ax = plt.subplot(2, n, i + 1 + n)
        plt.imshow(outputs[i][0], cmap="viridis")
        plt.title("Recon")
        plt.axis("off")
    plt.savefig(image_path)
    plt.close()
