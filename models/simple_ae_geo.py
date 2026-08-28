import geo_utils
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import geo_utils

# --- Configuration ---
RASTER_DIR = "./Au_Porphyry/"
FAULT_SHP = "./Geology_Faults/Geology_faults.shp"
MINE_SHP = "./mines_Index/Au_Index_B.shp"
OUTPUT_HEATMAP = "./output/anomaly_heatmap_simple_ae.tif"

# --- Params (Improved) ---
PATCH_SIZE = 32  # Increased from 16
STRIDE = 4
IN_CHANNELS = 13
BATCH_SIZE = 128
EPOCHS = 50      # Increased from 30
LEARNING_RATE = 1e-3
LATENT_DIM = 64  # Increased from 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")
print(f"Configuration: Patch={PATCH_SIZE}, Stride={STRIDE}, Latent={LATENT_DIM}")

# --- Set Seed ---
geo_utils.set_seed(42)

# --- Model Definition (Improved) ---
class SimpleAutoencoder(nn.Module):
    def __init__(self, input_dim):
        super(SimpleAutoencoder, self).__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(True),
            nn.Dropout(0.2), # Add dropout for regularization
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(True),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(True),
            nn.Linear(128, LATENT_DIM),
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(LATENT_DIM, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(True),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(True),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(True),
            nn.Linear(512, input_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x


# --- Main ---
def main():
    geo_utils.create_dir_if_not_exists()
    # Load and Preprocess Data using geo_utils
    stacked_data, meta = geo_utils.load_raster_data(RASTER_DIR, FAULT_SHP, IN_CHANNELS)
    mine_mask = geo_utils.create_mine_mask(MINE_SHP, meta)
    scaled_data = geo_utils.normalize_data(stacked_data, mine_mask)
    
    # Create Datasets with Augmentation enabled for training
    train_dataset, all_dataset, patch_coords = geo_utils.create_patch_datasets(
        scaled_data, mine_mask, PATCH_SIZE, STRIDE, augment=True
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    all_loader = DataLoader(
        all_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    input_dim = IN_CHANNELS * PATCH_SIZE * PATCH_SIZE
    model = SimpleAutoencoder(input_dim).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("\n--- Starting Model Training (Improved Simple AE) ---")
    model.train()
    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        for data, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            data = data.to(DEVICE)
            data_flat = data.view(data.size(0), -1)

            optimizer.zero_grad()
            recon = model(data_flat)
            loss = criterion(recon, data_flat)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss/len(train_loader)
        print(f"Epoch {epoch+1}: Loss {avg_loss:.6f}")

    # Use geo_utils to save metrics and comparison images
    geo_utils.save_results_and_images(
        model,
        all_loader,
        DEVICE,
        "./output/results_simple_ae.json",
        "./output/comparison_simple_ae.png",
        "Simple Autoencoder (Improved)",
        IN_CHANNELS,
        PATCH_SIZE
    )

    print("\n--- Generating Anomaly Map ---")
    model.eval()
    H, W = meta["height"], meta["width"]
    anomaly_map = np.zeros((H, W), dtype=np.float32)
    counts_map = np.zeros_like(anomaly_map, dtype=np.int32)
    error_criterion = nn.MSELoss(reduction="none")

    with torch.no_grad():
        for i, (data, _) in enumerate(tqdm(all_loader)):
            data = data.to(DEVICE)
            data_flat = data.view(data.size(0), -1)
            recon = model(data_flat)
            error = error_criterion(recon, data_flat)
            patch_error_flat = torch.mean(error, dim=1).cpu().numpy()

            patch_error = patch_error_flat[:, np.newaxis, np.newaxis] * np.ones(
                (data.shape[0], PATCH_SIZE, PATCH_SIZE)
            )

            batch_start_idx = i * BATCH_SIZE
            for j in range(patch_error.shape[0]):
                idx = batch_start_idx + j
                y, x = patch_coords[idx]

                anomaly_map[y : y + PATCH_SIZE, x : x + PATCH_SIZE] += patch_error[j]
                counts_map[y : y + PATCH_SIZE, x : x + PATCH_SIZE] += 1

    counts_map[counts_map == 0] = 1
    final_anomaly_map = anomaly_map / counts_map
    
    geo_utils.save_heatmap_as_geotiff(final_anomaly_map, meta, OUTPUT_HEATMAP)
    print("\n--- Process Complete ---")


if __name__ == "__main__":
    main()
