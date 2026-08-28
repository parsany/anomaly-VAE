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
OUTPUT_HEATMAP = "./output/anomaly_heatmap_denoising_ae.tif"

# Improved Hyperparameters
PATCH_SIZE = 32
STRIDE = 4         
IN_CHANNELS = 13
BATCH_SIZE = 128
EPOCHS = 30         
LEARNING_RATE = 1e-3
LATENT_DIM = 16    
NOISE_FACTOR = 0.2  
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Set Seed ---
geo_utils.set_seed(42)

# --- Model Definition ---
class DenoisingAutoencoder(nn.Module):
    def __init__(self, input_dim):
        super(DenoisingAutoencoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(True),
            nn.Linear(512, 256),
            nn.ReLU(True),
            nn.Linear(256, LATENT_DIM) 
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(LATENT_DIM, 256),
            nn.ReLU(True),
            nn.Linear(256, 512),
            nn.ReLU(True),
            nn.Linear(512, input_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x


# --- Main Execution ---
def main():
    geo_utils.create_dir_if_not_exists()
    # Load Data
    stacked_data, meta = geo_utils.load_raster_data(RASTER_DIR, FAULT_SHP, IN_CHANNELS)
    mine_mask = geo_utils.create_mine_mask(MINE_SHP, meta)
    scaled_data = geo_utils.normalize_data(stacked_data, mine_mask)
    
    # Dataset with Augmentation
    train_dataset, all_dataset, patch_coords = geo_utils.create_patch_datasets(
        scaled_data, mine_mask, PATCH_SIZE, STRIDE, augment=True
    )
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    all_loader = DataLoader(all_dataset, batch_size=BATCH_SIZE, shuffle=False)

    input_dim = IN_CHANNELS * PATCH_SIZE * PATCH_SIZE
    model = DenoisingAutoencoder(input_dim).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()

    print("\n--- Starting Denoising Training ---")
    model.train()
    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        for (data, _) in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            data = data.to(DEVICE)
            data_flat = data.view(data.size(0), -1)
            noise = torch.randn_like(data_flat) * NOISE_FACTOR
            noisy_data = data_flat + noise
            noisy_data = torch.clamp(noisy_data, 0., 1.)
            
            optimizer.zero_grad()
            recon = model(noisy_data)
            loss = criterion(recon, data_flat) 
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch+1}: Loss {epoch_loss/len(train_loader):.6f}")

    geo_utils.save_results_and_images(
        model, all_loader, DEVICE, 
        "./output/results_denoising_ae.json", 
        "./output/comparison_denoising_ae.png", 
        "Denoising Autoencoder",
        IN_CHANNELS,
        PATCH_SIZE
    )

    print("\n--- Generating Anomaly Map ---")
    model.eval()
    H, W = meta['height'], meta['width']
    anomaly_map = np.zeros((H, W), dtype=np.float32)
    counts_map = np.zeros_like(anomaly_map, dtype=np.int32)

    with torch.no_grad():
        for i, (data, _) in enumerate(tqdm(all_loader)):
            data = data.to(DEVICE)
            data_flat = data.view(data.size(0), -1)
            recon = model(data_flat)
            error = (data_flat - recon).pow(2).mean(dim=1).cpu().numpy()
            
            batch_start_idx = i * BATCH_SIZE
            for j in range(len(error)):
                y, x = patch_coords[batch_start_idx + j]
                anomaly_map[y:y+PATCH_SIZE, x:x+PATCH_SIZE] += error[j]
                counts_map[y:y+PATCH_SIZE, x:x+PATCH_SIZE] += 1

    counts_map[counts_map == 0] = 1
    final_anomaly_map = anomaly_map / counts_map
    geo_utils.save_heatmap_as_geotiff(final_anomaly_map, meta, OUTPUT_HEATMAP)
    print("Done.")

if __name__ == "__main__":
    main()