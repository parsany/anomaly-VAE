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
OUTPUT_HEATMAP = "./output/anomaly_heatmap_sparse_ae.tif"

# --- Params ---
PATCH_SIZE = 32
STRIDE = 4
IN_CHANNELS = 13
BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 1e-3
LATENT_DIM = 16
L1_WEIGHT = 1e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Set Seed ---
geo_utils.set_seed(42)

# --- Model ---
class SparseAutoencoder(nn.Module):
    def __init__(self, input_dim):
        super(SparseAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(True),
            nn.Linear(512, LATENT_DIM),
            nn.ReLU(True),
        )
        self.decoder = nn.Sequential(
            nn.Linear(LATENT_DIM, 512),
            nn.ReLU(True),
            nn.Linear(512, input_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        latent = self.encoder(x)
        recon = self.decoder(latent)
        return recon, latent

# --- Main ---
def main():
    geo_utils.create_dir_if_not_exists()
    # Load Data
    stacked_data, meta = geo_utils.load_raster_data(RASTER_DIR, FAULT_SHP, IN_CHANNELS)
    mine_mask = geo_utils.create_mine_mask(MINE_SHP, meta)
    scaled_data = geo_utils.normalize_data(stacked_data, mine_mask)
    
    # Create Datasets (with Augmentation for training)
    train_dataset, all_dataset, patch_coords = geo_utils.create_patch_datasets(
        scaled_data, mine_mask, PATCH_SIZE, STRIDE, augment=True
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    all_loader = DataLoader(all_dataset, batch_size=BATCH_SIZE, shuffle=False)

    input_dim = IN_CHANNELS * PATCH_SIZE**2
    model = SparseAutoencoder(input_dim).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()

    print("\n--- Training Sparse AE ---")
    model.train()
    for ep in range(EPOCHS):
        ep_loss = 0
        for x, _ in tqdm(train_loader, desc=f"Ep {ep+1}"):
            x = x.to(DEVICE).view(x.size(0), -1)
            optimizer.zero_grad()
            recon, latent = model(x)

            mse_loss = criterion(recon, x)
            l1_loss = torch.mean(torch.abs(latent))
            loss = mse_loss + (L1_WEIGHT * l1_loss)

            loss.backward()
            optimizer.step()
            ep_loss += loss.item()
        print(f"Loss: {ep_loss/len(train_loader):.6f}")

    # Generate Heatmap
    model.eval()
    heatmap = np.zeros((meta["height"], meta["width"]), dtype=np.float32)
    counts = np.zeros_like(heatmap, dtype=np.int32)
    with torch.no_grad():
        for i, (x, _) in enumerate(tqdm(all_loader)):
            x = x.to(DEVICE).view(x.size(0), -1)
            recon, _ = model(x)
            err = (x - recon).pow(2).mean(dim=1).cpu().numpy()

            start = i * BATCH_SIZE
            for j in range(len(err)):
                y, cx = patch_coords[start + j]
                heatmap[y : y + PATCH_SIZE, cx : cx + PATCH_SIZE] += err[j]
                counts[y : y + PATCH_SIZE, cx : cx + PATCH_SIZE] += 1

    geo_utils.save_heatmap_as_geotiff(heatmap / np.maximum(counts, 1), meta, OUTPUT_HEATMAP)

    # Note: save_results_and_images in utils expects a model that returns just 'recon', 
    # but SparseAE returns (recon, latent). We need to wrap it or handle it.
    # Actually, let's just make a wrapper class or lambda for the evaluation to be clean.
    # Or simpler: override the forward method temporarily or just duplicate the save logic?
    # To keep it clean, I'll just manually call the save logic here adapted for tuple return
    # OR, since I didn't change the utils to handle tuple returns, I should fix that in utils or here.
    # Let's write a custom save function or adapter here to avoid breaking utils.
    
    # Wait, the previous implementation had a custom check in save_results! "if 'Sparse' in model_name..."
    # I removed that from utils to make it clean.
    # So I should probably make the model return just recon by default, and have a separate method for training?
    # Or just wrap it.
    
    class ModelWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
        def forward(self, x):
            recon, _ = self.model(x)
            return recon
    
    wrapped_model = ModelWrapper(model)
    
    geo_utils.save_results_and_images(
        wrapped_model,
        all_loader,
        DEVICE,
        "./output/results_sparse_ae.json",
        "./output/comparison_sparse_ae.png",
        "Sparse AE",
        IN_CHANNELS,
        PATCH_SIZE
    )
    print("Sparse AE Complete")


if __name__ == "__main__":
    main()
