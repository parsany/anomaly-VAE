import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import geo_utils
from scipy.ndimage import gaussian_filter 

# --- Configuration ---
RASTER_DIR = "./Au_Porphyry/"
FAULT_SHP = "./Geology_Faults/Geology_faults.shp"
MINE_SHP = "./mines_Index/Au_Index_B.shp"
OUTPUT_HEATMAP = "./output/anomaly_heatmap_cae.tif"

# --- Hyperparameters ---
PATCH_SIZE = 32     
STRIDE = 4          
IN_CHANNELS = 13
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 1e-3
LATENT_DIM = 128    
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Set Seed ---
geo_utils.set_seed(42)

print(f"Using device: {DEVICE}")

# --- Model Definition  ---
class ConvAutoencoder(nn.Module):
    def __init__(self):
        super(ConvAutoencoder, self).__init__()
        
        # 1. Encoder 
        self.encoder = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(IN_CHANNELS, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2), 
            
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2)
        )
        
        self.flatten_dim = 128 * 4 * 4 
        self.bottleneck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flatten_dim, LATENT_DIM),
            nn.ReLU(True)
        )
        
        # 3. Decoder 
        self.decoder_input = nn.Linear(LATENT_DIM, self.flatten_dim)
        
        self.decoder = nn.Sequential(
            # Unflattened to (128, 4, 4) in forward

            # Block 3 Up: 4x4 -> 8x8
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            
            # Block 2 Up: 8x8 -> 16x16
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            
            # Block 1 Up: 16x16 -> 32x32
            nn.ConvTranspose2d(32, IN_CHANNELS, kernel_size=2, stride=2), 
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.bottleneck(x)
        x = self.decoder_input(x)
        x = x.view(-1, 128, 4, 4)
        x = self.decoder(x)
        return x

# --- Main ---
def main():
    geo_utils.create_dir_if_not_exists()
    # Load Data
    stacked_data, meta = geo_utils.load_raster_data(RASTER_DIR, FAULT_SHP, IN_CHANNELS)
    mine_mask = geo_utils.create_mine_mask(MINE_SHP, meta)
    scaled_data = geo_utils.normalize_data(stacked_data, mine_mask)
    
    # Dataset with Augmentation
    train_ds, all_ds, coords = geo_utils.create_patch_datasets(
        scaled_data, mine_mask, PATCH_SIZE, STRIDE, augment=True
    )
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    all_loader = DataLoader(all_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    model = ConvAutoencoder().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()
    
    print("--- Training CAE (BS=64, Patch=32) ---")
    model.train()
    for ep in range(EPOCHS):
        tl = 0
        for x, _ in tqdm(train_loader, desc=f"Ep {ep+1}"):
            x = x.to(DEVICE)
            optimizer.zero_grad()
            recon = model(x)
            loss = criterion(recon, x)
            loss.backward()
            optimizer.step()
            tl += loss.item()
        print(f"Loss: {tl/len(train_loader):.6f}")
        
    # Wrapper for CAE (handling flatten/unflatten)
    class CAEWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
            self.C, self.H, self.W = IN_CHANNELS, PATCH_SIZE, PATCH_SIZE
        def forward(self, x_flat):
            x = x_flat.view(-1, self.C, self.H, self.W)
            return self.model(x).view(x.size(0), -1)

    geo_utils.save_results_and_images(
        CAEWrapper(model), 
        all_loader, 
        DEVICE, 
        "./output/results_cae.json", 
        "./output/comparison_cae.png", 
        "CAE",
        IN_CHANNELS,
        PATCH_SIZE
    )

    print("--- Generating Heatmap ---")
    model.eval()
    hm = np.zeros((meta['height'], meta['width']), dtype=np.float32)
    cnt = np.zeros_like(hm, dtype=np.int32)
    
    with torch.no_grad():
        for i, (x, _) in enumerate(tqdm(all_loader)):
            x = x.to(DEVICE)
            recon = model(x)
            err = (x - recon).pow(2).mean(dim=(1,2,3)).cpu().numpy()
            
            start = i * BATCH_SIZE
            for j in range(len(err)):
                y, cx = coords[start+j]
                hm[y:y+PATCH_SIZE, cx:cx+PATCH_SIZE] += err[j]
                cnt[y:y+PATCH_SIZE, cx:cx+PATCH_SIZE] += 1
                
    # Normalize
    final_map = hm / np.maximum(cnt, 1)
    
    # Gaussian blur (kept from original)
    final_map = gaussian_filter(final_map, sigma=1.0)
    
    geo_utils.save_heatmap_as_geotiff(final_map, meta, OUTPUT_HEATMAP)
    print("Done. Check 'anomaly_heatmap_cae.tif'")

if __name__ == "__main__":
    main()