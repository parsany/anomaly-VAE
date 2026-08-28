```python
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
OUTPUT_HEATMAP = "./output/anomaly_heatmap_contractive.tif"

# --- Hyperparameters ---
PATCH_SIZE = 32
STRIDE = 4
IN_CHANNELS = 13
BATCH_SIZE = 128
EPOCHS = 40
LEARNING_RATE = 1e-3
LATENT_DIM = 64      
LAMBDA = 1e-4     
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Set Seed ---
geo_utils.set_seed(42)

print(f"Using device: {DEVICE}")

# --- Contractive Autoencoder Model ---
class ContractiveAE(nn.Module):
    def __init__(self, input_dim):
        super(ContractiveAE, self).__init__()
        
        # Encoder (Dense)
        self.fc1 = nn.Linear(input_dim, 512)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(512, LATENT_DIM) 
        self.sigmoid = nn.Sigmoid() 
        
        # Decoder
        self.fc3 = nn.Linear(LATENT_DIM, 512)
        self.fc4 = nn.Linear(512, input_dim)
        
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        h1 = self.relu(self.fc1(x))
        h_encoded = self.sigmoid(self.fc2(h1)) #Jacobian
        
        h3 = self.relu(self.fc3(h_encoded))
        x_recon = self.sigmoid(self.fc4(h3))
        
        return x_recon, h_encoded

# --- Custom Contractive Loss ---
def contractive_loss(model, hidden_output, mse_loss):
    """
    Computes the Frobenius norm of the Jacobian.
    Correct Logic: sum( (h*(1-h))^2 * sum(W^2) ) per sample, then average.
    """
    # Weights: [LATENT_DIM, 256] -> [64, 256]
    W = model.fc2.weight 
    
    # Derivative of Sigmoid: h * (1 - h)
    # Shape: [Batch, LATENT_DIM] -> [128, 64]
    dh = hidden_output * (1 - hidden_output)
    
    # Sum of squares of weights for each hidden unit
    # Shape: [LATENT_DIM] -> [64]
    w_sum = torch.sum(W**2, dim=1) 
    
    # Multiply element-wise (Broadcasting [128, 64] * [64])
    # Then sum over the hidden dimensions to get penalty per sample
    contractive_term = torch.sum(dh**2 * w_sum, dim=1) # Result: [128]
    
    # Return average penalty
    return mse_loss + (LAMBDA * contractive_term.mean())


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
    
    input_dim = IN_CHANNELS * PATCH_SIZE * PATCH_SIZE
    model = ContractiveAE(input_dim).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion_mse = nn.MSELoss()
    
    print("--- Training Contractive AE (Fixed) ---")
    model.train()
    for ep in range(EPOCHS):
        tl = 0
        for x, _ in tqdm(train_loader, desc=f"Ep {ep+1}"):
            x = x.to(DEVICE)
            x_flat = x.view(x.size(0), -1)
            
            optimizer.zero_grad()
            recon, h = model(x_flat)
            
            mse = criterion_mse(recon, x_flat)
            loss = contractive_loss(model, h, mse)
            
            loss.backward()
            optimizer.step()
            tl += loss.item()
        print(f"Loss: {tl/len(train_loader):.6f}")
        
    # Wrapper for evaluation (since Model returns tuple)
    class CAEWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
        def forward(self, x):
            recon, _ = self.model(x)
            return recon

    geo_utils.save_results_and_images(
        CAEWrapper(model), 
        all_loader, 
        DEVICE, 
        "./output/results_contractive.json", 
        "./output/comparison_contractive.png", 
        "Contractive AE",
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
            x_flat = x.view(x.size(0), -1)
            recon, _ = model(x_flat)
            x_recon_img = recon.view(-1, IN_CHANNELS, PATCH_SIZE, PATCH_SIZE)
            err = (x - x_recon_img).pow(2).mean(dim=(1,2,3)).cpu().numpy()
            
            start = i * BATCH_SIZE
            for j in range(len(err)):
                y, cx = coords[start+j]
                hm[y:y+PATCH_SIZE, cx:cx+PATCH_SIZE] += err[j]
                cnt[y:y+PATCH_SIZE, cx:cx+PATCH_SIZE] += 1
                
    final_map = hm / np.maximum(cnt, 1)
    final_map = gaussian_filter(final_map, sigma=1.0)
    geo_utils.save_heatmap_as_geotiff(final_map, meta, OUTPUT_HEATMAP)
    print("Done.")

if __name__ == "__main__":
    main()
```