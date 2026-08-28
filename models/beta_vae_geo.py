import torch
import torch.nn as nn
import torch.nn.functional as F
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
OUTPUT_HEATMAP = "./output/anomaly_heatmap_beta_vae.tif"

# --- Hyperparameters ---
PATCH_SIZE = 32
STRIDE = 4
IN_CHANNELS = 13
BATCH_SIZE = 128
EPOCHS = 40
LEARNING_RATE = 1e-3
LATENT_DIM = 16
BETA = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Set Seed ---
geo_utils.set_seed(42)

print(f"Using device: {DEVICE}")
print(f"Beta Parameter: {BETA}")


# --- Model Definition ---
class BetaVAE(nn.Module):
    def __init__(self, input_dim):
        super(BetaVAE, self).__init__()
        # Encoder
        self.fc1 = nn.Linear(input_dim, 512)
        self.fc2 = nn.Linear(512, 256)

        # Latent Space (Mean + Variance)
        self.fc_mu = nn.Linear(256, LATENT_DIM)
        self.fc_logvar = nn.Linear(256, LATENT_DIM)

        # Decoder
        self.fc3 = nn.Linear(LATENT_DIM, 256)
        self.fc4 = nn.Linear(256, 512)
        self.fc5 = nn.Linear(512, input_dim)

    def encode(self, x):
        h = F.relu(self.fc2(F.relu(self.fc1(x))))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = F.relu(self.fc4(F.relu(self.fc3(z))))
        return torch.sigmoid(self.fc5(h))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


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
    model = BetaVAE(input_dim).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("--- Training Beta-VAE ---")
    model.train()
    for ep in range(EPOCHS):
        tl = 0
        for x, _ in tqdm(train_loader, desc=f"Ep {ep+1}"):
            x = x.to(DEVICE).view(x.size(0), -1)
            optimizer.zero_grad()
            recon, mu, logvar = model(x)

            mse = F.mse_loss(recon, x, reduction="sum")
            kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss = mse + (BETA * kld)

            loss.backward()
            optimizer.step()
            tl += loss.item()
        print(f"Loss: {tl/len(train_loader):.6f}")

    # Wrapper for Beta-VAE (since it returns tuple)
    class BetaVAEWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
            self.C, self.H, self.W = IN_CHANNELS, PATCH_SIZE, PATCH_SIZE
        def forward(self, x_flat):
            recon, _, _ = self.model(x_flat)
            return recon

    geo_utils.save_results_and_images(
        BetaVAEWrapper(model),
        all_loader,
        DEVICE,
        "./output/results_beta_vae.json",
        "./output/comparison_beta_vae.png",
        "Beta-VAE",
        IN_CHANNELS,
        PATCH_SIZE
    )

    print("--- Generating Heatmap ---")
    model.eval()
    hm = np.zeros((meta["height"], meta["width"]), dtype=np.float32)
    cnt = np.zeros_like(hm, dtype=np.int32)

    with torch.no_grad():
        for i, (x, _) in enumerate(tqdm(all_loader)):
            x = x.to(DEVICE).view(x.size(0), -1)
            recon, _, _ = model(x)
            err = (x - recon).pow(2).mean(dim=1).cpu().numpy()

            start = i * BATCH_SIZE
            for j in range(len(err)):
                y, cx = coords[start + j]
                hm[y : y + PATCH_SIZE, cx : cx + PATCH_SIZE] += err[j]
                cnt[y : y + PATCH_SIZE, cx : cx + PATCH_SIZE] += 1

    final_map = hm / np.maximum(cnt, 1)
    final_map = gaussian_filter(final_map, sigma=1.0)
    geo_utils.save_heatmap_as_geotiff(final_map, meta, OUTPUT_HEATMAP)
    print("Done. Check 'anomaly_heatmap_beta_vae.tif'")


if __name__ == "__main__":
    main()
