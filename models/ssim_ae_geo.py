import geo_utils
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
OUTPUT_HEATMAP = "./output/anomaly_heatmap_ssim.tif"

# --- Parameters ---
PATCH_SIZE = 32
STRIDE = 4
IN_CHANNELS = 13
BATCH_SIZE = 64
EPOCHS = 40
LEARNING_RATE = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

# --- Set Seed ---
geo_utils.set_seed(42)

# --- Custom SSIM Loss ---
def ssim_loss(img1, img2, window_size=11, size_average=True):
    channel = img1.size(1)

    def create_window(window_size, channel):
        def gaussian(window_size, sigma):
            gauss = torch.Tensor(
                [
                    np.exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2))
                    for x in range(window_size)
                ]
            )
            return gauss / gauss.sum()

        _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = torch.Tensor(
            _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        )
        return window.to(img1.device)

    window = create_window(window_size, channel)
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = (
        F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    )
    sigma2_sq = (
        F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    )
    sigma12 = (
        F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel)
        - mu1_mu2
    )

    C1 = 0.01**2
    C2 = 0.03**2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )

    if size_average:
        return 1 - ssim_map.mean()
    else:
        return 1 - ssim_map.mean(1, keepdim=True)


# --- Enhanced Architecture ---
class SSIMAutoencoder(nn.Module):
    def __init__(self):
        super(SSIMAutoencoder, self).__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(IN_CHANNELS, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(True),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(64, IN_CHANNELS, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.encoder(x)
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

    model = SSIMAutoencoder().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("--- Training SSIM-AE (Texture Sensitive) ---")
    model.train()
    for ep in range(EPOCHS):
        tl = 0
        for x, _ in tqdm(train_loader, desc=f"Ep {ep+1}"):
            x = x.to(DEVICE)
            optimizer.zero_grad()
            recon = model(x)

            # Loss = SSIM + L1
            loss_ssim = ssim_loss(recon, x)
            loss_l1 = nn.L1Loss()(recon, x)
            loss = loss_ssim + (10 * loss_l1)

            loss.backward()
            optimizer.step()
            tl += loss.item()
        print(f"Loss: {tl/len(train_loader):.6f}")

    # Wrapper for SSIM AE (handling flatten/unflatten)
    class SSIMWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
            self.C, self.H, self.W = IN_CHANNELS, PATCH_SIZE, PATCH_SIZE
        def forward(self, x_flat):
            x = x_flat.view(-1, self.C, self.H, self.W)
            return self.model(x).view(x.size(0), -1)

    geo_utils.save_results_and_images(
        SSIMWrapper(model), 
        all_loader, 
        DEVICE, 
        "./output/results_ssim.json", 
        "./output/comparison_ssim.png", 
        "SSIM AE",
        IN_CHANNELS,
        PATCH_SIZE
    )

    print("--- Generating Heatmap (Structural Anomaly) ---")
    model.eval()
    hm = np.zeros((meta["height"], meta["width"]), dtype=np.float32)
    cnt = np.zeros_like(hm, dtype=np.int32)

    with torch.no_grad():
        for i, (x, _) in enumerate(tqdm(all_loader)):
            x = x.to(DEVICE)
            recon = model(x)

            ssim_out = ssim_loss(recon, x, size_average=False)

            batch_err = ssim_out.cpu().numpy()

            start = i * BATCH_SIZE
            for j in range(len(batch_err)):
                y, cx = coords[start + j]
                patch_err_map = batch_err[j, 0]
                hm[y : y + PATCH_SIZE, cx : cx + PATCH_SIZE] += patch_err_map
                cnt[y : y + PATCH_SIZE, cx : cx + PATCH_SIZE] += 1

    final_map = hm / np.maximum(cnt, 1)
    final_map = gaussian_filter(final_map, sigma=0.5)
    geo_utils.save_heatmap_as_geotiff(final_map, meta, OUTPUT_HEATMAP)
    print("Done. Check 'anomaly_heatmap_ssim.tif'")


if __name__ == "__main__":
    main()
