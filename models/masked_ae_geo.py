import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from scipy.ndimage import gaussian_filter
import geo_utils

# --- Configuration ---
RASTER_DIR = "./Au_Porphyry/"
FAULT_SHP = "./Geology_Faults/Geology_faults.shp"
MINE_SHP = "./mines_Index/Au_Index_B.shp"
OUTPUT_HEATMAP = "./output/anomaly_heatmap_mae.tif"

# --- Hyperparameters ---
PATCH_SIZE = 32
STRIDE = 4
IN_CHANNELS = 13
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 1e-3
MASK_RATIO = 0.75
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Set Seed ---
geo_utils.set_seed(42)

print(f"Using device: {DEVICE}")


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = self.relu(out)
        return out


class MaskedAutoencoder(nn.Module):
    def __init__(self):
        super(MaskedAutoencoder, self).__init__()

        self.entry = nn.Sequential(
            nn.Conv2d(IN_CHANNELS, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
        )
        # encoder
        self.res1 = ResidualBlock(64)
        self.down1 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)
        self.res2 = ResidualBlock(128)
        self.down2 = nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1)
        self.res3 = ResidualBlock(256)

        # decoder
        self.res4 = ResidualBlock(256)
        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1)
        self.res5 = ResidualBlock(128)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
        self.res6 = ResidualBlock(64)
        self.exit = nn.Conv2d(64, IN_CHANNELS, kernel_size=3, padding=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.entry(x)
        x = self.res1(x)
        x = self.down1(x)
        x = self.res2(x)
        x = self.down2(x)
        x = self.res3(x)
        x = self.res4(x)
        x = self.up1(x)
        x = self.res5(x)
        x = self.up2(x)
        x = self.res6(x)
        x = self.exit(x)
        return self.sigmoid(x)


def apply_mask(images, mask_ratio):
    """
    Randomly sets pixels to 0 based on mask_ratio.
    Returns: masked_images, mask_binary
    """
    batch, channel, height, width = images.shape
    mask = torch.rand(batch, 1, height, width, device=images.device)
    mask = (mask > mask_ratio).float()

    masked_imgs = images * mask
    return masked_imgs, mask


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

    model = MaskedAutoencoder().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()

    print(f"--- Training Masked AE (Mask Ratio: {MASK_RATIO}) ---")
    model.train()
    for ep in range(EPOCHS):
        tl = 0
        for x, _ in tqdm(train_loader, desc=f"Ep {ep+1}"):
            x = x.to(DEVICE)
            masked_x, mask_map = apply_mask(x, MASK_RATIO)

            optimizer.zero_grad()
            recon = model(masked_x)
            # For anomaly detection we train it to predict the hidden pixels.
            loss = criterion(recon, x)

            loss.backward()
            optimizer.step()
            tl += loss.item()
        print(f"Loss: {tl/len(train_loader):.6f}")

    # Wrapper for MAE (applies mask during eval to mirror training logic)
    class MAEWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
            self.C, self.H, self.W = IN_CHANNELS, PATCH_SIZE, PATCH_SIZE
        def forward(self, x_flat):
            # Reshape
            x = x_flat.view(-1, self.C, self.H, self.W)
            # Mask
            masked_x, _ = apply_mask(x, MASK_RATIO)
            # Predict
            recon = self.model(masked_x)
            # Flatten
            return recon.view(x.size(0), -1)

    geo_utils.save_results_and_images(
        MAEWrapper(model), 
        all_loader, 
        DEVICE, 
        "./output/results_mae.json", 
        "./output/comparison_mae.png", 
        "Masked AE",
        IN_CHANNELS,
        PATCH_SIZE
    )

    print("--- Generating Heatmap ---")
    model.eval()
    hm = np.zeros((meta["height"], meta["width"]), dtype=np.float32)
    cnt = np.zeros_like(hm, dtype=np.int32)

    """
    Inference strategy:
    We apply the mask. If it's a mine, and we mask the mine, 
    the model will fill it with "Background".
    Error = Real(Mine) - Recon(Background) = High.
    """

    with torch.no_grad():
        for i, (x, _) in enumerate(tqdm(all_loader)):
            x = x.to(DEVICE)

            masked_x, _ = apply_mask(x, MASK_RATIO)
            recon = model(masked_x)

            err = (x - recon).pow(2).mean(dim=(1, 2, 3)).cpu().numpy()

            start = i * BATCH_SIZE
            for j in range(len(err)):
                y, cx = coords[start + j]
                hm[y : y + PATCH_SIZE, cx : cx + PATCH_SIZE] += err[j]
                cnt[y : y + PATCH_SIZE, cx : cx + PATCH_SIZE] += 1

    final_map = hm / np.maximum(cnt, 1)
    final_map = gaussian_filter(final_map, sigma=1.0)
    geo_utils.save_heatmap_as_geotiff(final_map, meta, OUTPUT_HEATMAP)
    print("Done. Check 'anomaly_heatmap_mae.tif'")


if __name__ == "__main__":
    main()
