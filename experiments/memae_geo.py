import os
import glob
import numpy as np
import rasterio
from osgeo import ogr, gdal
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm
import json
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

# --- Configuration ---
RASTER_DIR = "./Au_Porphyry/"
FAULT_SHP = "./Geology_Faults/Geology_faults.shp"
MINE_SHP = "./mines_Index/Au_Index_B.shp"
OUTPUT_HEATMAP = "./anomaly_heatmap_memae.tif"

# --- Hyperparameters ---
PATCH_SIZE = 16
STRIDE = 4
IN_CHANNELS = 13
BATCH_SIZE = 64
EPOCHS = 40
LEARNING_RATE = 1e-3
MEM_DIM = 2000     
LATENT_DIM = 64    
SHRINK_THRES = 0.0025
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

 --- 1. The Memory Module (The "Brain") ---
class MemoryModule(nn.Module):
    def __init__(self, mem_dim, fea_dim, shrink_thres=0.0025):
        super(MemoryModule, self).__init__()
        self.mem_dim = mem_dim
        self.fea_dim = fea_dim
        self.shrink_thres = shrink_thres
        self.memory = nn.Parameter(torch.randn(mem_dim, fea_dim))

    def forward(self, z):
        s = z.shape
        z = z.permute(0, 2, 3, 1).contiguous()
        z_flat = z.view(-1, self.fea_dim) 
        norm_z = F.normalize(z_flat, dim=1)
        norm_mem = F.normalize(self.memory, dim=1)
        
        att_weight = torch.mm(norm_z, norm_mem.t())
        att_weight = F.softmax(att_weight, dim=1)

        if self.shrink_thres > 0:
            att_weight = (F.relu(att_weight - self.shrink_thres) * att_weight) / (torch.abs(att_weight - self.shrink_thres) + 1e-12)
            att_weight = F.normalize(att_weight, p=1, dim=1)

        z_hat = torch.mm(att_weight, self.memory)
        
        z_hat = z_hat.view(s[0], s[2], s[3], s[1])
        z_hat = z_hat.permute(0, 3, 1, 2).contiguous()
        
        return z_hat, att_weight

# --- MemAE Architecture ---
class MemAE(nn.Module):
    def __init__(self):
        super(MemAE, self).__init__()
        
        # Encoder (Standard CNN)
        self.encoder = nn.Sequential(
            nn.Conv2d(IN_CHANNELS, 32, 3, stride=2, padding=1), 
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), 
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, LATENT_DIM, 3, stride=1, padding=1), 
            nn.BatchNorm2d(LATENT_DIM),
            nn.LeakyReLU(0.2, inplace=True),
        )
        
        self.memory_module = MemoryModule(mem_dim=MEM_DIM, fea_dim=LATENT_DIM, shrink_thres=SHRINK_THRES)
        
        # Decoder (Standard CNN)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(LATENT_DIM, 64, 3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(32, IN_CHANNELS, 3, stride=2, padding=1, output_padding=1), 
            nn.Sigmoid()
        )

    def forward(self, x):
        z = self.encoder(x)
        z_hat, att = self.memory_module(z)
        out = self.decoder(z_hat)
        return out, att

# --- Helper Functions ---
def load_raster_data(raster_dir, fault_shp_path):
    print("Loading data...")
    raster_files = sorted(glob.glob(os.path.join(raster_dir, "N_*.tif"))) + \
                   sorted(glob.glob(os.path.join(raster_dir, "R*.tif")))
    
    min_h, min_w = float('inf'), float('inf')
    first_meta = None
    for f in raster_files:
        with rasterio.open(f) as src:
            if not first_meta: first_meta = src.profile
            min_h, min_w = min(min_h, src.height), min(min_w, src.width)
    
    meta = first_meta.copy()
    meta.update(height=min_h, width=min_w, count=IN_CHANNELS, dtype='float32')

    stacked = np.zeros((IN_CHANNELS, min_h, min_w), dtype=np.float32)
    for i, f in enumerate(raster_files[:12]):
        with rasterio.open(f) as src:
            stacked[i] = src.read(1, window=rasterio.windows.Window(0,0,min_w,min_h))
    
    try:
        f_ds = ogr.Open(fault_shp_path)
        t_ds = gdal.GetDriverByName('MEM').Create('', min_w, min_h, 1, gdal.GDT_Byte)
        t_ds.SetGeoTransform(meta['transform'].to_gdal())
        t_ds.SetProjection(meta['crs'].to_wkt())
        gdal.RasterizeLayer(t_ds, [1], f_ds.GetLayer(), burn_values=[1])
        stacked[12] = t_ds.GetRasterBand(1).ReadAsArray()
    except: print("Warning: Faults not loaded.")

    return np.nan_to_num(stacked), meta

def create_mine_mask(shp, meta):
    try:
        ds = ogr.Open(shp)
        t_ds = gdal.GetDriverByName('MEM').Create('', meta['width'], meta['height'], 1, gdal.GDT_Byte)
        t_ds.SetGeoTransform(meta['transform'].to_gdal())
        t_ds.SetProjection(meta['crs'].to_wkt())
        gdal.RasterizeLayer(t_ds, [1], ds.GetLayer(), burn_values=[1])
        return t_ds.GetRasterBand(1).ReadAsArray().astype(bool)
    except: return np.zeros((meta['height'], meta['width']), dtype=bool)

def normalize_data(data, mask):
    C, H, W = data.shape
    flat = data.reshape(C, -1).T
    scaler = MinMaxScaler()
    norm = flat[~mask.flatten()]
    scaler.fit(norm if len(norm)>0 else flat)
    return scaler.transform(flat).T.reshape(C, H, W).astype(np.float32)

def create_patch_datasets(data, mask):
    C, H, W = data.shape
    train_p, all_p, coords = [], [], []
    for y in range(0, H-PATCH_SIZE+1, STRIDE):
        for x in range(0, W-PATCH_SIZE+1, STRIDE):
            p = data[:, y:y+PATCH_SIZE, x:x+PATCH_SIZE]
            m = mask[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
            all_p.append(p); coords.append((y,x))
            if np.sum(m)==0 and np.std(p)>0.001: train_p.append(p)
    
    train_t = torch.from_numpy(np.array(train_p))
    all_t = torch.from_numpy(np.array(all_p))
    return TensorDataset(train_t, train_t), TensorDataset(all_t, all_t), coords

def save_heatmap(heatmap, meta, path):
    meta['count']=1; meta['dtype']='float32'; meta['nodata']=0.0
    with rasterio.open(path, 'w', **meta) as dst: dst.write(heatmap, 1)

def save_results_and_images(model, loader, device, metrics_path, image_path, model_name):
    model.eval()
    mse_accum = 0
    good_inputs = []
    with torch.no_grad():
        for data, _ in loader:
            data = data.to(device)
            recon, _ = model(data)
            mse_accum += nn.MSELoss()(recon, data).item()
            for i in range(len(data)):
                if len(good_inputs) < 5 and data[i].std() > 0.05: good_inputs.append(data[i].unsqueeze(0))
            if len(good_inputs) >= 5: break
            
    if not good_inputs: good_inputs = [data[:5]]
    batch = torch.cat(good_inputs).to(device)
    recon, _ = model(batch)
    inputs = batch.cpu().numpy()
    outputs = recon.detach().cpu().numpy()
    
    plt.figure(figsize=(10, 4))
    for i in range(len(inputs)):
        plt.subplot(2, 5, i+1); plt.imshow(inputs[i][0], cmap='viridis'); plt.axis('off')
        plt.subplot(2, 5, i+6); plt.imshow(outputs[i][0], cmap='viridis'); plt.axis('off')
    plt.savefig(image_path); plt.close()
    with open(metrics_path, 'w') as f: json.dump({"model": model_name, "mse": mse_accum/len(loader)}, f)

# --- Main ---
def main():
    data, meta = load_raster_data(RASTER_DIR, FAULT_SHP)
    mask = create_mine_mask(MINE_SHP, meta)
    scaled = normalize_data(data, mask)
    train_ds, all_ds, coords = create_patch_datasets(scaled, mask)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    all_loader = DataLoader(all_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    model = MemAE().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()
    entropy_loss_weight = 0.0002 
    
    print("--- Training MemAE (SOTA) ---")
    model.train()
    for ep in range(EPOCHS):
        tl = 0
        for x, _ in tqdm(train_loader, desc=f"Ep {ep+1}"):
            x = x.to(DEVICE)
            optimizer.zero_grad()
            recon, att = model(x)
            recon_loss = criterion(recon, x)
            entropy_loss = -torch.mean(torch.sum(att * torch.log(att + 1e-12), dim=1))
            loss = recon_loss + (entropy_loss_weight * entropy_loss)
            
            loss.backward()
            optimizer.step()
            tl += loss.item()
        print(f"Loss: {tl/len(train_loader):.6f}")
        
    save_results_and_images(model, all_loader, DEVICE, "results_memae.json", "comparison_memae.png", "MemAE")

    print("--- Generating Heatmap ---")
    model.eval()
    hm = np.zeros((meta['height'], meta['width']), dtype=np.float32)
    cnt = np.zeros_like(hm, dtype=np.int32)
    
    with torch.no_grad():
        for i, (x, _) in enumerate(tqdm(all_loader)):
            x = x.to(DEVICE)
            recon, _ = model(x)
            err = (x - recon).pow(2).mean(dim=(1,2,3)).cpu().numpy()
            
            start = i * BATCH_SIZE
            for j in range(len(err)):
                y, cx = coords[start+j]
                hm[y:y+PATCH_SIZE, cx:cx+PATCH_SIZE] += err[j]
                cnt[y:y+PATCH_SIZE, cx:cx+PATCH_SIZE] += 1
                
    final_map = hm / np.maximum(cnt, 1)
    final_map = gaussian_filter(final_map, sigma=1.0)
    save_heatmap(final_map, meta, OUTPUT_HEATMAP)
    print("Done. Check 'anomaly_heatmap_memae.tif'")

if __name__ == "__main__":
    main()
