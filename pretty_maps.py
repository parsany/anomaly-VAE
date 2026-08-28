import os
import glob
import numpy as np
import rasterio
import matplotlib.pyplot as plt

def convert_tif_to_png(tif_path):
    with rasterio.open(tif_path) as src:
        data = src.read(1)
        
        data_min = np.nanmin(data)
        data_max = np.nanmax(data)
        
        if data_max == data_min:
            print(f"Skipping {tif_path} (Data is constant/empty)")
            return

        norm_data = (data - data_min) / (data_max - data_min)
        
        plt.figure(figsize=(10, 10))
        plt.imshow(norm_data, cmap='jet')
        plt.colorbar(label="Anomaly Score")
        plt.title(f"Anomaly Heatmap: {os.path.basename(tif_path)}")
        plt.axis('off')
        
        output_name = tif_path.replace('.tif', '_COLOR.png')
        plt.savefig(output_name, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Generated: {output_name}")

if __name__ == "__main__":
    tif_files = glob.glob("./output/anomaly_heatmap_*.tif")
    
    if not tif_files:
        print("No .tif files found in ./output/")
    else:
        print(f"Found {len(tif_files)} maps. Converting...")
        for f in tif_files:
            convert_tif_to_png(f)