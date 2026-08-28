import rasterio

# Pick one of your output files
tif_path = "./output/anomaly_heatmap_cae.tif"

with rasterio.open(tif_path) as src:
    print(f"File: {tif_path}")
    print("-" * 30)
    print(f"Coordinate System (CRS): {src.crs}")
    print(f"Bounds (Left, Bottom, Right, Top): {src.bounds}")
    
    # Check if it has real coordinates
    if src.crs:
        print("SUCCESS: The file is Geo-Referenced.")
    else:
        print("ERROR: The file has no location data.")