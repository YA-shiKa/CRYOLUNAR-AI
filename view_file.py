import os
import glob
import rasterio
import matplotlib.pyplot as plt
import numpy as np

# Define path to raw data
base_dir = "data/raw"
dfsars = glob.glob(os.path.join(base_dir, "dfsar/**/*.tif"), recursive=True)
dem_path = os.path.join(base_dir, "dem/MOON_LRO_NAC_DEM_89S210E_4mp.tif")

print(f"Found {len(dfsars)} DFSAR files to plot.")

# 1. Plot the LOLA DEM first
if os.path.exists(dem_path):
    with rasterio.open(dem_path) as src:
        # Downsample read (factor 10) so your RAM doesn't crash on massive files
        dem_data = src.read(1, out_shape=(1, src.height // 10, src.width // 10))
        dem_data = np.nan_to_num(dem_data, nan=np.nanmin(dem_data))
        
        plt.figure(figsize=(6, 5))
        plt.imshow(dem_data, cmap='terrain')
        plt.title("LOLA DEM (Base Elevation)")
        plt.colorbar(label="Elevation (m)")
        plt.show()

# 2. Plot all 14 DFSAR bands in a grid layout
fig, axes = plt.subplots(4, 4, figsize=(20, 20))
axes = axes.flatten()

for i, file_path in enumerate(dfsars):
    ax = axes[i]
    folder_name = os.path.basename(os.path.dirname(file_path))
    band_name = os.path.basename(file_path).split('_')[-5] # extracts evn, odd, cpr, etc.
    
    with rasterio.open(file_path) as src:
        # Downsample by factor of 10 for quick plotting rendering
        data = src.read(1, out_shape=(1, src.height // 10, src.width // 10))
        
        # Replace NaNs with 0 to see if data exists or is truly blank
        vis_data = np.nan_to_num(data, nan=0.0)
        
        # Apply a minor percentile stretch to bring out faint radar details
        vmin, vmax = np.percentile(vis_data, [2, 98])
        if vmin == vmax: # If completely uniform/blank
            vmin, vmax = 0, 1
            
        im = ax.imshow(vis_data, cmap='gray', vmin=vmin, vmax=vmax)
        ax.set_title(f"{folder_name} -> [{band_name}]", fontsize=10)
        ax.axis('off')

# Hide unused grid subplots if any remain
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.suptitle("CryoLunar AI — Global Dataset Visualizer", fontsize=16, y=1.02)
plt.show()