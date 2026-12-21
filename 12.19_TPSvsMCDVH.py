# -*- coding: utf-8 -*-
"""
Created on Sat Dec 19 13:05:10 2026

@author: Cassidy.Northway
"""
import numpy as np
import pydicom
from matplotlib.path import Path
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.interpolate import make_interp_spline
import pandas as pd
from scipy.ndimage import gaussian_filter1d
plt.style.use('ggplot')
#%%
def compute_dvh(rs_path, rd_MC, rd_TPS):
    # 1. Load DICOM files
    rs = pydicom.dcmread(rs_path)
    #MC = pydicom.dcmread(rd_MC)
    TPS = pydicom.dcmread(rd_TPS)

    line = ["-","--"]
    i = 0

    fig, ax = plt.subplots(figsize=(12, 6))
    
    
    filepath = os.path.join(cd,'VMAT_Files\\3DDoseData\\DVHforMUvsTPS.csv')
    df = pd.read_csv(filepath)
    for compartment in plotnames: 
        columns = [col for col in df.columns if compartment in col]
        doseData = df[columns[0]].to_numpy() * 6
        volumeData = df[columns[1]].to_numpy()
        x =doseData[0:30]
        y = volumeData[0:30]
        
        x_resampled = np.linspace(x.min(), x.max(), 500)
        y_resampled = np.interp(x_resampled, x, y)
        y_gaussian = gaussian_filter1d(y_resampled, sigma=5)

  
        ax.plot(x_resampled, y_gaussian , label = compartment+" MC", color = "0", linestyle = line[i])
        
        i+=1
        
        
            

    # # 2. Extract and scale the 3D dose grid (in Gy)
    # # RD pixel_array shape is typically (Z, Y, X)
    # RD = MC   
    # dose_grid = RD.pixel_array * float(RD.DoseGridScaling)

    
    # # 3. Extract spatial coordinates of the dose grid (in mm)
    # x0, y0, z0 = [float(val) for val in RD.ImagePositionPatient]
    # dx, dy = [float(val) for val in RD.PixelSpacing]
    
    # # GridFrameOffsetVector gives the z-offsets relative to z0
    # z_coords = np.array([z0 + float(offset) for offset in RD.GridFrameOffsetVector])

    # # Create 2D meshgrid for X and Y voxel centers
    # rows, cols = dose_grid.shape[1], dose_grid.shape[2]
    # x_coords = x0 + np.arange(cols) * dx
    # y_coords = y0 + np.arange(rows) * dy
    # xv, yv = np.meshgrid(x_coords, y_coords)
    # # Flatten points for fast polygon inclusion testing
    # grid_points = np.vstack((xv.ravel(), yv.ravel())).T

    # # 4. Map ROI numbers to ROI names
    # roi_names = {
    # roi.ROINumber: roi.ROIName for roi in rs.StructureSetROISequence
    # }

    # # 5. Iterate through each structure's contours
    # for roi_contour in rs.ROIContourSequence:
    #     roi_num = roi_contour.ReferencedROINumber
    #     name = roi_names.get(roi_num, f"ROI_{roi_num}")

    #     if not hasattr(roi_contour, "ContourSequence"):
    #         continue
    #     if name in plotnames:
    #         # Create a 3D boolean mask matching the dose_grid shape
    #         mask_3d = np.zeros_like(dose_grid, dtype=bool)

    #         for contour in roi_contour.ContourSequence:
    #             # ContourData is a flat list: [x1, y1, z1, x2, y2, z2, ...]
    #             pts = np.array(contour.ContourData).reshape(-1, 3)
    #             contour_z = pts[0, 2]

    #             # Find the closest Z-slice index in the dose grid
    #             z_idx = np.argmin(np.abs(z_coords - contour_z))

    #             # Skip if the contour slice doesn't align closely with the dose grid
    #             if np.abs(z_coords[z_idx] - contour_z) > 1.5:  # 1.5 mm tolerance
    #                 continue

    #             # Create a 2D polygon and find which dose grid voxels fall inside
    #             poly_path = Path(pts[:, :2])
    #             slice_mask = poly_path.contains_points(grid_points).reshape(rows, cols)

    #             # XOR handles both filled contours and inner holes (e.g., ring structures)
    #             mask_3d[z_idx] ^= slice_mask

    #         # 6. Extract dose values inside the mask and compute statistics
    #         roi_doses = dose_grid[mask_3d]
  
    #         sns.ecdfplot(data= roi_doses,ax=ax, complementary = True, stat= "percent",
    #           label = name+" MC", color = "0", linestyle = line[i])
    #         i += 1
    RD = TPS   
    dose_grid = RD.pixel_array * float(RD.DoseGridScaling)
    i = 0
    
    # 3. Extract spatial coordinates of the dose grid (in mm)
    x0, y0, z0 = [float(val) for val in RD.ImagePositionPatient]
    dx, dy = [float(val) for val in RD.PixelSpacing]
    
    # GridFrameOffsetVector gives the z-offsets relative to z0
    z_coords = np.array([z0 + float(offset) for offset in RD.GridFrameOffsetVector])

    # Create 2D meshgrid for X and Y voxel centers
    rows, cols = dose_grid.shape[1], dose_grid.shape[2]
    x_coords = x0 + np.arange(cols) * dx
    y_coords = y0 + np.arange(rows) * dy
    xv, yv = np.meshgrid(x_coords, y_coords)
    # Flatten points for fast polygon inclusion testing
    grid_points = np.vstack((xv.ravel(), yv.ravel())).T

    # 4. Map ROI numbers to ROI names
    roi_names = {
    roi.ROINumber: roi.ROIName for roi in rs.StructureSetROISequence
    }

    # 5. Iterate through each structure's contours
    for roi_contour in rs.ROIContourSequence:
        roi_num = roi_contour.ReferencedROINumber
        name = roi_names.get(roi_num, f"ROI_{roi_num}")

        if not hasattr(roi_contour, "ContourSequence"):
            continue
        if name in plotnames:
            # Create a 3D boolean mask matching the dose_grid shape
            mask_3d = np.zeros_like(dose_grid, dtype=bool)

            for contour in roi_contour.ContourSequence:
                # ContourData is a flat list: [x1, y1, z1, x2, y2, z2, ...]
                pts = np.array(contour.ContourData).reshape(-1, 3)
                contour_z = pts[0, 2]

                # Find the closest Z-slice index in the dose grid
                z_idx = np.argmin(np.abs(z_coords - contour_z))

                # Skip if the contour slice doesn't align closely with the dose grid
                if np.abs(z_coords[z_idx] - contour_z) > 1.5:  # 1.5 mm tolerance
                    continue

                # Create a 2D polygon and find which dose grid voxels fall inside
                poly_path = Path(pts[:, :2])
                slice_mask = poly_path.contains_points(grid_points).reshape(rows, cols)

                # XOR handles both filled contours and inner holes (e.g., ring structures)
                mask_3d[z_idx] ^= slice_mask

            # 6. Extract dose values inside the mask and compute statistics
            roi_doses = dose_grid[mask_3d]
  
            sns.ecdfplot(data= roi_doses,ax=ax, complementary = True, stat= "percent",
              label = name+" TPS", color ="0.4", linestyle = line[i])
            i += 1
            
    ax.legend()
    ax.set_xlabel("Dose (Gy)")
    ax.set_ylabel("Relative Volume (%)")
    ax.set_title("POP VMAT TBI")
    ax.set_xlim((0,16))
    handles,leg= ax.get_legend_handles_labels()

# Reorder handles [1, 0] and assign matching new labels
    ax.legend(
        handles=[handles[0], handles[2],handles[1], handles[3]], 
        labels=["Body - MC", "Body - TPS", "PTV - MC", "PTV - TPS"],
        loc="lower left", fontsize=14
        
)
    

#%%

cd = os.getcwd()
rd_MC = os.path.join(cd,"MCDoseFiles\\allVMAT\\RD_VCCN_XCAT_plan05_MCDyna.dcm")
rd_TPS = os.path.join(cd,"MCDoseFiles\\VMAT\\RD.CN_XCAT.TBI_all600.dcm")
rs_path = os.path.join(cd,"MCDoseFiles\\VMAT\\RS.CN_XCAT.FullAP_cHU.dcm")

plotnames = ["BODY","PTV"]
compute_dvh(rs_path, rd_MC,rd_TPS)
