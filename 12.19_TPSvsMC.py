# -*- coding: utf-8 -*-
"""
Created on Sat Dec 19 13:05:10 2026

@author: Cassidy.Northway
"""
import numpy as np
import pydicom
from matplotlib.path import Path
import os

#%%
def compute_dose_stats(rs_path, rd_path):
  # 1. Load DICOM files
  rs = pydicom.dcmread(rs_path)
  rd = pydicom.dcmread(rd_path)

  # 2. Extract and scale the 3D dose grid (in Gy)
  # RD pixel_array shape is typically (Z, Y, X)
  dose_grid = rd.pixel_array * float(rd.DoseGridScaling)

  # 3. Extract spatial coordinates of the dose grid (in mm)
  x0, y0, z0 = [float(val) for val in rd.ImagePositionPatient]
  dx, dy = [float(val) for val in rd.PixelSpacing]
  # GridFrameOffsetVector gives the z-offsets relative to z0
  z_coords = np.array([z0 + float(offset) for offset in rd.GridFrameOffsetVector])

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

  results = {}

  # 5. Iterate through each structure's contours
  for roi_contour in rs.ROIContourSequence:
    roi_num = roi_contour.ReferencedROINumber
    name = roi_names.get(roi_num, f"ROI_{roi_num}")

    if not hasattr(roi_contour, "ContourSequence"):
      continue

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
    
    # Threshold is 95% of the prescription dose
    threshold_dose = 0.95 * 12
   
    # Count voxels meeting or exceeding the threshold
    voxels_above_95 = np.sum(roi_doses >= threshold_dose)
   
    # Relative V95 (%)
    v95_percent = (voxels_above_95 / roi_doses.size) * 100.0

    if roi_doses.size > 0:
      results[name] = {
          "Min (Gy)": np.min(roi_doses),
          "Max (Gy)": np.max(roi_doses),
          "Mean (Gy)": np.mean(roi_doses),
          "V95": v95_percent,
          "Voxels": roi_doses.size,
      }
    else:
      results[name] = "No overlapping dose voxels found"

  return results

#%%

cd = os.getcwd()
rd_MC = os.path.join(cd,"MCDoseFiles\\VMAT\\RD_VCCN_XCAT_plan02_MCDyna.dcm")
rd_TPS = os.path.join(cd,"MCDoseFiles\\VMAT\\RD.CN_XCAT.TBI_all600.dcm")
rs_path = os.path.join(cd,"MCDoseFiles\\VMAT\\RS.CN_XCAT.FullAP_cHU.dcm")

results_TPS = compute_dose_stats(rs_path, rd_TPS)
results_MC = compute_dose_stats(rs_path, rd_MC)