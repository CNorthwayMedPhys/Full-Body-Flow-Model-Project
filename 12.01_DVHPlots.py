# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 11:51:55 2026

@author: Cassidy.Northway
"""

"""
Plots I want:
    For 1 FX: DVH circ and static, all modalities -> DONE
    For 6 FX: DVH circ and static, all modalities _> DONE
    For 6 FX: DVH from TPS, PTV, lungs and vessels (VOI)
"""

import matplotlib.pyplot as plt
import pydicom
import os
import pandas as pd
import seaborn as sns
from dicompylercore import dvh
from matplotlib.lines import Line2D

plt.style.use('ggplot')
sns.set_palette('colorblind')
palette = sns.color_palette("colorblind", n_colors=6)
palette.pop(3)
cd = os.getcwd()

#%%Load in the dataframes

df = pd.read_pickle('DoseResultsDataFrame.pkl')
df_sum = pd.read_pickle("SummedDoseResultsDataFrame.pkl")
#%%Load in structure set names for Co-60
rs_path = os.path.join(cd,"EclipseExports\\RS.CN_XCAT.Full_AP.dcm")
rs =  pydicom.dcmread(rs_path)
Co60_names = {}
st = ["TorsoWOLungs","Lungs","VOI"]
for roi in rs.StructureSetROISequence:
    if  roi.ROIName in st:
        Co60_names[roi.ROINumber] = roi.ROIName
#Overwrite Co60 Names
Co60_names[3] = "Vessels"  
Co60_names[40] = "PTV"  
#%%Load in structure set names for VMAT
rs_path = os.path.join(cd,"EclipseExports\\RS.CN_XCAT.FullAP_cHU.dcm")
rs =  pydicom.dcmread(rs_path)
VMAT_names = {}
st = ["PTV","Lungs","VOI"]
for roi in rs.StructureSetROISequence:
    if  roi.ROIName in st:
        VMAT_names[roi.ROINumber] = roi.ROIName
#Overwrite VMAT Names
VMAT_names[2] = "Vessels"   
#%%Load in structure set names for TMI
rs_path = os.path.join(cd,"EclipseExports\\RS.CN_XCAT.FullAP_cHU_TMI.dcm")
rs =  pydicom.dcmread(rs_path)
TMI_names = {}
st = ["Lungs","V_oi","PTV","PTV_BoneLymph"]
for roi in rs.StructureSetROISequence:
    if  roi.ROIName in st:
        TMI_names[roi.ROINumber] = roi.ROIName
#Overwrite TMI Names
TMI_names[2] = "Vessels"
TMI_names[84] = "PTV" 
#note 84 = TMLI PTV and 60 = TMI PTV     
#%% Plot all modalities for one frac

fig, ax = plt.subplots(figsize=(10, 5))
word = df.sort_values('Dose')['Modality'].unique().tolist()
modality = ["Stationary Co-60","Swept Co-60", "VMAT", "TMI","TMLI"]
for i, word in enumerate(modality):
    subset = df[df['Modality'] == word]
    circ_subset = subset[subset["Motion"] == "Circulating"]
    static_subset = subset[subset["Motion"] == "Static"]
    sns.ecdfplot(data=circ_subset["Dose"], complementary = True, stat= "percent",
                 label = word + " Circulating BVs",
                 color = palette[i])
    sns.ecdfplot(data=static_subset["Dose"], complementary = True, stat= "percent",
                 label = word + " Static BVs",
                 color = palette[i],
                 linestyle = '--')
handles, labels = ax.get_legend_handles_labels()
order = [0,2,4,6,8,1,3,5,7,9]
ax.set_xlabel("Dose (Gy)", fontsize=15)
ax.set_ylabel("Percent Volume (%)", fontsize=15)
ax.set_title("Dose to Blood after 1 Fx", fontsize=18)
ax.set_ylim((0,101))
ax.set_xlim((0,5))
    
plt.legend([handles[i] for i in order], [labels[i] for i in order])   
plt.show()
    
#%% Plot all modalities for six frac

fig, ax = plt.subplots(figsize=(10, 5))
word = df.sort_values('Dose')['Modality'].unique().tolist()
modality = ["Stationary Co-60","Swept Co-60", "VMAT", "TMI","TMLI"]
for i, word in enumerate(modality):
    subset = df_sum[df_sum['Modality'] == word]
    circ_subset = subset[subset["Motion"] == "Circulating"]
    static_subset = subset[subset["Motion"] == "Static"]
    sns.ecdfplot(data=circ_subset["Dose"], complementary = True, stat= "percent",
                 label = word + " Circulating BVs",
                 color = palette[i])
    sns.ecdfplot(data=static_subset["Dose"], complementary = True, stat= "percent",
                 label = word + " Static BVs",
                 color = palette[i],
                 linestyle = '--')
handles, labels = ax.get_legend_handles_labels()
order = [0,2,4,6,8,1,3,5,7,9]

ax.set_xlabel("Dose (Gy)", fontsize=15)
ax.set_ylabel("Percent Volume (%)", fontsize=15)
ax.set_title("Dose to Blood after 6 Fx", fontsize=18)
ax.set_ylim((0,101))
ax.set_xlim((0,20))
    
plt.legend([handles[i] for i in order], [labels[i] for i in order])   
plt.show()


#%% Plot data from TPS  
fig, ax = plt.subplots(figsize=(10, 5))

lineStyles = [":","--","solid"]
i = 0
#Static  Co60
Static_path = os.path.join(cd,"EclipseExports\\RD.CN_XCAT.Static.dcm")
ds = pydicom.dcmread(Static_path)

if "DVHSequence" in ds:
    for item in ds.DVHSequence:
        # Extract the ROI number referenced by this DVH curve
        roi_num = item.DVHReferencedROISequence[0].ReferencedROINumber
        
        if roi_num in Co60_names.keys():
            # Parse the DVH using dicompyler-core
            roi_dvh = dvh.DVH.from_dicom_dvh(ds, roi_num)
            # Plot cumulative volume (%) vs dose (Gy)
            ax.plot(roi_dvh.bins[:-1] * 6, roi_dvh.relative_volume.counts, label=Co60_names[roi_num], color=palette[0],
                    linestyle = lineStyles[i])
            i += 1
           
#Swept Co60
Swept_path = os.path.join(cd,"EclipseExports\\RD.CN_XCAT.Sweep.dcm")
ds = pydicom.dcmread(Swept_path)
i = 0
if "DVHSequence" in ds:
    for item in ds.DVHSequence:
        # Extract the ROI number referenced by this DVH curve
        roi_num = item.DVHReferencedROISequence[0].ReferencedROINumber
        if roi_num in Co60_names.keys():
            # Parse the DVH using dicompyler-core
            roi_dvh = dvh.DVH.from_dicom_dvh(ds, roi_num)
            # Plot cumulative volume (%) vs dose (Gy)
            ax.plot(roi_dvh.bins[:-1] * 6, roi_dvh.relative_volume.counts, label=Co60_names[roi_num], color=palette[1],
                    linestyle = lineStyles[i])       
            i += 1
#VMAT 
VMAT_path = os.path.join(cd,"EclipseExports\\RD.CN_XCAT.VMAT.dcm")
ds = pydicom.dcmread(VMAT_path)
i = 0
if "DVHSequence" in ds:
    for item in ds.DVHSequence:
        # Extract the ROI number referenced by this DVH curve
        roi_num = item.DVHReferencedROISequence[0].ReferencedROINumber
        if roi_num in VMAT_names.keys():
            # Parse the DVH using dicompyler-core
            roi_dvh = dvh.DVH.from_dicom_dvh(ds, roi_num)
            
            # Plot cumulative volume (%) vs dose (Gy)
            ax.plot(roi_dvh.bins[:-1], roi_dvh.relative_volume.counts, label=VMAT_names[roi_num],color=palette[2],
                    linestyle = lineStyles[i])
            i += 1
#TMI
TMI_path = os.path.join(cd,"EclipseExports\\RD.CN_XCAT.TMI.dcm")
ds = pydicom.dcmread(TMI_path)
i = 0
if "DVHSequence" in ds:
    for item in ds.DVHSequence:
        # Extract the ROI number referenced by this DVH curve
        roi_num = item.DVHReferencedROISequence[0].ReferencedROINumber
        if roi_num in TMI_names.keys() and roi_num != 84 :
            # Parse the DVH using dicompyler-core
            roi_dvh = dvh.DVH.from_dicom_dvh(ds, roi_num)
            
            # Plot cumulative volume (%) vs dose (Gy)
            ax.plot(roi_dvh.bins[:-1], roi_dvh.relative_volume.counts, label=TMI_names[roi_num], color=palette[3],
                    linestyle = lineStyles[i])
            i += 1
#TMLI
TMLI_path = os.path.join(cd,"EclipseExports\\RD.CN_XCAT.TMLI.dcm")
ds = pydicom.dcmread(TMLI_path)
i = 0
if "DVHSequence" in ds:
    for item in ds.DVHSequence:
        # Extract the ROI number referenced by this DVH curve
        roi_num = item.DVHReferencedROISequence[0].ReferencedROINumber
        if roi_num in TMI_names.keys() and roi_num != 60 :
            # Parse the DVH using dicompyler-core
            roi_dvh = dvh.DVH.from_dicom_dvh(ds, roi_num)
            
            # Plot cumulative volume (%) vs dose (Gy)
            ax.plot(roi_dvh.bins[:-1], roi_dvh.relative_volume.counts, label=TMI_names[roi_num], color=palette[4],
                    linestyle = lineStyles[i])            
            i += 1
ax.set_xlabel("Dose (Gy)")
ax.set_ylabel("Volume (%)")
ax.set_xlim((0,20))
ax.set_ylim((0,101))
ax.set_title("Dose-Volume Histograms")

legend_elements = [   
    Line2D([0], [0], color=palette[0], label="Stationary Co-60"),
    Line2D([0], [0], color=palette[1], label="Swept Co-60"),
    Line2D([0], [0], color=palette[2], label="VMAT"),
    Line2D([0], [0], color=palette[3], label="TMI"),
    Line2D([0], [0], color=palette[4], label="TMLI"),
    Line2D([0], [0], color= 'grey', linestyle = 'solid' , label="PTV"),
    Line2D([0], [0], color= 'grey', linestyle = 'dotted' ,label="Vessels"),
    Line2D([0], [0], color= 'grey',linestyle = 'dashed' , label="Lungs"),
           
]


ax.legend(handles=legend_elements)
ax.grid(True)
plt.show()
