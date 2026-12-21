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

cd = os.getcwd()

fig, ax = plt.subplots(figsize=(12, 6))
plotnames = ["BODY","PTV","Torso"]    
line = ["-","--","-."]    
filepath = os.path.join(cd,'MCDoseFiles\\VMAT\\dvhMC.csv')
df = pd.read_csv(filepath)
i = 0
for compartment in plotnames: 
    columns = [col for col in df.columns if compartment in col]
    doseData = df[columns[0]].to_numpy()
    volumeData = df[columns[1]].to_numpy()
    ax.plot(doseData,volumeData , label = compartment+" MC", color = "0", linestyle = line[i])
    i+=1

filepath = os.path.join(cd,'MCDoseFiles\\VMAT\\dvhTPS.csv')
df = pd.read_csv(filepath)
i = 0
for compartment in plotnames: 
    columns = [col for col in df.columns if compartment in col]
    doseData = df[columns[0]].to_numpy()
    volumeData = df[columns[1]].to_numpy()
    ax.plot(doseData,volumeData , label = compartment+" TPS", color = "0.4", linestyle = line[i])
    i+=1


            
ax.legend()
ax.set_xlabel("Dose (Gy)")
ax.set_ylabel("Relative Volume (%)")
ax.set_title("POP VMAT TBI")
ax.set_xlim((0,16))
handles,leg= ax.get_legend_handles_labels()

# Reorder handles [1, 0] and assign matching new labels
ax.legend(
    handles=[handles[0], handles[3],handles[1], handles[4],handles[2], handles[5]], 
    labels=["Body - MC", "Body - TPS", "PTV - MC", "PTV - TPS","Torso - MC","Torso - TPS"],
    loc="lower left", fontsize=14
        
)
    

