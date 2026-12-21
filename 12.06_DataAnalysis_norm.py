# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 11:50:37 2026

@author: Cassidy.Northway
"""

import numpy as np
import pandas as pd
from datetime import datetime

now = datetime.now()
#%%
def calculate_HI(data):
    x = np.sort(data)                           # X-axis values sorted
    y = np.arange(1, len(data) + 1) / len(data) # Y-axis proportions (0 to 1)
    y = np.flip(y)
    i2 = np.where(y==0.02)[0]
    i98 = np.where(y==0.98)[0]
    i50 = np.where(y == 0.5)[0]
    HI = (x[i2]-x[i98])/x[i50]
    return HI[0]

#%%Load in the dataframes

df = pd.read_pickle('DoseResultsDataFrame.pkl')
df_sum = pd.read_pickle("SummedDoseResultsDataFrame.pkl")

#%% I want to write results into a text file instead printing into the terminal

Modality = ["Stationary Co-60","Swept Co-60", "VMAT", "allVMAT", "TMI","TMLI"]#, "lowDRVMAT"]
Movement = ["Circulating", "Static"]
Fracs = ["Fraction 1", "Fraction 2", "Fraction 3", "Fraction 4", "Fraction 5", "Fraction 6"]

with open("DataAnalysisResults_Norm.txt", "w", encoding="utf-8") as f:
    f.write(f"{now}\n")
    
    for i, modality in enumerate(Modality):
        for j, movement in enumerate(Movement):
            f.write(f"For modality: {modality} with BVs {movement}\n")
            for k, frac in enumerate(Fracs):
                f.write(f"for {frac}\n")
                subset = df[df["Modality"]==modality]
                subset = subset[subset["Motion"]==movement]
                subset = subset[subset["Fraction"]==frac]
                doseData = subset["Dose"].to_numpy()
                if modality == "Swept Co-60":
                    rx = 2.32
                else:
                    rx = 2
                doseData = subset["Dose"].to_numpy() * 100 / rx   
                f.write(f" Mean \u00b1 std = {np.mean(doseData):.2f} \u00b1 {np.std(doseData):.2f} \n")
                f.write(f" HI = {calculate_HI(doseData):.2f}\n")
                f.write(f" D95 = {np.percentile(doseData,5):.2f}\n")
            sum_subset = df_sum[df_sum["Modality"]==modality]
            sum_subset = sum_subset[sum_subset["Motion"]==movement]
            doseData = sum_subset["Dose"].to_numpy() * 100 /( rx *6)
            f.write("for SUMMED Fraction \n")
            f.write(f" Mean \u00b1 std = {np.mean(doseData):.2f} \u00b1 {np.std(doseData):.2f} \n")
            f.write(f" HI = {calculate_HI(doseData):.2f}\n")
            f.write(f" D95 = {np.percentile(doseData,5):.2f}\n")
    
    
    