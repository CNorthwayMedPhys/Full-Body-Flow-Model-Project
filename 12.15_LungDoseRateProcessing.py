# -*- coding: utf-8 -*-
"""
Created on Wed Oct  8 16:07:20 2025

@author: Cassidy.Northway
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#%% FCN: Convert MU Index to Time
def MU2Time(MUarray,key):
    timeArray = np.zeros_like(MUarray)
    keyTime = key[2,:]
    keyMU = key[1,:]
    for i in range(len(MUarray)):
        MU = MUarray[i]
        time = np.interp(MU, keyMU, keyTime)
        timeArray[i] = time
        
    return(timeArray)


#%%Files names and manual data 

cd = os.getcwd()

fileName = "lowDRVMAT27DoseRateCP.npy"
DoseArray = np.load(fileName) 


cd = os.getcwd()
excelfile = os.path.join(cd,'lowDRVMAT_Files\\FieldTime Calcs.xlsx' )
all_sheets = pd.read_excel(excelfile,sheet_name=None)
for iso in ["Chest"]:
    keys = [key for key in all_sheets if iso in key] 
    OutputRate = []
    time = []
    MU = [] 

    for key in keys:
        sheet = all_sheets[key]
        OutputRateseries = sheet.loc[:,'Dose Rate [MU/min]']
        OutputRate = np.append(OutputRate,OutputRateseries)
        #MU_per_field = np.append(MU_per_field,MU_per_fieldseries.to_numpy())
        MUseries = sheet.loc[:,'MU']
        MU= np.append(MU,MUseries.to_numpy())
        timeseries = sheet.loc[:,'Time (s)']
        time = np.append(time, timeseries.to_numpy())



# time = np.nan_to_num(time, nan = 0)
MU = np.nan_to_num(MU, nan = 0)
# # idx = np.where(time == 0)
# # time = np.delete(time,idx)
# # MU = np.delete(MU,idx)

#Sum dose array per control point, compute control points scaled
MUsum =np.cumsum(MU)
scaledMU = np.round((MUsum - MUsum.min()) / (MUsum.max() - MUsum.min()), decimals = 4)

SummedDose = np.zeros(len(scaledMU))
tempDoseArray = DoseArray
for i in range(1,len(scaledMU)):
    MUi = scaledMU[i]
    idx  = np.where(tempDoseArray[0,:] <= MUi)
    SummedDose[i] = np.sum(tempDoseArray[1,idx])
    tempDoseArray = np.delete(tempDoseArray, idx, axis = 1)

#Multiply
DR = SummedDose * OutputRate

# 
DRabs = DR * 100 * 6.6511073E13 * MU * 60 /time 
DRabs=np.nan_to_num(DRabs, nan = 0)
# # DRarrayAbs = DRarray * (MUarray *  6.6511073E13) * 100 * 60 

plt.plot(DRabs)
print(np.mean(DRabs))
print(np.mean(DRabs, axis=0, where=(DRabs != 0)))
# read = np.load(os.path.join(cd,'VMAT_Files\\4DDoseData\\Chest_Vessel.npy'))

