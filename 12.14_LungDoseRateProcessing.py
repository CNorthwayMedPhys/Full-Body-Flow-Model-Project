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

fileName = "VMAT27DoseRateCP.npy"
DoseArray = np.load(fileName) 
RX = 1560

cd = os.getcwd()
excelfile = os.path.join(cd,'allVMAT_Files\\FieldTime Calcs.xlsx' )
all_sheets = pd.read_excel(excelfile,sheet_name=None)
for iso in ["Chest"]:
    keys = [key for key in all_sheets if iso in key] 
    MU = []
    time = []
    MU_per_field = [] 
    i = 0
    for key in keys:
        sheet = all_sheets[key]
        MUseries = sheet.loc[:,'Meterset Weight']
        MU_per_fieldseries = sheet.loc[:,'MU']
        MU_per_field = np.append(MU_per_field,MU_per_fieldseries.to_numpy())
        MU= np.append(MU,MUseries.to_numpy() + i)
        timeseries = sheet.loc[:,'Time (s)']
        time = np.append(time, timeseries.to_numpy())
        i += 1.0001  


time = np.nan_to_num(time, nan = 0)
MU = np.nan_to_num(MU_per_field, nan = 0)
# idx = np.where(time == 0)
# time = np.delete(time,idx)
# MU = np.delete(MU,idx)

#Sum dose array per control point, compute control points scaled
MUsum =np.cumsum(MU)
scaledMU = np.round((MUsum - MUsum.min()) / (MUsum.max() - MUsum.min()), decimals = 4)

SummedDose = np.zeros(len(scaledMU))
tempDoseArray = DoseArray
for i in range(1,len(scaledMU)):
    MUi = scaledMU[i]
    idx  = np.where(tempDoseArray[0,:] <= MUi)
    SummedDose[i] = np.sum(DoseArray[1,idx])
    tempDoseArray = np.delete(tempDoseArray, idx, axis = 1)
    
#Now I need the ratio of MU per time step within the control point

ratio = MU /time 
ratio = np.nan_to_num(ratio, nan = 0)

#Multiply
DR = SummedDose * ratio

#
DRabs = DR * 60 * 100 * MU * 6.6511073E13

# DRarrayAbs = DRarray * (MUarray *  6.6511073E13) * 100 * 60 
timePlot = np.cumsum(time)
plt.plot(timePlot,DRabs)

read = np.load(os.path.join(cd,'VMAT_Files\\4DDoseData\\Chest_Vessel.npy'))

