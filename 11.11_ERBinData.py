# -*- coding: utf-8 -*-
"""
Created on Wed Nov 11 17:14:20 2026

@author: Cassidy.Northway
"""
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
#%%

cd = os.getcwd()
isos =['Abdomen','Chest','Feet','Head','Knee','Pelvis']
compartment = "allVMAT_files\\CompartmentData"
compartmentnumbers = [0,1,2,3,4,5,6,7,8,9,10,12,15,18,19,20,21,22,23,24,25,26,27]
binwidths = [0.025,0.05,0.075,0.1,0.25,0.5,0.75,1]
for iso in isos:
    for compartmentnum in compartmentnumbers:
        eventRateSignal = np.load(os.path.join(cd,compartment,iso,str(compartmentnum,)+'EventTrace.npy'))
        correctedER = eventRateSignal[1,:]/0.025
        event_trace = np.concatenate(([eventRateSignal[0,:]], [correctedER]),axis=0)
        #plt.plot(eventRateSignal[0,:],correctedER)
        #plt.show()
        savefilename = os.path.join(cd,compartment,iso,str(compartmentnum) +'eventTrace'+str(0.002)+'.npy')
        np.save(savefilename,event_trace)
        for binWidth in binwidths:
            chunk = int(binWidth/0.002)
            testTime = eventRateSignal[0,::chunk]
            arr = eventRateSignal[1,:]
            chunk_sums =np.array( [sum(arr[i : i + chunk]) for i in range(0, len(arr),chunk)])
            #plt.plot(testTime, chunk_sums/binWidth)
            event_trace = np.concatenate(([testTime], [chunk_sums/binWidth]),axis=0)
            savefilename = os.path.join(cd,compartment,iso,str(compartmentnum) +'eventTrace'+str(binWidth)+'.npy')
            np.save(savefilename,event_trace)
