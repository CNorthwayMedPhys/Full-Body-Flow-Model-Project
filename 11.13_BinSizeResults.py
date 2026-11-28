# -*- coding: utf-8 -*-
"""
Created on Thu Jan  8 13:29:53 2026

@author: cbnor
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from scipy import stats
#%%

binSizeArray = [0.025,0.05,0.075,0.1,0.25,0.5,0.75,1]
filename = "allVMAT_binSize.npy"

cd = os.getcwd()

results = np.load(os.path.join(cd,filename))
mean = results[:,0]
std = results[:,1]

upper = mean + std
lower = mean - std
plt.plot(binSizeArray, mean, color='blue', linewidth=2, label='Mean Dose to Blood')
plt.fill_between(
    binSizeArray,
    lower,
    upper,
    color='blue',
    alpha=0.2,
    label='Error Band',
)
#plt.gca().invert_yaxis() 
plt.ylabel('Mean Dose to Blood')
plt.xlabel('Bin Size')
#plt.xscale('log')
plt.show()



#mean= mean[mean != 0]
#std = std[std!=0]

#resMean = stats.spearmanr(mean,BVnum)
#resStd = stats.spearmanr(std,BVnum)

#%%
filename = "Co60Sweeping_binSize.npy"

cd = os.getcwd()

results = np.load(os.path.join(cd,filename))
mean = results[:,0]
std = results[:,1]
binSizeArray = [0.002,0.025,0.05,0.075,0.1,0.25,0.5,0.75]#,1]
upper = mean + std
lower = mean - std
plt.plot(binSizeArray, mean, color='blue', linewidth=2, label='Mean Dose to Blood')
plt.fill_between(
    binSizeArray,
    lower,
    upper,
    color='blue',
    alpha=0.2,
    label='Error Band',
)

plt.ylabel('Mean Dose to Blood')
plt.xlabel('Bin Size')
#plt.xscale('log')
plt.show()