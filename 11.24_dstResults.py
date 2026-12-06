# -*- coding: utf-8 -*-
"""
Created on Thu Jan  8 13:29:53 2026

@author: cbnor
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from scipy import stats
plt.style.use('ggplot')
#%%
filename = "allVMAT_dstSize.npy"
filename2 = "allVMAT_dstSize_part2.npy"
filename3 = "allVMAT_dstSize_part3.npy"
cd = os.getcwd()

results = np.load(os.path.join(cd,filename))
results2 = np.load(os.path.join(cd,filename2))
results3 = np.load(os.path.join(cd,filename3))


results =results[:12,:]
results2 =results2[12:38,:]
results3 =results3[38:,:]
results= np.append(results,results2,axis=0)
results= np.append(results,results3,axis=0)
mean = results[:,0]
std = results[:,1]
dstArray =np.round(np.linspace(0.025,1,num=40,endpoint=True), decimals=3)
dstArray = dstArray[::-1]
upper = mean + std
lower = mean - std
plt.plot(dstArray, mean, color='blue', linewidth=2, label='Mean Dose to Blood')
plt.fill_between(
    dstArray,
    lower,
    upper,
    color='blue',
    alpha=0.2,
    label='Error Band',
)
plt.gca().invert_yaxis() 
plt.ylabel('Mean Dose to Blood')
plt.xlabel('Dose Sampling Time Step Size')
plt.show()

#res_ind = stats.ttest_ind(group_a, group_b, equal_var=False)

#mean= mean[mean != 0]
#std = std[std!=0]

resMean = stats.spearmanr(mean,dstArray)
resStd = stats.spearmanr(std,dstArray)

#%%
filename = "Co60Sweeping_dstSize.npy"
filename2 ="Co60Sweeping_dstSize_part2.npy"
filename3 = "Co60Sweeping_dstSize_correction.npy"

filename4 = "dstResultsLarge.npy"
cd = os.getcwd()

results = np.load(os.path.join(cd,filename))
results2 = np.load(os.path.join(cd,filename2))
results3= np.load(os.path.join(cd,filename3))
results4 = np.load(os.path.join(cd,filename4))
results =results[:22,:]
results2 =results2[22:,:]

results= np.append(results,results2,axis=0)
dstArray = np.round(np.linspace(0.002,1,num=40,endpoint=True), decimals=3)
dstArray = dstArray[::-1]
def round_to_even(n):
    return round(n / 2, 3) * 2

for i in range(40):
    if results3[i,1] > 0:
        results[i,:] = results3[i,:]
        dstArray[i] = round_to_even(dstArray[i])
        
mean = results[:,0]
std = results[:,1]
resMean = stats.spearmanr(mean,dstArray)
resStd = stats.spearmanr(std,dstArray)
upper = mean + std
lower = mean - std
plt.plot(dstArray, mean, color='blue', linewidth=2, label='Mean Dose to Blood')
plt.fill_between(
    dstArray,
    lower,
    upper,
    color='blue',
    alpha=0.2,
    label='Error Band',
)
plt.gca().invert_yaxis() 
plt.ylabel('Mean Dose to Blood')
plt.xlabel('Dose Sampling Time Step Size')
plt.show()