# -*- coding: utf-8 -*-
"""
Created on Thu Jan  8 13:29:53 2026

@author: cbnor
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

plt.style.use('ggplot')
import os

#%%
filename = "allVMAT_BVCount.npy"
filename2 = "allVMAT_BVCount_part2.npy"
cd = os.getcwd()

results = np.load(os.path.join(cd,filename))
results2 = np.load(os.path.join(cd,filename2))

results = results[:47,:]
results2 = results2[47:,:]

results = np.append(results,results2, axis= 0)

mean = results[:,0]
std = np.round(results[:,1],decimals =2)

dataMean = np.mean(mean[42:])
stdMean = np.mean(std[42:])

BVArray =np.logspace(1, 4.5, num=50, endpoint=True, base=10.0, dtype=int, axis=0)
upper = mean + std
lower = mean - std

ax2 = plt.subplot(122)
plt.plot(BVArray, mean, color='blue', linewidth=2, label='Mean Dose to Blood')
plt.hlines(dataMean, 9,4*10**4, colors = 'k', linestyles = 'dashed', label = 'Average computed mean dose')
plt.fill_between(
    BVArray,
    lower,
    upper,
    color='blue',
    alpha=0.2,
    label='Error Band',
)
plt.title('all VMAT Dose')
plt.plot(BVArray, mean + stdMean, color='blue', linestyle='--', label = 'Average computed error of dose')#, linestyles = 'dashed' )
plt.plot(BVArray, mean - stdMean, color='blue', linestyle='--' )
plt.ylabel('Mean Dose to Blood (Gy)')
plt.xlabel('BVs Simulated')
plt.xscale("log")





#mean= mean[mean != 0]
#std = std[std!=0]

# resMean = stats.spearmanr(mean,BVArray)
# resStd = stats.spearmanr(std,BVArray)
# x = BVArray
# y = mean
# def statistic(x): # permute only `x`
#     return stats.spearmanr(x, y).statistic
# res_exact = stats.permutation_test((x,), statistic,
#     permutation_type='pairings')
# res_asymptotic = stats.spearmanr(x, y)
# res_exact.pvalue, res_asymptotic.pvalue 

#%%
filename = "Co60Sweeping_BVCount.npy"
results = np.load(os.path.join(cd,filename))
mean = results[:,0]
std = results[:,1]
std = np.round(results[:,1],decimals =2)
upper = mean + std
lower = mean - std


aboveTenThousand = 42
dataMean = np.mean(mean[42:])
stdMean = np.mean(std[42:])

ax1 = plt.subplot(121)

plt.plot(BVArray, mean, color='blue', linewidth=2, label='Computed mean dose to blood')
plt.hlines(dataMean, 9,4*10**4, colors = 'k', linestyles = 'dashed', label = 'Average computed mean dose')
plt.fill_between(
    BVArray,
    lower,
    upper,
    color='blue',
    alpha=0.2,
    label='Error band',
)
plt.plot(BVArray, mean + stdMean, color='blue', linestyle='--', label = 'Average computed error of dose')#, linestyles = 'dashed' )
plt.plot(BVArray, mean - stdMean, color='blue', linestyle='--' )
plt.ylabel('Mean Dose to Blood (Gy)')
plt.xlabel('BVs Simulated')
plt.xscale("log")
plt.title('Swept Co-60 Dose')
plt.tight_layout() # No overlap of subplots

h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()

#Shrink the subplots to make room for the legend
box = ax1.get_position()
ax1.set_position([box.x0 , box.y0 + box.height * 0.1,
                 box.width * 1.8  , box.height * 0.9])
box = ax2.get_position()
ax2.set_position([box.x0 + 0.33, box.y0 + box.height * 0.1,
                 box.width  * 1.8, box.height * 0.9])
#Make the legend
ax1.legend(h1, l1,  bbox_to_anchor=(.02,-.05, 2.2,-0.15), loc=9,
           ncol=4)
plt.show()