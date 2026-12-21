# -*- coding: utf-8 -*-
"""
Created on Mon Nov  9 15:49:13 2026

@author: Cassidy.Northway
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os
import seaborn as sns
plt.style.use('ggplot')
#%%FCN: Calculate the HI 
def calculate_HI(data):
    x = np.sort(data)                           # X-axis values sorted
    y = np.arange(1, len(data) + 1) / len(data) # Y-axis proportions (0 to 1)
    y = np.flip(y)
    i2 = np.where(y==0.02)[0]
    i98 = np.where(y==0.98)[0]
    i50 = np.where(y == 0.5)[0]
    HI = (x[i2]-x[i98])/x[i50]
    return HI[0]


#%% Load in data
cd = '//phsahome2.phsabc.ehcnet.ca/Cassidy.Northway/Remote Git/DoseResults'

#Load Gap Data 
Gap = np.load(os.path.join(cd,"BVResults_AllVMAT0.npy"))

#Load no Gap data
noGap = np.load(os.path.join(cd,"BVResults_AllVMAT_noGaps0.npy"))

#Combine the two arrays for prepping plot
allData = np.concat((Gap,noGap))
max_dose = np.max(allData)


fig, axs = plt.subplots(2, 2, sharey=True)
plt.subplots_adjust(wspace=0.3, hspace= 0.4)

#%%Plot the DVH

# Compute histogram counts All VMAT one FRAC
bins = np.linspace(0, np.max(Gap), 100)
counts, bin_edges = np.histogram(Gap, bins=bins)
dvh_counts = np.cumsum(counts[::-1])[::-1]
dvh_volume_percentGap = (dvh_counts / len(Gap)) * 100
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
axs[0,1].plot(bin_centers, dvh_volume_percentGap, linewidth=1, color='dimgrey', label='Including beam-off time')

# Compute histogram counts for noGap data
bins = np.linspace(0, np.max(Gap), 100)
counts, bin_edges = np.histogram(noGap, bins=bins)
dvh_counts = np.cumsum(counts[::-1])[::-1]
dvh_volume_percentnoGap = (dvh_counts / len(Gap)) * 100
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
axs[0,1].plot(bin_centers, dvh_volume_percentnoGap, linewidth=1, linestyle=(0, (4, 2)), color='black', label='Excluding beam-off time')

ax2 = axs[0,1].twinx()
diff = dvh_volume_percentGap - dvh_volume_percentnoGap
ax2.grid(False)
ax2.plot(bin_centers, diff, linewidth=1, color='red')
axs[0,1].set_xlim((0.25,3.6))
ax2.set_ylim((-1.3,1.3))
#axs[0,0].set_xlabel('Dose (Gy)')

#axs[0,1].set_ylabel('Volume (%)')
ax2.set_ylabel('Difference (%)', color ='red')
ax2.tick_params(axis='y', labelcolor='red',  labelsize = 10)
print(np.abs(diff).max())
#%%Determine the HI
print("Gap HI is " + f"{calculate_HI(Gap):.2f}")
print("no Gap HI is " + f"{calculate_HI(noGap):.2f}")


#%%What about all fracs?

#Load Gap Data 
Gap = Gap+np.load(os.path.join(cd,"BVResults_AllVMAT1.npy"))+np.load(os.path.join(cd,"BVResults_AllVMAT2.npy"))+np.load(os.path.join(cd,"BVResults_AllVMAT3.npy"))+np.load(os.path.join(cd,"BVResults_AllVMAT4.npy"))+np.load(os.path.join(cd,"BVResults_AllVMAT5.npy"))

#Load no Gap data
noGap = noGap + np.load(os.path.join(cd,"BVResults_AllVMAT_noGaps1.npy"))+ np.load(os.path.join(cd,"BVResults_AllVMAT_noGaps2.npy"))+ np.load(os.path.join(cd,"BVResults_AllVMAT_noGaps3.npy"))+ np.load(os.path.join(cd,"BVResults_AllVMAT_noGaps4.npy"))+ np.load(os.path.join(cd,"BVResults_AllVMAT_noGaps5.npy"))

#%%Plot the DVH for VMAT all FRACS
# Compute histogram counts for Gap data
bins = np.linspace(0, np.max(Gap), 100)
counts, bin_edges = np.histogram(Gap, bins=bins)
dvh_counts = np.cumsum(counts[::-1])[::-1]
dvh_volume_percentGap = (dvh_counts / len(Gap)) * 100
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
axs[1,1].plot(bin_centers, dvh_volume_percentGap, linewidth=1, color='dimgrey', label='Including beam-off time')

# Compute histogram counts for noGap data
bins = np.linspace(0, np.max(Gap), 100)
counts, bin_edges = np.histogram(noGap, bins=bins)
dvh_counts = np.cumsum(counts[::-1])[::-1]
dvh_volume_percentnoGap = (dvh_counts / len(Gap)) * 100
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
axs[1,1].plot(bin_centers, dvh_volume_percentnoGap, linewidth=1,linestyle=(0, (4, 2)), color='black', label='Excluding beam-off time')
plt.legend()

ax2 = axs[1,1].twinx()
diff = dvh_volume_percentGap - dvh_volume_percentnoGap
axs[1,1].set_xlabel('Dose (Gy)')
axs[1,1].set_xlim((7,17))
ax2.plot(bin_centers, diff, linewidth=1, color='red')
ax2.grid(False)

#plt.xlabel('Dose (Gy)')

#axs[1,1].set_ylabel('Volume (%)')
ax2.set_ylabel('Difference (%)', color ='red')
ax2.set_ylim((-1.1,1.1))
ax2.tick_params(axis='y', labelcolor='red', labelsize = 10)
print(np.abs(diff).max())

#%%Determine the HI
print("Gap HI all frac is " + f"{calculate_HI(Gap):.2f}")
print("no Gap HI all frac is " + f"{calculate_HI(noGap):.2f}")



#%%Repeat for Co-60

#Load Gap Data 
Gap = np.load(os.path.join(cd,"Co60Sweeping_1.npy"))

#Load no Gap data
noGap = np.load(os.path.join(cd,"Co60Sweeping_NoGAP.npy"))

# Compute histogram counts for Gap data
bins = np.linspace(0, np.max(Gap), 100)
counts, bin_edges = np.histogram(Gap, bins=bins)
dvh_counts = np.cumsum(counts[::-1])[::-1]
dvh_volume_percentGap = (dvh_counts / len(Gap)) * 100
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
axs[0,0].plot(bin_centers, dvh_volume_percentGap, linewidth=1, color='dimgrey', label='Including beam-off time')

# Compute histogram counts for noGap data
bins = np.linspace(0, np.max(Gap), 100)
counts, bin_edges = np.histogram(noGap, bins=bins)
dvh_counts = np.cumsum(counts[::-1])[::-1]
dvh_volume_percentnoGap = (dvh_counts / len(Gap)) * 100
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
axs[0,0].plot(bin_centers, dvh_volume_percentnoGap, linewidth=1,linestyle=(0, (4, 2)), color='black', label='Excluding beam-off time')
axs[0,0].set_xlim((1.5,2.3))

ax2 = axs[0,0].twinx()
diff = dvh_volume_percentGap - dvh_volume_percentnoGap
#axs[0,1].set_xlabel('Dose (Gy)')
ax2.plot(bin_centers, diff, linewidth=1, color='red')
ax2.grid(False)
ax2.set_ylim((-1.3,1.3))
axs[0,0].set_ylabel('Volume (%)')
#ax2.set_ylabel('Difference (%)', color ='red')
ax2.tick_params(axis='y', labelcolor='red',  labelsize = 10)
print("Gap HI is " + f"{calculate_HI(Gap):.2f}")
print("no Gap HI is " + f"{calculate_HI(noGap):.2f}")
print(np.abs(diff).max())
#Load Gap Data 
Gap = Gap+np.load(os.path.join(cd,"Co60Sweeping_2.npy"))+np.load(os.path.join(cd,"Co60Sweeping_3.npy"))+np.load(os.path.join(cd,"Co60Sweeping_4.npy"))+np.load(os.path.join(cd,"Co60Sweeping_5.npy"))+np.load(os.path.join(cd,"Co60Sweeping_6.npy"))

#Load no Gap data
noGap = np.load(os.path.join(cd,"Co60Sweeping_NoGAP.npy")) + np.load(os.path.join(cd,"Co60Sweeping_NoGAP2.npy")) + np.load(os.path.join(cd,"Co60Sweeping_NoGAP3.npy")) + np.load(os.path.join(cd,"Co60Sweeping_NoGAP4.npy")) + np.load(os.path.join(cd,"Co60Sweeping_NoGAP5.npy")) + np.load(os.path.join(cd,"Co60Sweeping_NoGAP6.npy"))

# Compute histogram counts for Gap data
bins = np.linspace(0, np.max(Gap), 100)
counts, bin_edges = np.histogram(Gap, bins=bins)
dvh_counts = np.cumsum(counts[::-1])[::-1]
dvh_volume_percentGap = (dvh_counts / len(Gap)) * 100
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
bin_centers = np.append(bin_centers, [12.5,13])
dvh_volume_percentGap = np.append(dvh_volume_percentGap, [0,0])
axs[1,0].plot(bin_centers, dvh_volume_percentGap, linewidth=1, color='dimgrey', label='Including beam-off time')

# Compute histogram counts for noGap data
bins = np.linspace(0, np.max(Gap), 100)
counts, bin_edges = np.histogram(noGap, bins=bins)
dvh_counts = np.cumsum(counts[::-1])[::-1]
dvh_volume_percentnoGap = (dvh_counts / len(Gap)) * 100
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
bin_centers = np.append(bin_centers, [12.5,13])
dvh_volume_percentnoGap = np.append(dvh_volume_percentnoGap, [0,0])
axs[1,0].plot(bin_centers, dvh_volume_percentnoGap, linewidth=1, linestyle=(0, (4, 2)), color='black', label='Excluding beam-off time')


ax2 = axs[1,0].twinx()
diff = dvh_volume_percentGap - dvh_volume_percentnoGap
axs[1,0].set_xlabel('Dose (Gy)')
ax2.plot(bin_centers, diff, linewidth=1, color='red', label = 'Difference')
ax2.grid(False)
axs[1,0].set_xlim((10,13))
axs[1,0].set_ylabel('Volume (%)')
#ax2.set_ylabel('Difference (%)', color ='red')
ax2.tick_params(axis='y', labelcolor='red',  labelsize = 10)
ax2.set_ylim((-1.2,1.2))
print("Gap HI is " + f"{calculate_HI(Gap):.2f}")
print("no Gap HI is " + f"{calculate_HI(noGap):.2f}")
h1, l1 = axs[0,0].get_legend_handles_labels()
print(np.abs(diff).max())
h2, l2 = ax2.get_legend_handles_labels()




axs[0,0].legend(h1+h2, l1+l2,  bbox_to_anchor=(.1,-1.6, 2.2,-0.15),
           loc=9,
           ncol=4)

axs[0, 0].set_title("1Fx Sweeping Co60")
axs[0,1].set_title("1Fx all VMAT")
axs[1, 0].set_title("6Fx Sweeping Co60")
axs[1, 1].set_title("6Fx all VMAT")
axs[0,0].set_facecolor('#F7F7F7')
axs[0,1].set_facecolor('#F7F7F7')
axs[1,0].set_facecolor('#F7F7F7')
axs[1,1].set_facecolor('#F7F7F7')

plt.subplots_adjust(wspace=0.5)
plt.show()