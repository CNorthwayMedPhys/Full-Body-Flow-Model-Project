# -*- coding: utf-8 -*-
"""
Created on Thu Jan  8 13:29:53 2026

@author: cbnor
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from scipy import stats
import seaborn as sns
from cycler import cycler
import colorsys
import matplotlib.patches as patches
plt.style.use('ggplot')


ggplot_colors = sns.husl_palette(n_colors=9, h=0.01, s=0.9, l=0.65)
sns.set_palette(ggplot_colors)
#%%
# cd = os.getcwd()
# binSizeArray = [0.025,0.05,0.075,0.1,0.25,0.5,0.75,1] # 0.075 0.05 0.1
# actualSize = [0.05,1,1,2]
# filenamebase = "allVMAT_binSize"

# for size in binSizeArray:
#     BVData = np.load(os.path.join(cd,filenamebase+str(size)+".npy"))

#     sns.ecdfplot(data=BVData, complementary = True, label = str (size))
#     print(str(size))
#     print(np.mean(BVData))
#     print(np.std(BVData))
    
# plt.xlim((0,4))    
# plt.legend()
# plt.show()

# for size in binSizeArray:
#     eventTrace = np.load(os.path.join(cd,"allVMAT_Files\\CompartmentData\\Abdomen\\2eventTrace"+str(size)+".npy"))
#     plt.plot(eventTrace[0,:],eventTrace[1,:], label = str(size))
# plt.legend()     
# plt.show()
  
#mean= mean[mean != 0]
#std = std[std!=0]

#resMean = stats.spearmanr(mean,BVnum)
#resStd = stats.spearmanr(std,BVnum)

#%%
filenamebase = "Co60Sweeping_binSize"
cd = os.getcwd()
binSizeArray = [0.002,0.025,0.05,0.75,0.1,0.25,0.5,0.75,1]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 4), gridspec_kw={'width_ratios': [2, 1]})

for size in binSizeArray:
    BVData = np.load(os.path.join(cd,filenamebase+str(size)+".npy"))
    sns.ecdfplot(data=BVData, complementary = True, stat = 'percent', label = str (size), ax=ax1)
ax1.set_xlabel('Dose (Gy)')
ax1.set_ylabel('Relative Volume (%)')
ax1.set_ylim((0,101))
rect = patches.Rectangle((1.75, 40), 0.25, 20, linewidth=1, edgecolor='k', facecolor='none')
ax1.add_patch(rect)


#ax1.set_title('Sweeping Co-60 DVHs')


#colors= ['#348ABD', '#988ED5','#777777','#FBC15E','#8EBA42','#FFB5B8','#E24A33','#348ABD']

j = 0
for size in [0.025,0.05,0.075,0.1,0.25,0.5,0.75,1]:
    BVData = np.load(os.path.join(cd,filenamebase+str(size)+".npy"))
    sns.ecdfplot(data=BVData, complementary = True, stat = 'percent', color = ggplot_colors[j+1], ax=ax2)
    j +=1 
#plt.legend(title = 'Bin Size Used (s)')
ax2.set_xlabel('')
ax2.set_ylabel('')
ax2.set_ylim((40,60))
ax2.set_xlim((1.75,2))

for spine in ax2.spines.values():
  spine.set_visible(True)
  spine.set_edgecolor('black')
  spine.set_linewidth(1.0)

ax2.tick_params(
    axis='both',
    which='both',
    direction='in',  # Points ticks inward
    top=False,  # Show ticks on top spine
    right=False,  # Show ticks on right spine
    color='black',  # Match bounding box color
)  
#ax2.set_title('Select Sweeping Co-60 DVHs')
handles1, labels1 = ax1.get_legend_handles_labels()
handles2, labels2 = ax2.get_legend_handles_labels()

# Add extra horizontal space between subplots
fig.subplots_adjust(wspace=0.2)

con = patches.ConnectionPatch((2,60), (1.75,60), coordsA="data", coordsB="data",
                              axesA=ax1, axesB=ax2, color="k")
con2 = patches.ConnectionPatch((2,40), (1.75,40), coordsA="data", coordsB="data",
                              axesA=ax1, axesB=ax2, color="k")
# Place legend in the center between the two plots

ax2.add_artist(con)
ax2.add_artist(con2)
fig.legend(
    handles1 + handles2, 
    labels1 + labels2,
    title ="Bin Size (s)",
    loc='right', 
    bbox_to_anchor=(1.06, 0.5)
)

# ax2.annotate(
#     "Increasing bin size results in ", 
#     xy=(1.7, 30),          # Arrow tip (x, y)
#     xytext=(2.1, 70),    # Arrow tail (x, y)
#     arrowprops=dict(arrowstyle="<-", color="black", lw=1)
# )
plt.suptitle('Sweeping Co-60 DVHs')
plt.show()

# #plot mean and std as a function of bin size
# fig, ax = plt.subplots()
# i = 1
# for size in [0.002,0.025,0.05,0.075,0.1,0.25,0.5,0.75,1]:
#     BVData = np.load(os.path.join(cd,filenamebase+str(size)+".npy"))
#     ax.boxplot(BVData, positions = [i])
#     i += 1
    

# plt.show()

