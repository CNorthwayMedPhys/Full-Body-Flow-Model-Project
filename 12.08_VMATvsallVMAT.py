# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 14:54:47 2026

@author: Cassidy.Northway
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os
import seaborn as sns
import pandas as pd
plt.style.use('ggplot')

def calculate_HI(data):
    x = np.sort(data)                           # X-axis values sorted
    y = np.arange(1, len(data) + 1) / len(data) # Y-axis proportions (0 to 1)
    y = np.flip(y)
    i2 = np.where(y==0.02)[0]
    i98 = np.where(y==0.98)[0]
    i50 = np.where(y == 0.5)[0]
    HI = (x[i2]-x[i98])/x[i50]
    return HI[0]

#%%Load in data
df = pd.read_pickle('DoseResultsDataFrame.pkl')
df_sum = pd.read_pickle("SummedDoseResultsDataFrame.pkl")

#%%Filter Data

df = df[df["Motion"]=="Circulating"]
df = df[df["Fraction"] =="Fraction 1"]
df_sum = df_sum[df_sum["Motion"]=="Circulating"]

fig, axs = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
modalities = ["VMAT", "allVMAT"]

vmat = df[df["Modality"] == "VMAT"]
vmat = vmat["Dose"].to_numpy()

allvmat = df[df["Modality"] == "allVMAT"]
allvmat = allvmat["Dose"].to_numpy()

vmat6 = df_sum[df_sum["Modality"] == "VMAT"]
vmat6 = vmat6["Dose"].to_numpy()

allvmat6 = df_sum[df_sum["Modality"] == "allVMAT"]
allvmat6 = allvmat6["Dose"].to_numpy()

# Compute histogram counts All VMAT one FRAC
bins = np.linspace(0, np.max(vmat), 100)
counts, bin_edges = np.histogram(vmat, bins=bins)
dvh_counts = np.cumsum(counts[::-1])[::-1]
dvh_volume_percentGap = (dvh_counts / len(vmat)) * 100
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
axs[0].plot(bin_centers, dvh_volume_percentGap, linewidth=1, color='dimgrey', label='VMAT TBI')
vmat50 = np.percentile(vmat, 50)


# Compute histogram counts for noGap data
bins = np.linspace(0, np.max(vmat), 100)
counts, bin_edges = np.histogram(allvmat, bins=bins)
dvh_counts = np.cumsum(counts[::-1])[::-1]
dvh_volume_percentnoGap = (dvh_counts / len(allvmat)) * 100
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
axs[0].plot(bin_centers, dvh_volume_percentnoGap, linewidth=1, linestyle=(0, (4, 2)), color='black', label='all VMAT TBI')
allvmat50 = np.percentile(allvmat,50)

diff = abs(vmat50 - allvmat50)/2

# ax2 = axs[0].twinx()
# diff = dvh_volume_percentGap - dvh_volume_percentnoGap
# ax2.grid(False)
# ax2.plot(bin_centers, diff, linewidth=1, color='red')
# ax2.set_ylabel("")
axs[0].set_xlim((0,3.6))
axs[0].set_ylim((0,101))
# ax2.set_ylim((-3.,1.))
axs[0].set_xlabel('Dose (Gy)')

axs[0].set_ylabel('Volume (%)')
#ax2.set_ylabel('Difference (%)', color ='red')
# ax2.tick_params(axis='y', labelcolor='red',  labelsize = 10)
# print(np.abs(diff).max())

print("vmat HI is " + f"{calculate_HI(vmat):.2f}")
print("all vmat HI is " + f"{calculate_HI(allvmat):.2f}")



bins = np.linspace(0, np.max(vmat6), 100)
counts, bin_edges = np.histogram(vmat6, bins=bins)
dvh_counts = np.cumsum(counts[::-1])[::-1]
dvh_volume_percentGap = (dvh_counts / len(vmat6)) * 100
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
axs[1].plot(bin_centers, dvh_volume_percentGap, linewidth=1, color='dimgrey', label='vmat6')

# Compute histogram counts for noGap data
bins = np.linspace(0, np.max(vmat6), 100)
counts, bin_edges = np.histogram(allvmat6, bins=bins)
dvh_counts = np.cumsum(counts[::-1])[::-1]
dvh_volume_percentnoGap = (dvh_counts / len(allvmat6)) * 100
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
axs[1].plot(bin_centers, dvh_volume_percentnoGap, linewidth=1,linestyle=(0, (4, 2)), color='black', label='allvmat6')
# plt.legend()

# ax2 = axs[1].twinx()
# diff = dvh_volume_percentGap - dvh_volume_percentnoGap
axs[1].set_xlabel('Dose (Gy)')
axs[1].set_xlim((0,15.5))
axs[0].set_ylim((0,101))
# ax2.plot(bin_centers, diff, linewidth=1, color='red', label = "Difference")
# ax2.grid(False)

diff6 = abs(np.percentile(vmat6,50) - np.percentile(allvmat6,50))/12
#plt.xlabel('Dose (Gy)')

#axs[1,1].set_ylabel('Volume (%)')
# ax2.set_ylabel('Difference (%)', color ='red')
# #ax2.set_ylim((-1.1,1.1))
# ax2.tick_params(axis='y', labelcolor='red', labelsize = 10)
# ax2.set_ylim((-3.,1.))
h1, l1 = axs[0].get_legend_handles_labels()

# h2, l2 = ax2.get_legend_handles_labels()
# print(np.abs(diff).max())
print("vmat HI is " + f"{calculate_HI(vmat6):.2f}")
print("all vmat HI is " + f"{calculate_HI(allvmat6):.2f}")


axs[0].legend(h1, l1,  bbox_to_anchor=(1.5,-0.2),
           loc=1,
           ncol=4)

axs[0].set_title("1 Fraction")
axs[1].set_title("6 Fractions")

axs[0].set_facecolor('#F7F7F7')
axs[1].set_facecolor('#F7F7F7')

# axs[0].annotate(
#     "", 
#     xy=(np.percentile(vmat,50), 50),             # Arrow head
#     xytext=(np.percentile(allvmat,50)+0.05, 50),         # Arrow tail
#     arrowprops=dict(arrowstyle="-", color="red", lw=1.5)
# )

# axs[1].annotate(
#     "", 
#     xy=(np.percentile(vmat6,50), 50),             # Arrow head
#     xytext=(np.percentile(allvmat6,50)+0.1, 50),         # Arrow tail
#     arrowprops=dict(arrowstyle="-", color="red", lw=1.5)
# )
# diff95 = np.abs(np.percentile(vmat,95)-np.percentile(allvmat,95))/2
# axs[0].annotate(
#     "", 
#     xy=(np.percentile(vmat,95), 95),             # Arrow head
#     xytext=(np.percentile(allvmat,95)+0.05, 50),         # Arrow tail
#     arrowprops=dict(arrowstyle="-", color="red", lw=1.5)
# )
# diff956 = np.abs(np.percentile(vmat6,95)-np.percentile(allvmat6,95))/12
# axs[1].annotate(
#     "", 
#     xy=(np.percentile(vmat6,50), 50),             # Arrow head
#     xytext=(np.percentile(allvmat6,50)+0.1, 50),         # Arrow tail
#     arrowprops=dict(arrowstyle="-", color="red", lw=1.5)
# )


plt.subplots_adjust(wspace=0.1)
plt.show()
