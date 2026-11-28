# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 15:24:58 2026

@author: Cassidy.Northway
"""

import numpy as np
import matplotlib.pyplot as plt
import os
plt.style.use('default')

cd = '//phsahome2.phsabc.ehcnet.ca/Cassidy.Northway/Remote Git'
#%% Load in data

co60_path = os.path.join(cd,'CompartmentData//AP//26eventTrace500ms.npy')
co60 = np.load(co60_path)


vmat_path = os.path.join(cd,'allVMAT_files//CompartmentData//Chest//26eventTrace.npy')
vmat = np.load(vmat_path)

#%% Generate plots

fig, (ax1,ax2) = plt.subplots(2,1)
ax1.plot(co60[0,:],co60 [1,:])

#Remove undesirable elements
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.set_xticks([0])
ax1.set_yticks([0])
ax1.set_ylim((0,np.max(co60 [1,:])))
ax1.set_xlim((0,np.max(co60 [0,:])))
ax1.set_xlabel('Time', labelpad=-2)
ax1.set_ylabel('Probability Density', labelpad=-2)
ax1.set_title ('Swept Co-60')


ax2.plot(vmat[0,:],vmat[1,:])

#Remove undesirable elements
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.set_xticks([0])
ax2.set_yticks([0])
ax2.set_ylim((0,np.max(vmat[1,:])))
ax2.set_xlim((0,np.max(vmat[0,:])))
ax2.set_xlabel('Time', labelpad=-2)
ax2.set_ylabel('Probability Density', labelpad=-2)
ax2.set_title('VMAT')
plt.tight_layout()
plt.show()