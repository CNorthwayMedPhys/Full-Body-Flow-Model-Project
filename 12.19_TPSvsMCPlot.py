# -*- coding: utf-8 -*-
"""
Created on Sat Dec 19 16:20:27 2026

@author: Cassidy.Northway
"""

import matplotlib.pyplot as plt
import numpy as np

#%%
def rpd(val1, val2):
    """Calculates symmetric percent difference between two independent values."""
    val1 =  np.array(val1)
    val2 = np.array(val2)
    avg = (np.abs(val1) + np.abs(val2)) / 2
    return (np.abs(val1 - val2) / avg) * 100


#%%
MCbodyV= [36.33, 32.09,76.57,88.86,71.21]
TPSbodyV = [33.64,29.78,91.23,90.01,91.23]

MCbodyD= [9.22,8.90,12.29,12.49,11.52]
TPSbodyD = [8.94,8.60,12.37,12.34,12.37]

MCptvV=[91.51, 91.91,80.81,95.03,76.45]
TPSptvV=[93.45,94.38,93.53,97,98.05]

MCptvD = [12.65,12.64,12.53,12.77,11.80]
TPSptvD = [12.33,12.33,12.44,12.65,12.69]


bodyV= rpd(MCbodyV,TPSbodyV)
bodyD= rpd(MCbodyD,TPSbodyD)
ptvV =rpd(MCptvV,TPSptvV)
ptvD =rpd(MCptvD,TPSptvD)



reorder = [2,3,4,1,0]
names = ["TMLI","TMI","VMAT","allVMAT","lowDRVMAT"]

print(str(ptvD[reorder]))