# -*- coding: utf-8 -*-
"""
Created on Wed Oct  8 16:07:20 2025

@author: Cassidy.Northway
"""

import os
import numpy as np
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

fileName = "VMAT27DoseRate.npy"
MUtimeloc = os.path.join(cd,"VMAT_Files\\MUvsTimeArray")

rxTime = 1560 #MU
step_size = 1 # MU
MUsize = 24
MUarray = np.arange(1,rxTime + step_size, step_size)

DoseArray = np.load(fileName) 
oldDoseArray = DoseArray
arr = DoseArray
DoseArray = np.add.reduceat(arr, np.arange(0, len(arr), MUsize), axis=0)


fieldname = "Chest"
muTime = np.load(os.path.join(MUtimeloc,fieldname+".npy" ))


timeStep = np.diff(muTime[2,:])
timeStep = np.append(timeStep,1)
dtArray=[]
#Determine dt/dMU
for MU in MUarray:
    dt = np.interp(MU,muTime[1,:],timeStep)
    dtArray = np.append(dtArray,dt)

arr = dtArray
dtArray = np.add.reduceat(dtArray, np.arange(0, len(dtArray), MUsize), axis=0)
dtArray = np.append(dtArray,dtArray[-1])

DRarray = DoseArray
for j in range(np.size(DoseArray, axis = 1)):
    DRarray[:,j] = DoseArray[:,j] /(dtArray[:])

DRarray= DRarray * 60 * 100  

for i in range(0,1):
    plt.plot(DRarray[:,i])
    plt.show()
print(np.max(DRarray))


#%%



# muSteps = np.diff(muTime[1,:]) 
# rounedTime =np.round(muTime[2,1:])

# keys, idx = np.unique(rounedTime , return_index=True)
# MUsums = np.add.reduceat(muSteps[:], idx[:])
# MUsums = np.append(MUsums,np.ones(11)*0.8)



# #Convert to time and sum
# #Sort array by the first column first if it isn't already sorted
# arr = DRarray
# # Find unique keys and their starting indices
# keys, idx = np.unique(timefromMU, return_index=True)

# # Sum the second column at each index slice
# sums = np.add.reduceat(arr[:, :], idx)
# DoseArray = sums

# for j in range(np.size(DoseArray, axis = 1)):
#     DoseArray[:,j] = DoseArray[:,j]*MUsums * 60 *100
    



# # Combine back into a 2D array
# for i in np.arange(0,475,25):
#     plt.plot(DoseArray[:,i])
#     plt.show()


# top_mean = np.zeros(4662)
# for i in range(4662):
#     top_10_mean = np.partition(DoseArray[:, i], -10)[-10:].mean()
#     top_mean[i] = top_10_mean

# p90 = np.max(top_mean)

# conv = p90 *60 * 100

    #doseArray = doseArray[0:101,:]
    #DoseArray = doseArray * 6.6511073E13 #dose rate Gy/MU
    #np.save("VMAT26DoseRate.npy", DoseArray)
# eventTrace = np.load(os.path.join(cd,"VMAT_Files\\CompartmentData\\Chest\\26eventTrace.npy"))
# plt.plot(eventTrace[0,:],eventTrace[1,:])
# plt.show()

# avgSpace = np.mean(DoseArray, axis = 1) #, axis=1, where=(DoseArray != 0))
# avgSpaceIgnore = np.mean(DoseArray, axis =1 , where=(DoseArray != 0)) 

# #avgSpace = np.append([avgSpace], [timefromMU], axis =0 )
# #avgSpaceIgnore = np.append([avgSpaceIgnore], [timefromMU], axis =0)

# keys = timefromMU
# values = avgSpace
# unique_keys, inverse_indices = np.unique(keys, return_inverse=True)
# sums = np.bincount(inverse_indices, weights=values)
# result = np.vstack((unique_keys, sums))

# result[1,:] = result[1,:] * 60 * 100

# plt.plot(result[1,:])
# plt.show()


# plt.plot(result[1,:])
# plt.show()
#     # DRArray = DoseArray/(step_size) * 100
#     # avgSpace = np.mean(DoseArray, axis=1, where=(DoseArray != 0))
#     # avgSpace = np.nan_to_num(avgSpace)
#     # avgDR = avgSpace/(step_size/60) * 100
#     # print(VOI)
#     # print(str(np.nanmean(avgDR)) + " cGy")
#     # print(str(np.nanmax(avgDR)) + " cGy")
#     # plt.plot(avgDR)
#     # q1, q3 = np.percentile(avgSpace, [25, 75])
#     # iqr = q3 - q1

    # lower_bound = q1 - 1.5 * iqr
    # upper_bound = q3 + 1.5 * iqr
    
    # filtered_data = avgSpace[(avgSpace >= lower_bound) & (avgSpace <= upper_bound)]
    # clean_mean = np.mean(filtered_data)
    # clean_max = np.max(filtered_data)
    # print(clean_max)
    # print(np.percentile(avgDR, 90))
    # print(np.percentile(avgDR, 80))
    # print(np.percentile(avgDR, 70))
    
