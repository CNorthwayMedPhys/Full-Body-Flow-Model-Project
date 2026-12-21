# -*- coding: utf-8 -*-
"""
Created on Wed Oct  8 16:07:20 2025

@author: Cassidy.Northway
"""

import os
import numpy as np
import matplotlib.pyplot as plt


#%% FCN: Read edepdat
def read_edepdat(datafile):
    with open(datafile, 'r') as fid:
        line1 = fid.readline().strip().split(' ')
        try: 
            line1 =list(filter(None,line1))
        except:
            print('issue')
        dat1 = [float(x) for x in line1]
        ncol = len(dat1)

        edep = []
        for line in fid:
            edep.extend([float(x) for x in line.split()])

        nrow = len(edep) // ncol
        edep = [edep[i * ncol:(i + 1) * ncol] for i in range(nrow)]

        edep = [dat1] + edep

    return edep

#%% FCN: Read edepheader
def read_edepheader(headerfile):
    # read phsp source data: xsrc, ysrc, muindx and num of voxel
    with open(headerfile, 'r') as fid:
        header = fid.read().split()
        header = list(map(float, header))
    header = [header[i:i+4] for i in range(0, len(header), 4)]
    return header

#%% FCN: Read ainflu
def read_ainflu(ainflufile):
    # read ainflu of each parallel job
    with open(ainflufile, 'r') as fid:
        ainflu = float(fid.read().strip().split()[0])
    return ainflu

#%% FCN and class: Read egsphant and voi
# class egsphant:
    
#     def __init__(self, nmaterials, materialList, dimensions, edges, centers, materialArray, densityArray, VOIArray):
#         self._nmaterials = nmaterials
#         self._materialList = materialList
#         self._dimensions = dimensions
#         self._edges = edges
#         self._centers = centers
#         self._materialArray = materialArray
#         self._densityArray = densityArray
#         self._VOIArray = VOIArray
        
#     @property
#     def dimensions(self):
#         return self._dimensions
#     @property
#     def edges(self):
#         return self._edges
#     @property
#     def materialArray(self):
#         return self._materialArray
#     @property
#     def densityArray(self):
#         return self._densityArray
#     @property
#     def VOIArray(self):
#         return self._VOIArray
#     @VOIArray.setter
#     def VOIArray(self,value):
#         self._VOIArray = value

# def readEgsphant(egsphantfile):    


#     #Parses file line by line
#     with open(egsphantfile) as x:
        
#         #Number of materials
#         nmaterials = int(x.readline().strip())
        
#         #List materials
#         materialList = []
#         for i in range(nmaterials):
#             material = x.readline().strip()
#             materialList.append(material)
            
#         #Placeholder values
#         estepe = x.readline().strip()
             
#         #Read dimensions
#         xdim, ydim, zdim = x.readline().split()
#         xdim = int(xdim)
#         ydim = int(ydim)
#         zdim = int(zdim)
        
#         #Read voxel edges
#         xedgesList = x.readline().split()
#         xedgesList = [float(item) for item in xedgesList]
#         yedgesList = x.readline().split()
#         yedgesList = [float(item) for item in yedgesList]
#         zedgesList = x.readline().split()
#         zedgesList = [float(item) for item in zedgesList]
        
#         #Determine the center of the voxels
#         xcenterList = []
#         ycenterList = []
#         zcenterList = []
#         for i in range(xdim):
#             edge1 = xedgesList[i]
#             edge2 = xedgesList[i+1]
#             xcenterList.append((edge1+edge2)/2)
#         for i in range(ydim):
#             edge1 = yedgesList[i]
#             edge2 = yedgesList[i+1]
#             ycenterList.append((edge1+edge2)/2)
#         for i in range(zdim):
#             edge1 = zedgesList[i]
#             edge2 = zedgesList[i+1]
#             zcenterList.append((edge1+edge2)/2)
        
#         #Build material image
#         materialArray = np.zeros((xdim,ydim,zdim))
#         for k in range(zdim):
#             for j in range(ydim+1):
#                 xRow = x.readline().strip()
#                 if len(xRow) == xdim:
#                     for i in range(xdim):
#                         materialArray[i,j,k] = int(xRow[i])
#                 else:
#                     m = 0
#                     for i in range(len(xRow)):
#                         try:
#                             xValue = int(xRow[i])
#                             if int(xRow[i]) in range(1,nmaterials):
#                                 materialArray[m,j,k] = int(xRow[i])
#                                 m += 1
#                         except:
#                             pass
        
#         #Build density image
#         densityArray = np.zeros((xdim,ydim,zdim))
#         for k in range(zdim):
#             for j in range(ydim+1):
#                 xRow = x.readline().strip().split()
#                 xRow = [float(item) for item in xRow]
#                 if len(xRow) == xdim:
#                     for i in range(xdim):
#                         densityArray[i,j,k] = xRow[i]


#     egsphantObject=egsphant(nmaterials, materialList, [xdim, ydim, zdim], [xedgesList, yedgesList, zedgesList], [xcenterList, ycenterList, zcenterList], materialArray, densityArray, []) 
#     return egsphantObject






# #%% FCN: Convert MU Index to Time
# def MU2Time(MUarray,key):
#     timeArray = np.zeros_like(MUarray)
#     keyTime = key[2,:]
#     keyMU = key[1,:]
#     for i in range(len(MUarray)):
#         MU = MUarray[i]
#         time = np.interp(MU, keyMU, keyTime)
#         timeArray[i] = time
        
#     return(timeArray)


#%%Files names and manual data 

cd = os.getcwd()
num_files  = 80
filePath = "LungDoseRateFiles\\lowDRVMAT"
majorDir = os.path.join(cd,filePath)
MUtimeloc = os.path.join(cd,"lowDRVMAT_Files\\MUvsTimeArray")
fieldname = "Chest"

rxTime = 1560 #MU
step_size = 1 # MU



#%%Read number of VOI


# voiArray = []
# egsvoifile = os.path.join(cd,"LungDoseRateFiles\\TMLI","VCCN_XCAT_Chest_plan15.egsvoi")
# with open(egsvoifile) as x:
#     numVOI = int(x.readline().split()[1])
#     for i in range(numVOI):
#         voiArray.append(int(x.readline()))
# voiArray = np.array(voiArray)        
    
    
#%% Process isos 
    
        
    
#Determine number of time intervals
#timeArray = np.arange(0,rxTime + step_size, step_size)

#Create empty aray
E_array = []
CParray = []
ainflu_sum = 0
fieldname = "Chest"
filename = 'VCCN_XCAT_'+fieldname+"_plan13"
muTime = np.load(os.path.join(MUtimeloc,fieldname+".npy" ))
  
         
for sub_files in range(1,num_files+1):
    
    headerfile = os.path.join(cd,filePath,filename +"_w" + str(sub_files) + '.edepheader')
    datafile = os.path.join(cd,filePath,filename +"_w" + str(sub_files) + '.edepdat')
    ainflufile = os.path.join(cd,filePath,filename +"_w" + str(sub_files) + '.ainflu')
    header = read_edepheader(headerfile)
    data = read_edepdat(datafile)
    ainflu = read_ainflu(ainflufile)
    
    ainflu_sum = ainflu_sum + ainflu
    
    #%%Create array of for all interactions 
    eventArray = np.zeros((4, len(data)))

    #for each incident particle in header, write particle with MU tag
    j = 0
    for i in range(len(header)):
        particle = header[i]
        muIndex = particle[2]
        numEvents = int(particle[3])
        for k in range(numEvents):
            event = data[j]
            eventArray[:,j] = np.hstack((event,muIndex,0))
            j += 1
    
    # #%%Scale MU and step size  and filter to one VOI
    # if eventArray[1,:] == 2980109
    # #Scale to total MU   
    # eventArray[2,:] = eventArray[2,:] * rxTime #MU
        
    # #Round to stepsizes
    # for j in range(np.size(eventArray, axis = 1)):
    #      new_value = round(eventArray[2,j] / step_size)*step_size
    #      eventArray[2,j] = new_value


#%% Fill E_Array
    for i in range(np.size(eventArray,axis = 1)):
        if eventArray[1,i] == 2980109:
            if eventArray[2,i] in CParray:
                cpIndex = np.where(CParray == eventArray[2,i])[0][0]
                E_array[cpIndex] = E_array[cpIndex] + eventArray[0,i]
            else:
                CParray = np.append(CParray,eventArray[2,i])
                E_array = np.append(E_array,eventArray[0,i])
            
    
           
    print(sub_files) 
#%% Generate Mass Array

voxelVolume = 0.5**3
voxelDensity = 0.3 #g/cm
voxelMass = voxelDensity * voxelVolume # g
massArray = voxelMass
    



#%% Convert from E to dose
ind = np.argsort(CParray)
CParray = CParray[ind]
E_array = E_array[ind]
doseArray = (1.602E-10 * E_array) / (massArray * ainflu_sum)    #dose rate Gy/particle
DoseArray = np.append([CParray],[doseArray],axis=0) #* 6.6511073E13 #dose rate Gy/MU
np.save("lowDRVMAT27DoseRateCP.npy", DoseArray)    

