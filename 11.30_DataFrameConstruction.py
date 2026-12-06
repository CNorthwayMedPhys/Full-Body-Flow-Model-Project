# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 15:22:25 2026

@author: Cassidy.Northway
"""

import numpy as np
import pandas as pd
import os
import pickle

cd = os.getcwd()
n = int(1E4)
rng = np.random.default_rng()
#%%Start with the Static Beam Co-60

Frac1 = np.load(os.path.join(cd,"DoseResults\\ExtSSD_Results1.npy"))#*100/StaticRx
Frac2 = np.load(os.path.join(cd,"DoseResults\\ExtSSD_Results2.npy"))#*100/StaticRx
Frac3 = np.load(os.path.join(cd,"DoseResults\\ExtSSD_Results3.npy"))#*100/StaticRx
Frac4 = np.load(os.path.join(cd,"DoseResults\\ExtSSD_Results4.npy"))#*100/StaticRx
Frac5 = np.load(os.path.join(cd,"DoseResults\\ExtSSD_Results5.npy"))#*100/StaticRx
Frac6 = np.load(os.path.join(cd,"DoseResults\\ExtSSD_Results6.npy"))#*100/StaticRx
 
frac = ['Fraction 1']*n + ['Fraction 2']*n + ['Fraction 3']*n +['Fraction 4']*n +['Fraction 5']*n +['Fraction 6']*n
modality = ['Stationary Co-60'] * n * 6
motion = ['Circulating'] * n* 6

df = pd.DataFrame({'Dose': np.concatenate([Frac1, Frac2,Frac3,Frac4,Frac5,Frac6]),
                   'Modality': modality,
                  'Fraction': frac,
                  'Motion': motion})

for x in [Frac1,Frac2,Frac3,Frac4,Frac5,Frac6]:
    rng.shuffle(x)
modality_sum = ['Stationary Co-60'] * n
motion_sum = ['Circulating'] * n   
df_summed = pd.DataFrame({'Dose': np.concatenate([Frac1+ Frac2+Frac3+Frac4+Frac5+Frac6]),
                   'Modality': modality_sum,
                  'Motion': motion_sum})
#%% Add in the non-circ static

Frac1 = np.load(os.path.join(cd,"DoseResults\\ExtSSD_Results_Static1.npy"))#*100/StaticRx
Frac2 = np.load(os.path.join(cd,"DoseResults\\ExtSSD_Results_Static2.npy"))#*100/StaticRx
Frac3 = np.load(os.path.join(cd,"DoseResults\\ExtSSD_Results_Static3.npy"))#*100/StaticRx
Frac4 = np.load(os.path.join(cd,"DoseResults\\ExtSSD_Results_Static4.npy"))#*100/StaticRx
Frac5 = np.load(os.path.join(cd,"DoseResults\\ExtSSD_Results_Static5.npy"))#*100/StaticRx
Frac6 = np.load(os.path.join(cd,"DoseResults\\ExtSSD_Results_Static6.npy"))#*100/StaticRx

motion = ['Static'] * n* 6

df_temp = pd.DataFrame({'Dose': np.concatenate([Frac1, Frac2,Frac3,Frac4,Frac5,Frac6]),
                   'Modality': modality,
                  'Fraction': frac,
                  'Motion': motion})

df = pd.concat([df,df_temp],ignore_index=True)

for x in [Frac1,Frac2,Frac3,Frac4,Frac5,Frac6]:
    rng.shuffle(x)
motion_sum = ['Static'] * n   
df_summed_temp = pd.DataFrame({'Dose': np.concatenate([Frac1+ Frac2+Frac3+Frac4+Frac5+Frac6]),
                   'Modality': modality_sum,
                  'Motion': motion_sum})

df_summed = pd.concat([df_summed,df_summed_temp],ignore_index=True)
#%% Add in the circulating swept beam

Frac1 = np.load(os.path.join(cd,"DoseResults\\Co60Sweeping_1.npy"))#*100/StaticRx
Frac2 = np.load(os.path.join(cd,"DoseResults\\Co60Sweeping_2.npy"))#*100/StaticRx
Frac3 = np.load(os.path.join(cd,"DoseResults\\Co60Sweeping_3.npy"))#*100/StaticRx
Frac4 = np.load(os.path.join(cd,"DoseResults\\Co60Sweeping_4.npy"))#*100/StaticRx
Frac5 = np.load(os.path.join(cd,"DoseResults\\Co60Sweeping_5.npy"))#*100/StaticRx
Frac6 = np.load(os.path.join(cd,"DoseResults\\Co60Sweeping_6.npy"))#*100/StaticRx

modality = ['Swept Co-60'] * n * 6
motion = ['Circulating'] * n* 6

df_temp = pd.DataFrame({'Dose': np.concatenate([Frac1, Frac2,Frac3,Frac4,Frac5,Frac6]),
                   'Modality': modality,
                  'Fraction': frac,
                  'Motion': motion})

df = pd.concat([df,df_temp],ignore_index=True)

for x in [Frac1,Frac2,Frac3,Frac4,Frac5,Frac6]:
    rng.shuffle(x)
modality_sum =['Swept Co-60'] * n 
motion_sum = ['Circulating'] * n   
df_summed_temp = pd.DataFrame({'Dose': np.concatenate([Frac1+ Frac2+Frac3+Frac4+Frac5+Frac6]),
                   'Modality': modality_sum,
                  'Motion': motion_sum})

df_summed = pd.concat([df_summed,df_summed_temp],ignore_index=True)

#%%Add in the static swept beam

Frac1 = np.load(os.path.join(cd,"DoseResults\\Co60Sweeping_Static1.npy"))#*100/StaticRx
Frac2 = np.load(os.path.join(cd,"DoseResults\\Co60Sweeping_Static2.npy"))#*100/StaticRx
Frac3 = np.load(os.path.join(cd,"DoseResults\\Co60Sweeping_Static3.npy"))#*100/StaticRx
Frac4 = np.load(os.path.join(cd,"DoseResults\\Co60Sweeping_Static4.npy"))#*100/StaticRx
Frac5 = np.load(os.path.join(cd,"DoseResults\\Co60Sweeping_Static5.npy"))#*100/StaticRx
Frac6 = np.load(os.path.join(cd,"DoseResults\\Co60Sweeping_Static6.npy"))#*100/StaticRx

motion = ['Static'] * n* 6

df_temp = pd.DataFrame({'Dose': np.concatenate([Frac1, Frac2,Frac3,Frac4,Frac5,Frac6]),
                   'Modality': modality,
                  'Fraction': frac,
                  'Motion': motion})

df = pd.concat([df,df_temp],ignore_index=True)

for x in [Frac1,Frac2,Frac3,Frac4,Frac5,Frac6]:
    rng.shuffle(x)
modality_sum =['Swept Co-60'] * n 
motion_sum = ['Static'] * n   
df_summed_temp = pd.DataFrame({'Dose': np.concatenate([Frac1+ Frac2+Frac3+Frac4+Frac5+Frac6]),
                   'Modality': modality_sum,
                  'Motion': motion_sum})

df_summed = pd.concat([df_summed,df_summed_temp],ignore_index=True)

#%%Add in the circulating VMAT beam

Frac1 = np.load(os.path.join(cd,"DoseResults\\BVResults_VMAT_0.npy"))#*100/SweepingRx
Frac2 = np.load(os.path.join(cd,"DoseResults\\BVResults_VMAT_1.npy"))#*100/SweepingRx
Frac3 = np.load(os.path.join(cd,"DoseResults\\BVResults_VMAT_2.npy"))#*100/SweepingRx
Frac4 = np.load(os.path.join(cd,"DoseResults\\BVResults_VMAT_3.npy"))#*100/SweepingRx
Frac5 = np.load(os.path.join(cd,"DoseResults\\BVResults_VMAT_4.npy"))#*100/SweepingRx
Frac6 = np.load(os.path.join(cd,"DoseResults\\BVResults_VMAT_5.npy"))#*100/SweepingRx

modality = ['VMAT'] * n * 6
motion = ['Circulating'] * n* 6

df_temp = pd.DataFrame({'Dose': np.concatenate([Frac1, Frac2,Frac3,Frac4,Frac5,Frac6]),
                   'Modality': modality,
                  'Fraction': frac,
                  'Motion': motion})

df = pd.concat([df,df_temp],ignore_index=True)

for x in [Frac1,Frac2,Frac3,Frac4,Frac5,Frac6]:
    rng.shuffle(x)
modality_sum =['VMAT'] * n 
motion_sum = ['Circulating'] * n   
df_summed_temp = pd.DataFrame({'Dose': np.concatenate([Frac1+ Frac2+Frac3+Frac4+Frac5+Frac6]),
                   'Modality': modality_sum,
                  'Motion': motion_sum})

df_summed = pd.concat([df_summed,df_summed_temp],ignore_index=True)
#%%Add the static VMAT 
Frac1 = np.load(os.path.join(cd,"DoseResults\\BVResults_VMAT_static.npy"))#*100/SweepingRx
Frac2 = np.load(os.path.join(cd,"DoseResults\\BVResults_VMAT_static_1.npy"))#*100/SweepingRx
Frac3 = np.load(os.path.join(cd,"DoseResults\\BVResults_VMAT_static_2.npy"))#*100/SweepingRx
Frac4 = np.load(os.path.join(cd,"DoseResults\\BVResults_VMAT_static_3.npy"))#*100/SweepingRx
Frac5 = np.load(os.path.join(cd,"DoseResults\\BVResults_VMAT_static_4.npy"))#*100/SweepingRx
Frac6 = np.load(os.path.join(cd,"DoseResults\\BVResults_VMAT_static_5.npy"))#*100/SweepingRx


motion = ['Static'] * n* 6

df_temp = pd.DataFrame({'Dose': np.concatenate([Frac1, Frac2,Frac3,Frac4,Frac5,Frac6]),
                   'Modality': modality,
                  'Fraction': frac,
                  'Motion': motion})

df = pd.concat([df,df_temp],ignore_index=True)

for x in [Frac1,Frac2,Frac3,Frac4,Frac5,Frac6]:
    rng.shuffle(x)
modality_sum =['VMAT'] * n 
motion_sum = ['Static'] * n   
df_summed_temp = pd.DataFrame({'Dose': np.concatenate([Frac1+ Frac2+Frac3+Frac4+Frac5+Frac6]),
                   'Modality': modality_sum,
                  'Motion': motion_sum})

df_summed = pd.concat([df_summed,df_summed_temp],ignore_index=True)
#%%Add in the circulating all VMAT beam

Frac1 = np.load(os.path.join(cd,"DoseResults\\BVResults_allVMAT0.npy"))#*100/SweepingRx
Frac2 = np.load(os.path.join(cd,"DoseResults\\BVResults_allVMAT1.npy"))#*100/SweepingRx
Frac3 = np.load(os.path.join(cd,"DoseResults\\BVResults_allVMAT2.npy"))#*100/SweepingRx
Frac4 = np.load(os.path.join(cd,"DoseResults\\BVResults_allVMAT3.npy"))#*100/SweepingRx
Frac5 = np.load(os.path.join(cd,"DoseResults\\BVResults_allVMAT4.npy"))#*100/SweepingRx
Frac6 = np.load(os.path.join(cd,"DoseResults\\BVResults_allVMAT5.npy"))#*100/SweepingRx

modality = ['allVMAT'] * n * 6
motion = ['Circulating'] * n* 6

df_temp = pd.DataFrame({'Dose': np.concatenate([Frac1, Frac2,Frac3,Frac4,Frac5,Frac6]),
                   'Modality': modality,
                  'Fraction': frac,
                  'Motion': motion})

df = pd.concat([df,df_temp],ignore_index=True)

for x in [Frac1,Frac2,Frac3,Frac4,Frac5,Frac6]:
    rng.shuffle(x)
modality_sum =['allVMAT'] * n 
motion_sum = ['Circulating'] * n   
df_summed_temp = pd.DataFrame({'Dose': np.concatenate([Frac1+ Frac2+Frac3+Frac4+Frac5+Frac6]),
                   'Modality': modality_sum,
                  'Motion': motion_sum})

df_summed = pd.concat([df_summed,df_summed_temp],ignore_index=True)

#%%Add in the static all VMAT beam

Frac1 = np.load(os.path.join(cd,"DoseResults\\BVResults_allVMAT_Static0.npy"))#*100/SweepingRx
Frac2 = np.load(os.path.join(cd,"DoseResults\\BVResults_allVMAT_Static1.npy"))#*100/SweepingRx
Frac3 = np.load(os.path.join(cd,"DoseResults\\BVResults_allVMAT_Static2.npy"))#*100/SweepingRx
Frac4 = np.load(os.path.join(cd,"DoseResults\\BVResults_allVMAT_Static3.npy"))#*100/SweepingRx
Frac5 = np.load(os.path.join(cd,"DoseResults\\BVResults_allVMAT_Static4.npy"))#*100/SweepingRx
Frac6 = np.load(os.path.join(cd,"DoseResults\\BVResults_allVMAT_Static5.npy"))#*100/SweepingRx

motion = ['Static'] * n* 6

df_temp = pd.DataFrame({'Dose': np.concatenate([Frac1, Frac2,Frac3,Frac4,Frac5,Frac6]),
                   'Modality': modality,
                  'Fraction': frac,
                  'Motion': motion})

df = pd.concat([df,df_temp],ignore_index=True)

for x in [Frac1,Frac2,Frac3,Frac4,Frac5,Frac6]:
    rng.shuffle(x)
modality_sum =['allVMAT'] * n 
motion_sum = ['Static'] * n   
df_summed_temp = pd.DataFrame({'Dose': np.concatenate([Frac1+ Frac2+Frac3+Frac4+Frac5+Frac6]),
                   'Modality': modality_sum,
                  'Motion': motion_sum})

df_summed = pd.concat([df_summed,df_summed_temp],ignore_index=True)

#%% Add on circulating TMI

Frac1 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMI0.npy"))#*100/SweepingRx
Frac2 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMI1.npy"))#*100/SweepingRx
Frac3 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMI2.npy"))#*100/SweepingRx
Frac4 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMI3.npy"))#*100/SweepingRx
Frac5 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMI4.npy"))#*100/SweepingRx
Frac6 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMI5.npy"))#*100/SweepingRx

modality = ['TMI'] * n * 6
motion = ['Circulating'] * n* 6

df_temp = pd.DataFrame({'Dose': np.concatenate([Frac1, Frac2,Frac3,Frac4,Frac5,Frac6]),
                   'Modality': modality,
                  'Fraction': frac,
                  'Motion': motion})

df = pd.concat([df,df_temp],ignore_index=True)

for x in [Frac1,Frac2,Frac3,Frac4,Frac5,Frac6]:
    rng.shuffle(x)
modality_sum =['TMI'] * n 
motion_sum = ['Circulating'] * n   
df_summed_temp = pd.DataFrame({'Dose': np.concatenate([Frac1+ Frac2+Frac3+Frac4+Frac5+Frac6]),
                   'Modality': modality_sum,
                  'Motion': motion_sum})

df_summed = pd.concat([df_summed,df_summed_temp],ignore_index=True)

#%% Add on static TMI

Frac1 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMI_Static0.npy"))#*100/SweepingRx
Frac2 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMI_Static1.npy"))#*100/SweepingRx
Frac3 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMI_Static2.npy"))#*100/SweepingRx
Frac4 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMI_Static3.npy"))#*100/SweepingRx
Frac5 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMI_Static4.npy"))#*100/SweepingRx
Frac6 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMI_Static5.npy"))#*100/SweepingRx

modality = ['TMI'] * n * 6
motion = ['Static'] * n* 6

df_temp = pd.DataFrame({'Dose': np.concatenate([Frac1, Frac2,Frac3,Frac4,Frac5,Frac6]),
                   'Modality': modality,
                  'Fraction': frac,
                  'Motion': motion})

df = pd.concat([df,df_temp],ignore_index=True)

for x in [Frac1,Frac2,Frac3,Frac4,Frac5,Frac6]:
    rng.shuffle(x)
modality_sum =['TMI'] * n 
motion_sum = ['Static'] * n   
df_summed_temp = pd.DataFrame({'Dose': np.concatenate([Frac1+ Frac2+Frac3+Frac4+Frac5+Frac6]),
                   'Modality': modality_sum,
                  'Motion': motion_sum})

df_summed = pd.concat([df_summed,df_summed_temp],ignore_index=True)

#%% Add on circulating TMLI

Frac1 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMLI0.npy"))#*100/SweepingRx
Frac2 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMLI1.npy"))#*100/SweepingRx
Frac3 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMLI2.npy"))#*100/SweepingRx
Frac4 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMLI3.npy"))#*100/SweepingRx
Frac5 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMLI4.npy"))#*100/SweepingRx
Frac6 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMLI5.npy"))#*100/SweepingRx

modality = ['TMLI'] * n * 6
motion = ['Circulating'] * n* 6

df_temp = pd.DataFrame({'Dose': np.concatenate([Frac1, Frac2,Frac3,Frac4,Frac5,Frac6]),
                   'Modality': modality,
                  'Fraction': frac,
                  'Motion': motion})

df = pd.concat([df,df_temp],ignore_index=True)

for x in [Frac1,Frac2,Frac3,Frac4,Frac5,Frac6]:
    rng.shuffle(x)
modality_sum =['TMLI'] * n 
motion_sum = ['Circulating'] * n   
df_summed_temp = pd.DataFrame({'Dose': np.concatenate([Frac1+ Frac2+Frac3+Frac4+Frac5+Frac6]),
                   'Modality': modality_sum,
                  'Motion': motion_sum})

df_summed = pd.concat([df_summed,df_summed_temp],ignore_index=True)


#%% Add on static TMLI

Frac1 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMLI_Static0.npy"))#*100/SweepingRx
Frac2 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMLI_Static1.npy"))#*100/SweepingRx
Frac3 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMLI_Static2.npy"))#*100/SweepingRx
Frac4 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMLI_Static3.npy"))#*100/SweepingRx
Frac5 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMLI_Static4.npy"))#*100/SweepingRx
Frac6 = np.load(os.path.join(cd,"DoseResults\\BVResults_TMLI_Static5.npy"))#*100/SweepingRx

motion = ['Static'] * n* 6

df_temp = pd.DataFrame({'Dose': np.concatenate([Frac1, Frac2,Frac3,Frac4,Frac5,Frac6]),
                   'Modality': modality,
                  'Fraction': frac,
                  'Motion': motion})

df = pd.concat([df,df_temp],ignore_index=True)

for x in [Frac1,Frac2,Frac3,Frac4,Frac5,Frac6]:
    rng.shuffle(x)
modality_sum =['TMLI'] * n 
motion_sum = ['Static'] * n   
df_summed_temp = pd.DataFrame({'Dose': np.concatenate([Frac1+ Frac2+Frac3+Frac4+Frac5+Frac6]),
                   'Modality': modality_sum,
                  'Motion': motion_sum})

df_summed = pd.concat([df_summed,df_summed_temp],ignore_index=True)

#%% Add on lowDR VMAT

# Frac1 = np.load(os.path.join(cd,"DoseResults\\BVResults_lowDRVMAT0.npy"))#*100/SweepingRx
# Frac2 = np.load(os.path.join(cd,"DoseResults\\BVResults_lowDRVMAT1.npy"))#*100/SweepingRx
# Frac3 = np.load(os.path.join(cd,"DoseResults\\BVResults_lowDRVMAT2.npy"))#*100/SweepingRx
# Frac4 = np.load(os.path.join(cd,"DoseResults\\BVResults_lowDRVMAT3.npy"))#*100/SweepingRx
# Frac5 = np.load(os.path.join(cd,"DoseResults\\BVResults_lowDRVMAT4.npy"))#*100/SweepingRx
# Frac6 = np.load(os.path.join(cd,"DoseResults\\BVResults_lowDRVMAT5.npy"))#*100/SweepingRx

# modality = ['lowDRVMAT'] * n * 6
# motion = ['Circulating'] * n* 6

# df_temp = pd.DataFrame({'Dose': np.concatenate([Frac1, Frac2,Frac3,Frac4,Frac5,Frac6]),
#                    'Modality': modality,
#                   'Fraction': frac,
#                   'Motion': motion})

# df = pd.concat([df,df_temp],ignore_index=True)

# for x in [Frac1,Frac2,Frac3,Frac4,Frac5,Frac6]:
#     rng.shuffle(x)
# modality_sum =['lowDRVMAT'] * n 
# motion_sum = ['Circulating'] * n   
# df_summed_temp = pd.DataFrame({'Dose': np.concatenate([Frac1+ Frac2+Frac3+Frac4+Frac5+Frac6]),
#                    'Modality': modality_sum,
#                   'Motion': motion_sum})

# df_summed = pd.concat([df_summed,df_summed_temp],ignore_index=True)

#%%Save dataframe
file_name = 'DoseResultsDataFrame.pkl'
df.to_pickle(file_name) 

file_name = 'SummedDoseResultsDataFrame.pkl'
df_summed.to_pickle(file_name) 