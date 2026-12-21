# -*- coding: utf-8 -*-
"""
Created on Wed Dec  2 15:58:59 2026

@author: Cassidy.Northway
"""
"""
I want to plot:
    Hist dose over one frac circ, static, 6 frac circ, static for all main modalities (2 x 2)
"""
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats
from scipy.stats import norm, cauchy
import seaborn as sns

plt.style.use('ggplot')
sns.set_palette('colorblind')
palette = sns.color_palette("colorblind", n_colors=6)
palette.pop(3)

#%%Load in the dataframes

df = pd.read_pickle('DoseResultsDataFrame.pkl')
df_sum = pd.read_pickle("SummedDoseResultsDataFrame.pkl")

#%%

modalities = ["Stationary Co-60","Swept Co-60", "VMAT", "allVMAT", "TMI","TMLI"]
i = 0

x_lims = [[(1,3.25), (9,15)],
          [(),()],
          [],
          [],
          []]

for modality in modalities:
    x_lim = x_lims[i]
    #Prep SubPlots
    fig, axs = plt.subplots(1, 2, figsize=(8, 4)) 
    
    
    subset = df[df['Modality']==modality]
    subset = subset[subset["Fraction"] == "Fraction 1"]
    
    subset_sum = df_sum[df_sum["Modality"]==modality]
    
    oneFracCirc = subset[subset["Motion"]=="Circulating"]["Dose"].to_numpy()
    mu, std = norm.fit(oneFracCirc)
    
    #oneFracStatic = subset[subset["Motion"]=="Static"]["Dose"].to_numpy()
    
    sixFracCirc = subset_sum[subset_sum["Motion"]=="Circulating"]["Dose"].to_numpy()
    sixFracStatic = subset_sum[subset_sum["Motion"]=="Static"]["Dose"].to_numpy()
    
    sns.histplot( data=oneFracCirc,stat="density", ax = axs[0], color = palette [i], 
                 alpha = 0.5,
                 edgecolor="none",
                 binwidth= 0.05)
    x = np.linspace(np.min(oneFracCirc),np.max(oneFracCirc), 200)
    mu, std = norm.fit(oneFracCirc)
    axs[0].plot(x, norm.pdf(x, mu, std), color = palette[i])
                  
    #sns.histplot( data=oneFracStatic,stat="density", ax = axs[0,1],  color = palette [i],
                 # alpha = 0.5,
                 # edgecolor="none",
                 # binwidth= 0.05)
    #x = np.linspace(np.min(oneFracStatic),np.max(oneFracStatic), 200)
    #mu, std = norm.fit(oneFracStatic)
    #axs[0,1].plot(x, norm.pdf(x, mu, std), color = palette[i])
    
    sns.histplot( data=sixFracCirc,stat="density", ax = axs[1], color = palette [i],
                 alpha = 0.5,
                 edgecolor="none",
                 binwidth= 0.1)
    x = np.linspace(sixFracCirc.min(), sixFracCirc.max(), 200)
    mu, std = norm.fit(sixFracCirc)
    #loc, scale = cauchy.fit(sixFracCirc)
    axs[1].plot(x, norm.pdf(x, mu, std), color = palette[i])
    #axs[1,0].plot(x,cauchy.pdf(x,loc=loc,scale=scale))
    res = stats.normaltest(sixFracCirc)
    print(res.pvalue)
    
    
    #sns.histplot( data=sixFracStatic,stat="density", ax = axs[1,1], color = palette [i],
    #              alpha = 0.5,
    #              edgecolor="none",
    #              binwidth= 0.1)
    # x = np.linspace(sixFracStatic.min(), sixFracStatic.max(), 200)
    # mu, std = norm.fit(sixFracStatic)
    # axs[1,1].plot(x, norm.pdf(x, mu, std), color = palette[i])

    axs[0].set_xlabel("Dose (Gy)")
    axs[1].set_xlabel("Dose (Gy)")
    
    axs[0].set_title("Circulating Blood after 1 Fx", size = "large",
                       fontfamily = 'sans-serif', color = '#555555')
    #axs[0,1].set_title("Static Blood after 1 Fx", size = "large",
                       #fontfamily = 'sans-serif', color = '#555555')
    axs[1].set_title("Circulating Blood after 6 Fx", size = "large",
                       fontfamily = 'sans-serif', color = '#555555')
    #axs[1,1].set_title("Static Blood after 6 Fx", size = "large",
                       #fontfamily = 'sans-serif', color = '#555555')
    
    axs[0].set_ylabel("Probabilty Density")
    #axs[1,0].set_ylabel("Probabilty Density")
    axs[1].set_ylabel("")
    #axs[1,1].set_ylabel("")
    
    fig.suptitle(modality, fontsize=14,  y=1)
    plt.subplots_adjust(hspace = 0.3, wspace=0.2)
    plt.show()
    i += 1

    
