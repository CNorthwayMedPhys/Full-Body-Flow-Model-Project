# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 16:33:01 2026

@author: Cassidy.Northway
"""
import matplotlib.pyplot as plt
import pandas as pd
import ptitprince as pt
import seaborn as sns

#Load in dataframe
df = pd.read_pickle('SummedDoseResultsDataFrame.pkl')
df= df[df['Motion']=='Circulating']
#df = df.drop(df[df['Modality']=='allVMAT'].index)
#%%
MODALITY = ["Stationary Co-60", "Swept Co-60", "VMAT",'allVMAT', "TMI", "TMLI"]
fig, ax = plt.subplots(figsize=(7, 10))

pt.half_violinplot(x="Dose", y="Modality", data=df, palette = 'colorblind',
                   inner=None,width=1, ax=ax)

# for i, modality in enumerate(MODALITY):
#     # Subset the data
#     data = df[df["Modality"] == modality]
    
#     # Jitter the values on the vertical axis
#     y = i + np.random.uniform(high=0.3, size=len(data))
    
#     # Select the values of the horizontal axis
#     x = data["Dose"]
    
#     # Add the rain using the scatter method.
#     ax.scatter(x, y, alpha=0.25)

# # 1. Calculate outlier bounds (1.5 * IQR) per category
# q1 = df.groupby('Modality', observed=False)['Dose'].transform('quantile', 0.25)
# q3 = df.groupby('Modality', observed=False)['Dose'].transform('quantile', 0.75)
# iqr = q3 - q1

# outliers = df[
#     (df['Dose'] < (q1 - 1.5 * iqr)) | (df['Dose'] > (q3 + 1.5 * iqr))
# ]

# # 3. Overlay jittered outliers
# sns.stripplot(
#     data=outliers,
#     x='Dose',
#     y='Modality',
#     jitter=0.1,
#     size=4,
#     alpha = 0.6,
#     ax=ax,
#     palette = 'colorblind',
# )


boxplot_data = [
    df[df["Modality"] == modality]["Dose"].values 
    for modality in MODALITY
]


# The style of the line that represents the median.
medianprops = {"linewidth": 1.5, "color": "#a9a9a9", "solid_capstyle": "butt"}
# The style of the box ... This is also used for the whiskers
boxprops = {"linewidth": 1.5, "color": "#a9a9a9"}

# Vertical positions for the boxplots
# Positions are shifted now
SHIFT = 0
POSITIONS = [0 + SHIFT, 1 + SHIFT, 2 + SHIFT, 3+ SHIFT, 4+SHIFT,  5+SHIFT]

ax.boxplot(boxplot_data,
           vert=False, 
    positions=POSITIONS, 
    manage_ticks=False,
    showfliers = False, # Do not show the outliers beyond the caps.
    showcaps = False,   # Do not show the caps
    medianprops = medianprops,
    whiskerprops = boxprops,
    boxprops = boxprops,
    widths = 0.2)

# Finally, add labels and a title
ax.set_xlabel("Dose (Gy)", fontsize=15)
ax.set_ylabel("", fontsize=15)
ax.set_title("Dose to Blood after 6 Fx", fontsize=18)
ax.set_ylim(top=-0.75)

# Change size of tick labels
ax.tick_params(labelsize=13)

#%%Repeat above for a single fraction

#Load in dataframe
df = pd.read_pickle('DoseResultsDataFrame.pkl')
df= df[df['Motion']=='Circulating']
df =df[df['Fraction']=='Fraction 1']

#%%
MODALITY = ["Stationary Co-60", "Swept Co-60", "VMAT",'allVMAT', "TMI", "TMLI"]
fig, ax = plt.subplots(figsize=(7, 10))

pt.half_violinplot(x="Dose", y="Modality", data=df, palette = 'colorblind',
                   inner=None,width=1, ax=ax)

# for i, modality in enumerate(MODALITY):
#     # Subset the data
#     data = df[df["Modality"] == modality]
    
#     # Jitter the values on the vertical axis
#     y = i + np.random.uniform(high=0.3, size=len(data))
    
#     # Select the values of the horizontal axis
#     x = data["Dose"]
    
#     # Add the rain using the scatter method.
#     ax.scatter(x, y, alpha=0.25)

# # 1. Calculate outlier bounds (1.5 * IQR) per category
# q1 = df.groupby('Modality', observed=False)['Dose'].transform('quantile', 0.25)
# q3 = df.groupby('Modality', observed=False)['Dose'].transform('quantile', 0.75)
# iqr = q3 - q1

# outliers = df[
#     (df['Dose'] < (q1 - 1.5 * iqr)) | (df['Dose'] > (q3 + 1.5 * iqr))
# ]

# # 3. Overlay jittered outliers
# sns.stripplot(
#     data=outliers,
#     x='Dose',
#     y='Modality',
#     jitter=0.1,
#     size=4,
#     alpha = 0.6,
#     ax=ax,
#     palette = 'colorblind',
# )


boxplot_data = [
    df[df["Modality"] == modality]["Dose"].values 
    for modality in MODALITY
]


# The style of the line that represents the median.
medianprops = {"linewidth": 1.5, "color": "#a9a9a9", "solid_capstyle": "butt"}
# The style of the box ... This is also used for the whiskers
boxprops = {"linewidth": 1.5, "color": "#a9a9a9"}

# Vertical positions for the boxplots
# Positions are shifted now
SHIFT = 0
POSITIONS = [0 + SHIFT, 1 + SHIFT, 2 + SHIFT, 3+ SHIFT, 4+SHIFT, 5+SHIFT]

ax.boxplot(boxplot_data,
           vert=False, 
    positions=POSITIONS, 
    manage_ticks=False,
    showfliers = False, # Do not show the outliers beyond the caps.
    showcaps = False,   # Do not show the caps
    medianprops = medianprops,
    whiskerprops = boxprops,
    boxprops = boxprops,
    widths = 0.2)

# Finally, add labels and a title
ax.set_xlabel("Dose (Gy)", fontsize=15)
ax.set_ylabel("", fontsize=15)
ax.set_title("Dose to Blood after 1 Fx", fontsize=18)
ax.set_ylim(top=-0.75)

# Change size of tick labels
ax.tick_params(labelsize=13)

