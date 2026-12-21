# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 17:03:38 2026

@author: Cassidy.Northway
"""
from scipy.stats import levene
import pandas as pd
import numpy as np
from itertools import combinations
#%%
from scipy import stats


def conover_squared_ranks(*groups, center="mean"):
    """Conover squared ranks test for equality of dispersion across >=2 groups."""
    cleaned = [np.asarray(g, dtype=float) for g in groups]
    k = len(cleaned)
    if k < 2:
        raise ValueError("At least two groups are required.")

    ns = np.array([len(g) for g in cleaned])
    N = ns.sum()

    deviations = []
    for g in cleaned:
        loc = np.mean(g) if center == "mean" else np.median(g)
        deviations.append(np.abs(g - loc))

    all_dev = np.concatenate(deviations)
    ranks = stats.rankdata(all_dev, method="average")
    sq_ranks = ranks**2

    # Split squared ranks back into groups
    splits = np.cumsum(ns[:-1])
    group_sq_ranks = np.split(sq_ranks, splits)
    S = np.array([np.sum(sr) for sr in group_sq_ranks])

    s_bar = np.mean(sq_ranks)
    d_sq = (np.sum(ranks**4) - N * (s_bar**2)) / (N - 1)
    stat = (np.sum((S**2) / ns) - N * (s_bar**2)) / d_sq

    df = k - 1
    p_value = stats.chi2.sf(stat, df=df)
    return stat, p_value


#%%Import data
df_sum = pd.read_pickle("SummedDoseResultsDataFrame.pkl")
df_sum = df_sum[df_sum['Motion']=="Circulating"]

a = df_sum[df_sum["Modality"]=="Stationary Co-60"]
a = a["Dose"].to_numpy()

b = df_sum[df_sum["Modality"]=="Swept Co-60"]
b = b["Dose"].to_numpy()

c = df_sum[df_sum["Modality"]=="VMAT"]
c = c["Dose"].to_numpy()

d = df_sum[df_sum["Modality"]=="TMI"]
d = d["Dose"].to_numpy()

e = df_sum[df_sum["Modality"]=="TMLI"]
e = e["Dose"].to_numpy()





# Brown-Forsythe test (median-centered; also the default in SciPy)
bf_stat, bf_p = levene(a,b,c,d,e, center="median")

# Classic mean-centered Levene's test
lev_stat, lev_p = levene(a,b,c,d,e, center="mean")

# Conover
stat, p_value = conover_squared_ranks(a,b,c,d,e, center="mean")

print(f"Brown-Forsythe: stat={bf_stat:.4f}, p={bf_p}")
print(f"Levene (mean):  stat={lev_stat:.4f}, p={lev_p}")

#%%Pair-wise

group_names = df_sum['Modality'].unique()
pair_results = []

for g1, g2 in combinations(group_names, 2):
    s1 = df_sum.loc[df_sum['Modality'] == g1, 'Dose'].dropna()
    s2 = df_sum.loc[df_sum['Modality'] == g2, 'Dose'].dropna()
    
    stat, p_val = stats.levene(s1, s2, center="trimmed")
    pair_results.append({'pair': f'{g1} vs {g2}', 'statistic': stat, 'p_value': p_val})

pair_df = pd.DataFrame(pair_results)
pair_df['p_adj'] = stats.false_discovery_control(pair_df['p_value'], method='bh')
print(pair_df)