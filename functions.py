from IPython.display import display
import av
import json
import io 
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from PIL import Image
import plotly.express as px
from skimage.metrics import mean_squared_error as mse
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.util import crop
from scipy import ndimage, datasets
from scipy.ndimage import uniform_filter, gaussian_filter
from tqdm import tqdm
import yuvio
import sys
import warnings
warnings.filterwarnings('ignore')

def jpeg_compress(orig, quality = 75):
    buffer = io.BytesIO()
    Image.fromarray(orig, 'L').save(buffer, format = "JPEG", quality = quality)
    buffer.seek(0)
    return np.array(Image.open(buffer))

def MSE(orig, pred):
    mse = np.mean(np.square(orig.astype(np.float64) - pred.astype(np.float64)))
    return mse

def mse_from_psnr(psnr, b):
    mse = ((2**b -1)**2)/10**(psnr/10)
    return mse

def comparing_implementations(means, labels, colors, errors, title, xticks = [i for i in range(30, 101, 10)], yticks = [0.70, 0.80, 0.90, 1.00], loc_legend = 'best'):
    qualities = np.arange(30, 99, 5)

    fig, ax = plt.subplots(figsize = (5, 5))

    if errors != 0:
        for media, erro, label, cor in zip (means, errors, labels, colors):
            ax.errorbar(qualities, media, erro, fmt = '-o', label = label, color = cor, markersize = 5)
    else:
        for media, label, cor in zip (means, labels, colors):
            ax.plot(qualities, media, '-o', label = label, color = cor, markersize = 4)
    
    ax.legend(loc = loc_legend)
    ax.grid()
    
    ax.set_title(title, loc = 'left')
    ax.set_xlabel('JPEG Quality')
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticks)
    ax.set_ylabel('MSSIM')
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticks)
    ax.set_ylim([min(yticks), max(yticks)+.01])
    ax.set_xlim([min(xticks)-5, max(xticks)+10])

    return ax, fig

def comparar_implementacoes_lf(dfs, colors, labels, name_lfs, i, f, txs=[1.5, 3, 12, 30, 96], ax=None, loc = 'best'):
    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 4))

    for df, color, label in zip(dfs, colors, labels):
        ax.errorbar(txs, df.iloc[i:f]['mean'], df.iloc[i:f]['std'], fmt='-o', color=color, label=label)
        # print(df.iloc[i:f].index)
    ax.legend(loc = loc, title = 'SSIMs')
    ax.set_xscale('log')
    ax.set_title(name_lfs, loc='left')
    ax.set_xticks(txs)
    ax.set_xticklabels(txs)
    ax.set_xlabel('BPP')
    ax.set_ylabel('MSSIM')
    ax.grid(True, linestyle = '--', alpha = 0.3)
    return ax

def just_errors_lf(dfs_erro, df_ref, labels, colors, i, f, name="", txs=[1.5, 3, 12, 30, 96], ax=None, loc = 'upper right'):
    if ax is None:
        _, ax = plt.subplots()

    for df, color, label in zip(dfs_erro, colors, labels):
        erro_relativa = ((df_ref.iloc[i:f] - df.iloc[i:f]) / df_ref.iloc[i:f]).mean(axis=1, skipna=True) * 100
        ax.plot(txs, erro_relativa, "-o", label=label, color=color, markersize=4)

    ax.set_title(f"{name}", loc="left")
    ax.set_xscale("log")
    ax.set_xlabel("BPP")
    ax.set_xticks(txs)
    ax.set_xticklabels(txs)
    ax.set_ylabel("Relative Error (%)")
    ax.grid(True, linestyle = '--', alpha = 0.3)
    ax.legend(loc = loc, title = 'SSIMs')

    return ax

def comparing_errors_lf(dfs_erro, df_ref, labels, colors, i, f, txs=[1.5, 3, 12, 30, 96], ax=None, com_barra = True, loc = 'upper right', name_lf = False):
    if ax is None:
        fig, ax = plt.subplots()

    if com_barra:
        for df, color, label in zip(dfs_erro, colors, labels):
            erro_media = ((df_ref.iloc[i:f] - df.iloc[i:f]) / df_ref.iloc[i:f]).mean(axis=1, skipna=True) * 100
            erro_std = ((df_ref.iloc[i:f] - df.iloc[i:f]) / df_ref.iloc[i:f]).std(axis=1, skipna=True) * 100
    
            ax.errorbar(txs, erro_media, erro_std, fmt='-o', label=label, color=color, ecolor=to_rgba(color, alpha=0.4))
    else:
        for df, color, label in zip(dfs_erro, colors, labels):
            erro_media = ((df_ref.iloc[i:f] - df.iloc[i:f]) / df_ref.iloc[i:f]).mean(axis=1, skipna=True) * 100

            ax.plot(txs, erro_media, '-o', label=label, color=color, markersize = 4)

    if name_lf:
        ax.set_title(f'Erro relativo (%) - {name_lf}', loc = 'left')
    else:
        ax.set_title('Erro relativo (%)', loc = 'left')
        
    ax.legend(loc = loc, title = 'SSIMs')
    ax.set_xscale('log')
    ax.set_xlabel('BPP')
    ax.set_xticks(txs)
    ax.set_xticklabels(txs)
    ax.set_ylabel('MSSIM')
    return ax