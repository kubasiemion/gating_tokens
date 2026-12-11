#!/usr/bin/env python3
# spectral_batch_pngs.py
# Usage:
#   python3 spectral_batch_pngs.py /path/to/file_or_dir
# Requirements: numpy scipy matplotlib
# Produces PNGs in /tmp/spectral_outputs/

import os
import sys
import json
import glob
import math
import numpy as np
import scipy.signal as sps
import matplotlib
matplotlib.use('Agg')   # non-interactive backend
import matplotlib.pyplot as plt
from scipy.signal import hilbert, butter, filtfilt

OUTDIR = "/tmp/spectral_outputs"
os.makedirs(OUTDIR, exist_ok=True)

def load_trace(path):
    with open(path, 'r') as f:
        data = json.load(f)
    # Prefer explicit chosen-token logprobs
    if 'logprobs' in data and isinstance(data['logprobs'], list) and len(data['logprobs'])>0:
        trace = np.array(data['logprobs'], dtype=float)
    elif 'top_lps' in data and isinstance(data['top_lps'], list) and len(data['top_lps'])>0:
        # top_lps is list of lists; take first element if present
        trace = np.array([row[0] if (isinstance(row, list) and len(row)>0) else 0.0 for row in data['top_lps']], dtype=float)
    else:
        raise ValueError("No per-token logprob found in JSON")
    return trace, data

def preprocess(trace, detrend=True, zscore=True):
    if detrend:
        trace = sps.detrend(trace, type='linear')
    if zscore:
        trace = (trace - trace.mean()) / (trace.std() + 1e-12)
    return trace

def spectrogram(trace, fs=1.0, nperseg=128, noverlap=96, window='hann'):
    f, t, Sxx = sps.spectrogram(trace, fs=fs, window=window, nperseg=nperseg,
                                noverlap=noverlap, detrend='linear', scaling='density', mode='psd')
    return f, t, Sxx

def bandpass(x, low, high, fs=1.0, order=4):
    nyq = 0.5 * fs
    lown = max(low/nyq, 1e-8)
    highn = min(high/nyq, 0.999999)
    if lown >= highn:
        # fallback to a very wide pass
        return x
    b, a = butter(order, [lown, highn], btype='band')
    try:
        return filtfilt(b, a, x)
    except Exception:
        # if filtfilt fails on short signals, fallback to lfilter
        return sps.lfilter(b, a, x)

def inst_amp_phase(x):
    analytic = hilbert(x)
    amp = np.abs(analytic)
    phase = np