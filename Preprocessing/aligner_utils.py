import os

from sys import platform
import sys
if platform == 'linux':
    directory ='/hpc/home/akm87/scripts/coganlab_TIMIT'
    root = '/hpc/home/akm87/workspace/TIMIT'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_TIMIT'
else:
    directory ='C:\\Users\\akm87\\Documents\\github\\coganlab_TIMIT'

utils = os.path.join(directory, 'utils')
sys.path.append(utils)
import config
import numpy as np
import pandas as pd
import h5py


def load_task(which_root, sub, cond, stat_type, model, sig_window=(0.0, 1.0), data_window=(0.0, 1.0)):
    stats_path = os.path.join(which_root, "BIDS", "derivatives", "stats")
    h5_gamma_perm = os.path.join(stats_path, sub, f"{sub}_gamma_perm.h5")

    with h5py.File(h5_gamma_perm, "r") as f:
        X = np.array(f[cond][stat_type])

        ch_names_raw = np.array([
            ch.decode("utf-8") for ch in f[cond]["ch_names"][:]
        ])
        keep_ch_mask = ch_names_raw != "Trigger"
        ch_names = ch_names_raw[keep_ch_mask]

        # mask: (channels, time) significance flags, incl. the Trigger row -
        # drop that row the same way as ch_names so indices line up.
        mask = np.array(f[cond]["mask"])
        mask = mask[keep_ch_mask]

        times = np.array(f[cond]["times"])  # (time,) in seconds

        events = np.array(f[cond]["events"])
        event_ids = np.array(f[cond]["event_ids"])
        event_labels = np.array([
            s.decode("utf-8") for s in f[cond]["event_labels"][:]
        ])

    words = [
        lab.split("/")[-2] if "/" in lab else lab
        for lab in event_labels
    ]

    id_to_word = dict(zip(event_ids, words))

    trial_words = np.array([id_to_word[e] for e in events])

    # A channel counts as significant if ANY timepoint within sig_window
    # (default 0-1 s) is flagged True in the mask.
    time_win = (times >= sig_window[0]) & (times <= sig_window[1])
    sig_chans = mask[:, time_win].any(axis=1)

    # Optionally crop X's time axis down to data_window (independent of
    # sig_window, which is only used to decide channel significance above).
    if data_window is not None:
        data_time_win = (times >= data_window[0]) & (times <= data_window[1])
        X = X[:, :, data_time_win]

    return X, trial_words, ch_names, sig_chans


def align_channels(X1, ch1, X2, ch2, sig1=None, sig2=None):
    """
    Align two datasets by common channel names.

    If sig1/sig2 are given (per-channel significance boolean arrays matching
    ch1/ch2), they are reindexed to the common-channel order too.

    Returns
    -------
    X1, X2, ch_names                       (if sig1/sig2 not given)
    X1, X2, ch_names, sig1, sig2            (if sig1/sig2 given)
    """

    ch1 = np.asarray(ch1)
    ch2 = np.asarray(ch2)

    common = [ch for ch in ch1 if ch in ch2]

    idx1 = [np.where(ch1 == ch)[0][0] for ch in common]
    idx2 = [np.where(ch2 == ch)[0][0] for ch in common]

    X1 = X1[:, idx1, :]
    X2 = X2[:, idx2, :]

    print(f"Keeping {len(common)} common channels")
    print(f"Dropped {len(ch1)-len(common)} channels from dataset 1")
    print(f"Dropped {len(ch2)-len(common)} channels from dataset 2")

    if sig1 is not None and sig2 is not None:
        sig1 = np.asarray(sig1)[idx1]
        sig2 = np.asarray(sig2)[idx2]
        return X1, X2, np.array(common), sig1, sig2

    return X1, X2, np.array(common)


if __name__ == "__main__":
    import gensim.downloader as api

    model = api.load("word2vec-google-news-300")
    DELAY_root = '/hpc/home/akm87/workspace/BIDS-1.0_LexicalDecRepDelay'
    NODELAY_root = '/hpc/home/akm87/workspace/BIDS-1.0_LexicalDecRepNoDelay'

    sub = 'D0100'
    cond = 'stim'
    stat_type = 'zscore'

    X_delay, words_delay, ch_delay, sig_delay = load_task(
        DELAY_root, sub, cond, stat_type, model
    )
    X_nodelay, words_nodelay, ch_nodelay, sig_nodelay = load_task(
        NODELAY_root, sub, cond, stat_type, model
    )

    X_delay, X_nodelay, ch_names, sig_delay, sig_nodelay = align_channels(
        X_delay, ch_delay, X_nodelay, ch_nodelay, sig_delay, sig_nodelay
    )

    # channel counts as significant if flagged in EITHER dataset
    sig_chans = sig_delay | sig_nodelay
    X_delay = X_delay[:, sig_chans, :]
    X_nodelay = X_nodelay[:, sig_chans, :]
    ch_names = ch_names[sig_chans]

    X = np.concatenate([X_delay, X_nodelay], axis=0)
    word_arr = np.concatenate([words_delay, words_nodelay])
    y = np.stack([model[w] for w in word_arr])

    print(f"X shape: {X.shape}, y shape: {y.shape}, ch_names: {len(ch_names)}")