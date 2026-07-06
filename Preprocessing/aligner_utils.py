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


def load_task(which_root, sub, cond, stat_type, model):
    stats_path = os.path.join(which_root, "BIDS", "derivatives", "stats")
    h5_gamma_perm = os.path.join(stats_path, sub, f"{sub}_gamma_perm.h5")

    with h5py.File(h5_gamma_perm, "r") as f:
        X = np.array(f[cond][stat_type])

        ch_names = np.array([
            ch.decode("utf-8")
            for ch in f[cond]["ch_names"][:]
            if ch.decode("utf-8") != "Trigger"
        ])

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

    return X, trial_words, ch_names


def align_channels(X1, ch1, X2, ch2):
    """
    Align two datasets by common channel names.

    Returns
    -------
    X1, X2 : aligned data
    ch_names : common channel names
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

    return X1, X2, np.array(common)


if __name__ == "__main__":
    # from transformers import AutoTokenizer, AutoModelForCausalLM
    import gensim.downloader as api
    import h5py

    model = api.load("word2vec-google-news-300")
    DELAY_root = '/hpc/home/akm87/workspace/BIDS-1.0_LexicalDecRepDelay'
    NODELAY_root = '/hpc/home/akm87/workspace/BIDS-1.0_LexicalDecRepNoDelay'

    sub = 'D0100'
    cond = 'stim'
    stat_type = 'zscore'
    
    X_delay, words_delay, ch_delay = load_task(
        DELAY_root, sub, cond, stat_type, model
    )

    X_nodelay, words_nodelay, ch_nodelay = load_task(
        NODELAY_root, sub, cond, stat_type, model
    )

    # just use common channels
    X_delay, X_nodelay, ch_names = align_channels(
        X_delay, ch_delay,
        X_nodelay, ch_nodelay
    )
    
    # concatenate the two datasets
    X = np.concatenate([X_delay, X_nodelay], axis=0)
    word_arr = np.concatenate([words_delay, words_nodelay])

    # get embeddings for the concatenated words
    y = np.stack([model[w] for w in word_arr])

    print(f"X shape: {X.shape}, y shape: {y.shape}, ch_names: {len(ch_names)}")
