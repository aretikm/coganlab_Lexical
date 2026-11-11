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

def _resolve_conds(available_conds, cond):
    """Turn the user-facing `cond` argument into a concrete list of condition
    group names that exist in this subject's h5 file.
 
    `cond` can be:
      - an exact group name ('repeat_stimon')             -> [that name]
      - a list/tuple/set of exact names                    -> the subset present
      - a substring not matching any exact name ('stimon')  -> every present
        group name containing that substring
    """
    if isinstance(cond, (list, tuple, set)):
        resolved = [c for c in cond if c in available_conds]
        missing = [c for c in cond if c not in available_conds]
        if missing:
            print(f"  [load_task] requested cond(s) not found, skipping: {missing}")
        if not resolved:
            raise ValueError(f"None of the requested conds {list(cond)} were found "
                              f"among available conds {available_conds}")
        return resolved
 
    if cond in available_conds:
        return [cond]
 
    resolved = [c for c in available_conds if cond in c]
    if not resolved:
        raise ValueError(f"No condition matches '{cond}' (exact or substring) "
                          f"among available conds {available_conds}")
    return resolved



def _load_single_cond(f, cond, stat_type, sig_window, data_window):
    """Load one condition group from an already-open h5py.File, returning the
    same pieces the original single-cond load_task computed."""
    X = np.array(f[cond][stat_type])
 
    ch_names_raw = np.array([
        ch.decode("utf-8") for ch in f[cond]["ch_names"][:]
    ])
    keep_ch_mask = ch_names_raw != "Trigger"
    ch_names = ch_names_raw[keep_ch_mask]
 
    mask = np.array(f[cond]["mask"])
    mask = mask[keep_ch_mask]
 
    times = np.array(f[cond]["times"])
 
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
 
    time_win = (times >= sig_window[0]) & (times <= sig_window[1])
    sig_chans = mask[:, time_win].any(axis=1)
 
    if data_window is not None:
        data_time_win = (times >= data_window[0]) & (times <= data_window[1])
        X = X[:, :, data_time_win]
        times = times[data_time_win]
 
    return dict(X=X, trial_words=trial_words, ch_names=ch_names,
                sig_chans=sig_chans, times=times)


def _concat_conds(per_cond, resolved_conds):
    """Channel-align and concatenate multiple loaded conditions along the
    trial axis into one X / trial_words / ch_names / sig_chans set."""
    if len(per_cond) == 1:
        d = per_cond[0]
        return d["X"], d["trial_words"], d["ch_names"], d["sig_chans"]
 
    # Channels should already match across conds recorded in the same
    # session, but don't assume it - take the intersection (order = first
    # cond's order) and warn if any condition needed trimming.
    common_ch = per_cond[0]["ch_names"]
    for d in per_cond[1:]:
        if not np.array_equal(d["ch_names"], common_ch):
            common_ch = np.array([c for c in common_ch if c in set(d["ch_names"])])
    if any(not np.array_equal(d["ch_names"], common_ch) for d in per_cond):
        print(f"  [load_task] channel sets differ across {resolved_conds}; "
              f"using {len(common_ch)} common channels")
 
    # Time axis should match after identical data_window cropping; if it
    # doesn't (e.g. slightly different sampling per cond), trim every
    # condition down to the shortest one rather than failing outright.
    min_t = min(d["X"].shape[-1] for d in per_cond)
    if any(d["X"].shape[-1] != min_t for d in per_cond):
        print(f"  [load_task] time-axis length differs across {resolved_conds}; "
              f"trimming all to {min_t} samples")
 
    Xs, words_list, sig_list = [], [], []
    for d, c in zip(per_cond, resolved_conds):
        ch_idx = np.array([np.where(d["ch_names"] == ch)[0][0] for ch in common_ch])
        Xs.append(d["X"][:, ch_idx, :min_t])
        words_list.append(d["trial_words"])
        sig_list.append(d["sig_chans"][ch_idx])
        print(f"    + {c}: {d['X'].shape[0]} trials, {len(ch_idx)} channels")
 
    X = np.concatenate(Xs, axis=0)
    trial_words = np.concatenate(words_list)
    # Channel counts as significant if flagged in ANY included condition
    sig_chans = np.any(np.stack(sig_list, axis=0), axis=0)
 
    return X, trial_words, common_ch, sig_chans
 
 
def load_task(which_root, sub, cond, stat_type, sig_window=(0.0, 1.0), data_window=(0.0, 1.0)):
    """
    `cond` can be:
      - an exact condition name, e.g. 'repeat_stimon' (original behavior)
      - a substring, e.g. 'stimon', matched against every condition group
        present for this subject (so for a subject with repeat_stimon,
        decision_stimon, and passive_stimon, 'stimon' loads all three; for a
        subject missing passive_stimon, it loads whichever two exist)
      - an explicit list/tuple of condition names, e.g. ['repeat_stimon',
        'decision_stimon'] - only those present for this subject are used,
        with a printed note for any missing ones
 
    All matched conditions are loaded, channel-aligned, and concatenated
    along the trial axis into one X / trial_words array. Per-channel
    significance (sig_chans) is OR'd across every included condition - a
    channel counts as significant if it's flagged significant in ANY of them.
    """
    stats_path = os.path.join(which_root, "BIDS", "derivatives", "stats")
    h5_gamma_perm = os.path.join(stats_path, sub, f"{sub}_gamma_perm.h5")
 
    with h5py.File(h5_gamma_perm, "r") as f:
        available_conds = list(f.keys())
        resolved_conds = _resolve_conds(available_conds, cond)
        print(f"  [load_task] cond={cond!r} -> {resolved_conds}")
 
        per_cond = [_load_single_cond(f, c, stat_type, sig_window, data_window)
                    for c in resolved_conds]
 
    return _concat_conds(per_cond, resolved_conds)


def load_task_single(which_root, sub, cond, stat_type, sig_window=(0.0, 1.0), data_window=(0.0, 1.0)):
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
    # import gensim.downloader as api

    # model = api.load("word2vec-google-news-300")
    DELAY_root = '/hpc/home/akm87/workspace/BIDS-1.0_LexicalDecRepDelay'
    NODELAY_root = '/hpc/home/akm87/workspace/BIDS-1.0_LexicalDecRepNoDelay'

    sub = 'D0024'
    cond = 'stim'
    stat_type = 'zscore'

    X_delay, words_delay, ch_delay, sig_delay = load_task(
        DELAY_root, sub, cond, stat_type
    )
    X_nodelay, words_nodelay, ch_nodelay, sig_nodelay = load_task(
        NODELAY_root, sub, cond, stat_type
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
    # y = np.stack([model[w] for w in word_arr])

    print(f"X shape: {X.shape}, y shape: {y.shape}, ch_names: {len(ch_names)}")