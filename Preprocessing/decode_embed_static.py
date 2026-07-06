"""
run_all_subjects.py

Loops over all subjects in the BIDS layout, runs the full HG → word2vec embedding
decoding pipeline, and saves per-subject arrays to disk.

Saved per subject (in <save_root>/<sub>/):
    X.npy              – (words, channels, time)
    y.npy              – (words, embedding_dim)
    word_list.npy      – (words,)  strings
    trial_ids.npy      – (words,)  ints
    keep_channels.npy  – boolean channel mask
    keep_trials.npy    – boolean trial mask (applied to X/y already)
    keep_chan_names.npy– channel name strings
    y_te_true.npy      – list of arrays, true embeddings per fold
    y_te_pred.npy      – list of arrays, predicted embeddings per fold
    y_tr_true.npy      – list of arrays, true training embeddings per fold
    y_tr_pred.npy      – list of arrays, predicted training embeddings per fold
    y_te_pred_shuff.npy– list of (10, n_test, emb_dim) arrays per fold
    real_cos.npy       – (n_folds,) mean diagonal cosine per fold
    real_accs.npy      – (n_folds,) top-1 accuracy per fold
    shuff_cos.npy      – (n_folds,) mean shuffled cosine per fold
    shuff_accs.npy     – (n_folds * 10,) shuffled top-1 accuracies
    metrics.txt        – human-readable summary

NOTES: 
- D28, D29, D30 have a different events.tsv structure and are currently skipped.
    Can add them in later


## Version history
v1.0: Initial version, based on the notebook pipeline. Uses word2vec embeddings
  and ridge regression decoding. Saves all relevant arrays for later analysis and
  plotting.
v2.0: Attempting to correct sampling bias.
  Introduces sample weighting at the sentence level to reduce the influence of over-represented 
  sentences during model training.
  Each word-level training example is assigned a weight equal to the inverse frequency of its 
  corresponding sentence in the dataset. These weights are passed to the regression model during 
  fitting and scale each sample’s contribution to the loss function. This ensures that sentences appearing 
  more frequently do not disproportionately influence the learned mapping, effectively balancing the 
  contribution of sentences rather than raw word tokens.
"""

# ──────────────────────────────────────────────────────────────────────────────
# Imports
# ──────────────────────────────────────────────────────────────────────────────
import os
import sys
from sys import platform
import gensim.downloader as api
from collections import Counter



if platform == "linux":
    directory = "/hpc/home/akm87/scripts/coganlab_TIMIT"
    root = "/hpc/home/akm87/workspace/TIMIT"
elif platform == "darwin":
    directory = "/Users/areti/Documents/Duke/CoganLab/coganlab_TIMIT"
else:
    directory = "C:\\Users\\akm87\\Documents\\github\\coganlab_TIMIT"
    root = "C:\\Users\\akm87\\Box\\TIMIT"

utils = os.path.join(directory, "utils")
sys.path.append(utils)
sys.path.append(directory)

import config
import numpy as np
import pandas as pd
# import torch
import mne
from mne_bids import BIDSPath
from bids import BIDSLayout
# from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import Ridge

from aligner_utils import build_embedding_w2v

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────
task_v = 1.0
task_name = "TIMIT"
HOME = os.path.expanduser("~")
LAB_root = config.LAB_root
load_from = os.path.join(
    LAB_root, f"BIDS-{task_v}_{task_name}", "BIDS"
)
layout = BIDSLayout(load_from, derivatives=True)
sent_root = os.path.join(layout.root, "derivatives", "TIMIT")

SAVE_ROOT = os.path.join(layout.root, 'derivatives', 'decode_static', 'v2')
os.makedirs(SAVE_ROOT, exist_ok=True)
N_CV_SPLITS = 10
N_SHUFFLE = 10
RIDGE_ALPHA = 100
BAD_CHAN_THRESH = 0.5
BAD_TRIAL_THRESH = 0.5
WINDOW_SIZE_SEC = 2.0

# ──────────────────────────────────────────────────────────────────────────────
# Helper functions  (identical to notebook versions)
# ──────────────────────────────────────────────────────────────────────────────

def load_events(root, sub):
    sub_dfs = []
    for run in range(1, 5):
        try:
            fname = f"sub-{sub}_task-TIMIT_acq-01_run-0{run}_events.tsv"
            df = pd.read_csv(
                os.path.join(root, f"sub-{sub}", "ieeg", fname), sep="\t"
            )
            df["run"] = run
            df["sub"] = sub
            df["stim"] = df["path"].apply(
                lambda x: os.path.basename(x).split(".")[0]
            )
            sub_dfs.append(df)
        except FileNotFoundError:
            print(f"  [events] run {run} not found, skipping.")
    return pd.concat(sub_dfs, ignore_index=True)


def load_word_alignments(trial_num, dfs):
    fname = (
        os.path.join(sent_root, dfs.iloc[trial_num].path).replace(".WAV", ".WRD")
    )
    df_align = pd.read_csv(fname, sep=r"\s+", names=["start", "end", "word"])
    df_align["start_sec"] = df_align["start"] / 16000
    df_align["end_sec"] = df_align["end"] / 16000
    return df_align


def load_sentence_embedding(trial_num, df_emb):
    return (
        df_emb[df_emb.sentence_id == trial_num]
        .groupby("word_pos")
        .first()
        .reset_index()
    )


def drop_bad_channels(X, threshold=0.5):
    if X.size == 0:
        return X, np.ones(X.shape[1], dtype=bool)
    n_trials = X.shape[0]
    bad_trial_mask = np.isnan(X).any(axis=2)
    frac_bad = bad_trial_mask.sum(axis=0) / n_trials
    keep_mask = frac_bad <= threshold
    print(f"  Dropped {np.sum(~keep_mask)} channels")
    return X[:, keep_mask, :], keep_mask


def drop_bad_trials(X, threshold=0.5):
    if X.size == 0:
        print("  Dropped 0 trials")
        return X, np.ones(X.shape[0], dtype=bool)
    n_channels = X.shape[1]
    bad_channel_mask = np.isnan(X).any(axis=2)
    frac_bad = bad_channel_mask.sum(axis=1) / n_channels
    keep_mask = frac_bad <= threshold
    print(f"  Dropped {np.sum(~keep_mask)} trials")
    return X[keep_mask, :, :], keep_mask


# def sample_fold(X, y, train_idx, test_idx):
#     from ieeg.calc.oversample import mixup2

#     X_, y_ = X.copy(), y.copy()
#     X_train, X_test = X_[train_idx], X_[test_idx]
#     y_train, y_test = y_[train_idx], y_[test_idx]
#     mixup2(X_train, y_train, 0)

#     is_nan_test = np.isnan(X_test)
#     if is_nan_test.any():
#         X_test[is_nan_test] = np.random.normal(0, 1, int(np.sum(is_nan_test)))

#     return X_train, X_test, y_train, y_test
def sample_fold(
    X,
    y,
    train_idx,
    test_idx
):
    """Sample a fold of data for cross-validation."""
    from ieeg.calc.fast import mixup
    from ieeg.calc.oversample import mixup2

    X_, y_ = X.copy(), y.copy()
    X_train, X_test = X_[train_idx], X_[test_idx]
    y_train, y_test = np.array(y_)[train_idx], np.array(y_)[test_idx]

    is_nan_train = np.isnan(X_train)
    if is_nan_train.any():
        X_train[is_nan_train] = np.random.normal(0, 1, int(np.sum(is_nan_train)))

    is_nan_test = np.isnan(X_test)
    if is_nan_test.any():
        X_test[is_nan_test] = np.random.normal(0, 1, int(np.sum(is_nan_test)))
    
    return X_train, X_test, y_train, y_test

# ──────────────────────────────────────────────────────────────────────────────
# Load model once (shared across subjects)
# ──────────────────────────────────────────────────────────────────────────────
model = api.load("word2vec-google-news-300")


# ──────────────────────────────────────────────────────────────────────────────
# Discover subjects
# ──────────────────────────────────────────────────────────────────────────────
hg_deriv = os.path.join(layout.root, "derivatives", "HG")
all_subs = sorted(
    d for d in os.listdir(hg_deriv)
    if d.startswith("sub-") and os.path.isdir(os.path.join(hg_deriv, d))
)
# Strip the "sub-" prefix to get just the IDs
all_subs = [s.replace("sub-", "") for s in all_subs]
print(f"Found {len(all_subs)} subjects: {all_subs}\n")

# all_subs = ['D0046']

# ──────────────────────────────────────────────────────────────────────────────
# Per-subject loop
# ──────────────────────────────────────────────────────────────────────────────
for sub in all_subs:
    print(f"\n{'='*60}")
    print(f"  Subject: {sub}")
    print(f"{'='*60}")

    save_dir = os.path.join(SAVE_ROOT, f"sub-{sub}")
    os.makedirs(save_dir, exist_ok=True)

    # ── 1. Load neural data ──────────────────────────────────────────────────
    try:
        trial_fpath = BIDSPath(
            root=hg_deriv,
            subject=sub,
            task="TIMIT",
            description="trial",
            suffix="epo",
            extension=".fif",
            check=False,
        ).fpath
        trial_in = mne.read_epochs(trial_fpath, preload=True)
    except Exception as e:
        print(f"  [SKIP] Could not load epochs: {e}")
        continue

    try:
        sig_fpath = BIDSPath(
            root=hg_deriv,
            subject=sub,
            task="TIMIT",
            description="sigmask",
            suffix="stats",
            extension=".npz",
            check=False,
        ).fpath
        sig_e = np.load(sig_fpath, allow_pickle=True)
        sig_names = sig_e["ch_names"][sig_e["sig_chans"]].tolist()
    except Exception as e:
        print(f"  [SKIP] Could not load sig mask: {e}")
        continue

    print(f"  Keeping {len(sig_names)} significant channels")
    trial = trial_in.copy().pick(sig_names)

    # ── 2. Load events & build sentence embeddings ───────────────────────────
    try:
        dfs = load_events(layout.root, sub)
    except Exception as e:
        print(f"  [SKIP] Could not load events: {e}")
        continue

    sentences = dfs.text.to_list()
    print(f"  {len(sentences)} sentences loaded.")
    sentence_counts = Counter(sentences)
    sentence_id_map = {s: i for i, s in enumerate(sorted(set(sentences)))}
    trial_sentence_weights  = {
        sid: 1.0 / sentence_counts[sentences[sid]]
        for sid in range(len(sentences))
    }
    df_emb = build_embedding_w2v(sentences, model)

    # ── 3. Build word-level X / y arrays ────────────────────────────────────
    X_list, y_list, word_list, trial_ids, weight_list = [], [], [], [], []
    times = trial.times
    n_samples = int(WINDOW_SIZE_SEC * trial.info["sfreq"])
    sentence_ids = []

    for tr in range(len(trial)):
        tr_data = trial.get_data(copy=True)[tr]
        df_align = load_word_alignments(tr, dfs)
        emb_sent = load_sentence_embedding(tr, df_emb)

        w = trial_sentence_weights[tr]   # <-- FIX: assign once per trial

        for (_, align_row), (_, emb_row) in zip(
            df_align.iterrows(), emb_sent.iterrows()
        ):
            center_idx = np.searchsorted(times, align_row.start_sec)
            start_idx = center_idx - n_samples // 2
            end_idx = center_idx + n_samples // 2

            hg_word = tr_data[:, start_idx:end_idx]

            X_list.append(hg_word)
            y_list.append(np.array(emb_row.token_emb))
            word_list.append(align_row.word)
            trial_ids.append(tr)
            weight_list.append(w)


    X = np.stack(X_list)        # words × channels × time
    y = np.stack(y_list)        # words × embedding_dim
    word_arr = np.array(word_list)
    trial_id_arr = np.array(trial_ids)
    weights = np.array(weight_list)
    print(f"  Raw X: {X.shape}, y: {y.shape}")

    # ── 4. Clean ─────────────────────────────────────────────────────────────
    X, keep_channels = drop_bad_channels(X, BAD_CHAN_THRESH)
    X, keep_trials = drop_bad_trials(X, BAD_TRIAL_THRESH)

    # Apply trial mask to labels
    y = y[keep_trials]
    word_arr = word_arr[keep_trials]
    trial_id_arr = trial_id_arr[keep_trials]

    chans = list(trial.ch_names)
    keep_chan_names = np.array([chans[i] for i in range(len(chans)) if keep_channels[i]])

    if X.shape[0] < N_CV_SPLITS:
        print(f"  [SKIP] Too few trials ({X.shape[0]}) for {N_CV_SPLITS}-fold CV.")
        continue

    print(f"  Clean X: {X.shape}, y: {y.shape}")

    # ── 5. Cross-validated decoding ──────────────────────────────────────────
    cv = StratifiedGroupKFold(n_splits=N_CV_SPLITS)
    splits = list(cv.split(X, word_arr, groups=trial_id_arr))

    y_tr_true, y_tr_pred = [], []
    y_te_true, y_te_pred = [], []
    y_tr_word, y_te_word = [], []
    tr_idxs, te_idxs = [],[]
    y_te_pred_shuff = []
    Ws = []

    for fold_i, (tr_idx, te_idx) in enumerate(splits):
        X_tr, X_te, y_tr, y_te = sample_fold(X, y, tr_idx, te_idx)
        tr_words = word_arr[tr_idx]
        te_words = word_arr[te_idx]
        y_tr_word.append(tr_words)
        y_te_word.append(te_words)
        tr_idxs.append(tr_idx)
        te_idxs.append(te_idx)

        # Flatten
        X_train_flat = X_tr.reshape(X_tr.shape[0], -1)
        X_test_flat = X_te.reshape(X_te.shape[0], -1)

        # Scale
        scaler_X = StandardScaler()
        X_train_flat = scaler_X.fit_transform(X_train_flat)
        X_test_flat = scaler_X.transform(X_test_flat)

        scaler_y = StandardScaler()
        y_train_z = scaler_y.fit_transform(y_tr)
        y_test_z = scaler_y.transform(y_te)

        # Fit
        ridge = Ridge(alpha=RIDGE_ALPHA)
        ridge.fit(X_train_flat, y_train_z, sample_weight=weights[tr_idx])
        Ws.append(ridge.coef_)

        y_pred_tr = scaler_y.inverse_transform(ridge.predict(X_train_flat))
        y_pred_te = scaler_y.inverse_transform(ridge.predict(X_test_flat))

        y_tr_true.append(y_tr)
        y_tr_pred.append(y_pred_tr)
        y_te_true.append(y_te)
        y_te_pred.append(y_pred_te)

        # Shuffled baselines
        fold_shuff = []
        for _ in range(N_SHUFFLE):
            y_shuff = np.random.permutation(y_tr.copy())
            shuff_ridge = Ridge(alpha=RIDGE_ALPHA)
            shuff_ridge.fit(X_train_flat, scaler_y.transform(y_shuff))
            fold_shuff.append(
                scaler_y.inverse_transform(shuff_ridge.predict(X_test_flat))
            )
        y_te_pred_shuff.append(fold_shuff)

        print(f"  Fold {fold_i+1}/{N_CV_SPLITS} done: train={len(tr_idx)}, test={len(te_idx)}")

    # ── 6. Compute metrics ───────────────────────────────────────────────────
    real_cos, real_accs, real5_accs = [], [], []
    for true, pred in zip(y_te_true, y_te_pred):
        cos = cosine_similarity(true, pred)
        real_cos.append(float(np.mean(np.diag(cos))))
        real_accs.append(float(np.mean([np.argmax(cos[i]) == i for i in range(len(true))])))
        real5_accs.append(float(np.mean([i in np.argsort(cos[i])[::-1][:5] for i in range(len(true))])))

    shuff_cos, shuff_accs, shuff5_accs = [], [], []
    for true, shuff_list in zip(y_te_true, y_te_pred_shuff):
        fold_scores = []
        for shuff_pred in shuff_list:
            cos = cosine_similarity(true, shuff_pred)
            fold_scores.append(float(np.mean(np.diag(cos))))
            shuff_accs.append(float(np.mean([np.argmax(cos[i]) == i for i in range(len(true))])))
            shuff5_accs.append(float(np.mean([i in np.argsort(cos[i])[::-1][:5] for i in range(len(true))])))
        shuff_cos.append(float(np.mean(fold_scores)))

    print(f"\n  Cosine:  real={np.mean(real_cos):.4f}  shuff={np.mean(shuff_cos):.4f}")
    print(f"  Top-1:   real={np.mean(real_accs):.4f}  shuff={np.mean(shuff_accs):.4f}")
    print(f"  Top-5:   real={np.mean(real5_accs):.4f}  shuff={np.mean(shuff5_accs):.4f}")

    # ── 7. Save ──────────────────────────────────────────────────────────────
    np.save(os.path.join(save_dir, "X.npy"), X)
    np.save(os.path.join(save_dir, "y.npy"), y)
    np.save(os.path.join(save_dir, "Ws.npy"), np.array(Ws))
    np.save(os.path.join(save_dir, "word_list.npy"), word_arr)
    np.save(os.path.join(save_dir, "trial_ids.npy"), trial_id_arr)
    np.save(os.path.join(save_dir, "keep_channels.npy"), keep_channels)
    np.save(os.path.join(save_dir, "keep_trials.npy"), keep_trials)
    np.save(os.path.join(save_dir, "keep_chan_names.npy"), keep_chan_names)
    np.save(os.path.join(save_dir, "tr_idx.npy"), np.array(tr_idxs,dtype=object))
    np.save(os.path.join(save_dir, "te_idx.npy"), np.array(te_idxs,dtype=object))
    
    # CV result lists saved as object arrays so ragged shapes are handled
    np.save(os.path.join(save_dir, "y_te_true.npy"),      np.array(y_te_true,      dtype=object))
    np.save(os.path.join(save_dir, "y_te_pred.npy"),      np.array(y_te_pred,      dtype=object))
    np.save(os.path.join(save_dir, "y_tr_true.npy"),      np.array(y_tr_true,      dtype=object))
    np.save(os.path.join(save_dir, "y_tr_pred.npy"),      np.array(y_tr_pred,      dtype=object))
    np.save(os.path.join(save_dir, "y_te_pred_shuff.npy"),np.array(y_te_pred_shuff,dtype=object))
    np.save(os.path.join(save_dir, "y_tr_word.npy"), np.array(y_tr_word, dtype=object))
    np.save(os.path.join(save_dir, "y_te_word.npy"), np.array(y_te_word, dtype=object))

    np.save(os.path.join(save_dir, "real_cos.npy"),  np.array(real_cos))
    np.save(os.path.join(save_dir, "real_accs.npy"), np.array(real_accs))
    np.save(os.path.join(save_dir, "shuff_cos.npy"), np.array(shuff_cos))
    np.save(os.path.join(save_dir, "shuff_accs.npy"),np.array(shuff_accs))

    with open(os.path.join(save_dir, "metrics.txt"), "w") as f:
        f.write(f"Subject: {sub}\n")
        f.write(f"X shape: {X.shape}\n")
        f.write(f"y shape: {y.shape}\n")
        f.write(f"Kept channels: {keep_chan_names.tolist()}\n\n")
        f.write(f"Mean real cosine:     {np.mean(real_cos):.6f}\n")
        f.write(f"Mean shuffled cosine: {np.mean(shuff_cos):.6f}\n")
        f.write(f"Mean real top-1 acc:  {np.mean(real_accs):.6f}\n")
        f.write(f"Mean shuff top-1 acc: {np.mean(shuff_accs):.6f}\n")
        f.write(f"Mean real top-5 acc:  {np.mean(real5_accs):.6f}\n")
        f.write(f"Mean shuff top-5 acc: {np.mean(shuff5_accs):.6f}\n")

    print(f"  Saved to {save_dir}")

print("\n\nAll subjects complete.")