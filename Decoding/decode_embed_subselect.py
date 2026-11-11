"""
decode_embed_learning_curve.py

Learning-curve version of decode_embed_static.py.

For a SINGLE subject:
    1. Hold out one fixed test set.
    2. Use the remaining trials as the training pool.
    3. Repeatedly subsample increasing amounts of the training pool.
    4. Fit HG -> word2vec embedding Ridge regression.
    5. Predict embeddings for the same fixed test trials.
    6. Evaluate cosine similarity and word-identification accuracy.

This tests how decode-embedding performance changes as the amount of
available training data increases.
"""

import os
import sys
from sys import platform

if platform == "linux":
    directory = "/hpc/home/akm87/scripts/coganlab_TIMIT"
elif platform == "darwin":
    directory = "/Users/areti/Documents/Duke/CoganLab/coganlab_TIMIT"
else:
    directory = "C:\\Users\\akm87\\Documents\\github\\coganlab_TIMIT"

utils = os.path.join(directory, "utils")
sys.path.append(utils)
sys.path.append(directory)

import config
import numpy as np
import pandas as pd
import gensim.downloader as api

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import make_scorer

from aligner_utils import load_task, align_channels


# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

LAB_root = config.LAB_root

DELAY_root = os.path.join(LAB_root, "BIDS-1.0_LexicalDecRepDelay")
NODELAY_root = os.path.join(LAB_root, "BIDS-1.0_LexicalDecRepNoDelay")

COND_DELAY = "stimon"
COND_NODELAY = "passive_stimon"

STAT_TYPE = "zscore"
SIG_WINDOW = (0, 1)
DATA_WINDOW = (0, 1)

USE_SIG_CHANS_ONLY = True
USE_SCORER = "cosine"
MODE = "both"

if MODE == "both":
    version = "v1"
elif MODE == "delay":
    version = "v2"
elif MODE == "nodelay":
    version = "v3"

if COND_DELAY == "stimon" and COND_NODELAY == "stimon":
    version += "_allstimon"

if "resp" in COND_DELAY or "resp" in COND_NODELAY:
    version += "_prod_pre"
else:
    version += f"_delay-{COND_DELAY}_nodelay-{COND_NODELAY}"

SAVE_ROOT = os.path.join(LAB_root, "decode_lexical", "decode_embed", version)

BAD_CHAN_THRESH = 0.5
BAD_TRIAL_THRESH = 0.5

# Learning curve
SUB = "D0024"

TEST_FRAC = 0.1

TRAIN_FRACS = np.array([
    0.05, 0.10, 0.15, 0.20,
    0.30, 0.40, 0.50, 0.60,
    0.70, 0.80, 0.90, 1.00
])

N_REPEATS = 50
MIN_TRAIN_SIZE = 10

ALPHAS = np.logspace(1, 2, 10)
ALPHA_CV_FOLDS = 5

DO_SHUFFLE = True
N_SHUFFLE = 5

RANDOM_STATE = 42


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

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


def fill_nans(X, rng):
    X = X.copy()
    nan_mask = np.isnan(X)

    if nan_mask.any():
        X[nan_mask] = rng.normal(0, 1, int(np.sum(nan_mask)))

    return X


def mean_diag_cosine_score(y_true, y_pred):
    cos = cosine_similarity(y_true, y_pred)
    return float(np.mean(np.diag(cos)))


cosine_scorer = make_scorer(
    mean_diag_cosine_score,
    greater_is_better=True
)


def get_subs(which_root):
    stats_path = os.path.join(
        which_root,
        "BIDS",
        "derivatives",
        "stats"
    )

    if not os.path.isdir(stats_path):
        return set()

    out = set()

    for d in os.listdir(stats_path):
        h5_path = os.path.join(
            stats_path,
            d,
            f"{d}_gamma_perm.h5"
        )

        if os.path.isfile(h5_path):
            out.add(d)

    return out


def load_data(
    mode,
    sub,
    cond_delay,
    cond_nodelay,
    stat_type,
    model,
    sig_window,
    data_window
):

    if mode == "delay":

        X_delay, words_delay, ch_delay, sig_delay = load_task(
            DELAY_root,
            sub,
            cond_delay,
            stat_type,
            sig_window=sig_window,
            data_window=data_window
        )

        sig_chans = sig_delay
        word_arr = words_delay

        if USE_SIG_CHANS_ONLY:
            X_delay = X_delay[:, sig_chans, :]
            ch_names = ch_delay[sig_chans]
            print(
                f"  Keeping {np.sum(sig_chans)}/"
                f"{len(sig_chans)} significant channels"
            )
        else:
            ch_names = ch_delay

        X = X_delay.copy()

    elif mode == "nodelay":

        X_nodelay, words_nodelay, ch_nodelay, sig_nodelay = load_task(
            NODELAY_root,
            sub,
            cond_nodelay,
            stat_type,
            sig_window=sig_window,
            data_window=data_window
        )

        sig_chans = sig_nodelay
        word_arr = words_nodelay

        if USE_SIG_CHANS_ONLY:
            X_nodelay = X_nodelay[:, sig_chans, :]
            ch_names = ch_nodelay[sig_chans]
            print(
                f"  Keeping {np.sum(sig_chans)}/"
                f"{len(sig_chans)} significant channels"
            )
        else:
            ch_names = ch_nodelay

        X = X_nodelay.copy()

    elif mode == "both":

        X_delay, words_delay, ch_delay, sig_delay = load_task(
            DELAY_root,
            sub,
            cond_delay,
            stat_type,
            sig_window=sig_window,
            data_window=data_window
        )

        X_nodelay, words_nodelay, ch_nodelay, sig_nodelay = load_task(
            NODELAY_root,
            sub,
            cond_nodelay,
            stat_type,
            sig_window=sig_window,
            data_window=data_window
        )

        X_delay, X_nodelay, ch_names, sig_delay, sig_nodelay = align_channels(
            X_delay,
            ch_delay,
            X_nodelay,
            ch_nodelay,
            sig_delay,
            sig_nodelay
        )

        sig_chans = sig_delay | sig_nodelay

        if USE_SIG_CHANS_ONLY:
            X_delay = X_delay[:, sig_chans, :]
            X_nodelay = X_nodelay[:, sig_chans, :]
            ch_names = ch_names[sig_chans]

            print(
                f"  Keeping {np.sum(sig_chans)}/"
                f"{len(sig_chans)} significant channels"
            )

        X = np.concatenate(
            [X_delay, X_nodelay],
            axis=0
        )

        word_arr = np.concatenate(
            [words_delay, words_nodelay]
        )

    in_vocab = np.array([
        w in model
        for w in word_arr
    ])

    if not in_vocab.all():
        print(
            f"  Dropping {np.sum(~in_vocab)} "
            "words not in embedding vocab"
        )

    X = X[in_vocab]
    word_arr = word_arr[in_vocab]

    y = np.stack([
        model[w]
        for w in word_arr
    ])

    print(f"  X: {X.shape}, y: {y.shape}")

    return X, y, word_arr, ch_names, sig_chans


# ──────────────────────────────────────────────────────────────────────────────
# Identification
# ──────────────────────────────────────────────────────────────────────────────

def identify_embeddings(y_true, y_pred, candidate_words, candidate_embeddings, true_words):

    cos = cosine_similarity(y_pred, candidate_embeddings)

    order = np.argsort(cos, axis=1)[:, ::-1]

    word_to_idx = {
        word: i
        for i, word in enumerate(candidate_words)
    }

    true_idx = np.array([
        word_to_idx[word]
        for word in true_words
    ])

    ranks = np.array([
        np.where(order[i] == true_idx[i])[0][0]
        for i in range(len(true_idx))
    ])

    top1 = float(np.mean(ranks == 0))
    top5 = float(np.mean(ranks < min(5, len(candidate_words))))

    true_cos = np.array([
        cos[i, true_idx[i]]
        for i in range(len(true_idx))
    ])

    mean_corr = float(np.mean(true_cos))

    return top1, top5, mean_corr


# ──────────────────────────────────────────────────────────────────────────────
# Load embedding model + subject
# ──────────────────────────────────────────────────────────────────────────────

model = api.load("word2vec-google-news-300")

sub = SUB

save_dir = os.path.join(
    SAVE_ROOT,
    f"sub-{sub}",
    "learning_curve"
)

os.makedirs(save_dir, exist_ok=True)

X, y, word_arr, ch_names, sig_chans = load_data(
    MODE,
    sub,
    COND_DELAY,
    COND_NODELAY,
    STAT_TYPE,
    model,
    SIG_WINDOW,
    DATA_WINDOW
)

X, keep_channels = drop_bad_channels(
    X,
    BAD_CHAN_THRESH
)

X, keep_trials = drop_bad_trials(
    X,
    BAD_TRIAL_THRESH
)

y = y[keep_trials]
word_arr = word_arr[keep_trials]

n_total = X.shape[0]

print(f"  Clean HG: {X.shape}")
print(f"  Embeddings: {y.shape}")


# ──────────────────────────────────────────────────────────────────────────────
# Fixed test set
# ──────────────────────────────────────────────────────────────────────────────

all_idx = np.arange(n_total)

train_pool_idx, test_idx = train_test_split(
    all_idx,
    test_size=TEST_FRAC,
    random_state=RANDOM_STATE
)

n_pool = len(train_pool_idx)

X_test_raw = X[test_idx]
y_test = y[test_idx]
words_test = word_arr[test_idx]


# ──────────────────────────────────────────────────────────────────────────────
# Candidate sets
# ──────────────────────────────────────────────────────────────────────────────

# Local: words represented in fixed test set
candidate_words = np.unique(words_test)
candidate_embeddings = np.stack([
    model[w]
    for w in candidate_words
])

# Global: every word available for this subject
global_candidate_words = np.unique(word_arr)
global_candidate_embeddings = np.stack([
    model[w]
    for w in global_candidate_words
])

chance_top1 = 1 / len(candidate_words)
chance_top1_global = 1 / len(global_candidate_words)

print(f"  Held-out test: {len(test_idx)} trials")
print(f"  Training pool: {n_pool} trials")
print(f"  Local candidates: {len(candidate_words)}")
print(f"  Global candidates: {len(global_candidate_words)}")


np.save(
    os.path.join(save_dir, "test_idx.npy"),
    test_idx
)

np.save(
    os.path.join(save_dir, "train_pool_idx.npy"),
    train_pool_idx
)

np.save(
    os.path.join(save_dir, "candidate_words.npy"),
    candidate_words
)

np.save(
    os.path.join(save_dir, "global_candidate_words.npy"),
    global_candidate_words
)


# ──────────────────────────────────────────────────────────────────────────────
# Training sizes
# ──────────────────────────────────────────────────────────────────────────────

train_sizes = sorted(set(
    n
    for n in (
        int(round(f * n_pool))
        for f in TRAIN_FRACS
    )
    if MIN_TRAIN_SIZE <= n <= n_pool
))

print(
    f"  Training sizes: {train_sizes}"
)


# ──────────────────────────────────────────────────────────────────────────────
# Learning curve
# ──────────────────────────────────────────────────────────────────────────────

rows = []

master_rng = np.random.default_rng(
    RANDOM_STATE
)

for n_train in train_sizes:

    print(
        f"\n  n_train = {n_train}"
    )

    for rep in range(N_REPEATS):

        rep_seed = master_rng.integers(
            0,
            2**32 - 1
        )

        rng = np.random.default_rng(
            rep_seed
        )

        # Independent random subset
        sub_idx = rng.choice(
            train_pool_idx,
            size=n_train,
            replace=False
        )

        X_train_raw = X[sub_idx]
        y_train = y[sub_idx]

        X_train_flat = fill_nans(
            X_train_raw.reshape(
                X_train_raw.shape[0],
                -1
            ),
            rng
        )

        X_test_flat = fill_nans(
            X_test_raw.reshape(
                X_test_raw.shape[0],
                -1
            ),
            rng
        )

        # --------------------------------------------------------------
        # HG scaling
        # --------------------------------------------------------------

        scaler_X = StandardScaler()

        X_train_z = scaler_X.fit_transform(
            X_train_flat
        )

        X_test_z = scaler_X.transform(
            X_test_flat
        )

        # --------------------------------------------------------------
        # Embedding scaling
        # --------------------------------------------------------------

        scaler_y = StandardScaler()

        y_train_z = scaler_y.fit_transform(
            y_train
        )

        # --------------------------------------------------------------
        # Fit HG -> embedding
        # --------------------------------------------------------------

        n_inner_folds = min(
            ALPHA_CV_FOLDS,
            n_train
        )

        if USE_SCORER == "cosine":

            ridge = RidgeCV(
                alphas=ALPHAS,
                cv=n_inner_folds,
                scoring=cosine_scorer
            )

        else:

            ridge = RidgeCV(
                alphas=ALPHAS,
                cv=n_inner_folds
            )

        ridge.fit(
            X_train_z,
            y_train_z
        )

        # --------------------------------------------------------------
        # Predict held-out embeddings
        # --------------------------------------------------------------

        y_pred_z = ridge.predict(
            X_test_z
        )

        y_pred = scaler_y.inverse_transform(
            y_pred_z
        )

        # Direct prediction cosine
        direct_cos = cosine_similarity(
            y_test,
            y_pred
        )

        mean_cos = float(
            np.mean(
                np.diag(direct_cos)
            )
        )

        # --------------------------------------------------------------
        # Local identification
        # --------------------------------------------------------------

        top1, top5, mean_true_cos = identify_embeddings(
            y_test,
            y_pred,
            candidate_words,
            candidate_embeddings,
            words_test
        )

        # --------------------------------------------------------------
        # Global identification
        # --------------------------------------------------------------

        top1_global, top5_global, mean_true_cos_global = identify_embeddings(
            y_test,
            y_pred,
            global_candidate_words,
            global_candidate_embeddings,
            words_test
        )

        row = {
            "subject": sub,
            "n_total": n_total,
            "n_pool": n_pool,
            "n_train": n_train,
            "train_frac": n_train / n_pool,
            "repeat": rep,
            "alpha": float(ridge.alpha_),
            "mean_cos": mean_cos,
            "top1": top1,
            "top5": top5,
            "mean_true_cos": mean_true_cos,
            "top1_global": top1_global,
            "top5_global": top5_global,
            "mean_true_cos_global": mean_true_cos_global,
        }

        # --------------------------------------------------------------
        # Shuffle control
        # --------------------------------------------------------------

        if DO_SHUFFLE:

            shuff_cos = []
            shuff_top1 = []
            shuff_top5 = []
            shuff_top1_global = []
            shuff_top5_global = []

            for s in range(N_SHUFFLE):

                perm = rng.permutation(
                    n_train
                )

                shuff_ridge = Ridge(
                    alpha=ridge.alpha_
                )

                shuff_ridge.fit(
                    X_train_z,
                    y_train_z[perm]
                )

                shuff_pred_z = shuff_ridge.predict(
                    X_test_z
                )

                shuff_pred = scaler_y.inverse_transform(
                    shuff_pred_z
                )

                cos = cosine_similarity(
                    y_test,
                    shuff_pred
                )

                shuff_cos.append(
                    float(
                        np.mean(
                            np.diag(cos)
                        )
                    )
                )

                s_top1, s_top5, _ = identify_embeddings(
                    y_test,
                    shuff_pred,
                    candidate_words,
                    candidate_embeddings,
                    words_test
                )

                s_top1_global, s_top5_global, _ = identify_embeddings(
                    y_test,
                    shuff_pred,
                    global_candidate_words,
                    global_candidate_embeddings,
                    words_test
                )

                shuff_top1.append(
                    s_top1
                )

                shuff_top5.append(
                    s_top5
                )

                shuff_top1_global.append(
                    s_top1_global
                )

                shuff_top5_global.append(
                    s_top5_global
                )

            row["shuff_cos"] = float(
                np.mean(shuff_cos)
            )

            row["shuff_top1"] = float(
                np.mean(shuff_top1)
            )

            row["shuff_top5"] = float(
                np.mean(shuff_top5)
            )

            row["shuff_top1_global"] = float(
                np.mean(shuff_top1_global)
            )

            row["shuff_top5_global"] = float(
                np.mean(shuff_top5_global)
            )

        rows.append(row)

    print(
        f"  n_train={n_train}: done"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Save
# ──────────────────────────────────────────────────────────────────────────────

results_df = pd.DataFrame(
    rows
)

results_df.to_csv(
    os.path.join(
        save_dir,
        "learning_curve_results.csv"
    ),
    index=False
)

print(
    f"\nSaved to {save_dir}"
)