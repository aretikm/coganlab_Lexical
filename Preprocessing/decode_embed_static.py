"""
decode_embed_static.py

Loops over all subjects common to the LexicalDecRepDelay and LexicalDecRepNoDelay
BIDS projects, runs the HG -> word2vec embedding decoding pipeline on the
lexical (single-word) task, and saves per-subject arrays to disk.

This replaces the TIMIT sentence-alignment pipeline (run_all_subjects.py).
Sentence-based word alignment, HG epoch windowing, and significant-channel
filtering are no longer needed because aligner_utils.load_task() already
returns word-level (words, channels, time) arrays straight from the
gamma_perm.h5 stats files, pre-aligned to trial/word identity.

Saved per subject (in <save_root>/<sub>/):
    X.npy              - (words, channels, time), concatenated Delay + NoDelay
    y.npy              - (words, embedding_dim)
    word_list.npy      - (words,)  strings
    keep_channels.npy  - boolean channel mask (post NaN-based cleaning)
    keep_trials.npy    - boolean trial/word mask (applied to X/y already)
    keep_chan_names.npy- channel name strings (post cleaning)
    Ws.npy             - ridge coefficients per fold
    y_te_true.npy / y_te_pred.npy       - true / predicted test embeddings per fold
    y_tr_true.npy / y_tr_pred.npy       - true / predicted train embeddings per fold
    y_te_pred_shuff.npy- (10, n_test, emb_dim) shuffled predictions per fold
    real_cos.npy / real_accs.npy        - per-fold real cosine / top-1 accuracy
    shuff_cos.npy / shuff_accs.npy      - shuffled cosine / top-1 accuracy
    metrics.txt        - human-readable summary

## Design decisions vs. the TIMIT (run_all_subjects.py) pipeline
- Significant-channel filtering now uses each dataset's per-timepoint 'mask'
  (from the gamma_perm.h5 stats file) collapsed to one flag per channel: a
  channel counts as significant if ANY timepoint in SIG_WINDOW (default 0-1 s)
  is flagged. A channel is kept if significant in EITHER the Delay or NoDelay
  dataset (sig_delay | sig_nodelay) - swap to `&` for "significant in both".
- No sample weighting: the TIMIT v2 script inverse-weighted by sentence
  frequency; there is no equivalent grouping structure applied here (uniform
  weights).
- CV is a plain KFold on word identity (word_arr) - there is no
  sentence/trial grouping to preserve, since each row of X is already a
  standalone word presentation. Stratification isn't used because some words
  have as few as 2 repeats, too few for N_CV_SPLITS-fold stratification.
- Ridge alpha is chosen per fold via RidgeCV over an alpha grid (ALPHAS),
  scored by mean diagonal cosine similarity rather than default R^2.

NOTE: adjust SAVE_ROOT below to wherever you want combined Delay/NoDelay
decoding outputs to live - it currently defaults to a "decode_static_lexical"
folder alongside the two BIDS project roots.

VERSION HISTORY:
v1: both
v2: delay
v3: nodelay
"""

# ──────────────────────────────────────────────────────────────────────────────
# Imports
# ──────────────────────────────────────────────────────────────────────────────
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
import gensim.downloader as api
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GroupKFold, LeaveOneOut, LeaveOneGroupOut
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import make_scorer
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from einops import rearrange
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
SIG_WINDOW = (0.0, 1)  # seconds; a channel is "significant" if flagged anywhere in this window
DATA_WINDOW = (0.0, 1) # seconds; crop X to this window (independent of sig_window)
USE_SIG_CHANS_ONLY = True
USE_SCORER = 'cosine'  # 'cosine' or 'r2'
MODE = 'both'  # 'delay', 'nodelay', or 'both' (concatenate Delay + NoDelay)
# PCA_EMBED_DIM = 50  # int for fixed n_components, or float in (0,1) for variance-explained

if MODE == 'both':
    version = 'v1'
elif MODE == 'delay':
    version = 'v2'
elif MODE == 'nodelay':
    version = 'v3'

if COND_DELAY == 'stimon' and COND_NODELAY == 'stimon':
    version += '_allstimon'
else:
    version += f"_delay-{COND_DELAY}_nodelay-{COND_NODELAY}"

SAVE_ROOT = os.path.join(LAB_root, "decode_lexical", 'decode_embed', f"{version}")
os.makedirs(SAVE_ROOT, exist_ok=True)

N_CV_SPLITS = 10
N_SHUFFLE = 50
ALPHAS = np.logspace(1, 2, 10)  # np.logspace(-3, 4, 20) grid searched by RidgeCV; widen if best_alpha hits an edge
ALPHA_CV_FOLDS = 5              # inner CV folds RidgeCV uses on the training data
BAD_CHAN_THRESH = 0.5
BAD_TRIAL_THRESH = 0.5
MIN_SIG_CHANS=15

# ──────────────────────────────────────────────────────────────────────────────
# Helper functions
# ──────────────────────────────────────────────────────────────────────────────
def to_object_array(lst):
    """Safely build a 1-D object array from a list of per-fold arrays whose
    shapes may differ across folds (e.g. KFold splits aren't perfectly even,
    and now that candidates are test-fold-local, n_candidates itself varies
    fold to fold too).

    np.array(lst, dtype=object) is NOT safe for this: if several items happen
    to share a shape and only one or two differ, numpy's shape-inference
    tries to build a uniform array first and can raise a broadcasting error
    instead of falling back to object storage. Pre-allocating and assigning
    by index sidesteps that entirely.
    """
    arr = np.empty(len(lst), dtype=object)
    for i, item in enumerate(lst):
        arr[i] = item
    return arr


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


def mean_diag_cosine_score(y_true, y_pred):
    """Mean diagonal cosine similarity: true_i vs predicted_i, averaged over rows.
    Used as the scoring function RidgeCV optimizes over when picking alpha,
    so alpha selection matches the same metric used in final evaluation."""
    cos = cosine_similarity(y_true, y_pred)
    return float(np.mean(np.diag(cos)))


cosine_scorer = make_scorer(mean_diag_cosine_score, greater_is_better=True)


def sample_fold(X, y, train_idx, test_idx):
    """Sample a fold of data for cross-validation, filling any NaNs."""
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


def get_subs(which_root):
    """Return a list of subject IDs in a BIDS project root."""
    stats_path = os.path.join(which_root, "BIDS", "derivatives", "stats")
    if not os.path.isdir(stats_path):
        return set()
    out = set()
    for d in os.listdir(stats_path):
        h5_path = os.path.join(stats_path, d, f"{d}_gamma_perm.h5")
        if os.path.isfile(h5_path):
            out.add(d)
    return out


def get_common_subjects(delay_root, nodelay_root):
    """Subjects that have a gamma_perm.h5 stats file in both BIDS projects."""
    delay_subs = get_subs(delay_root)
    nodelay_subs = get_subs(nodelay_root)
    common = sorted(delay_subs & nodelay_subs)
    print(f"  {len(delay_subs)} subjects in Delay, {len(nodelay_subs)} in NoDelay, "
          f"{len(common)} common.")
    return common


# def load_data(mode, sub, cond, stat_type, model, sig_window, data_window):
#     """Load and align Delay / NoDelay data for a single subject.
    
#     allows to run single task or multiple tasks (Delay and NoDelay) for a single subject. Returns X, y, words, channels, and significant channel mask.
#     """
#     if mode == "delay":
#         X_delay, words_delay, ch_delay, sig_delay = load_task(
#             DELAY_root, sub, COND, STAT_TYPE, sig_window=SIG_WINDOW, data_window=DATA_WINDOW
#         )
#         sig_chans = sig_delay
#         word_arr = words_delay
#         if USE_SIG_CHANS_ONLY:
#             X_delay = X_delay[:, sig_chans, :]
#             ch_names = ch_delay[sig_chans]
#             print(f"  Keeping {n_sig}/{len(sig_chans)} significant channels")
#         else:
#             ch_names = ch_delay
#             print("  Keeping all aligned channels (USE_SIG_CHANS_ONLY=False)")

#         X = X_delay.copy()
        
#     elif mode == "nodelay":
#         X_nodelay, words_nodelay, ch_nodelay, sig_nodelay = load_task(
#             NODELAY_root, sub, COND, STAT_TYPE, sig_window=SIG_WINDOW, data_window=DATA_WINDOW
#         )
#         sig_chans = sig_nodelay
#         word_arr = words_nodelay
#         if USE_SIG_CHANS_ONLY:
#             X_nodelay = X_nodelay[:, sig_chans, :]
#             ch_names = ch_nodelay[sig_chans]
#             print(f"  Keeping {n_sig}/{len(sig_chans)} significant channels")
#         else:
#             ch_names = ch_nodelay
#             print("  Keeping all aligned channels (USE_SIG_CHANS_ONLY=False)")

#         X = X_nodelay.copy()

#     elif mode == 'both':
#         X_delay, words_delay, ch_delay, sig_delay = load_task(
#             DELAY_root, sub, COND, STAT_TYPE, sig_window=SIG_WINDOW, data_window=DATA_WINDOW
#         )
#         X_nodelay, words_nodelay, ch_nodelay, sig_nodelay = load_task(
#             NODELAY_root, sub, COND, STAT_TYPE, sig_window=SIG_WINDOW, data_window=DATA_WINDOW
#         )
#         X_delay, X_nodelay, ch_names, sig_delay, sig_nodelay = align_channels(
#             X_delay, ch_delay, X_nodelay, ch_nodelay, sig_delay, sig_nodelay
#         )
#         sig_chans = sig_delay | sig_nodelay
#         n_sig = np.sum(sig_chans)

#         if USE_SIG_CHANS_ONLY:
#             X_delay = X_delay[:, sig_chans, :]
#             X_nodelay = X_nodelay[:, sig_chans, :]
#             ch_names = ch_names[sig_chans]
#             print(f"  Keeping {n_sig}/{len(sig_chans)} significant channels")
#         else:
#             print("  Keeping all aligned channels (USE_SIG_CHANS_ONLY=False)")

#         X = np.concatenate([X_delay, X_nodelay], axis=0)
#         word_arr = np.concatenate([words_delay, words_nodelay])

#     in_vocab = np.array([w in model for w in word_arr])
#     if not in_vocab.all():
#         print(f"  Dropping {np.sum(~in_vocab)} words not in embedding vocab")
#     X = X[in_vocab]
#     word_arr = word_arr[in_vocab]

#     y = np.stack([model[w] for w in word_arr])

#     print(f"  X: {X.shape}, y: {y.shape}")
#     return X, y, word_arr, ch_names, sig_chans
    
def load_data(mode, sub, cond_delay, cond_nodelay, stat_type, model, sig_window, data_window):
    """Load and align Delay / NoDelay data for a single subject.

    cond_delay is used for the Delay root, cond_nodelay for the NoDelay root -
    these can differ (e.g. all stimon conditions from Delay, but only the
    passive condition from NoDelay).
    """
    if mode == "delay":
        X_delay, words_delay, ch_delay, sig_delay = load_task(
            DELAY_root, sub, cond_delay, stat_type, sig_window=sig_window, data_window=data_window
        )
        sig_chans = sig_delay
        word_arr = words_delay
        if USE_SIG_CHANS_ONLY:
            X_delay = X_delay[:, sig_chans, :]
            ch_names = ch_delay[sig_chans]
            print(f"  Keeping {np.sum(sig_chans)}/{len(sig_chans)} significant channels")
        else:
            ch_names = ch_delay
            print("  Keeping all aligned channels (USE_SIG_CHANS_ONLY=False)")

        X = X_delay.copy()

    elif mode == "nodelay":
        X_nodelay, words_nodelay, ch_nodelay, sig_nodelay = load_task(
            NODELAY_root, sub, cond_nodelay, stat_type, sig_window=sig_window, data_window=data_window
        )
        sig_chans = sig_nodelay
        word_arr = words_nodelay
        if USE_SIG_CHANS_ONLY:
            X_nodelay = X_nodelay[:, sig_chans, :]
            ch_names = ch_nodelay[sig_chans]
            print(f"  Keeping {np.sum(sig_chans)}/{len(sig_chans)} significant channels")
        else:
            ch_names = ch_nodelay
            print("  Keeping all aligned channels (USE_SIG_CHANS_ONLY=False)")

        X = X_nodelay.copy()

    elif mode == 'both':
        X_delay, words_delay, ch_delay, sig_delay = load_task(
            DELAY_root, sub, cond_delay, stat_type, sig_window=sig_window, data_window=data_window
        )
        X_nodelay, words_nodelay, ch_nodelay, sig_nodelay = load_task(
            NODELAY_root, sub, cond_nodelay, stat_type, sig_window=sig_window, data_window=data_window
        )
        X_delay, X_nodelay, ch_names, sig_delay, sig_nodelay = align_channels(
            X_delay, ch_delay, X_nodelay, ch_nodelay, sig_delay, sig_nodelay
        )
        sig_chans = sig_delay | sig_nodelay
        n_sig = np.sum(sig_chans)

        if USE_SIG_CHANS_ONLY:
            X_delay = X_delay[:, sig_chans, :]
            X_nodelay = X_nodelay[:, sig_chans, :]
            ch_names = ch_names[sig_chans]
            print(f"  Keeping {n_sig}/{len(sig_chans)} significant channels")
        else:
            print("  Keeping all aligned channels (USE_SIG_CHANS_ONLY=False)")

        X = np.concatenate([X_delay, X_nodelay], axis=0)
        word_arr = np.concatenate([words_delay, words_nodelay])

    in_vocab = np.array([w in model for w in word_arr])
    if not in_vocab.all():
        print(f"  Dropping {np.sum(~in_vocab)} words not in embedding vocab")
    X = X[in_vocab]
    word_arr = word_arr[in_vocab]

    y = np.stack([model[w] for w in word_arr])

    print(f"  X: {X.shape}, y: {y.shape}")
    return X, y, word_arr, ch_names, sig_chans

# ──────────────────────────────────────────────────────────────────────────────
# Load model once (shared across subjects)
# ──────────────────────────────────────────────────────────────────────────────
model = api.load("word2vec-google-news-300")

# ──────────────────────────────────────────────────────────────────────────────
# Discover subjects
# ──────────────────────────────────────────────────────────────────────────────

if MODE == 'both':
    all_subs = get_common_subjects(DELAY_root, NODELAY_root)
elif MODE == 'delay':
    all_subs = get_subs(DELAY_root)
elif MODE == 'nodelay':
    all_subs = get_subs(NODELAY_root)
print(f"Found {len(all_subs)} subjects: {all_subs}\n")

# all_subs = ['D0071']

# ──────────────────────────────────────────────────────────────────────────────
# Per-subject loop
# ──────────────────────────────────────────────────────────────────────────────
for sub in all_subs:
    print(f"\n{'='*60}")
    print(f"  Subject: {sub}")
    print(f"{'='*60}")

    save_dir = os.path.join(SAVE_ROOT, f"sub-{sub}")
    os.makedirs(save_dir, exist_ok=True)

    # ── 1. Load + align Delay / NoDelay data ─────────────────────────────────
    X, y, word_arr, ch_names, sig_chans = load_data(MODE, sub, COND_DELAY, COND_NODELAY, STAT_TYPE, model, SIG_WINDOW, DATA_WINDOW)

    # ── 3. Clean NaNs (bad channels / bad trials) ─────────────────────────────
    X, keep_channels = drop_bad_channels(X, BAD_CHAN_THRESH)
    X, keep_trials = drop_bad_trials(X, BAD_TRIAL_THRESH)

    y = y[keep_trials]
    word_arr = word_arr[keep_trials]
    keep_chan_names = ch_names[keep_channels]

    if X.shape[0] < N_CV_SPLITS:
        print(f"  [SKIP] Too few trials ({X.shape[0]}) for {N_CV_SPLITS}-fold CV.")
        continue

    print(f"  Clean X: {X.shape}, y: {y.shape}")

    # ── 4. Cross-validated decoding ───────────────────────────────────────────
    # Plain (non-stratified) KFold: word classes are too small (some words
    # appear only twice) to support stratification at N_CV_SPLITS folds. Since
    # this is a regression task (predicting continuous embeddings) rather than
    # word classification, exact per-fold word-class balance isn't required.
    # cv = GroupKFold(n_splits=N_CV_SPLITS, shuffle=True)
    cv = KFold(n_splits=N_CV_SPLITS, shuffle=True, random_state=42)
    try:
        splits = list(cv.split(X))
        # splits = list(cv.split(X, y, groups=word_arr))
    except ValueError as e:
        print(f"  [SKIP] Could not build {N_CV_SPLITS}-fold splits: {e}")
        continue

    y_tr_true, y_tr_pred = [], []
    y_te_true, y_te_pred = [], []
    y_tr_word, y_te_word = [], []
    tr_idxs, te_idxs = [], []
    y_te_pred_shuff = []
    Ws = []
    best_alphas = []

    for fold_i, (tr_idx, te_idx) in enumerate(splits):
        X_tr, X_te, y_tr, y_te = sample_fold(X, y, tr_idx, te_idx)
        y_tr_word.append(word_arr[tr_idx])
        y_te_word.append(word_arr[te_idx])
        tr_idxs.append(tr_idx)
        te_idxs.append(te_idx)

        # Flatten
        X_train_flat = X_tr.reshape(X_tr.shape[0], -1)
        X_test_flat = X_te.reshape(X_te.shape[0], -1)

        # Scale
        scaler_X = StandardScaler()
        X_train_flat = scaler_X.fit_transform(X_train_flat)
        X_test_flat = scaler_X.transform(X_test_flat)

        # PCA on channel dimension
        # pca = PCA(n_components=0.9)
        # X_train_temp = rearrange(X_train_flat, 'o (c t) -> (o t) c', t=X_tr.shape[-1])
        # X_test_temp = rearrange(X_test_flat, 'o (c t) -> (o t) c', t=X_te.shape[-1])
        
        # X_train_pca = pca.fit_transform(X_train_temp)
        # X_test_pca = pca.transform(X_test_temp)

        # # transform back into (o (c t)) shape
        # X_train_flat = rearrange(X_train_pca, '(o t) c -> o (c t)', t=X_tr.shape[-1])
        # X_test_flat = rearrange(X_test_pca, '(o t) c -> o (c t)', t=X_te.shape[-1])

        # TRYING OUT PCA ON Y
        # PCA on embedding space — fit on train only to avoid leakage
        # pca_y = PCA(n_components=PCA_EMBED_DIM)
        # y_tr_pca = pca_y.fit_transform(y_tr)
        # y_te_pca = pca_y.transform(y_te)

        scaler_y = StandardScaler()
        y_train_z = scaler_y.fit_transform(y_tr)
        y_test_z = scaler_y.transform(y_te)
        # y_train_z = scaler_y.fit_transform(y_tr_pca)
        # y_test_z = scaler_y.transform(y_te_pca)

        # Fit: RidgeCV searches ALPHAS using only the training fold (inner CV),
        if USE_SCORER == 'cosine':
            ridge = RidgeCV(alphas=ALPHAS, cv=ALPHA_CV_FOLDS, scoring=cosine_scorer)
        elif USE_SCORER == 'r2':
            ridge = RidgeCV(alphas=ALPHAS, cv=ALPHA_CV_FOLDS)
        ridge.fit(X_train_flat, y_train_z)
        Ws.append(ridge.coef_)
        best_alphas.append(ridge.alpha_)

        y_pred_tr = scaler_y.inverse_transform(ridge.predict(X_train_flat))
        y_pred_te = scaler_y.inverse_transform(ridge.predict(X_test_flat))

        ## PCA INVERSE TRANSFORM
        # y_pred_tr = pca_y.inverse_transform(y_pred_tr)
        # y_pred_te = pca_y.inverse_transform(y_pred_te)

        
        # Save predictions
        y_tr_true.append(y_tr)
        y_tr_pred.append(y_pred_tr)
        y_te_true.append(y_te)
        y_te_pred.append(y_pred_te)

        # Shuffled baselines (fixed at the fold's chosen alpha - re-running the
        # full alpha search on shuffled labels would be both slow and meaningless)
        fold_shuff = []
        for _ in range(N_SHUFFLE):
            y_shuff = np.random.permutation(y_tr.copy())
            ## PCA ON Y SHUFF
            # y_shuff_pca = pca_y.transform(y_shuff)
            # y_shuff_z = scaler_y.transform(y_shuff_pca)
            y_shuff_z = scaler_y.transform(y_shuff)
            

            shuff_ridge = Ridge(alpha=ridge.alpha_)
            shuff_ridge.fit(X_train_flat, y_shuff_z)
            pred_shuff = scaler_y.inverse_transform(shuff_ridge.predict(X_test_flat))
            fold_shuff.append(
                pred_shuff
            )
           
        y_te_pred_shuff.append(fold_shuff)

        print(f"  Fold {fold_i+1}/{N_CV_SPLITS} done: train={len(tr_idx)}, "
              f"test={len(te_idx)}")

    # ── 5. Compute metrics ────────────────────────────────────────────────────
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

    # ── 6. Save ────────────────────────────────────────────────────────────────
    np.save(os.path.join(save_dir, "X.npy"), X)
    np.save(os.path.join(save_dir, "y.npy"), y)
    np.save(os.path.join(save_dir, "Ws.npy"), np.array(Ws))
    np.save(os.path.join(save_dir, "best_alphas.npy"), np.array(best_alphas))
    np.save(os.path.join(save_dir, "word_list.npy"), word_arr)
    np.save(os.path.join(save_dir, "keep_channels.npy"), ch_names)
    np.save(os.path.join(save_dir, "sig_chans.npy"), sig_chans)
    np.save(os.path.join(save_dir, "keep_trials.npy"), keep_trials)
    np.save(os.path.join(save_dir, "keep_chan_names.npy"), keep_chan_names)
    np.save(os.path.join(save_dir, "tr_idx.npy"), np.array(tr_idxs, dtype=object))
    np.save(os.path.join(save_dir, "te_idx.npy"), np.array(te_idxs, dtype=object))

    # CV result lists saved as object arrays so ragged shapes are handled
    np.save(os.path.join(save_dir, "y_te_true.npy"),       np.array(y_te_true,       dtype=object))
    np.save(os.path.join(save_dir, "y_te_pred.npy"),       np.array(y_te_pred,       dtype=object))
    np.save(os.path.join(save_dir, "y_tr_true.npy"),       np.array(y_tr_true,       dtype=object))
    np.save(os.path.join(save_dir, "y_tr_pred.npy"),       np.array(y_tr_pred,       dtype=object))
    np.save(os.path.join(save_dir, "y_te_pred_shuff.npy"), np.array(y_te_pred_shuff, dtype=object))
    np.save(os.path.join(save_dir, "y_tr_word.npy"), np.array(y_tr_word, dtype=object))
    np.save(os.path.join(save_dir, "y_te_word.npy"), np.array(y_te_word, dtype=object))

    np.save(os.path.join(save_dir, "real_cos.npy"),   np.array(real_cos))
    np.save(os.path.join(save_dir, "real_accs.npy"),  np.array(real_accs))
    np.save(os.path.join(save_dir, "shuff_cos.npy"),  np.array(shuff_cos))
    np.save(os.path.join(save_dir, "shuff_accs.npy"), np.array(shuff_accs))

    with open(os.path.join(save_dir, "metrics.txt"), "w") as f:
        f.write(f"Subject: {sub}\n")
        f.write(f"X shape: {X.shape}\n")
        f.write(f"y shape: {y.shape}\n")
        f.write(f"Kept channels: {keep_chan_names.tolist()}\n")
        f.write(f"Per-fold alphas: {best_alphas}\n\n")
        f.write(f"Mean real cosine:     {np.mean(real_cos):.6f}\n")
        f.write(f"Mean shuffled cosine: {np.mean(shuff_cos):.6f}\n")
        f.write(f"Mean real top-1 acc:  {np.mean(real_accs):.6f}\n")
        f.write(f"Mean shuff top-1 acc: {np.mean(shuff_accs):.6f}\n")
        f.write(f"Mean real top-5 acc:  {np.mean(real5_accs):.6f}\n")
        f.write(f"Mean shuff top-5 acc: {np.mean(shuff5_accs):.6f}\n")

    print(f"  Saved to {save_dir}")

print("\n\nAll subjects complete.")