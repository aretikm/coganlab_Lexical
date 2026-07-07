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
from sklearn.model_selection import KFold
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import make_scorer
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression

from aligner_utils import load_task, align_channels

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────
LAB_root = config.LAB_root
DELAY_root = os.path.join(LAB_root, "BIDS-1.0_LexicalDecRepDelay")
NODELAY_root = os.path.join(LAB_root, "BIDS-1.0_LexicalDecRepNoDelay")
COND = "stim"
STAT_TYPE = "zscore"
SIG_WINDOW = (0.0, 1.0)  # seconds; a channel is "significant" if flagged anywhere in this window
DATA_WINDOW = (0.0, 1.0) # seconds; crop X to this window (independent of sig_window)
USE_SIG_CHANS_ONLY = False
USE_SCORER = 'cosine'  # 'cosine' or 'r2'

# TODO: point this wherever you want combined decoding outputs saved.
SAVE_ROOT = os.path.join(LAB_root, "decode_static_lexical", "v1")
os.makedirs(SAVE_ROOT, exist_ok=True)

N_CV_SPLITS = 10
N_SHUFFLE = 10
ALPHAS = np.logspace(1, 4, 10)  # np.logspace(-3, 4, 20) grid searched by RidgeCV; widen if best_alpha hits an edge
ALPHA_CV_FOLDS = 5              # inner CV folds RidgeCV uses on the training data
PLS_COMPS = [5, 10, 20, 30, 40] # PLS components to try (if using PLS regression instead of Ridge)
BAD_CHAN_THRESH = 0.5
BAD_TRIAL_THRESH = 0.5
MIN_SIG_CHANS=15

# ──────────────────────────────────────────────────────────────────────────────
# Helper functions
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


def get_common_subjects(delay_root, nodelay_root):
    """Subjects that have a gamma_perm.h5 stats file in both BIDS projects."""
    def subs_with_stats(which_root):
        stats_path = os.path.join(which_root, "BIDS", "derivatives", "stats")
        if not os.path.isdir(stats_path):
            return set()
        out = set()
        for d in os.listdir(stats_path):
            h5_path = os.path.join(stats_path, d, f"{d}_gamma_perm.h5")
            if os.path.isfile(h5_path):
                out.add(d)
        return out

    delay_subs = subs_with_stats(delay_root)
    nodelay_subs = subs_with_stats(nodelay_root)
    common = sorted(delay_subs & nodelay_subs)
    print(f"  {len(delay_subs)} subjects in Delay, {len(nodelay_subs)} in NoDelay, "
          f"{len(common)} common.")
    return common


# ──────────────────────────────────────────────────────────────────────────────
# Load model once (shared across subjects)
# ──────────────────────────────────────────────────────────────────────────────
model = api.load("word2vec-google-news-300")

# ──────────────────────────────────────────────────────────────────────────────
# Discover subjects
# ──────────────────────────────────────────────────────────────────────────────
all_subs = get_common_subjects(DELAY_root, NODELAY_root)
print(f"Found {len(all_subs)} subjects: {all_subs}\n")

# all_subs = ['D0100']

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
    try:
        X_delay, words_delay, ch_delay, sig_delay = load_task(
            DELAY_root, sub, COND, STAT_TYPE, model, sig_window=SIG_WINDOW, data_window=DATA_WINDOW
        )
        X_nodelay, words_nodelay, ch_nodelay, sig_nodelay = load_task(
            NODELAY_root, sub, COND, STAT_TYPE, model, sig_window=SIG_WINDOW, data_window=DATA_WINDOW
        )
    except Exception as e:
        print(f"  [SKIP] Could not load task data: {e}")
        continue

    try:
        X_delay, X_nodelay, ch_names, sig_delay, sig_nodelay = align_channels(
            X_delay, ch_delay, X_nodelay, ch_nodelay, sig_delay, sig_nodelay
        )
    except Exception as e:
        print(f"  [SKIP] Could not align channels: {e}")
        continue

    # A channel counts as significant if flagged in EITHER dataset.
    # (Swap to `sig_delay & sig_nodelay` if you want "significant in both" instead.)
    sig_chans = sig_delay | sig_nodelay
    n_sig = np.sum(sig_chans)
    

    if USE_SIG_CHANS_ONLY:
        if n_sig < MIN_SIG_CHANS:
            print(f"  [SKIP] Only {n_sig} significant channels (< {MIN_SIG_CHANS}).")
            continue
        X_delay = X_delay[:, sig_chans, :]
        X_nodelay = X_nodelay[:, sig_chans, :]
        ch_names = ch_names[sig_chans]
        print(f"  Keeping {n_sig}/{len(sig_chans)} significant channels")
    else:
        print("  Keeping all aligned channels (USE_SIG_CHANS_ONLY=False)")
 

    X = np.concatenate([X_delay, X_nodelay], axis=0)
    word_arr = np.concatenate([words_delay, words_nodelay])
    print(f"  Raw X: {X.shape}, {len(word_arr)} words")

    # ── 2. Drop words missing from the embedding vocabulary ──────────────────
    in_vocab = np.array([w in model for w in word_arr])
    if not in_vocab.all():
        print(f"  Dropping {np.sum(~in_vocab)} words not in embedding vocab")
    X = X[in_vocab]
    word_arr = word_arr[in_vocab]

    y = np.stack([model[w] for w in word_arr])
    print(f"  X: {X.shape}, y: {y.shape}")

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
    cv = KFold(n_splits=N_CV_SPLITS, shuffle=True)
    try:
        splits = list(cv.split(X))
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

        scaler_y = StandardScaler()
        y_train_z = scaler_y.fit_transform(y_tr)
        y_test_z = scaler_y.transform(y_te)

        # # Fit: RidgeCV searches ALPHAS using only the training fold (inner CV),
        # if USE_SCORER == 'cosine':
        #     ridge = RidgeCV(alphas=ALPHAS, cv=ALPHA_CV_FOLDS, scoring=cosine_scorer)
        # elif USE_SCORER == 'r2':
        #     ridge = RidgeCV(alphas=ALPHAS, cv=ALPHA_CV_FOLDS)
        # ridge.fit(X_train_flat, y_train_z)
        # Ws.append(ridge.coef_)
        # best_alphas.append(ridge.alpha_)

        # y_pred_tr = scaler_y.inverse_transform(ridge.predict(X_train_flat))
        # y_pred_te = scaler_y.inverse_transform(ridge.predict(X_test_flat))


        inner_cv = KFold(
            n_splits=ALPHA_CV_FOLDS,
            shuffle=True
        )
        best_score = -np.inf
        best_n_comp = None
        for n_comp in PLS_COMPS:

            inner_scores = []

            for inner_tr_idx, inner_val_idx in inner_cv.split(X_train_flat):

                X_inner_tr = X_train_flat[inner_tr_idx]
                X_inner_val = X_train_flat[inner_val_idx]

                y_inner_tr = y_train_z[inner_tr_idx]
                y_inner_val = y_train_z[inner_val_idx]

                pls = PLSRegression(
                    n_components=n_comp,
                    scale=False
                )

                pls.fit(
                    X_inner_tr,
                    y_inner_tr
                )

                y_val_pred_z = pls.predict(X_inner_val)

                # back to original embedding space
                y_val_pred = scaler_y.inverse_transform(y_val_pred_z)
                y_val_true = scaler_y.inverse_transform(y_inner_val)

                score = mean_diag_cosine_score(
                    y_val_true,
                    y_val_pred
                )

                inner_scores.append(score)

            mean_inner_score = np.mean(inner_scores)

            if mean_inner_score > best_score:
                best_score = mean_inner_score
                best_n_comp = n_comp


        # Refit best model on ALL outer training data
        best_pls = PLSRegression(
            n_components=best_n_comp,
            scale=False
        )

        best_pls.fit(
            X_train_flat,
            y_train_z
        )

        Ws.append(best_pls.coef_)

        # Predictions on outer test set (never used for choosing n_components)
        y_pred_tr = scaler_y.inverse_transform(
            best_pls.predict(X_train_flat)
        )

        y_pred_te = scaler_y.inverse_transform(
            best_pls.predict(X_test_flat)
        )

        best_alphas.append(best_n_comp)  # rename later to best_components
        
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
            y_shuff_z = scaler_y.transform(y_shuff)

            # shuff_ridge = Ridge(alpha=ridge.alpha_)
            # shuff_ridge.fit(X_train_flat, scaler_y.transform(y_shuff))
            # fold_shuff.append(
            #     scaler_y.inverse_transform(shuff_ridge.predict(X_test_flat))
            # )
            shuff_pls = PLSRegression(
                n_components=best_n_comp,
                scale=False
            )

            shuff_pls.fit(
                X_train_flat,
                y_shuff_z
            )

            fold_shuff.append(
                scaler_y.inverse_transform(
                    shuff_pls.predict(X_test_flat)
                )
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
    np.save(os.path.join(save_dir, "keep_channels.npy"), keep_channels)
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