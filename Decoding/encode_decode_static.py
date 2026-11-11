"""
encode_decode_static.py

Loops over all subjects common to the LexicalDecRepDelay and LexicalDecRepNoDelay
BIDS projects and runs an ENCODING model (word2vec embedding -> HG response)
on the lexical (single-word) task, then decodes held-out trials via
"identification": predict the expected HG pattern for every candidate word in
the CURRENT TEST FOLD's vocabulary, correlate each candidate's predicted
pattern against the actual observed HG pattern for a test trial, and pick the
best-matching candidate as the decoded word.

This is the mirror image of decode_embed_static.py, which fit
HG -> embedding regressions and read off predicted embeddings directly.
Here the regression direction is flipped (embedding -> HG) and word
identification is done via encoding-model pattern matching rather than
by reading off a predicted embedding, following the classic fMRI
"encoding model + identification decoding" approach (e.g. Mitchell et al.
2008; Kay et al. 2008).

Saved per subject (in <save_root>/<sub>/):
    X.npy                  - (words, channels, time), concatenated Delay + NoDelay
    y.npy                  - (words, embedding_dim)
    word_list.npy          - (words,)  strings
    keep_channels.npy      - boolean channel mask (post NaN-based cleaning)
    keep_trials.npy        - boolean trial/word mask (applied to X/y already)
    keep_chan_names.npy    - channel name strings (post cleaning)
    candidate_words_per_fold.npy - per fold, (n_candidates_fold,) unique words
                             appearing in THAT FOLD's test set - the candidate
                             set is test-fold-local, not subject-wide (see
                             "Design decisions" below)
    n_candidates_per_fold.npy - (n_folds,) candidate count per fold
    best_alphas.npy        - ridge alpha chosen per fold
    real_corr_mats.npy     - per fold, (n_test, n_candidates_fold) Pearson
                             correlation of each test trial's true HG pattern
                             against every candidate's *predicted* HG pattern
    shuff_corr_mats.npy    - per fold, (N_SHUFFLE, n_test, n_candidates_fold)
                             same, but using an encoding model fit on
                             permuted embedding<->HG correspondence
    global_shuff_corr_mats.npy - per fold, (N_SHUFFLE, n_test, n_global_candidates)
                             global-candidate-set analogue of shuff_corr_mats.npy
    real_accs.npy / real5_accs.npy / real_meancorr.npy
                           - per-fold top-1 / top-5 identification accuracy,
                             and mean correlation assigned to the true word
    shuff_accs.npy / shuff5_accs.npy / shuff_meancorr.npy
                           - (n_folds, N_SHUFFLE) PER-SHUFFLE chance-level
                             versions of the above (not pre-averaged over
                             shuffles - see "Design decisions")
    shuff_accs_mean.npy / shuff5_accs_mean.npy / shuff_meancorr_mean.npy
                           - (n_folds,) convenience fold-mean-over-shuffles,
                             i.e. what shuff_accs.npy etc. used to contain
    global_real_accs.npy / global_real5_accs.npy / global_real_meancorr.npy
                           - same as real_* but scored against the subject's
                             whole task vocabulary instead of the fold-local
                             candidate set
    global_shuff_accs.npy / global_shuff5_accs.npy / global_shuff_meancorr.npy
                           - (n_folds, N_SHUFFLE) PER-SHUFFLE chance-level
                             global-candidate versions
    global_shuff_accs_mean.npy / global_shuff5_accs_mean.npy / global_shuff_meancorr_mean.npy
                           - (n_folds,) convenience fold-mean-over-shuffles
    metrics.txt            - human-readable summary

## Design decisions
- Encoding model: per fold, Ridge regresses embeddings (input, ~300-d) onto
  the FULL flattened HG response (channels*time, target). This direction is
  computationally cheap regardless of target width, since Ridge's normal
  equations scale with the number of *input* features (the small embedding
  dimension), not the number of targets.
- Alpha is selected per fold via RidgeCV's default (R^2) scoring rather than
  the cosine scorer used in decode_embed_static.py - R^2/MSE is the natural
  criterion when the regression target is the neural response itself, and
  RidgeCV's efficient multi-output path only supports its built-in scoring.
- Candidate set for identification = unique words in THAT FOLD's test set
  only (recomputed fresh every fold from words_te). This means top-1/top-5
  reflects identification among only the words actually being tested that
  fold, not against the subject's whole task vocabulary. As a consequence
  n_candidates - and therefore chance level (1/n_candidates) - varies fold to
  fold; the shuffled baseline uses the same per-fold n_candidates so real vs.
  shuffled stay comparable within each fold.
- HG patterns are z-scored per feature (channel x timepoint) using
  training-fold statistics before computing Pearson correlation, so noisy /
  high-amplitude channels don't dominate the match purely due to scale. The
  same training-fold scaler is applied to both the candidate-predicted
  patterns and the actual observed test pattern, so the comparison stays
  apples-to-apples.
- Chance-level baseline: re-fit the encoding model with the trial<->embedding
  correspondence shuffled (mirrors the shuffling approach in
  decode_embed_static.py), then repeat the same identification procedure.
- Shuffle summaries (shuff_accs / shuff5_accs / shuff_meancorr and their
  global_* counterparts) are saved PER SHUFFLE, i.e. shape (n_folds,
  N_SHUFFLE), rather than pre-averaged over N_SHUFFLE into a single number
  per fold. This preserves the full null distribution so you can compute a
  proper per-subject null (e.g. for a permutation p-value) instead of only a
  point estimate. Fold-mean convenience versions are saved alongside with a
  "_mean" suffix for quick summaries. The full per-shuffle correlation
  matrices were already being saved for the fold-candidate case
  (shuff_corr_mats.npy); the global-candidate case now has the same
  (global_shuff_corr_mats.npy), so nothing about the shuffle distribution is
  discarded in either candidate scheme.
- CV is a plain KFold on word identity (word_arr) - there is no
  sentence/trial grouping to preserve, since each row of X is already a
  standalone word presentation.

NOTE: adjust SAVE_ROOT below to wherever you want combined Delay/NoDelay
encoding/decoding outputs to live.

CAUTION: with USE_SIG_CHANS_ONLY=False and a wide DATA_WINDOW, the flattened
HG target (channels*time) can be large (e.g. 100 channels x 200 timepoints =
20,000 features). Ridge coefficients (Ws) are shape (n_targets, embed_dim)
per fold, which can be tens of MB per fold; saving them is gated behind
SAVE_ENCODING_WEIGHTS (default False) to avoid runaway disk usage - the
per-candidate correlation matrices are saved unconditionally instead, since
they're what you need for identification analysis and are much smaller.

CAUTION: global_shuff_corr_mats.npy is (N_SHUFFLE, n_test, n_global_candidates)
PER FOLD - with a large global vocabulary this can be substantially bigger
than shuff_corr_mats.npy (which only has n_candidates_fold candidates, a
subset of the global vocab). Expect it to dominate this script's disk usage.

VERSION HISTORY:
v1: both
v2: delay
v3: nodelay
v4: save full per-shuffle accuracy/meancorr distributions (not just fold
    means) for both fold-candidate and global-candidate shuffles; add
    global_shuff_corr_mats.npy to match the existing shuff_corr_mats.npy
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
from sklearn.linear_model import Ridge, RidgeCV
from aligner_utils import load_task, align_channels
from sklearn.decomposition import PCA
# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────
LAB_root = config.LAB_root
DELAY_root = os.path.join(LAB_root, "BIDS-1.0_LexicalDecRepDelay")
NODELAY_root = os.path.join(LAB_root, "BIDS-1.0_LexicalDecRepNoDelay")
COND_DELAY = "repeat_resp"
COND_NODELAY = "repeat_resp"
STAT_TYPE = "zscore"
SIG_WINDOW = (-0.5, 0.5)  # seconds; a channel is "significant" if flagged anywhere in this window
DATA_WINDOW = (-0.5, 0.5) # seconds; crop X to this window (independent of sig_window)
USE_SIG_CHANS_ONLY = True
MODE = 'both'  # 'delay', 'nodelay', or 'both' (concatenate Delay + NoDelay)


if MODE == 'both':
    version = 'v1'
elif MODE == 'delay':
    version = 'v2'
elif MODE == 'nodelay':
    version = 'v3'

if COND_DELAY == 'stimon' and COND_NODELAY == 'stimon':
    version += '_allstimon'
if 'resp' in COND_DELAY or 'resp' in COND_NODELAY:
    version += '_prod'
else:
    version += f"_delay-{COND_DELAY}_nodelay-{COND_NODELAY}"
SAVE_ROOT = os.path.join(LAB_root, "decode_lexical", 'encode_decode', f"{version}")
os.makedirs(SAVE_ROOT, exist_ok=True)

N_CV_SPLITS = 10
N_SHUFFLE = 50
ALPHAS = np.logspace(1, 2, 10)  # np.logspace(-3, 4, 20) grid searched by RidgeCV; widen if best_alpha hits an edge
ALPHA_CV_FOLDS = 5              # inner CV folds RidgeCV uses on the training data
BAD_CHAN_THRESH = 0.5
BAD_TRIAL_THRESH = 0.5
MIN_SIG_CHANS = 15
SAVE_ENCODING_WEIGHTS = False    # ridge coef_ per fold can be large (n_flat_features, embed_dim); see module docstring
# PCA_EMBED_DIM = 50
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


def pearson_corr_rows(u, V):
    """Pearson correlation of a single flattened HG pattern u (n_features,)
    against every row of V (n_candidates, n_features).

    Used for identification decoding: u is a single test trial's observed
    (z-scored) HG pattern, V is the set of candidate words' *predicted*
    (z-scored) HG patterns from the encoding model. Returns one correlation
    per candidate.
    """
    u_c = u - u.mean()
    V_c = V - V.mean(axis=1, keepdims=True)
    num = V_c @ u_c
    denom = np.linalg.norm(V_c, axis=1) * np.linalg.norm(u_c)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = num / denom
    corr[denom == 0] = 0.0
    return corr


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
    X, y, word_arr, ch_names, sig_chans =  load_data(MODE, sub, COND_DELAY, COND_NODELAY, STAT_TYPE, model, SIG_WINDOW, DATA_WINDOW)


    # ── 3. Clean NaNs (bad channels / bad trials) ─────────────────────────────
    X, keep_channels = drop_bad_channels(X, BAD_CHAN_THRESH)
    X, keep_trials = drop_bad_trials(X, BAD_TRIAL_THRESH)

    y = y[keep_trials]
    word_arr = word_arr[keep_trials]
    keep_chan_names = ch_names[keep_channels]

    if X.shape[0] < N_CV_SPLITS:
        print(f"  [SKIP] Too few trials ({X.shape[0]}) for {N_CV_SPLITS}-fold CV.")
        continue

    print(f"  Clean HG: {X.shape}, Embeddings: {y.shape}")

    # ── 4. Cross-validated encoding + identification decoding ────────────────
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

    tr_idxs, te_idxs = [], []
    y_tr_word, y_te_word = [], []
    Ws = []
    Ws_shuff = []
    best_alphas = []

    candidate_words_per_fold = []  # per fold: (n_candidates_fold,) unique test-fold words
    real_corr_mats = []     # per fold: (n_test, n_candidates_fold)
    shuff_corr_mats = []    # per fold: (N_SHUFFLE, n_test, n_candidates_fold)
    global_shuff_corr_mats = []  # per fold: (N_SHUFFLE, n_test, n_global_candidates)
    real_accs, real5_accs, real_meancorr = [], [], []
    # NOTE: these three now hold, per fold, a (N_SHUFFLE,) array rather than a
    # scalar - i.e. the per-shuffle accuracy/mean-corr distribution, not just
    # its mean. See module docstring "Design decisions".
    shuff_accs, shuff5_accs, shuff_meancorr = [], [], []
    global_real_accs, global_real5_accs, global_real_meancorr = [], [], []
    global_shuff_accs, global_shuff5_accs, global_shuff_meancorr = [], [], []
    n_candidates_per_fold = []


    for fold_i, (tr_idx, te_idx) in enumerate(splits):
        X_tr, X_te, y_tr, y_te = sample_fold(X, y, tr_idx, te_idx)
        words_tr, words_te = word_arr[tr_idx], word_arr[te_idx]
        y_tr_word.append(words_tr)
        y_te_word.append(words_te)
        tr_idxs.append(tr_idx)
        te_idxs.append(te_idx)

        # ── Candidate set for THIS fold only: unique words in the test split.
        # Identification is now scored only against words the test set could
        # actually contain, not the subject's whole task vocabulary - so
        # top-1/top-5 reflects "which of the words in this held-out set is
        # this trial", not "which of every word the subject ever saw".
        candidate_words = np.unique(words_te)
        candidate_embed = np.stack([model[w] for w in candidate_words])
        word_to_idx = {w: i for i, w in enumerate(candidate_words)}
        n_candidates = len(candidate_words)
        candidate_words_per_fold.append(candidate_words)
        n_candidates_per_fold.append(n_candidates)

        # All unique words seen by this subject
        global_candidate_words = np.unique(word_arr)
        global_candidate_embed = np.stack([model[w] for w in global_candidate_words])
        global_word_to_idx = {w: i for i, w in enumerate(global_candidate_words)}

        n_global_candidates = len(global_candidate_words)

        # Flatten HG - this is now the regression TARGET, not the input
        X_train_flat = X_tr.reshape(X_tr.shape[0], -1)
        X_test_flat = X_te.reshape(X_te.shape[0], -1)

        # Scale HG per feature (channel x timepoint) using training-fold
        # stats only. The same scaler is later applied to the candidates'
        # predicted patterns AND to the actual observed test pattern, so the
        # correlation-based comparison stays in a consistent feature space.
        scaler_X = StandardScaler()
        X_train_z = scaler_X.fit_transform(X_train_flat)
        X_test_z = scaler_X.transform(X_test_flat)

        # Scale embeddings - now the regression INPUT
        scaler_E = StandardScaler()
        E_train_z = scaler_E.fit_transform(y_tr)
        E_cand_z = scaler_E.transform(candidate_embed)
        E_global_z = scaler_E.transform(global_candidate_embed)

        # PCA on embedding space - fit on train only to avoid leakage
        # pca_E = PCA(n_components=PCA_EMBED_DIM)
        # E_train_pca = pca_E.fit_transform(E_train_z)
        # E_cand_pca = pca_E.transform(E_cand_z)
        # E_global_pca = pca_E.transform(E_global_z)

        # Fit encoding model: embedding -> full flattened HG response.
        # RidgeCV's efficient multi-output path uses its built-in R^2
        # scoring (a custom scorer like the cosine one used for the
        # embedding-decoding direction isn't supported here).
        ridge = RidgeCV(alphas=ALPHAS, cv=ALPHA_CV_FOLDS)
        ridge.fit(E_train_z, X_train_z)
        # ridge.fit(E_train_pca, X_train_z)
        if SAVE_ENCODING_WEIGHTS:
            Ws.append(ridge.coef_)
        best_alphas.append(ridge.alpha_)

        # Predicted HG pattern for every candidate word in THIS FOLD's test set
        X_pred_cand = ridge.predict(E_cand_z)  # (n_candidates, n_flat_features)
        X_pred_global = ridge.predict(E_global_z)
        # X_pred_cand = ridge.predict(E_cand_pca)
        # X_pred_global = ridge.predict(E_global_pca)

        fold_corr_global = np.zeros((len(te_idx), n_global_candidates))

        for i in range(len(te_idx)):
            fold_corr_global[i] = pearson_corr_rows(
                X_test_z[i],
                X_pred_global
            )

        true_idx_global = np.array(
            [global_word_to_idx[w] for w in words_te]
        )

        order_global = np.argsort(fold_corr_global, axis=1)[:, ::-1]

        ranks_global = np.array([
            np.where(order_global[i] == true_idx_global[i])[0][0]
            for i in range(len(te_idx))
        ])

        global_real_accs.append(np.mean(ranks_global == 0))
        global_real5_accs.append(
            np.mean(ranks_global < min(5, n_global_candidates))
        )
        global_real_meancorr.append(
            np.mean(fold_corr_global[np.arange(len(te_idx)), true_idx_global])
        )

        # ── Identification: for each test trial, correlate its real HG
        # pattern against every candidate's *predicted* pattern; the
        # best-matching candidate is the decoded word.
        fold_corr = np.zeros((len(te_idx), n_candidates))
        for i in range(len(te_idx)):
            fold_corr[i] = pearson_corr_rows(X_test_z[i], X_pred_cand)
        real_corr_mats.append(fold_corr)

        true_idx = np.array([word_to_idx[w] for w in words_te])
        order = np.argsort(fold_corr, axis=1)[:, ::-1]
        ranks = np.array([np.where(order[i] == true_idx[i])[0][0] for i in range(len(te_idx))])
        real_accs.append(float(np.mean(ranks == 0)))
        real5_accs.append(float(np.mean(ranks < min(5, n_candidates))))
        real_meancorr.append(float(np.mean(fold_corr[np.arange(len(te_idx)), true_idx])))

        # Shuffled baseline: re-fit the encoding model with the
        # embedding<->HG trial correspondence permuted, at the same alpha,
        # then repeat the identical identification procedure (same per-fold
        # candidate set, so real vs. shuffled stay comparable).
        fold_shuff_corr = np.zeros((N_SHUFFLE, len(te_idx), n_candidates))
        fold_shuff_corr_global = np.zeros((N_SHUFFLE, len(te_idx), n_global_candidates))
        for s in range(N_SHUFFLE):
            perm = np.random.permutation(len(tr_idx))
            shuff_ridge = Ridge(alpha=ridge.alpha_)
            shuff_ridge.fit(E_train_z[perm], X_train_z)

            if SAVE_ENCODING_WEIGHTS:
                Ws_shuff.append(shuff_ridge.coef_)
            X_pred_cand_shuff = shuff_ridge.predict(E_cand_z)
            X_pred_global_shuff = shuff_ridge.predict(E_global_z)
            # perm = np.random.permutation(len(tr_idx))
            # shuff_ridge = Ridge(alpha=ridge.alpha_)
            # shuff_ridge.fit(E_train_pca[perm], X_train_z)
            # X_pred_cand_shuff = shuff_ridge.predict(E_cand_pca)
            # X_pred_global_shuff = shuff_ridge.predict(E_global_pca)

            for i in range(len(te_idx)):
                fold_shuff_corr[s, i] = pearson_corr_rows(X_test_z[i], X_pred_cand_shuff)
                fold_shuff_corr_global[s, i] = pearson_corr_rows(X_test_z[i],X_pred_global_shuff)

        shuff_corr_mats.append(fold_shuff_corr)
        global_shuff_corr_mats.append(fold_shuff_corr_global)

        # ── Fold-candidate shuffle summaries: keep PER-SHUFFLE values -----
        shuff_order = np.argsort(fold_shuff_corr, axis=2)[:, :, ::-1]
        shuff_ranks = np.array([
            [np.where(shuff_order[s, i] == true_idx[i])[0][0] for i in range(len(te_idx))]
            for s in range(N_SHUFFLE)
        ])
        # (N_SHUFFLE,) arrays - one accuracy/mean-corr value per shuffle,
        # averaged only over this fold's test trials (not over shuffles).
        shuff_accs.append(np.mean(shuff_ranks == 0, axis=1))
        shuff5_accs.append(np.mean(shuff_ranks < min(5, n_candidates), axis=1))
        shuff_meancorr.append(
            np.mean(fold_shuff_corr[:, np.arange(len(te_idx)), true_idx], axis=1)
        )

        # ── Global-candidate shuffle summaries: keep PER-SHUFFLE values ---
        global_shuff_order = np.argsort(fold_shuff_corr_global, axis=2)[:, :, ::-1]
        global_shuff_ranks = np.array([
            [np.where(global_shuff_order[s, i] == true_idx_global[i])[0][0] for i in range(len(te_idx))]
            for s in range(N_SHUFFLE)
        ])
        global_shuff_accs.append(np.mean(global_shuff_ranks == 0, axis=1))
        global_shuff5_accs.append(np.mean(global_shuff_ranks < min(5, n_global_candidates), axis=1))
        global_shuff_meancorr.append(
            np.mean(fold_shuff_corr_global[:, np.arange(len(te_idx)), true_idx_global], axis=1)
        )

        
    # ── 5. Summary across folds ────────────────────────────────────────────────
    # shuff_accs etc. are now lists of (N_SHUFFLE,) arrays, one per fold, all
    # the same length (N_SHUFFLE) since they're already averaged over each
    # fold's (varying) number of test trials - safe to stack into
    # (n_folds, N_SHUFFLE) and take a plain mean over both axes for a
    # single-number summary.
    shuff_accs_arr = np.stack(shuff_accs)              # (n_folds, N_SHUFFLE)
    shuff5_accs_arr = np.stack(shuff5_accs)
    shuff_meancorr_arr = np.stack(shuff_meancorr)
    global_shuff_accs_arr = np.stack(global_shuff_accs)
    global_shuff5_accs_arr = np.stack(global_shuff5_accs)
    global_shuff_meancorr_arr = np.stack(global_shuff_meancorr)

    print("\nFold candidates")
    print(f"Top-1 : {np.mean(real_accs):.4f}  (shuffled: {np.mean(shuff_accs_arr):.4f})")
    print(f"Top-5 : {np.mean(real5_accs):.4f}  (shuffled: {np.mean(shuff5_accs_arr):.4f})")

    print("\nAll candidates")
    print(f"Top-1 : {np.mean(global_real_accs):.4f}  (shuffled: {np.mean(global_shuff_accs_arr):.4f})")
    print(f"Top-5 : {np.mean(global_real5_accs):.4f}  (shuffled: {np.mean(global_shuff5_accs_arr):.4f})")


    # ── 6. Save ────────────────────────────────────────────────────────────────
    np.save(os.path.join(save_dir, "X.npy"), X)
    np.save(os.path.join(save_dir, "y.npy"), y)
    np.save(os.path.join(save_dir, "best_alphas.npy"), np.array(best_alphas))
    np.save(os.path.join(save_dir, "word_list.npy"), word_arr)
    np.save(os.path.join(save_dir, "candidate_words_per_fold.npy"), to_object_array(candidate_words_per_fold))
    np.save(os.path.join(save_dir, "n_candidates_per_fold.npy"), np.array(n_candidates_per_fold))
    np.save(os.path.join(save_dir, "global_candidate_words.npy"),global_candidate_words)
    np.save(os.path.join(save_dir, "keep_channels.npy"), keep_channels)
    np.save(os.path.join(save_dir, "keep_trials.npy"), keep_trials)
    np.save(os.path.join(save_dir, "keep_chan_names.npy"), keep_chan_names)
    np.save(os.path.join(save_dir, "tr_idx.npy"), to_object_array(tr_idxs))
    np.save(os.path.join(save_dir, "te_idx.npy"), to_object_array(te_idxs))
    np.save(os.path.join(save_dir, "y_tr_word.npy"), to_object_array(y_tr_word))
    np.save(os.path.join(save_dir, "y_te_word.npy"), to_object_array(y_te_word))

    if SAVE_ENCODING_WEIGHTS:
        np.save(os.path.join(save_dir, "Ws.npy"), to_object_array(Ws))

    # Per-fold (n_test, n_candidates_fold) / (N_SHUFFLE, n_test, n_candidates_fold)
    # correlation matrices - the full identification result, ragged across
    # folds since both fold sizes AND n_candidates differ fold to fold now.
    np.save(os.path.join(save_dir, "real_corr_mats.npy"),  to_object_array(real_corr_mats))
    np.save(os.path.join(save_dir, "shuff_corr_mats.npy"), to_object_array(shuff_corr_mats))
    # Global-candidate analogue of shuff_corr_mats.npy - previously computed
    # but never saved. n_global_candidates is fixed across folds (whole
    # subject's vocab), but n_test still varies fold to fold, so this stays
    # ragged too.
    np.save(os.path.join(save_dir, "global_shuff_corr_mats.npy"), to_object_array(global_shuff_corr_mats))

    np.save(os.path.join(save_dir, "real_meancorr.npy"),  np.array(real_meancorr))
    np.save(os.path.join(save_dir, "real_accs.npy"),      np.array(real_accs))
    np.save(os.path.join(save_dir, "real5_accs.npy"),     np.array(real5_accs))

    # Per-shuffle (n_folds, N_SHUFFLE) arrays - the full null distribution,
    # not just its fold-mean.
    np.save(os.path.join(save_dir, "shuff_meancorr.npy"), shuff_meancorr_arr)
    np.save(os.path.join(save_dir, "shuff_accs.npy"),     shuff_accs_arr)
    np.save(os.path.join(save_dir, "shuff5_accs.npy"),    shuff5_accs_arr)
    # Convenience fold-mean-over-shuffles versions (what shuff_accs.npy etc.
    # used to contain before this patch).
    np.save(os.path.join(save_dir, "shuff_meancorr_mean.npy"), shuff_meancorr_arr.mean(axis=1))
    np.save(os.path.join(save_dir, "shuff_accs_mean.npy"),     shuff_accs_arr.mean(axis=1))
    np.save(os.path.join(save_dir, "shuff5_accs_mean.npy"),    shuff5_accs_arr.mean(axis=1))

    np.save(os.path.join(save_dir, "global_real_meancorr.npy"),np.array(global_real_meancorr))
    np.save(os.path.join(save_dir, "global_real_accs.npy"),np.array(global_real_accs))
    np.save(os.path.join(save_dir, "global_real5_accs.npy"),np.array(global_real5_accs))

    # Per-shuffle (n_folds, N_SHUFFLE) arrays for the global-candidate case.
    np.save(os.path.join(save_dir, "global_shuff_meancorr.npy"), global_shuff_meancorr_arr)
    np.save(os.path.join(save_dir, "global_shuff_accs.npy"),     global_shuff_accs_arr)
    np.save(os.path.join(save_dir, "global_shuff5_accs.npy"),    global_shuff5_accs_arr)
    # Convenience fold-mean-over-shuffles versions.
    np.save(os.path.join(save_dir, "global_shuff_meancorr_mean.npy"), global_shuff_meancorr_arr.mean(axis=1))
    np.save(os.path.join(save_dir, "global_shuff_accs_mean.npy"),     global_shuff_accs_arr.mean(axis=1))
    np.save(os.path.join(save_dir, "global_shuff5_accs_mean.npy"),    global_shuff5_accs_arr.mean(axis=1))

    with open(os.path.join(save_dir, "metrics.txt"), "w") as f:
        f.write(f"Subject: {sub}\n")
        f.write(f"X shape: {X.shape}\n")
        f.write(f"y shape: {y.shape}\n")
        f.write(f"Mean n_candidates/fold: {np.mean(n_candidates_per_fold):.2f}\n")
        f.write(f"Per-fold n_candidates: {n_candidates_per_fold}\n")
        f.write(f"Kept channels: {keep_chan_names.tolist()}\n")
        f.write(f"Per-fold alphas: {best_alphas}\n\n")
        f.write("\n===== Fold candidates =====\n")
        f.write(f"Mean real top-1 acc:  {np.mean(real_accs):.6f}\n")
        f.write(f"Mean real top-5 acc:  {np.mean(real5_accs):.6f}\n")
        f.write(f"Mean shuff top-1 acc (over folds & shuffles): {np.mean(shuff_accs_arr):.6f}\n")
        f.write(f"Mean shuff top-5 acc (over folds & shuffles): {np.mean(shuff5_accs_arr):.6f}\n")
        f.write(f"Chance top-1: {np.mean(1.0/np.array(n_candidates_per_fold)):.6f}\n")
        f.write(f"Chance top-5: {np.mean(np.minimum(1.0,5.0/np.array(n_candidates_per_fold))):.6f}\n")

        f.write("\n===== Global candidates =====\n")
        f.write(f"Number of global candidates: {n_global_candidates}\n")
        f.write(f"Mean real top-1 acc:  {np.mean(global_real_accs):.6f}\n")
        f.write(f"Mean real top-5 acc:  {np.mean(global_real5_accs):.6f}\n")
        f.write(f"Mean shuff top-1 acc (over folds & shuffles): {np.mean(global_shuff_accs_arr):.6f}\n")
        f.write(f"Mean shuff top-5 acc (over folds & shuffles): {np.mean(global_shuff5_accs_arr):.6f}\n")
        f.write(f"Chance top-1: {1.0/n_global_candidates:.6f}\n")
        f.write(f"Chance top-5: {min(5.0/n_global_candidates, 1.0):.6f}\n")

    print(f"  Saved to {save_dir}")

print("\n\nAll subjects complete.")