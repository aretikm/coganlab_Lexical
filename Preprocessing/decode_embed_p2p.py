"""
decode_embed_perception_to_production.py

Cross-generalization variants of decode_embed_static.py: fit HG -> word2vec
embedding ridge model(s) on PERCEPTION trials, then evaluate on held-out
PRODUCTION trials via cosine-similarity identification. Production is never
used for training. Two variants are provided (mirroring the encode_decode
perception->production script of the same design):

- all_percep_fold_produc(all_subs): fit ONE model on ALL perception trials.
  KFold only chunks the PRODUCTION side into folds for scoring (does NOT
  retrain per fold) - real + shuffled-null metrics per production fold.
- fold_percep_all_produc(all_subs): KFold splits the PERCEPTION side into
  train subsets (a different subset trains each split); every split is
  scored against the SAME, FULL production set. This gives a "different
  training draws" baseline for how much cross-domain performance varies
  just from which perception trials happen to end up in training, since
  production is never subsetted.

## Data pools
- PERCEPTION (train): Delay root, cond="stimon" (-> repeat_stimon,
  decision_stimon, passive_stimon) concatenated with NoDelay root,
  cond="passive_stimon".
- PRODUCTION (test): "repeat_resp" from BOTH Delay and NoDelay roots,
  concatenated.
Change PERCEPTION_CONDS / PRODUCTION_CONDS below to adjust this mapping.

## Design decisions
- Channel selection: a channel must pass the NaN-based bad-channel
  threshold in BOTH pools (intersection), so the same channel set backs
  the model on both sides. Trial-level NaN-based cleaning is independent
  per pool.
- Any NaNs remaining after threshold-based cleaning are filled with N(0,1)
  noise (fill_nans), matching sample_fold()'s behavior in the CV version.
- In all_percep_fold_produc, shuffled-null models are fit ONCE each
  (N_SHUFFLE total) on ALL perception (shuffled correspondence) and
  predict on ALL production ONCE; KFold on production only slices these
  fixed predictions per fold - this avoids refitting N_SHUFFLE models per
  fold.
- In fold_percep_all_produc, real AND shuffled models are refit within
  each perception-side split (since the training subset itself changes
  every split), but every split's models are always evaluated against the
  SAME full production set - so per-split metrics differ only because of
  which perception trials trained the model that split, not because of
  which production trials were scored.
- Identification (top-1 / top-5) is scored against the CURRENT candidate
  batch each time: in all_percep_fold_produc that's the production fold's
  own test trials (matching the original within-domain script's
  convention); in fold_percep_all_produc that's the FULL production set
  every split (there's no separate fold-local candidate subset, since
  production is never subsetted).

VERSION HISTORY:
v1: initial cross-generalization (perception -> production) variant with
    training-subsample baseline (fit-at-fixed-alpha on random perception
    subsets)
v2: replaced the fixed-alpha subsample baseline with fold_percep_all_produc,
    which reruns RidgeCV's full alpha search per perception-side split and
    always re-derives its own shuffled null within that split - mirroring
    the equivalent encode_decode variant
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
from aligner_utils import load_task, align_channels

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────
LAB_root = config.LAB_root
DELAY_root = os.path.join(LAB_root, "BIDS-1.0_LexicalDecRepDelay")
NODELAY_root = os.path.join(LAB_root, "BIDS-1.0_LexicalDecRepNoDelay")

PERCEPTION_CONDS = {"delay": "stimon", "nodelay": "passive_stimon"}
PRODUCTION_CONDS = {"delay": "repeat_resp"}

STAT_TYPE = "zscore"
SIG_WINDOW = (0.0, 1.0)
DATA_WINDOW = (0.0, 1.0)
USE_SIG_CHANS_ONLY = True
USE_SCORER = 'cosine'     # 'cosine' or 'r2'

version = 'v1_perception_to_production'
SAVE_ROOT = os.path.join(LAB_root, "decode_lexical", 'decode_embed', version)
os.makedirs(SAVE_ROOT, exist_ok=True)

N_CV_SPLITS = 10
N_SHUFFLE = 50
ALPHAS = np.logspace(1, 2, 10)
ALPHA_CV_FOLDS = 5
BAD_CHAN_THRESH = 0.5
BAD_TRIAL_THRESH = 0.5

# ──────────────────────────────────────────────────────────────────────────────
# Helper functions
# ──────────────────────────────────────────────────────────────────────────────
def to_object_array(lst):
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
    return X[:, keep_mask, :], keep_mask


def drop_bad_trials(X, threshold=0.5):
    if X.size == 0:
        return X, np.ones(X.shape[0], dtype=bool)
    n_channels = X.shape[1]
    bad_channel_mask = np.isnan(X).any(axis=2)
    frac_bad = bad_channel_mask.sum(axis=1) / n_channels
    keep_mask = frac_bad <= threshold
    return X[keep_mask, :, :], keep_mask


def fill_nans(X):
    """Fill any remaining NaNs (trials/channels under the drop threshold but
    not entirely clean) with unit Gaussian noise, matching sample_fold()'s
    behavior in the CV version of this pipeline."""
    X = X.copy()
    nan_mask = np.isnan(X)
    if nan_mask.any():
        X[nan_mask] = np.random.normal(0, 1, int(np.sum(nan_mask)))
    return X


def mean_diag_cosine_score(y_true, y_pred):
    cos = cosine_similarity(y_true, y_pred)
    return float(np.mean(np.diag(cos)))


cosine_scorer = make_scorer(mean_diag_cosine_score, greater_is_better=True)


def get_subs(which_root):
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
    delay_subs = get_subs(delay_root)
    nodelay_subs = get_subs(nodelay_root)
    common = sorted(delay_subs & nodelay_subs)
    print(f"  {len(delay_subs)} subjects in Delay, {len(nodelay_subs)} in NoDelay, "
          f"{len(common)} common.")
    return common


def load_pool(sub, conds_dict, sig_window, data_window):
    """Load and concatenate one data pool (perception or production) from
    the Delay and/or NoDelay roots per conds_dict = {'delay': cond_or_None,
    'nodelay': cond_or_None}. Channel-aligns across roots if both are used."""
    pieces = []
    if conds_dict.get("delay") is not None:
        Xd, wd, chd, sigd = load_task(
            DELAY_root, sub, conds_dict["delay"], STAT_TYPE,
            sig_window=sig_window, data_window=data_window
        )
        pieces.append((Xd, wd, chd, sigd, f"delay:{conds_dict['delay']}"))
    if conds_dict.get("nodelay") is not None:
        Xn, wn, chn, sign = load_task(
            NODELAY_root, sub, conds_dict["nodelay"], STAT_TYPE,
            sig_window=sig_window, data_window=data_window
        )
        pieces.append((Xn, wn, chn, sign, f"nodelay:{conds_dict['nodelay']}"))

    if not pieces:
        raise ValueError("conds_dict must specify at least one of 'delay'/'nodelay'")

    if len(pieces) == 1:
        X, words, ch_names, sig_chans, lbl = pieces[0]
        print(f"    + {lbl}: {X.shape[0]} trials, {len(ch_names)} channels")
        return X, words, ch_names, sig_chans

    (X1, w1, ch1, sig1, lbl1), (X2, w2, ch2, sig2, lbl2) = pieces
    X1, X2, ch_names, sig1, sig2 = align_channels(X1, ch1, X2, ch2, sig1, sig2)
    sig_chans = sig1 | sig2
    X = np.concatenate([X1, X2], axis=0)
    words = np.concatenate([w1, w2])
    print(f"    + {lbl1}: {X1.shape[0]} trials; + {lbl2}: {X2.shape[0]} trials; "
          f"{len(ch_names)} common channels")
    return X, words, ch_names, sig_chans


def load_data_cross(sub, model, sig_window, data_window):
    print("  Perception pool:")
    X_perc, words_perc, ch_perc, sig_perc = load_pool(sub, PERCEPTION_CONDS, sig_window, data_window)
    print("  Production pool:")
    # X_prod, words_prod, ch_prod, sig_prod = load_pool(sub, PRODUCTION_CONDS, sig_window, data_window)
    X_prod, words_prod, ch_prod, sig_prod = load_pool(sub, PRODUCTION_CONDS, (-1,0), (-1,0))

    X_perc, X_prod, ch_names, sig_perc, sig_prod = align_channels(
        X_perc, ch_perc, X_prod, ch_prod, sig_perc, sig_prod
    )
    sig_chans = sig_perc | sig_prod
    n_sig = np.sum(sig_chans)

    if USE_SIG_CHANS_ONLY:
        X_perc = X_perc[:, sig_chans, :]
        X_prod = X_prod[:, sig_chans, :]
        ch_names = ch_names[sig_chans]
        print(f"  Keeping {n_sig}/{len(sig_chans)} significant channels")
    else:
        print("  Keeping all aligned channels (USE_SIG_CHANS_ONLY=False)")

    def _filter_vocab(X, words):
        in_vocab = np.array([w in model for w in words])
        if not in_vocab.all():
            print(f"  Dropping {np.sum(~in_vocab)} words not in embedding vocab")
        return X[in_vocab], words[in_vocab]

    X_perc, words_perc = _filter_vocab(X_perc, words_perc)
    X_prod, words_prod = _filter_vocab(X_prod, words_prod)

    y_perc = np.stack([model[w] for w in words_perc])
    y_prod = np.stack([model[w] for w in words_prod])

    print(f"  Perception: X={X_perc.shape}, y={y_perc.shape}")
    print(f"  Production: X={X_prod.shape}, y={y_prod.shape}")

    return (X_perc, y_perc, words_perc), (X_prod, y_prod, words_prod), ch_names, sig_chans


def clean_cross(X_perc, X_prod, thresh_chan, thresh_trial):
    """Channel-level: keep only channels usable in BOTH pools (intersection).
    Trial-level: independent per pool."""
    _, keep_ch_perc = drop_bad_channels(X_perc, thresh_chan)
    _, keep_ch_prod = drop_bad_channels(X_prod, thresh_chan)
    keep_channels = keep_ch_perc & keep_ch_prod
    print(f"  Dropped {np.sum(~keep_channels)} channels (bad in either pool)")
    X_perc = X_perc[:, keep_channels, :]
    X_prod = X_prod[:, keep_channels, :]

    X_perc, keep_trials_perc = drop_bad_trials(X_perc, thresh_trial)
    print(f"  Dropped {np.sum(~keep_trials_perc)} perception trials")
    X_prod, keep_trials_prod = drop_bad_trials(X_prod, thresh_trial)
    print(f"  Dropped {np.sum(~keep_trials_prod)} production trials")

    return X_perc, X_prod, keep_channels, keep_trials_perc, keep_trials_prod


# ──────────────────────────────────────────────────────────────────────────────
# Load model once (shared across subjects)
# ──────────────────────────────────────────────────────────────────────────────
model = api.load("word2vec-google-news-300")

# ──────────────────────────────────────────────────────────────────────────────
# Discover subjects (must have data in both roots)
# ──────────────────────────────────────────────────────────────────────────────
all_subs = get_common_subjects(DELAY_root, NODELAY_root)
print(f"Found {len(all_subs)} subjects: {all_subs}\n")

# all_subs = ['D0071']


def all_percep_fold_produc(all_subs):
    """Fit ONE HG->embedding model on ALL perception trials. KFold only
    chunks the PRODUCTION side into folds for scoring - does NOT retrain
    per fold. Shuffled-null models are also fit ONCE each on perception and
    predicted on ALL production ONCE; folds slice those fixed predictions."""
    # ──────────────────────────────────────────────────────────────────────────
    # Per-subject loop
    # ──────────────────────────────────────────────────────────────────────────
    for sub in all_subs:
        print(f"\n{'='*60}")
        print(f"  Subject: {sub}")
        print(f"{'='*60}")

        save_dir = os.path.join(SAVE_ROOT, f"sub-{sub}")
        os.makedirs(save_dir, exist_ok=True)

        # ── 1. Load + align perception / production pools ────────────────────
        (X_perc, y_perc, words_perc), (X_prod, y_prod, words_prod), ch_names, sig_chans = \
            load_data_cross(sub, model, SIG_WINDOW, DATA_WINDOW)

        # ── 2. Clean NaNs (channel intersection, trials independent) ──────────
        X_perc, X_prod, keep_channels, keep_trials_perc, keep_trials_prod = clean_cross(
            X_perc, X_prod, BAD_CHAN_THRESH, BAD_TRIAL_THRESH
        )
        y_perc, words_perc = y_perc[keep_trials_perc], words_perc[keep_trials_perc]
        y_prod, words_prod = y_prod[keep_trials_prod], words_prod[keep_trials_prod]
        keep_chan_names = ch_names[keep_channels]

        X_perc = fill_nans(X_perc)
        X_prod = fill_nans(X_prod)

        if X_prod.shape[0] < N_CV_SPLITS:
            print(f"  [SKIP] Too few production trials ({X_prod.shape[0]}) for {N_CV_SPLITS}-fold scoring.")
            continue
        if X_perc.shape[0] < ALPHA_CV_FOLDS * 2:
            print(f"  [SKIP] Too few perception trials ({X_perc.shape[0]}) to fit reliably.")
            continue

        print(f"  Clean perception: X={X_perc.shape}, y={y_perc.shape}")
        print(f"  Clean production: X={X_prod.shape}, y={y_prod.shape}")

        # ── 3. Fit ONE model on all perception data ────────────────────────────
        X_perc_flat = X_perc.reshape(X_perc.shape[0], -1)
        X_prod_flat = X_prod.reshape(X_prod.shape[0], -1)

        scaler_X = StandardScaler()
        X_perc_z = scaler_X.fit_transform(X_perc_flat)
        X_prod_z = scaler_X.transform(X_prod_flat)

        scaler_y = StandardScaler()
        y_perc_z = scaler_y.fit_transform(y_perc)

        if USE_SCORER == 'cosine':
            ridge = RidgeCV(alphas=ALPHAS, cv=ALPHA_CV_FOLDS, scoring=cosine_scorer)
        else:
            ridge = RidgeCV(alphas=ALPHAS, cv=ALPHA_CV_FOLDS)
        ridge.fit(X_perc_z, y_perc_z)
        best_alpha = ridge.alpha_
        print(f"  Fit on {X_perc.shape[0]} perception trials, alpha={best_alpha:.4g}")

        y_pred_prod = scaler_y.inverse_transform(ridge.predict(X_prod_z))  # fixed, (n_prod, emb_dim)

        # ── 4. Shuffled-null models: fit ONCE each on perception, predict on ALL
        # production ONCE. Folds below only slice these fixed predictions.
        y_pred_prod_shuff = []
        for _ in range(N_SHUFFLE):
            y_shuff = np.random.permutation(y_perc.copy())
            y_shuff_z = scaler_y.transform(y_shuff)
            shuff_ridge = Ridge(alpha=best_alpha)
            shuff_ridge.fit(X_perc_z, y_shuff_z)
            y_pred_prod_shuff.append(scaler_y.inverse_transform(shuff_ridge.predict(X_prod_z)))
        y_pred_prod_shuff = np.stack(y_pred_prod_shuff)  # (N_SHUFFLE, n_prod, emb_dim)

        # ── 5. KFold on PRODUCTION only, purely to chunk scoring into folds ────
        cv = KFold(n_splits=N_CV_SPLITS, shuffle=True, random_state=42)
        try:
            splits = list(cv.split(X_prod))
        except ValueError as e:
            print(f"  [SKIP] Could not build {N_CV_SPLITS}-fold production splits: {e}")
            continue

        te_idxs = []
        y_te_true, y_te_pred = [], []
        y_te_word = []
        real_cos, real_accs, real5_accs = [], [], []
        shuff_cos, shuff_accs, shuff5_accs = [], [], []

        for fold_i, (_, te_idx) in enumerate(splits):
            te_idxs.append(te_idx)
            true = y_prod[te_idx]
            pred = y_pred_prod[te_idx]
            y_te_true.append(true)
            y_te_pred.append(pred)
            y_te_word.append(words_prod[te_idx])

            cos = cosine_similarity(true, pred)
            real_cos.append(float(np.mean(np.diag(cos))))
            real_accs.append(float(np.mean([np.argmax(cos[i]) == i for i in range(len(true))])))
            real5_accs.append(float(np.mean([i in np.argsort(cos[i])[::-1][:5] for i in range(len(true))])))

            fold_scores = []
            for s in range(N_SHUFFLE):
                pred_s = y_pred_prod_shuff[s][te_idx]
                cos_s = cosine_similarity(true, pred_s)
                fold_scores.append(float(np.mean(np.diag(cos_s))))
                shuff_accs.append(float(np.mean([np.argmax(cos_s[i]) == i for i in range(len(true))])))
                shuff5_accs.append(float(np.mean([i in np.argsort(cos_s[i])[::-1][:5] for i in range(len(true))])))
            shuff_cos.append(float(np.mean(fold_scores)))

            print(f"  Fold {fold_i+1}/{N_CV_SPLITS}: n_test={len(te_idx)}")

        print(f"\n  Cosine:  real={np.mean(real_cos):.4f}  shuff={np.mean(shuff_cos):.4f}")
        print(f"  Top-1:   real={np.mean(real_accs):.4f}  shuff={np.mean(shuff_accs):.4f}")
        print(f"  Top-5:   real={np.mean(real5_accs):.4f}  shuff={np.mean(shuff5_accs):.4f}")

        # ── 6. Save ─────────────────────────────────────────────────────────────
        np.save(os.path.join(save_dir, "X_perc.npy"), X_perc)
        np.save(os.path.join(save_dir, "y_perc.npy"), y_perc)
        np.save(os.path.join(save_dir, "word_list_perc.npy"), words_perc)
        np.save(os.path.join(save_dir, "X_prod.npy"), X_prod)
        np.save(os.path.join(save_dir, "y_prod.npy"), y_prod)
        np.save(os.path.join(save_dir, "word_list_prod.npy"), words_prod)

        np.save(os.path.join(save_dir, "best_alpha.npy"), np.array(best_alpha))
        np.save(os.path.join(save_dir, "keep_channels.npy"), keep_channels)
        np.save(os.path.join(save_dir, "sig_chans.npy"), sig_chans)
        np.save(os.path.join(save_dir, "keep_trials_perc.npy"), keep_trials_perc)
        np.save(os.path.join(save_dir, "keep_trials_prod.npy"), keep_trials_prod)
        np.save(os.path.join(save_dir, "keep_chan_names.npy"), keep_chan_names)
        np.save(os.path.join(save_dir, "te_idx.npy"), to_object_array(te_idxs))
        np.save(os.path.join(save_dir, "y_te_word.npy"), to_object_array(y_te_word))

        np.save(os.path.join(save_dir, "y_pred_prod.npy"), y_pred_prod)
        np.save(os.path.join(save_dir, "y_pred_prod_shuff.npy"), y_pred_prod_shuff)
        np.save(os.path.join(save_dir, "y_te_true.npy"), to_object_array(y_te_true))
        np.save(os.path.join(save_dir, "y_te_pred.npy"), to_object_array(y_te_pred))

        np.save(os.path.join(save_dir, "real_cos.npy"), np.array(real_cos))
        np.save(os.path.join(save_dir, "real_accs.npy"), np.array(real_accs))
        np.save(os.path.join(save_dir, "real5_accs.npy"), np.array(real5_accs))
        np.save(os.path.join(save_dir, "shuff_cos.npy"), np.array(shuff_cos))
        np.save(os.path.join(save_dir, "shuff_accs.npy"), np.array(shuff_accs))
        np.save(os.path.join(save_dir, "shuff5_accs.npy"), np.array(shuff5_accs))

        with open(os.path.join(save_dir, "metrics.txt"), "w") as f:
            f.write(f"Subject: {sub}\n")
            f.write(f"Perception pool: {PERCEPTION_CONDS}\n")
            f.write(f"Production pool: {PRODUCTION_CONDS}\n")
            f.write(f"X_perc shape: {X_perc.shape}\n")
            f.write(f"X_prod shape: {X_prod.shape}\n")
            f.write(f"Kept channels: {keep_chan_names.tolist()}\n")
            f.write(f"Alpha (fit on all perception): {best_alpha:.6g}\n\n")
            f.write(f"Mean real cosine:     {np.mean(real_cos):.6f}\n")
            f.write(f"Mean shuffled cosine: {np.mean(shuff_cos):.6f}\n")
            f.write(f"Mean real top-1 acc:  {np.mean(real_accs):.6f}\n")
            f.write(f"Mean shuff top-1 acc: {np.mean(shuff_accs):.6f}\n")
            f.write(f"Mean real top-5 acc:  {np.mean(real5_accs):.6f}\n")
            f.write(f"Mean shuff top-5 acc: {np.mean(shuff5_accs):.6f}\n")

        print(f"  Saved to {save_dir}")

    print("\n\nAll subjects complete (all_percep_fold_produc).")


def fold_percep_all_produc(all_subs):
    """KFold splits the PERCEPTION side into train subsets - a different
    subset trains each split. Every split is scored against the SAME, FULL
    production set (never subsetted). Both the real model and its shuffled
    null are refit within each split, since the training data itself
    changes - unlike all_percep_fold_produc, where only one real + one set
    of shuffled models ever get fit."""
    # ──────────────────────────────────────────────────────────────────────────
    # Per-subject loop
    # ──────────────────────────────────────────────────────────────────────────
    for sub in all_subs:
        print(f"\n{'='*60}")
        print(f"  Subject: {sub}")
        print(f"{'='*60}")

        save_dir = os.path.join(SAVE_ROOT, f"sub-{sub}")
        os.makedirs(save_dir, exist_ok=True)

        # ── 1. Load + align perception / production pools ────────────────────
        (X_perc, y_perc, words_perc), (X_prod, y_prod, words_prod), ch_names, sig_chans = \
            load_data_cross(sub, model, SIG_WINDOW, DATA_WINDOW)

        # ── 2. Clean NaNs (channel intersection, trials independent) ──────────
        X_perc, X_prod, keep_channels, keep_trials_perc, keep_trials_prod = clean_cross(
            X_perc, X_prod, BAD_CHAN_THRESH, BAD_TRIAL_THRESH
        )
        y_perc, words_perc = y_perc[keep_trials_perc], words_perc[keep_trials_perc]
        y_prod, words_prod = y_prod[keep_trials_prod], words_prod[keep_trials_prod]
        keep_chan_names = ch_names[keep_channels]

        X_perc = fill_nans(X_perc)
        X_prod = fill_nans(X_prod)

        # if X_prod.shape[0] < N_CV_SPLITS:
        #     print(f"  [SKIP] Too few production trials ({X_prod.shape[0]}) for scoring.")
        #     continue
        # if X_perc.shape[0] < ALPHA_CV_FOLDS * 2:
        #     print(f"  [SKIP] Too few perception trials ({X_perc.shape[0]}) to fit reliably.")
        #     continue

        print(f"  Clean perception: X={X_perc.shape}, y={y_perc.shape}")
        print(f"  Clean production: X={X_prod.shape}, y={y_prod.shape}")

        cv = KFold(n_splits=N_CV_SPLITS, shuffle=True, random_state=42)

        real_cos, real_accs, real5_accs = [], [], []
        shuff_cos, shuff_accs, shuff5_accs = [], [], []
        best_alphas = []

        X_prod_flat = X_prod.reshape(X_prod.shape[0], -1)

        for split_i, (train_idx, _) in enumerate(cv.split(X_perc)):
            print(f"  Split {split_i+1}/{N_CV_SPLITS}: train n={len(train_idx)}")

            X_train = X_perc[train_idx]
            y_train = y_perc[train_idx]
            X_train_flat = X_train.reshape(len(train_idx), -1)

            scaler_X = StandardScaler()
            X_train_z = scaler_X.fit_transform(X_train_flat)
            X_prod_z = scaler_X.transform(X_prod_flat)

            scaler_y = StandardScaler()
            y_train_z = scaler_y.fit_transform(y_train)

            if USE_SCORER == 'cosine':
                ridge = RidgeCV(alphas=ALPHAS, cv=ALPHA_CV_FOLDS, scoring=cosine_scorer)
            else:
                ridge = RidgeCV(alphas=ALPHAS, cv=ALPHA_CV_FOLDS)
            ridge.fit(X_train_z, y_train_z)
            best_alpha = ridge.alpha_
            best_alphas.append(best_alpha)

            # Predict on the ENTIRE production set - never subsetted.
            y_pred_prod = scaler_y.inverse_transform(ridge.predict(X_prod_z))

            cos = cosine_similarity(y_prod, y_pred_prod)
            real_cos.append(float(np.mean(np.diag(cos))))
            real_accs.append(float(np.mean([np.argmax(cos[i]) == i for i in range(len(y_prod))])))
            real5_accs.append(float(np.mean([i in np.argsort(cos[i])[::-1][:5] for i in range(len(y_prod))])))

            # Shuffled null, refit within this split's training subset.
            fold_shuff_scores = []
            shuff_accs_this = []
            shuff5_accs_this = []
            for _ in range(N_SHUFFLE):
                y_shuff = np.random.permutation(y_train.copy())
                y_shuff_z = scaler_y.transform(y_shuff)
                shuff_ridge = Ridge(alpha=best_alpha)
                shuff_ridge.fit(X_train_z, y_shuff_z)
                pred_s = scaler_y.inverse_transform(shuff_ridge.predict(X_prod_z))
                cos_s = cosine_similarity(y_prod, pred_s)
                fold_shuff_scores.append(float(np.mean(np.diag(cos_s))))
                shuff_accs_this.append(float(np.mean([np.argmax(cos_s[i]) == i for i in range(len(y_prod))])))
                shuff5_accs_this.append(float(np.mean([i in np.argsort(cos_s[i])[::-1][:5] for i in range(len(y_prod))])))
            shuff_cos.append(float(np.mean(fold_shuff_scores)))
            shuff_accs.append(np.array(shuff_accs_this))
            shuff5_accs.append(np.array(shuff5_accs_this))

        real_cos = np.array(real_cos)
        real_accs = np.array(real_accs)
        real5_accs = np.array(real5_accs)
        shuff_cos = np.array(shuff_cos)
        shuff_accs = np.stack(shuff_accs)    # (N_CV_SPLITS, N_SHUFFLE)
        shuff5_accs = np.stack(shuff5_accs)  # (N_CV_SPLITS, N_SHUFFLE)
        best_alphas = np.array(best_alphas)  # (N_CV_SPLITS,)

        print(f"\n  Cosine: real={real_cos.mean():.4f}  shuff={shuff_cos.mean():.4f}")
        print(f"  Real Top-1: {real_accs.mean():.3f}   Null Top-1: {shuff_accs.mean():.3f}")
        print(f"  Real Top-5: {real5_accs.mean():.3f}   Null Top-5: {shuff5_accs.mean():.3f}")

        # ── Save ────────────────────────────────────────────────────────────────
        np.save(os.path.join(save_dir, "X_perc.npy"), X_perc)
        np.save(os.path.join(save_dir, "y_perc.npy"), y_perc)
        np.save(os.path.join(save_dir, "word_list_perc.npy"), words_perc)
        np.save(os.path.join(save_dir, "X_prod.npy"), X_prod)
        np.save(os.path.join(save_dir, "y_prod.npy"), y_prod)
        np.save(os.path.join(save_dir, "word_list_prod.npy"), words_prod)

        np.save(os.path.join(save_dir, "best_alphas.npy"), best_alphas)  # (N_CV_SPLITS,), not just the last split
        np.save(os.path.join(save_dir, "keep_channels.npy"), keep_channels)
        np.save(os.path.join(save_dir, "sig_chans.npy"), sig_chans)
        np.save(os.path.join(save_dir, "keep_trials_perc.npy"), keep_trials_perc)
        np.save(os.path.join(save_dir, "keep_trials_prod.npy"), keep_trials_prod)
        np.save(os.path.join(save_dir, "keep_chan_names.npy"), keep_chan_names)

        np.save(os.path.join(save_dir, "real_cos.npy"), real_cos)
        np.save(os.path.join(save_dir, "real_accs.npy"), real_accs)
        np.save(os.path.join(save_dir, "real5_accs.npy"), real5_accs)
        np.save(os.path.join(save_dir, "shuff_cos.npy"), shuff_cos)
        np.save(os.path.join(save_dir, "shuff_accs.npy"), shuff_accs)
        np.save(os.path.join(save_dir, "shuff5_accs.npy"), shuff5_accs)
        np.save(os.path.join(save_dir, "shuff_accs_mean.npy"), shuff_accs.mean(axis=1))
        np.save(os.path.join(save_dir, "shuff5_accs_mean.npy"), shuff5_accs.mean(axis=1))

        with open(os.path.join(save_dir, "metrics.txt"), "w") as f:
            f.write(f"Subject: {sub}\n")
            f.write(f"Perception pool: {PERCEPTION_CONDS}\n")
            f.write(f"Production pool: {PRODUCTION_CONDS}\n")
            f.write(f"X_perc shape: {X_perc.shape}\n")
            f.write(f"X_prod shape: {X_prod.shape}\n")
            f.write(f"Kept channels: {keep_chan_names.tolist()}\n")
            f.write(f"Per-split alphas: {best_alphas.tolist()}\n\n")
            f.write(f"Mean real cosine:     {real_cos.mean():.6f}\n")
            f.write(f"Mean shuffled cosine: {shuff_cos.mean():.6f}\n")
            f.write(f"Mean real top-1 acc:  {real_accs.mean():.6f}\n")
            f.write(f"Mean shuff top-1 acc (over splits & shuffles): {shuff_accs.mean():.6f}\n")
            f.write(f"Mean real top-5 acc:  {real5_accs.mean():.6f}\n")
            f.write(f"Mean shuff top-5 acc (over splits & shuffles): {shuff5_accs.mean():.6f}\n")

        print(f"  Saved to {save_dir}")

    print("\n\nAll subjects complete (fold_percep_all_produc).")


def main():
    # all_percep_fold_produc(all_subs)
    fold_percep_all_produc(all_subs)


if __name__ == "__main__":
    main()