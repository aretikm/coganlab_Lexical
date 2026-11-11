"""
encode_decode_perception_to_production.py

Cross-generalization variant of encode_decode_static.py: fits ONE encoding
model (embedding -> HG) on all PERCEPTION trials, then decodes held-out
PRODUCTION trials via identification (correlate each test trial's real HG
pattern against every candidate word's predicted HG pattern from the
perception-fit model). Production is never used for training. K-fold CV is
applied only to the production (test) side, purely to chunk scoring into
folds and to get a per-fold null distribution.

## Data pools
- PERCEPTION (train): Delay root, cond="stimon" (-> repeat_stimon,
  decision_stimon, passive_stimon) concatenated with NoDelay root,
  cond="passive_stimon".
- PRODUCTION (test): "repeat_resp" from BOTH Delay and NoDelay roots,
  concatenated.
Change PERCEPTION_CONDS / PRODUCTION_CONDS below to adjust this mapping.

## Design decisions
- Encoding model fit ONCE on all perception data: embedding (input) -> full
  flattened HG response (target). RidgeCV's inner cv (ALPHA_CV_FOLDS) only
  sees perception data.
- Global candidate vocabulary = unique words appearing in the PRODUCTION
  pool (not perception) - identification is only ever scored among words
  that could actually appear in a production test trial. Predicted HG
  patterns for every global candidate are computed ONCE from the real
  perception-fit model.
- Shuffled-null models: fit ONCE each (N_SHUFFLE total) on perception with
  the embedding<->HG correspondence permuted, and predicted HG patterns for
  every global candidate are computed ONCE per shuffle. This gives
  N_SHUFFLE total model fits, not N_SHUFFLE * N_CV_SPLITS.
- KFold on the production side only chunks test trials into groups for
  scoring; the fold-local candidate set (unique words in that fold's test
  trials) is a subset of the fixed global candidate predictions, so no
  re-prediction is needed per fold - just indexing into the global arrays.
- HG patterns are z-scored per feature using PERCEPTION-fold statistics
  (the only "training" data), and the same scaler is applied to production
  test patterns and to all candidate-predicted patterns.
- Channel selection: a channel must pass the NaN-based bad-channel
  threshold in BOTH pools (intersection), so the same channel set backs the
  model on both sides. Trial-level NaN-based cleaning is independent per
  pool.

VERSION HISTORY:
v1: initial cross-generalization (perception -> production) variant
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
from sklearn.linear_model import Ridge, RidgeCV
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

version = 'v1_perception_to_production'
SAVE_ROOT = os.path.join(LAB_root, "decode_lexical", 'encode_decode', version)
os.makedirs(SAVE_ROOT, exist_ok=True)

N_CV_SPLITS = 10           # folds on the PRODUCTION (test) side only
N_SHUFFLE = 50
ALPHAS = np.logspace(1, 2, 10)
ALPHA_CV_FOLDS = 5         # inner CV folds RidgeCV uses on perception (train) data
BAD_CHAN_THRESH = 0.5
BAD_TRIAL_THRESH = 0.5
SAVE_ENCODING_WEIGHTS = True  # ridge coef_ can be large (n_flat_features, embed_dim)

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
    X = X.copy()
    nan_mask = np.isnan(X)
    if nan_mask.any():
        X[nan_mask] = np.random.normal(0, 1, int(np.sum(nan_mask)))
    return X


def pearson_corr_rows(u, V):
    u_c = u - u.mean()
    V_c = V - V.mean(axis=1, keepdims=True)
    num = V_c @ u_c
    denom = np.linalg.norm(V_c, axis=1) * np.linalg.norm(u_c)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = num / denom
    corr[denom == 0] = 0.0
    return corr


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
    """Load and concatenate one data pool from the Delay and/or NoDelay
    roots per conds_dict = {'delay': cond_or_None, 'nodelay': cond_or_None}.
    Channel-aligns across roots if both are used."""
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
# Discover subjects
# ──────────────────────────────────────────────────────────────────────────────
all_subs = get_common_subjects(DELAY_root, NODELAY_root)
print(f"Found {len(all_subs)} subjects: {all_subs}\n")

all_subs = ['D0029', 'D0086', 'D0057', 
            'D0092', 'D0094', 'D0139']

def all_percep_fold_produc(all_subs):
    # ──────────────────────────────────────────────────────────────────────────────
    # Per-subject loop
    # ──────────────────────────────────────────────────────────────────────────────
    for sub in all_subs:
        print(f"\n{'='*60}")
        print(f"  Subject: {sub}")
        print(f"{'='*60}")

        save_dir = os.path.join(SAVE_ROOT, f"sub-{sub}")
        os.makedirs(save_dir, exist_ok=True)

        # ── 1. Load + align perception / production pools ────────────────────────
        (X_perc, y_perc, words_perc), (X_prod, y_prod, words_prod), ch_names, sig_chans = \
            load_data_cross(sub, model, SIG_WINDOW, DATA_WINDOW)

        # ── 2. Clean NaNs (channel intersection, trials independent) ─────────────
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

        print(f"  Clean perception (HG/Embed): {X_perc.shape} / {y_perc.shape}")
        print(f"  Clean production (HG/Embed): {X_prod.shape} / {y_prod.shape}")

        # ── 3. Fit ONE encoding model on all perception data ──────────────────────
        X_perc_flat = X_perc.reshape(X_perc.shape[0], -1)
        X_prod_flat = X_prod.reshape(X_prod.shape[0], -1)

        scaler_X = StandardScaler()
        X_perc_z = scaler_X.fit_transform(X_perc_flat)
        X_prod_z = scaler_X.transform(X_prod_flat)

        scaler_E = StandardScaler()
        E_perc_z = scaler_E.fit_transform(y_perc)

        # Global candidate vocabulary = unique words in the PRODUCTION pool.
        global_candidate_words = np.unique(words_prod)
        global_candidate_embed = np.stack([model[w] for w in global_candidate_words])
        global_word_to_idx = {w: i for i, w in enumerate(global_candidate_words)}
        n_global_candidates = len(global_candidate_words)
        E_global_z = scaler_E.transform(global_candidate_embed)

        ridge = RidgeCV(alphas=ALPHAS, cv=ALPHA_CV_FOLDS)
        ridge.fit(E_perc_z, X_perc_z)
        best_alpha = ridge.alpha_
        print(f"  Fit on {X_perc.shape[0]} perception trials, alpha={best_alpha:.4g}")
        if SAVE_ENCODING_WEIGHTS:
            np.save(os.path.join(save_dir, "Ws.npy"), ridge.coef_)

        # Predicted HG pattern for every global (production-vocab) candidate,
        # from the real perception-fit model - computed ONCE.
        X_pred_global = ridge.predict(E_global_z)  # (n_global_candidates, n_flat_features)

        # ── 4. Shuffled-null encoding models: fit ONCE each on perception (shuffled
        # embedding<->HG correspondence), predict global-candidate patterns ONCE
        # each. Folds below only index into these fixed predictions.
        X_pred_global_shuff = np.zeros((N_SHUFFLE, n_global_candidates, X_prod_z.shape[1]))
        for s in range(N_SHUFFLE):
            perm = np.random.permutation(len(E_perc_z))
            shuff_ridge = Ridge(alpha=best_alpha)
            shuff_ridge.fit(E_perc_z[perm], X_perc_z)
            X_pred_global_shuff[s] = shuff_ridge.predict(E_global_z)

        # ── 5. KFold on PRODUCTION only, purely to chunk scoring into folds ───────
        cv = KFold(n_splits=N_CV_SPLITS, shuffle=True, random_state=42)
        try:
            splits = list(cv.split(X_prod))
        except ValueError as e:
            print(f"  [SKIP] Could not build {N_CV_SPLITS}-fold production splits: {e}")
            continue

        te_idxs = []
        y_te_word = []
        candidate_words_per_fold = []
        n_candidates_per_fold = []
        real_corr_mats = []
        shuff_corr_mats = []
        global_shuff_corr_mats = []
        real_accs, real5_accs, real_meancorr = [], [], []
        shuff_accs, shuff5_accs, shuff_meancorr = [], [], []
        global_real_accs, global_real5_accs, global_real_meancorr = [], [], []
        global_shuff_accs, global_shuff5_accs, global_shuff_meancorr = [], [], []

        for fold_i, (_, te_idx) in enumerate(splits):
            te_idxs.append(te_idx)
            words_te = words_prod[te_idx]
            y_te_word.append(words_te)
            X_te_z = X_prod_z[te_idx]

            # Fold-local candidate set: unique words in THIS fold's test trials,
            # indexed into the fixed global candidate arrays (no re-prediction).
            candidate_words = np.unique(words_te)
            cand_idx_global = np.array([global_word_to_idx[w] for w in candidate_words])
            word_to_idx = {w: i for i, w in enumerate(candidate_words)}
            n_candidates = len(candidate_words)
            candidate_words_per_fold.append(candidate_words)
            n_candidates_per_fold.append(n_candidates)

            X_pred_cand = X_pred_global[cand_idx_global]                      # real, fold-local
            X_pred_cand_shuff = X_pred_global_shuff[:, cand_idx_global, :]    # shuff, fold-local

            # ── Real: fold-local identification ──────────────────────────────────
            fold_corr = np.zeros((len(te_idx), n_candidates))
            for i in range(len(te_idx)):
                fold_corr[i] = pearson_corr_rows(X_te_z[i], X_pred_cand)
            real_corr_mats.append(fold_corr)

            true_idx = np.array([word_to_idx[w] for w in words_te])
            order = np.argsort(fold_corr, axis=1)[:, ::-1]
            ranks = np.array([np.where(order[i] == true_idx[i])[0][0] for i in range(len(te_idx))])
            real_accs.append(float(np.mean(ranks == 0)))
            real5_accs.append(float(np.mean(ranks < min(5, n_candidates))))
            real_meancorr.append(float(np.mean(fold_corr[np.arange(len(te_idx)), true_idx])))

            # ── Real: global identification ──────────────────────────────────────
            fold_corr_global = np.zeros((len(te_idx), n_global_candidates))
            for i in range(len(te_idx)):
                fold_corr_global[i] = pearson_corr_rows(X_te_z[i], X_pred_global)

            true_idx_global = np.array([global_word_to_idx[w] for w in words_te])
            order_global = np.argsort(fold_corr_global, axis=1)[:, ::-1]
            ranks_global = np.array([
                np.where(order_global[i] == true_idx_global[i])[0][0] for i in range(len(te_idx))
            ])
            global_real_accs.append(np.mean(ranks_global == 0))
            global_real5_accs.append(np.mean(ranks_global < min(5, n_global_candidates)))
            global_real_meancorr.append(
                np.mean(fold_corr_global[np.arange(len(te_idx)), true_idx_global])
            )

            # ── Shuffled: fold-local + global, using the fixed shuffled predictions ──
            fold_shuff_corr = np.zeros((N_SHUFFLE, len(te_idx), n_candidates))
            fold_shuff_corr_global = np.zeros((N_SHUFFLE, len(te_idx), n_global_candidates))
            for s in range(N_SHUFFLE):
                for i in range(len(te_idx)):
                    fold_shuff_corr[s, i] = pearson_corr_rows(X_te_z[i], X_pred_cand_shuff[s])
                    fold_shuff_corr_global[s, i] = pearson_corr_rows(X_te_z[i], X_pred_global_shuff[s])
            shuff_corr_mats.append(fold_shuff_corr)
            global_shuff_corr_mats.append(fold_shuff_corr_global)

            shuff_order = np.argsort(fold_shuff_corr, axis=2)[:, :, ::-1]
            shuff_ranks = np.array([
                [np.where(shuff_order[s, i] == true_idx[i])[0][0] for i in range(len(te_idx))]
                for s in range(N_SHUFFLE)
            ])
            shuff_accs.append(np.mean(shuff_ranks == 0, axis=1))
            shuff5_accs.append(np.mean(shuff_ranks < min(5, n_candidates), axis=1))
            shuff_meancorr.append(
                np.mean(fold_shuff_corr[:, np.arange(len(te_idx)), true_idx], axis=1)
            )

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

            print(f"  Fold {fold_i+1}/{N_CV_SPLITS}: n_test={len(te_idx)}, n_candidates={n_candidates}")

        # ── 6. Summary across folds ────────────────────────────────────────────────
        shuff_accs_arr = np.stack(shuff_accs)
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

        # ── 7. Save ────────────────────────────────────────────────────────────────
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

        np.save(os.path.join(save_dir, "candidate_words_per_fold.npy"), to_object_array(candidate_words_per_fold))
        np.save(os.path.join(save_dir, "n_candidates_per_fold.npy"), np.array(n_candidates_per_fold))
        np.save(os.path.join(save_dir, "global_candidate_words.npy"), global_candidate_words)

        np.save(os.path.join(save_dir, "real_corr_mats.npy"), to_object_array(real_corr_mats))
        np.save(os.path.join(save_dir, "shuff_corr_mats.npy"), to_object_array(shuff_corr_mats))
        np.save(os.path.join(save_dir, "global_shuff_corr_mats.npy"), to_object_array(global_shuff_corr_mats))

        np.save(os.path.join(save_dir, "real_meancorr.npy"), np.array(real_meancorr))
        np.save(os.path.join(save_dir, "real_accs.npy"), np.array(real_accs))
        np.save(os.path.join(save_dir, "real5_accs.npy"), np.array(real5_accs))

        np.save(os.path.join(save_dir, "shuff_meancorr.npy"), shuff_meancorr_arr)
        np.save(os.path.join(save_dir, "shuff_accs.npy"), shuff_accs_arr)
        np.save(os.path.join(save_dir, "shuff5_accs.npy"), shuff5_accs_arr)
        np.save(os.path.join(save_dir, "shuff_meancorr_mean.npy"), shuff_meancorr_arr.mean(axis=1))
        np.save(os.path.join(save_dir, "shuff_accs_mean.npy"), shuff_accs_arr.mean(axis=1))
        np.save(os.path.join(save_dir, "shuff5_accs_mean.npy"), shuff5_accs_arr.mean(axis=1))

        np.save(os.path.join(save_dir, "global_real_meancorr.npy"), np.array(global_real_meancorr))
        np.save(os.path.join(save_dir, "global_real_accs.npy"), np.array(global_real_accs))
        np.save(os.path.join(save_dir, "global_real5_accs.npy"), np.array(global_real5_accs))

        np.save(os.path.join(save_dir, "global_shuff_meancorr.npy"), global_shuff_meancorr_arr)
        np.save(os.path.join(save_dir, "global_shuff_accs.npy"), global_shuff_accs_arr)
        np.save(os.path.join(save_dir, "global_shuff5_accs.npy"), global_shuff5_accs_arr)
        np.save(os.path.join(save_dir, "global_shuff_meancorr_mean.npy"), global_shuff_meancorr_arr.mean(axis=1))
        np.save(os.path.join(save_dir, "global_shuff_accs_mean.npy"), global_shuff_accs_arr.mean(axis=1))
        np.save(os.path.join(save_dir, "global_shuff5_accs_mean.npy"), global_shuff5_accs_arr.mean(axis=1))

        with open(os.path.join(save_dir, "metrics.txt"), "w") as f:
            f.write(f"Subject: {sub}\n")
            f.write(f"Perception pool: {PERCEPTION_CONDS}\n")
            f.write(f"Production pool: {PRODUCTION_CONDS}\n")
            f.write(f"X_perc shape: {X_perc.shape}\n")
            f.write(f"X_prod shape: {X_prod.shape}\n")
            f.write(f"Mean n_candidates/fold: {np.mean(n_candidates_per_fold):.2f}\n")
            f.write(f"Per-fold n_candidates: {n_candidates_per_fold}\n")
            f.write(f"Kept channels: {keep_chan_names.tolist()}\n")
            f.write(f"Alpha (fit on all perception): {best_alpha:.6g}\n\n")

            f.write("\n===== Fold candidates =====\n")
            f.write(f"Mean real top-1 acc:  {np.mean(real_accs):.6f}\n")
            f.write(f"Mean real top-5 acc:  {np.mean(real5_accs):.6f}\n")
            f.write(f"Mean shuff top-1 acc (over folds & shuffles): {np.mean(shuff_accs_arr):.6f}\n")
            f.write(f"Mean shuff top-5 acc (over folds & shuffles): {np.mean(shuff5_accs_arr):.6f}\n")
            f.write(f"Chance top-1: {np.mean(1.0/np.array(n_candidates_per_fold)):.6f}\n")
            f.write(f"Chance top-5: {np.mean(np.minimum(1.0, 5.0/np.array(n_candidates_per_fold))):.6f}\n")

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


def fold_percep_all_produc(all_subs):
    # ──────────────────────────────────────────────────────────────────────────────
    # Per-subject loop
    # ──────────────────────────────────────────────────────────────────────────────
    for sub in all_subs:
        print(f"\n{'='*60}")
        print(f"  Subject: {sub}")
        print(f"{'='*60}")

        save_dir = os.path.join(SAVE_ROOT, f"sub-{sub}")
        os.makedirs(save_dir, exist_ok=True)

        # ── 1. Load + align perception / production pools ────────────────────────
        (X_perc, y_perc, words_perc), (X_prod, y_prod, words_prod), ch_names, sig_chans = \
            load_data_cross(sub, model, SIG_WINDOW, DATA_WINDOW)

        # ── 2. Clean NaNs (channel intersection, trials independent) ─────────────
        X_perc, X_prod, keep_channels, keep_trials_perc, keep_trials_prod = clean_cross(
            X_perc, X_prod, BAD_CHAN_THRESH, BAD_TRIAL_THRESH
        )
        y_perc, words_perc = y_perc[keep_trials_perc], words_perc[keep_trials_perc]
        y_prod, words_prod = y_prod[keep_trials_prod], words_prod[keep_trials_prod]
        keep_chan_names = ch_names[keep_channels]

        X_perc = fill_nans(X_perc)
        X_prod = fill_nans(X_prod)

        # if X_prod.shape[0] < N_CV_SPLITS:
        #     print(f"  [SKIP] Too few production trials ({X_prod.shape[0]}) for {N_CV_SPLITS}-fold scoring.")
        #     continue
        # if X_perc.shape[0] < ALPHA_CV_FOLDS * 2:
        #     print(f"  [SKIP] Too few perception trials ({X_perc.shape[0]}) to fit reliably.")
        #     continue

        print(f"  Clean perception (HG/Embed): {X_perc.shape} / {y_perc.shape}")
        print(f"  Clean production (HG/Embed): {X_prod.shape} / {y_prod.shape}")


        cv = KFold(n_splits=N_CV_SPLITS, shuffle=True, random_state=42)
        real_accs = []
        real5_accs = []
        real_meancorr = []

        shuff_accs = []
        shuff5_accs = []
        shuff_meancorr = []

        X_prod_flat = X_prod.reshape(X_prod.shape[0], -1)

        global_candidate_words = np.unique(words_prod)
        global_candidate_embed = np.stack([model[w] for w in global_candidate_words])
        global_word_to_idx = {
            w: i
            for i, w in enumerate(global_candidate_words)
        }
        n_global_candidates = len(global_candidate_words)

        fold_coefs = []
        shuff_fold_coefs = []

        for split_i, (train_idx, _) in enumerate(cv.split(X_perc)):

            print(f"Split {split_i+1}")

            X_train = X_perc[train_idx]
            E_train = y_perc[train_idx]

            X_train_flat = X_train.reshape(len(train_idx), -1)

            scaler_X = StandardScaler()
            X_train_z = scaler_X.fit_transform(X_train_flat)
            X_prod_z = scaler_X.transform(X_prod_flat)

            scaler_E = StandardScaler()
            E_train_z = scaler_E.fit_transform(E_train)

            E_global_z = scaler_E.transform(global_candidate_embed)

            ridge = RidgeCV(
                alphas=ALPHAS,
                cv=ALPHA_CV_FOLDS,
            )

            ridge.fit(E_train_z, X_train_z)
            best_alpha = ridge.alpha_

            if SAVE_ENCODING_WEIGHTS:
                fold_coefs.append(ridge.coef_)

            X_pred_global = ridge.predict(E_global_z)

            corr = np.zeros(
                (
                    len(words_prod),
                    len(global_candidate_words),
                )
            )

            for i in range(len(words_prod)):
                corr[i] = pearson_corr_rows(
                    X_prod_z[i],
                    X_pred_global,
                )

            true_idx = np.array([
                global_word_to_idx[w]
                for w in words_prod
            ])

            order = np.argsort(corr, axis=1)[:, ::-1]

            ranks = np.array([
                np.where(order[i] == true_idx[i])[0][0]
                for i in range(len(words_prod))
            ])

            real_accs.append(np.mean(ranks == 0))
            real5_accs.append(np.mean(ranks < 5))
            real_meancorr.append(
                np.mean(
                    corr[
                        np.arange(len(words_prod)),
                        true_idx,
                    ]
                )
            )

            shuff_corrs = np.zeros(
                (
                    N_SHUFFLE,
                    len(words_prod),
                    n_global_candidates,
                )
            )

            for s in range(N_SHUFFLE):

                perm = np.random.permutation(len(E_train_z))

                shuff_ridge = Ridge(alpha=best_alpha)

                shuff_ridge.fit(
                    E_train_z[perm],
                    X_train_z,
                )

                if SAVE_ENCODING_WEIGHTS:
                    shuff_fold_coefs.append(shuff_ridge.coef_)

                pred = shuff_ridge.predict(E_global_z) 

                
                for i in range(len(words_prod)):
                    shuff_corrs[s, i] = pearson_corr_rows(
                        X_prod_z[i],
                        pred,
                    )
            shuff_order = np.argsort(
                shuff_corrs,
                axis=2,
            )[:, :, ::-1]

            shuff_ranks = np.zeros((N_SHUFFLE, len(words_prod)), dtype=int)

            for s in range(N_SHUFFLE):
                shuff_ranks[s] = [
                    np.where(shuff_order[s, trial] == true_idx[trial])[0][0]
                    for trial in range(len(words_prod))
                ]

            shuff_accs.append(
                np.mean(shuff_ranks == 0, axis=1)
            )

            shuff5_accs.append(
                np.mean(shuff_ranks < 5, axis=1)
            )

            shuff_meancorr.append(
                np.mean(
                    shuff_corrs[
                        :,
                        np.arange(len(words_prod)),
                        true_idx,
                    ],
                    axis=1,
                )
            )
        real_accs = np.array(real_accs)
        real5_accs = np.array(real5_accs)
        real_meancorr = np.array(real_meancorr)

        shuff_accs = np.stack(shuff_accs)
        shuff5_accs = np.stack(shuff5_accs)
        shuff_meancorr = np.stack(shuff_meancorr)
        print(f"Real Top1: {real_accs.mean():.3f}")
        print(f"Null Top1: {shuff_accs.mean():.3f}")

         # ── 7. Save ────────────────────────────────────────────────────────────────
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
        # np.save(os.path.join(save_dir, "te_idx.npy"), to_object_array(te_idxs))
        # np.save(os.path.join(save_dir, "y_te_word.npy"), to_object_array(y_te_word))

        # np.save(os.path.join(save_dir, "candidate_words_per_fold.npy"), to_object_array(candidate_words_per_fold))
        # np.save(os.path.join(save_dir, "n_candidates_per_fold.npy"), np.array(n_candidates_per_fold))
        np.save(os.path.join(save_dir, "global_candidate_words.npy"), global_candidate_words)

        np.save(os.path.join(save_dir, "real_meancorr.npy"), np.array(real_meancorr))
        np.save(os.path.join(save_dir, "real_accs.npy"), np.array(real_accs))
        np.save(os.path.join(save_dir, "real5_accs.npy"), np.array(real5_accs))

        np.save(os.path.join(save_dir, "global_real_meancorr.npy"), np.array(real_meancorr))
        np.save(os.path.join(save_dir, "global_real_accs.npy"), np.array(real_accs))
        np.save(os.path.join(save_dir, "global_real5_accs.npy"), np.array(real5_accs))

        np.save(os.path.join(save_dir, "global_shuff_accs.npy"), shuff_accs)
        np.save(os.path.join(save_dir, "global_shuff5_accs.npy"), shuff5_accs)
        np.save(os.path.join(save_dir, "global_shuff_meancorr_mean.npy"), shuff_meancorr.mean(axis=1))
        np.save(os.path.join(save_dir, "global_shuff_accs_mean.npy"), shuff_accs.mean(axis=1))
        np.save(os.path.join(save_dir, "global_shuff5_accs_mean.npy"), shuff5_accs.mean(axis=1))

        if SAVE_ENCODING_WEIGHTS:
            fold_coefs = np.stack(fold_coefs)                      # (n_folds, n_chan*n_time, embed_dim)
            shuffle_fold_coefs = np.stack(shuff_fold_coefs)         # (n_folds*N_SHUFFLE, n_chan*n_time, embed_dim)

            n_chans = X_perc.shape[1]
            n_time = X_perc.shape[2]

            fold_coefs_reshaped = fold_coefs.reshape(fold_coefs.shape[0], n_chans, n_time, -1)
            chan_importance_p_fold = np.linalg.norm(fold_coefs_reshaped, axis=(2, 3))      # (n_folds, n_chan)
            chan_importance_mean = chan_importance_p_fold.mean(axis=0)                     # (n_chan,)

            # reshape shuffle coefs back to (n_folds, N_SHUFFLE, ...) instead of flat
            shuffle_fold_coefs_reshaped = shuffle_fold_coefs.reshape(
                fold_coefs.shape[0], N_SHUFFLE, n_chans, n_time, -1
            )
            chan_importance_p_shuff = np.linalg.norm(shuffle_fold_coefs_reshaped, axis=(3, 4))  # (n_folds, N_SHUFFLE, n_chan)
            chan_importance_null = chan_importance_p_shuff.mean(axis=0)                    # (N_SHUFFLE, n_chan) <- fold-averaged, matches real stat

            np.save(os.path.join(save_dir, "chan_importance_mean.npy"), chan_importance_mean)
            np.save(os.path.join(save_dir, "chan_importance_null.npy"), chan_importance_null)
            print(f"  Saved channel importance stats to {save_dir}")



def main():
    # all_percep_fold_produc(all_subs)
    fold_percep_all_produc(all_subs)

if __name__ == "__main__":
    main()