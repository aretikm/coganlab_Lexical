"""
encode_decode_learning_curve.py

Same encoding-model + identification-decoding pipeline as
encode_decode_static.py, but for a SINGLE subject, run repeatedly while
varying the amount of training data. Produces a distribution of
identification accuracy (top-1, top-5, mean assigned correlation) as a
function of training-set size, to help estimate how many trials are needed
before performance saturates.

Two candidate sets are scored at every point, mirroring the
local/"fold"-candidate vs. global-candidate distinction in
encode_decode_static.py:
  - LOCAL candidates ("*_local" / unsuffixed legacy columns): unique words
    in the fixed held-out test set only. Chance level = 1/n_candidates_local,
    fixed and small.
  - GLOBAL candidates ("*_global"): unique words across the WHOLE clean
    dataset for this subject (train pool + test set combined) - i.e. every
    word the subject was ever shown, not just the ones that happen to reappear
    in the held-out test set. Chance level = 1/n_candidates_global, fixed and
    typically much larger (harder task), giving a stricter identification
    benchmark at each training size.

## Design decisions (differences from encode_decode_static.py)
- A single TEST SET is carved out once per subject and held fixed across
  every training-size condition and every repeat. This isolates the effect
  of training-set size: the thing being scored (which words, how many
  candidates, chance level) never changes, only how much data the encoding
  model got to learn from.
- The remaining trials form a TRAINING POOL. For each training size in
  TRAIN_FRACS (expressed as a fraction of the training pool), we draw
  N_REPEATS independent random subsamples (without replacement) of that
  size from the pool, re-fit the encoding model each time, and evaluate
  identification on the fixed test set. This gives a distribution (not just
  a point estimate) of accuracy at each training size.
- LOCAL candidate set for identification = unique words in the fixed test
  set (computed once, reused for every condition/repeat) -- analogous to the
  per-fold candidate set in encode_decode_static.py, except here there's
  only one "fold" (the held-out test set), so the candidate set and chance
  level are constant across the whole learning curve, keeping points
  comparable to each other.
- GLOBAL candidate set = unique words across ALL clean trials for this
  subject (train pool + test set), computed once and also held fixed across
  every condition/repeat -- analogous to global_candidate_words in
  encode_decode_static.py. This is strictly a superset of the local
  candidate set, so its chance level is <= the local chance level.
- HG patterns are z-scored per feature (channel x timepoint) using the
  CURRENT TRAINING SUBSAMPLE's statistics (not the full training pool's),
  since that's the scaling an encoding model fit on only that subsample
  would actually have access to. The same scaler is applied to the
  candidate-predicted patterns (both local and global) and the observed test
  pattern.
- Shuffled (chance) control is OFF by default (DO_SHUFFLE=False) because it
  multiplies runtime by N_SHUFFLE for every repeat at every training size.
  When on, the empirical shuffle baseline is computed for BOTH candidate
  sets from the same shuffled encoding model fit (one fit per shuffle,
  scored against both candidate sets), so turning it on doesn't double the
  shuffle cost.
- RidgeCV's inner alpha-selection CV (ALPHA_CV_FOLDS) needs at least that
  many samples in the training subsample; training sizes smaller than
  ALPHA_CV_FOLDS are skipped automatically (see MIN_TRAIN_SIZE below).

Saved (in <save_root>/<sub>/learning_curve/):
    learning_curve_results.csv   - one row per (train_size, repeat) with
                                    n_train, alpha, and top1/top5/mean_corr
                                    for both local and global candidate sets
                                    (plus shuff_* variants if DO_SHUFFLE)
    learning_curve_summary.csv   - one row per train_size with mean/std/sem
                                    across repeats, for both candidate sets
    learning_curve.png           - local-candidate accuracy vs. n_train,
                                    shaded by std, with chance line
    learning_curve_global.png    - global-candidate accuracy vs. n_train,
                                    shaded by std, with chance line
    test_idx.npy / train_pool_idx.npy - the fixed held-out split used
    candidate_words.npy          - the fixed local (test-set) candidate set
    global_candidate_words.npy   - the fixed global (whole-subject) candidate set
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
import pandas as pd
import gensim.downloader as api
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge, RidgeCV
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

SAVE_ROOT = os.path.join(LAB_root, "decode_lexical", "encode_decode", version)

BAD_CHAN_THRESH = 0.5
BAD_TRIAL_THRESH = 0.5

# ── Learning-curve-specific config ──────────────────────────────────────────
SUB = 'D0092'
TEST_FRAC = 0.1          # fraction of ALL trials held out as the fixed test set
TRAIN_FRACS = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
                          # fractions of the TRAINING POOL (= 1 - TEST_FRAC of all trials)
N_REPEATS = 50            # independent random subsamples per training size
MIN_TRAIN_SIZE = 10       # skip sizes smaller than this (RidgeCV inner-CV needs enough samples)
ALPHAS = np.logspace(1, 2, 10)
ALPHA_CV_FOLDS = 5
DO_SHUFFLE = True        # set True to also compute an empirical chance baseline per point
N_SHUFFLE = 5             # only used if DO_SHUFFLE=True
RANDOM_STATE = 42         # controls the fixed train/test split; repeats use derived seeds

# ──────────────────────────────────────────────────────────────────────────────
# Helper functions (shared logic with encode_decode_static.py)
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


def pearson_corr_rows(u, V):
    """Correlate one flattened HG pattern u against every row of V."""
    u_c = u - u.mean()
    V_c = V - V.mean(axis=1, keepdims=True)
    num = V_c @ u_c
    denom = np.linalg.norm(V_c, axis=1) * np.linalg.norm(u_c)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = num / denom
    corr[denom == 0] = 0.0
    return corr


def identify(X_test_z, X_pred_cand, true_idx, n_candidates):
    """Run identification for one candidate set and return (top1, top5, mean_corr)."""
    n_test = X_test_z.shape[0]
    corr_mat = np.zeros((n_test, n_candidates))
    for i in range(n_test):
        corr_mat[i] = pearson_corr_rows(X_test_z[i], X_pred_cand)
    order = np.argsort(corr_mat, axis=1)[:, ::-1]
    ranks = np.array([np.where(order[i] == true_idx[i])[0][0] for i in range(n_test)])
    top1 = float(np.mean(ranks == 0))
    top5 = float(np.mean(ranks < min(5, n_candidates)))
    mean_corr = float(np.mean(corr_mat[np.arange(n_test), true_idx]))
    return top1, top5, mean_corr


def fill_nans(X, rng):
    X = X.copy()
    nan_mask = np.isnan(X)
    if nan_mask.any():
        X[nan_mask] = rng.normal(0, 1, int(np.sum(nan_mask)))
    return X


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

def load_data(mode, sub, cond_delay, cond_nodelay, stat_type, model, sig_window, data_window):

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

    elif mode == "both":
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
# Load embedding model + subject data
# ──────────────────────────────────────────────────────────────────────────────
model = api.load("word2vec-google-news-300")

sub = SUB
save_dir = os.path.join(SAVE_ROOT, f"sub-{sub}", "learning_curve")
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
X, keep_channels = drop_bad_channels(X, BAD_CHAN_THRESH)
X, keep_trials = drop_bad_trials(X, BAD_TRIAL_THRESH)
y = y[keep_trials]
word_arr = word_arr[keep_trials]
keep_chan_names = ch_names[keep_channels]

n_total = X.shape[0]
print(f"  Clean HG: {X.shape}, Embeddings: {y.shape}")

if n_total < MIN_TRAIN_SIZE + 5:
    raise SystemExit(f"[ABORT] Only {n_total} clean trials for {sub}; too few for a learning curve.")

# ──────────────────────────────────────────────────────────────────────────────
# 1. Fixed held-out test set (same for every training size / repeat)
# ──────────────────────────────────────────────────────────────────────────────
all_idx = np.arange(n_total)
train_pool_idx, test_idx = train_test_split(
    all_idx, test_size=TEST_FRAC, random_state=RANDOM_STATE
)
n_pool = len(train_pool_idx)

words_te = word_arr[test_idx]

# ── LOCAL candidate set: unique words in the fixed test set only ───────────
candidate_words = np.unique(words_te)
candidate_embed = np.stack([model[w] for w in candidate_words])
word_to_idx = {w: i for i, w in enumerate(candidate_words)}
n_candidates = len(candidate_words)

chance_top1 = 1.0 / n_candidates
chance_top5 = min(1.0, 5.0 / n_candidates)

# ── GLOBAL candidate set: unique words across the WHOLE clean dataset for
# this subject (train pool + test set), fixed once, analogous to
# global_candidate_words in encode_decode_static.py. Always a superset of
# the local candidate set, so its chance level is <= the local one.
global_candidate_words = np.unique(word_arr)
global_candidate_embed = np.stack([model[w] for w in global_candidate_words])
global_word_to_idx = {w: i for i, w in enumerate(global_candidate_words)}
n_global_candidates = len(global_candidate_words)

chance_top1_global = 1.0 / n_global_candidates
chance_top5_global = min(1.0, 5.0 / n_global_candidates)

print(f"  Held-out test set: {len(test_idx)} trials")
print(f"  Local candidates (test-set vocab): {n_candidates}  "
      f"(chance top-1: {chance_top1:.4f}, chance top-5: {chance_top5:.4f})")
print(f"  Global candidates (whole-subject vocab): {n_global_candidates}  "
      f"(chance top-1: {chance_top1_global:.4f}, chance top-5: {chance_top5_global:.4f})")
print(f"  Training pool: {n_pool} trials")

np.save(os.path.join(save_dir, "test_idx.npy"), test_idx)
np.save(os.path.join(save_dir, "train_pool_idx.npy"), train_pool_idx)
np.save(os.path.join(save_dir, "candidate_words.npy"), candidate_words)
np.save(os.path.join(save_dir, "global_candidate_words.npy"), global_candidate_words)

X_test_raw = X[test_idx]
X_test_flat_raw = X_test_raw.reshape(X_test_raw.shape[0], -1)
true_idx = np.array([word_to_idx[w] for w in words_te])
true_idx_global = np.array([global_word_to_idx[w] for w in words_te])

# ──────────────────────────────────────────────────────────────────────────────
# 2. Sweep training-set size x repeats
# ──────────────────────────────────────────────────────────────────────────────
train_sizes = sorted(set(
    n for n in (int(round(f * n_pool)) for f in TRAIN_FRACS)
    if MIN_TRAIN_SIZE <= n <= n_pool
))
print(f"  Training sizes to test: {train_sizes}")
rows = []
master_rng = np.random.default_rng(RANDOM_STATE)

for n_train in train_sizes:
    for rep in range(N_REPEATS):
        rep_seed = master_rng.integers(0, 2**32 - 1)
        rng = np.random.default_rng(rep_seed)

        sub_idx = rng.choice(train_pool_idx, size=n_train, replace=False)
        X_train_raw = X[sub_idx]
        y_train = y[sub_idx]

        X_train_flat = fill_nans(X_train_raw.reshape(X_train_raw.shape[0], -1), rng)
        X_test_flat = fill_nans(X_test_flat_raw.copy(), rng)

        n_inner_folds = min(ALPHA_CV_FOLDS, n_train)
        if n_inner_folds < 2:
            continue  # can't do RidgeCV with fewer than 2 inner folds

        scaler_X = StandardScaler()
        X_train_z = scaler_X.fit_transform(X_train_flat)
        X_test_z = scaler_X.transform(X_test_flat)

        scaler_E = StandardScaler()
        E_train_z = scaler_E.fit_transform(y_train)
        E_cand_z = scaler_E.transform(candidate_embed)
        E_global_z = scaler_E.transform(global_candidate_embed)

        try:
            ridge = RidgeCV(alphas=ALPHAS, cv=n_inner_folds)
            ridge.fit(E_train_z, X_train_z)
        except Exception as e:
            print(f"  [SKIP] n_train={n_train} rep={rep}: {e}")
            continue

        X_pred_cand = ridge.predict(E_cand_z)
        X_pred_global = ridge.predict(E_global_z)

        top1, top5, mean_corr = identify(X_test_z, X_pred_cand, true_idx, n_candidates)
        top1_global, top5_global, mean_corr_global = identify(
            X_test_z, X_pred_global, true_idx_global, n_global_candidates
        )

        row = dict(
            n_train=n_train, repeat=rep, alpha=float(ridge.alpha_),
            top1=top1, top5=top5, mean_corr=mean_corr,
            top1_global=top1_global, top5_global=top5_global, mean_corr_global=mean_corr_global,
        )

        if DO_SHUFFLE:
            shuff_top1s, shuff_top5s = [], []
            shuff_top1s_global, shuff_top5s_global = [], []
            for s in range(N_SHUFFLE):
                perm = rng.permutation(n_train)
                shuff_ridge = Ridge(alpha=ridge.alpha_)
                shuff_ridge.fit(E_train_z[perm], X_train_z)
                # One shuffled fit, scored against both candidate sets - no
                # extra shuffle refits needed for the global track.
                X_pred_cand_shuff = shuff_ridge.predict(E_cand_z)
                X_pred_global_shuff = shuff_ridge.predict(E_global_z)

                s_top1, s_top5, _ = identify(X_test_z, X_pred_cand_shuff, true_idx, n_candidates)
                s_top1_g, s_top5_g, _ = identify(
                    X_test_z, X_pred_global_shuff, true_idx_global, n_global_candidates
                )
                shuff_top1s.append(s_top1)
                shuff_top5s.append(s_top5)
                shuff_top1s_global.append(s_top1_g)
                shuff_top5s_global.append(s_top5_g)

            row["shuff_top1"] = float(np.mean(shuff_top1s))
            row["shuff_top5"] = float(np.mean(shuff_top5s))
            row["shuff_top1_global"] = float(np.mean(shuff_top1s_global))
            row["shuff_top5_global"] = float(np.mean(shuff_top5s_global))

        rows.append(row)

    # print(f"  repeat={rep + 1}/{N_REPEATS}: done")
results_df = pd.DataFrame(rows)
results_df.to_csv(os.path.join(save_dir, "learning_curve_results.csv"), index=False)

# # ──────────────────────────────────────────────────────────────────────────────
# # 3. Summarize + plot
# # ──────────────────────────────────────────────────────────────────────────────
# agg = {
#     "top1": ["mean", "std", "count"], "top5": ["mean", "std"], "mean_corr": ["mean", "std"],
#     "top1_global": ["mean", "std"], "top5_global": ["mean", "std"], "mean_corr_global": ["mean", "std"],
# }
# if DO_SHUFFLE:
#     agg["shuff_top1"] = ["mean", "std"]
#     agg["shuff_top5"] = ["mean", "std"]
#     agg["shuff_top1_global"] = ["mean", "std"]
#     agg["shuff_top5_global"] = ["mean", "std"]

# summary = results_df.groupby("n_train").agg(agg)
# summary.columns = ["_".join(c) for c in summary.columns]
# summary["top1_sem"] = summary["top1_std"] / np.sqrt(summary["top1_count"])
# summary["top1_global_sem"] = summary["top1_global_std"] / np.sqrt(summary["top1_count"])
# summary = summary.reset_index()
# summary.to_csv(os.path.join(save_dir, "learning_curve_summary.csv"), index=False)

# try:
#     import matplotlib
#     matplotlib.use("Agg")
#     import matplotlib.pyplot as plt

#     def make_plot(suffix, chance1, chance5, n_cand, title_suffix, out_name):
#         fig, ax = plt.subplots(figsize=(7, 5))
#         ax.plot(summary["n_train"], summary[f"top1_{suffix}mean"], "-o", color="C0", label="Top-1 accuracy")
#         ax.fill_between(
#             summary["n_train"],
#             summary[f"top1_{suffix}mean"] - summary[f"top1_{suffix}std"],
#             summary[f"top1_{suffix}mean"] + summary[f"top1_{suffix}std"],
#             alpha=0.2, color="C0",
#         )
#         ax.plot(summary["n_train"], summary[f"top5_{suffix}mean"], "-o", color="C1", label="Top-5 accuracy")
#         ax.fill_between(
#             summary["n_train"],
#             summary[f"top5_{suffix}mean"] - summary[f"top5_{suffix}std"],
#             summary[f"top5_{suffix}mean"] + summary[f"top5_{suffix}std"],
#             alpha=0.2, color="C1",
#         )
#         ax.axhline(chance1, color="C0", linestyle="--", linewidth=1, label="Chance top-1")
#         ax.axhline(chance5, color="C1", linestyle="--", linewidth=1, label="Chance top-5")
#         ax.set_xlabel("Number of training trials")
#         ax.set_ylabel("Accuracy")
#         ax.set_title(f"sub-{sub}: encoding-model identification vs. training-set size\n"
#                     f"({title_suffix}, {n_cand} candidates, {N_REPEATS} repeats/point)")
#         ax.legend(loc="lower right", fontsize=8)
#         fig.tight_layout()
#         fig.savefig(os.path.join(save_dir, out_name), dpi=150)
#         plt.close(fig)
#         print(f"  Saved plot to {os.path.join(save_dir, out_name)}")

#     # make_plot("", chance_top1, chance_top5, n_candidates, "local/test-set candidates", "learning_curve.png")
#     # make_plot("_global", chance_top1_global, chance_top5_global, n_global_candidates,
#     #         "global/whole-subject candidates", "learning_curve_global.png")

#     make_plot("", chance_top1, chance_top5, n_candidates, "local/test-set candidates", "learning_curve.png")
#     make_plot("global_", chance_top1_global, chance_top5_global, n_global_candidates,
#                "global/whole-subject candidates", "learning_curve_global.png")
# except ImportError:
#     print("  matplotlib not available; skipped plotting (CSV results still saved).")

# print(f"\nDone. Results saved to {save_dir}")
# print(summary)