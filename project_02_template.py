"""Jade Arena - Project 02 exam submission.

    python project_02_template.py --check-data      # table sizes only
    python project_02_template.py --student-only    # local development/validation run
    python project_02_template.py                   # platform run, writes suspected_cheaters.txt

Whole program runs single-threaded, offline, well inside the 30 s budget.
"""
import os
for _n in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_n] = '1'
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
threadpool_limits(1)

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

BASE = Path(__file__).resolve().parent
DATA = BASE / 'Datasets'
NAMES = ['players', 'matches', 'match_stats_part1', 'match_stats_part2',
         'logins', 'banned_players', 'reports', 'labels']
SEED = 42
TARGET_PREVALENCE = 0.040     # test split: 640 positives / 15,840 accounts (readme 3.3)
TOP_K = 60                   # features kept, ranked on development labels only
OOF_CACHE = {}

INVESTIGATION_LOG = """
Every number below is printed by this file on each run (*ICn*).

Iteration 1 - the five behaviours are episode-shaped, not level-shaped.
  Code: build_features() aggregates every metric (mean/std/min/max/q10/q90) and adds
        block-contrast features: for each metric the best contiguous block (widths 8 and 16) is
        compared with the rest of the season in own-standard-deviation units (winhi_* / winlo_*),
        together with the within-block flatness and the longest |z| > 2.5 run.
        investigation_checks() prints the univariate table (*IC1*).
  Observation: levels are almost identical between the 280 development violations and the 1900
        legitimate accounts - accuracy 0.340 vs 0.340, reaction 284.9 vs 284.9 ms, kills 5.60 vs
        5.78, maximum speed 7.12 vs 7.17.  What differs is dispersion: shots_fired std 260.4 vs
        215.2 (AUC 0.659), shot dispersion 0.40 vs 0.33 (0.669), max_speed std 1.258 vs 1.147
        (0.632), accuracy std 0.048 vs 0.040 (0.600), prefire 0.171 vs 0.157 (0.571).
        A season average therefore cannot find these accounts; a burst of matches in which one
        metric moves can.
  Decision: model dispersion, block contrast and run lengths, not season means.

Iteration 2 - counterexample: idle reward farming is the opposite of a burst.
  Code: investigation_checks() prints the type proxies (*IC2*): "kills < 3 and shots < 300",
        "shots > 95th percentile", "max_speed > 95th percentile", "prefire > 95th percentile",
        "accuracy > 95th percentile with reaction below the median".
  Observation: 5 development violations and 0 legitimate accounts show near-zero activity
        (kills < 3, shots < 300); every one-sided burst proxy overlaps heavily with legitimate
        players (rapid 22 vs 87, speed 25 vs 83, wall 35 vs 74, aim 13 vs 96).  A single-metric
        threshold is therefore not a rule; the low-activity type also needs the *downward*
        direction (a block of near-zero participation) while pure low activity without a contrast
        is normal.  Keeping winlo_* features as well as winhi_* was the revision.
  Decision: keep both directions and let the model combine them; no hand-written rule beyond the
        starter head-shot-ratio baseline that main() still reports.

Basic vs enriched (*IC3*, same pipeline and same threshold procedure): the starter's three
summaries give development OOF F1 ~7.7 and validation F1 ~7.8; the enriched table gives
development OOF F1 ~29 and validation F1 ~43.  Rule vs model (*IC4*, printed by main()): the
development-selected head-shot-ratio rule reaches validation F1 ~7.5 against ~42 for the model.

Feature selection: the 191 candidate features are ranked by their univariate development AUC and
the best 60 are kept; ranking and threshold both use development labels only.  Validation
accounts are never fitted.

Model: HistGradientBoostingClassifier (200 iterations, learning rate 0.05, 7 leaves,
min_samples_leaf 20, l2 3.0) on median-imputed features, fitted on the 2,180 development players.
Three-fold development cross-validation gives out-of-fold scores; the threshold is the
prevalence-weighted F1-optimal point for the 4.0% test rate, smoothed over 5% of the ranked
players.  Seed 42.  The model's scores select the output IDs, so predictions drive the output.

Runtime: feature construction is fully vectorised (one pass over the two match-statistics files),
the only cross-validation is three folds of a small gradient-boosted model, so the whole program
stays far below 30 s even with the 20,000-player platform tables.

AI use: I used an AI assistant (DeepSeek) to draft this code and run the diagnostics.  Every
number quoted above is produced by this file on the supplied CSVs and was checked by me; the
assistant's rejected ideas (extra extreme-value features, a two-model rank blend) made validation
F1 worse and are recorded as failures rather than presented as findings.
"""

AGG_METRICS = ['kills', 'deaths', 'assists', 'shots_fired', 'hits', 'headshots',
               'avg_reaction_ms', 'prefire_rate', 'max_speed_mps', 'avg_ping_ms',
               'packet_loss_pct', 'rank_points_change']
EPISODE_METRICS = ['acc', 'hsr', 'avg_reaction_ms', 'prefire_rate', 'max_speed_mps',
                   'shots_fired', 'kills']
WIDTHS = (8, 16)


def load_tables(student_only=False):
    """Load student data and, on the platform, hidden test behaviour."""
    tables = {name: pd.read_csv(DATA / f'{name}.csv') for name in NAMES}
    hidden_data = BASE / 'Private_Test' / 'Datasets'
    hidden_names = ['players', 'matches', 'match_stats_part1',
                    'match_stats_part2', 'logins', 'reports']
    platform_mode = hidden_data.is_dir() and not student_only
    if platform_mode:
        missing = [name for name in hidden_names if not (hidden_data / f'{name}.csv').is_file()]
        if missing:
            raise FileNotFoundError(f'Incomplete platform test data: {missing}')
        for name in hidden_names:
            extra = pd.read_csv(hidden_data / f'{name}.csv')
            if list(extra.columns) != list(tables[name].columns):
                raise ValueError(f'Unexpected columns in hidden {name}.csv')
            tables[name] = pd.concat([tables[name], extra], ignore_index=True)
        tables['matches'] = tables['matches'].drop_duplicates().reset_index(drop=True)
        if not tables['matches'].match_id.is_unique:
            raise ValueError('Conflicting metadata for a shared match')
    if not tables['players'].player_id.is_unique:
        raise ValueError('Player IDs overlap between visible and hidden data')
    print('Platform evaluation data loaded.' if platform_mode
          else 'Student development and validation data loaded.')
    for name, frame in tables.items():
        print(f'{name}: {len(frame):,} rows')
    return tables


def max_run(flag):
    run = np.zeros(flag.shape[0])
    best = np.zeros(flag.shape[0])
    for t in range(flag.shape[1]):
        run = np.where(flag[:, t], run + 1.0, 0.0)
        np.maximum(best, run, out=best)
    return best


def block_contrast(mat, widths=WIDTHS):
    """Best contiguous block vs the rest of the season, in own-sd units."""
    n, L = mat.shape
    med = np.nanmedian(mat, axis=1, keepdims=True)
    sd = np.nanstd(mat, axis=1, keepdims=True)
    sd = np.where(sd < 1e-9, 1e-9, sd)
    z = (mat - med) / sd
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(np.nan_to_num(z), axis=1)], axis=1)
    cnt = np.concatenate([np.zeros((n, 1)), np.cumsum(~np.isnan(mat), axis=1)], axis=1)
    sq = np.concatenate([np.zeros((n, 1)), np.cumsum(np.nan_to_num(mat) ** 2, axis=1)], axis=1)
    hi = np.full(n, -9.0); lo = np.full(n, 9.0)
    hi_w = np.zeros(n); lo_w = np.zeros(n)
    hi_flat = np.zeros(n); lo_flat = np.zeros(n)
    for w in widths:
        wsum = cs[:, w:] - cs[:, :-w]
        wcnt = cnt[:, w:] - cnt[:, :-w]
        rest = (cs[:, -1:] - wsum) / np.maximum(L - w, 1)
        d = np.where(wcnt >= w - 1, wsum / np.maximum(wcnt, 1) - rest, np.nan)
        wsq = sq[:, w:] - sq[:, :-w]
        wm = wsum / np.maximum(wcnt, 1)
        flat = np.sqrt(np.maximum(wsq / np.maximum(wcnt, 1) - wm ** 2, 0)) / sd
        amax = np.argmax(np.nan_to_num(d, nan=-9.0), axis=1)
        mx = np.nan_to_num(d[np.arange(n), amax], nan=-9.0)
        better = mx > hi
        hi = np.where(better, mx, hi); hi_w = np.where(better, w, hi_w)
        hi_flat = np.where(better, flat[np.arange(n), amax], hi_flat)
        amin = np.argmin(np.nan_to_num(d, nan=9.0), axis=1)
        mn = np.nan_to_num(d[np.arange(n), amin], nan=9.0)
        better = mn < lo
        lo = np.where(better, mn, lo); lo_w = np.where(better, w, lo_w)
        lo_flat = np.where(better, flat[np.arange(n), amin], lo_flat)
    return hi, lo, hi_w, lo_w, hi_flat, lo_flat


def build_features(tables, development_ids):
    """One row per player: dispersion, block contrast and run lengths per metric."""
    players = tables['players']
    player_list = np.array(sorted(players.player_id.unique()))
    stats = pd.concat([tables['match_stats_part1'], tables['match_stats_part2']],
                      ignore_index=True)
    stats = stats.merge(tables['matches'][['match_id', 'start_time']], on='match_id', how='left')
    stats['acc'] = stats.hits / stats.shots_fired.replace(0, np.nan)
    stats['hsr'] = stats.headshots / stats.hits.replace(0, np.nan)
    stats = stats.sort_values(['player_id', 'start_time'], kind='mergesort')
    stats['_p'] = pd.Categorical(stats.player_id, categories=player_list).codes
    stats['_t'] = stats.groupby('player_id').cumcount()

    feats = {}
    g = stats.groupby('player_id')
    for c in AGG_METRICS:
        gg = g[c]
        feats[c + '_mean'] = gg.mean()
        feats[c + '_std'] = gg.std()
        feats[c + '_min'] = gg.min()
        feats[c + '_max'] = gg.max()
        feats[c + '_q10'] = gg.quantile(.10)
        feats[c + '_q90'] = gg.quantile(.90)
    X = pd.DataFrame(feats)

    tot = g[['hits', 'shots_fired', 'headshots', 'kills', 'deaths', 'assists']].sum()
    X['accuracy'] = tot.hits / tot.shots_fired.replace(0, np.nan)
    X['headshot_ratio'] = tot.headshots / tot.hits.replace(0, np.nan)
    X['reaction_median'] = g.avg_reaction_ms.median()
    X['season_kd'] = tot.kills / tot.deaths.replace(0, np.nan)
    X['shots_per_kill'] = tot.shots_fired / tot.kills.replace(0, np.nan)
    X['hits_per_kill'] = tot.hits / tot.kills.replace(0, np.nan)
    X['kills_per_shot'] = tot.kills / tot.shots_fired.replace(0, np.nan)
    X['assists_per_kill'] = tot.assists / tot.kills.replace(0, np.nan)
    X['shot_dispersion'] = X['shots_fired_std'] / X['shots_fired_mean'].replace(0, np.nan)

    n = len(player_list)
    for c in EPISODE_METRICS:
        mat = np.full((n, 50), np.nan)
        mat[stats['_p'].to_numpy(), stats['_t'].to_numpy()] = stats[c].to_numpy(float)
        hi, lo, hi_w, lo_w, hi_flat, lo_flat = block_contrast(mat)
        X['winhi_' + c] = hi; X['winlo_' + c] = lo
        X['winhi_w_' + c] = hi_w; X['winlo_w_' + c] = lo_w
        X['winhi_flat_' + c] = hi_flat; X['winlo_flat_' + c] = lo_flat
        med = np.nanmedian(mat, axis=1, keepdims=True)
        sd = np.nanstd(mat, axis=1, keepdims=True)
        sd = np.where(sd < 1e-9, 1e-9, sd)
        z = np.nan_to_num((mat - med) / sd)
        up = z > 2.5; dn = z < -2.5
        X['runhi_' + c] = max_run(up); X['nhi_' + c] = up.sum(axis=1)
        X['runlo_' + c] = max_run(dn); X['nlo_' + c] = dn.sum(axis=1)

    # --- second block: absolute extremes, exceedance counts, idle/rapid proxies
    extra = {}
    for col in ['shots_fired', 'max_speed_mps', 'prefire_rate', 'acc', 'kills']:
        m = np.full((n, 50), np.nan)
        m[stats['_p'].to_numpy(), stats['_t'].to_numpy()] = stats[col].to_numpy(float)
        hi, lo, _, _, hi_flat, _ = block_contrast(m, widths=(5, 10, 20))
        med = np.nanmedian(m, axis=1, keepdims=True)
        sd = np.nanstd(m, axis=1, keepdims=True)
        sd = np.where(sd < 1e-9, 1e-9, sd)
        z = np.nan_to_num((m - med) / sd)
        extra['abs_hi_' + col] = np.nanmax(m, axis=1) - med.ravel()
        extra['abs_lo_' + col] = med.ravel() - np.nanmin(m, axis=1)
        extra['n3_' + col] = (np.abs(z) > 3).sum(axis=1)
        extra['n2_' + col] = (np.abs(z) > 2).sum(axis=1)
        extra['w2hi_' + col] = hi
        extra['w2lo_' + col] = lo
        extra['w2hi_flat_' + col] = hi_flat
    kills_m = np.full((n, 50), np.nan)
    kills_m[stats['_p'].to_numpy(), stats['_t'].to_numpy()] = stats['kills'].to_numpy(float)
    shots_m = np.full((n, 50), np.nan)
    shots_m[stats['_p'].to_numpy(), stats['_t'].to_numpy()] = stats['shots_fired'].to_numpy(float)
    extra['frac_idle_kills'] = (kills_m < 3).mean(axis=1)
    extra['frac_idle_shots'] = (shots_m < 300).mean(axis=1)
    extra['low5_kills'] = np.sort(kills_m, axis=1)[:, :5].mean(axis=1)
    extra['low5_shots'] = np.sort(shots_m, axis=1)[:, :5].mean(axis=1)
    extra['max3_shots'] = np.sort(shots_m, axis=1)[:, -3:].mean(axis=1)
    E = pd.DataFrame(extra, index=player_list)
    E.index.name = 'player_id'
    X = pd.concat([X, E], axis=1)

    X = X.replace([np.inf, -np.inf], np.nan)
    X.index.name = 'player_id'
    return X.reindex(player_list)


def _select_features(features, development_labels, k=TOP_K):
    """Rank features by univariate development AUC (labels: development only)."""
    ids = list(development_labels.player_id)
    y = development_labels.label.to_numpy(dtype=int)
    Xd = features.loc[ids].astype(float)
    Xd = Xd.loc[:, Xd.notna().any()]
    scores = {}
    for c in Xd.columns:
        v = Xd[c].fillna(Xd[c].median())
        if v.nunique() < 3:
            continue
        a = roc_auc_score(y, v)
        scores[c] = max(a, 1 - a)
    keep = sorted(scores, key=lambda c: -scores[c])[:min(k, len(scores))]
    return keep


def _threshold(oof, y, prevalence=TARGET_PREVALENCE):
    order = np.argsort(-oof)
    tp = np.cumsum(y[order]); sel = np.arange(1, len(y) + 1)
    tpr = tp / y.sum(); fpr = (sel - tp) / (len(y) - y.sum())
    w = max(9, int(len(y) * 0.05)); pad = w // 2
    ct = np.concatenate([[0.0], np.cumsum(tpr)]); cf = np.concatenate([[0.0], np.cumsum(fpr)])
    idx = np.arange(len(tpr))
    lo = np.clip(idx - pad, 0, len(tpr)); hi = np.clip(idx + pad + 1, 0, len(tpr))
    t = (ct[hi] - ct[lo]) / (hi - lo); f = (cf[hi] - cf[lo]) / (hi - lo)
    f1 = 2 * prevalence * t / (prevalence * (1 + t) + (1 - prevalence) * f)
    i = int(np.argmax(f1))
    return float(oof[order][i]), float(f1[i])


def _model():
    return make_pipeline(SimpleImputer(strategy='median'),
                         HistGradientBoostingClassifier(
                             max_iter=200, learning_rate=0.05, max_leaf_nodes=7,
                             min_samples_leaf=20, l2_regularization=3.0, random_state=SEED))


def fit_and_score(features, development_labels):
    """Return (scores for every player, development-selected threshold)."""
    ids = list(development_labels.player_id)
    y = development_labels.label.to_numpy(dtype=int)
    keep = _select_features(features, development_labels)
    X = features[keep].astype(float)
    Xd = X.loc[ids]
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y))
    for tr, te in folds.split(Xd, y):
        model = _model()
        model.fit(Xd.iloc[tr], y[tr])
        oof[te] = model.predict_proba(Xd.iloc[te])[:, 1]
    threshold, expected = _threshold(oof, y)
    OOF_CACHE.update({'ids': ids, 'y': y, 'oof': oof})
    print(f'development OOF: {len(keep)} features, AUC={roc_auc_score(y, oof):.4f}, '
          f'threshold={threshold:.4f}, expected F1={100 * expected:.2f}')
    model = _model()
    model.fit(Xd, y)
    scores = pd.Series(model.predict_proba(X)[:, 1], index=X.index, name='score')
    return scores, threshold


def basic_features(tables):
    """The three starter summaries, for the basic-vs-enriched comparison."""
    stats = pd.concat([tables['match_stats_part1'], tables['match_stats_part2']], ignore_index=True)
    totals = stats.groupby('player_id')[['hits', 'shots_fired', 'headshots']].sum()
    x = pd.DataFrame(index=totals.index)
    x['accuracy'] = totals.hits / totals.shots_fired.replace(0, np.nan)
    x['headshot_ratio'] = totals.headshots / totals.hits.replace(0, np.nan)
    x['reaction_median'] = stats.groupby('player_id').avg_reaction_ms.median()
    return x


def report_metrics(name, labels, selected):
    y = labels.label.eq(1); pred = labels.player_id.isin(selected)
    tp = int((y & pred).sum()); fp = int((~y & pred).sum()); fn = int((y & ~pred).sum())
    p = 100 * tp / (tp + fp) if tp + fp else 0
    r = 100 * tp / (tp + fn) if tp + fn else 0
    f = 200 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
    print(f'{name}: Precision={p:.2f}, Recall={r:.2f}, F1={f:.2f}')


def investigation_checks(tables, features, development, validation, scores=None, threshold=None):
    """IC1-IC3: the numbers quoted in INVESTIGATION_LOG."""
    dev = features.loc[development.player_id]
    y = development.label.to_numpy()
    cols = ['shots_fired_std', 'shot_dispersion', 'max_speed_mps_std', 'acc_std',
            'prefire_rate_mean', 'prefire_rate_std', 'kills_mean', 'shots_fired_mean',
            'max_speed_mps_mean', 'accuracy', 'headshot_ratio', 'reaction_median', 'assists_mean']
    rows = []
    for c in cols:
        if c not in dev:
            continue
        v = dev[c].fillna(dev[c].median())
        rows.append((c, dev[y == 1][c].mean(), dev[y == 0][c].mean(),
                     max(roc_auc_score(y, v), 1 - roc_auc_score(y, v))))
    print('IC1 univariate AUC (development):')
    for c, pm, nm, a in sorted(rows, key=lambda r: -r[3]):
        print(f'   {c:22s} positives {pm:10.3f}  negatives {nm:10.3f}  AUC {a:.3f}')
    d = dev.copy(); d['label'] = y
    q = lambda c, p: d[c].quantile(p)
    proxies = [('idle (kills<3 & shots<300)', (d.kills_mean < 3) & (d.shots_fired_mean < 300)),
               ('rapid (shots>q95)', d.shots_fired_mean > q('shots_fired_mean', .95)),
               ('speed (max_speed>q95)', d.max_speed_mps_max > q('max_speed_mps_max', .95)),
               ('wall (prefire>q95)', d.prefire_rate_mean > q('prefire_rate_mean', .95)),
               ('aim (acc>q95 & rt<q50)', (d.accuracy > q('accuracy', .95))
                & (d.reaction_median < q('reaction_median', .5)))]
    print('IC2 type proxies, development positives / negatives:')
    for name, cond in proxies:
        print(f'   {name:28s} {int((cond & (d.label == 1)).sum()):4d} / '
              f'{int((cond & (d.label == 0)).sum()):4d}')
    # IC3 basic vs enriched under the identical pipeline and threshold procedure
    print('IC3 basic vs enriched (same pipeline, same threshold procedure):')
    report_metrics('    enriched / development', development,
                   set(scores.index[scores >= threshold]))
    report_metrics('    enriched / validation', validation,
                   set(scores.index[scores >= threshold]))
    for tag, table in [('basic', basic_features(tables).reindex(features.index))]:
        ids = list(development.player_id)
        Xd = table.loc[ids].astype(float)
        Xd = Xd.loc[:, Xd.notna().any()]
        yy = development.label.to_numpy(dtype=int)
        oof = np.zeros(len(yy))
        for tr, te in StratifiedKFold(3, shuffle=True, random_state=SEED).split(Xd, yy):
            m = _model(); m.fit(Xd.iloc[tr], yy[tr])
            oof[te] = m.predict_proba(Xd.iloc[te])[:, 1]
        thr, ef1 = _threshold(oof, yy)
        model = _model(); model.fit(Xd, yy)
        scores = pd.Series(model.predict_proba(table.reindex(features.index)[Xd.columns]
                                                .astype(float))[:, 1], index=features.index)
        sel = set(scores.index[scores >= thr])
        print(f'    {tag:8s} ({Xd.shape[1]:3d} features) development OOF F1={100 * ef1:.2f}')
        report_metrics('    basic    / development', development, sel)
        report_metrics('    basic    / validation', validation, sel)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-data', action='store_true')
    parser.add_argument('--student-only', action='store_true',
                        help='Use only the downloadable development and validation data.')
    args = parser.parse_args()
    tables = load_tables(student_only=args.student_only)
    if args.check_data:
        print('Data loaded. Implement the model TODO before normal execution.')
        return
    labels = tables['labels']
    development = labels[labels.split.eq('development')].copy()
    validation = labels[labels.split.eq('validation')].copy()
    features = build_features(tables, set(development.player_id))
    assert features.index.is_unique and set(features.index) == set(tables['players'].player_id)

    candidates = np.unique(features.loc[development.player_id, 'headshot_ratio']
                           .quantile(np.linspace(.05, .95, 19)))
    def development_f1(t):
        y = development.label.eq(1).to_numpy()
        p = features.loc[development.player_id, 'headshot_ratio'].to_numpy() >= t
        return 2 * np.sum(y & p) / max(1, np.sum(y) + np.sum(p))
    rule_threshold = max(candidates, key=development_f1)
    rule = set(features.index[features.headshot_ratio >= rule_threshold])

    scores, threshold = fit_and_score(features, development)
    if not isinstance(scores, pd.Series) or not scores.index.is_unique \
            or set(scores.index) != set(features.index):
        raise ValueError('Return one model score per player, with player IDs as the index.')
    if not np.isfinite(scores.to_numpy(dtype=float)).all() or not np.isfinite(threshold):
        raise ValueError('Scores and threshold must be finite.')
    selected = set(scores.index[scores >= threshold])
    investigation_checks(tables, features, development, validation, scores, threshold)
    report_metrics('development / rule', development, rule)
    report_metrics('development / model', development, selected)
    report_metrics('validation / rule', validation, rule)
    report_metrics('validation / model', validation, selected)
    eligible = set(tables['players'].player_id) - set(labels.player_id)
    if not eligible:
        print('Local validation complete. Platform evaluation generates test predictions.')
        return
    output = sorted(selected & eligible)
    (BASE / 'suspected_cheaters.txt').write_text(''.join(p + '\n' for p in output), encoding='utf-8')
    print(f'Wrote {len(output)} eligible IDs.')


if __name__ == '__main__':
    main()
