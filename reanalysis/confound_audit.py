"""Confound-controlled evaluation of a binary classifier from a table of predictions.

Implements steps 1 and 2 of the procedure in Section 3.6 of the paper for any classifier and any recorded confounder:
  1. how far the confounder goes without the model's features (confounder-only baseline and share S, Eq. 1)
  2. ROC-AUC over pairs that agree on the confounder (matched-pair ROC-AUC, Eq. 2)
plus accuracy per category of the confounder. Intervals come from a participant-cluster bootstrap.

Input: a CSV with one row per recording and columns for the true label (0/1), the out-of-fold probability,
the participant and one or more confounders.

Example
  python confound_audit.py predictions.csv --label y --prob p --participant id --categorical task sex --numeric age --tolerance 3

The confounder-only baseline is a class-weighted logistic regression evaluated with participant-grouped five-fold
cross-validation. Written with Claude (Anthropic); see the declaration in the paper.
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _match(values, i1, i0, tolerance=None):
    """boolean matrix: does positive case i agree with negative case j on this variable?"""
    if tolerance is None:
        code = pd.factorize(values)[0]
        return (code[i1][:, None] == code[i0][None, :]) & (code[i1][:, None] >= 0)
    v = np.asarray(values, float)
    with np.errstate(invalid="ignore"):
        return np.abs(v[i1][:, None] - v[i0][None, :]) <= tolerance


def matched_auc(y, p, participant, match=None, n_boot=1000, seed=0):
    """ROC-AUC over pairs allowed by `match` (None: all pairs). Returns value, 95% interval and number of pairs."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    M = np.ones((len(i1), len(i0))) if match is None else match.astype(float)
    if M.sum() == 0:
        return np.nan, np.nan, np.nan, 0
    d = p[i1][:, None] - p[i0][None, :]
    S = ((d > 0) + 0.5 * (d == 0)) * M
    units, inv = np.unique(np.asarray(participant), return_inverse=True)
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, len(units), len(units)), minlength=len(units)) for _ in range(n_boot)]).astype(float)
    W1, W0 = W[:, inv[i1]], W[:, inv[i0]]
    den = ((W1 @ M) * W0).sum(1)
    b = ((W1 @ S) * W0).sum(1)[den > 0] / den[den > 0]
    return S.sum() / M.sum(), np.quantile(b, 0.025), np.quantile(b, 0.975), int(M.sum())


def balanced_accuracy(y, p, threshold=0.5):
    y, h = np.asarray(y) == 1, np.asarray(p) >= threshold
    return (h[y].mean() + (~h[~y]).mean()) / 2


def confounder_baseline(df, y, participant, categorical=(), numeric=(), seed=0):
    """out-of-fold probability of a logistic regression that sees only the confounders"""
    use = df[[*categorical, *numeric]].notna().all(axis=1).to_numpy()
    out = np.full(len(df), np.nan)
    d = df[use]
    yy, gg = np.asarray(y)[use], np.asarray(participant)[use]
    pred = np.zeros(len(d))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(d, yy, gg):
        A, B = [], []
        if categorical:
            enc = OneHotEncoder(handle_unknown="ignore").fit(d.iloc[tr][list(categorical)].astype(str))
            A.append(enc.transform(d.iloc[tr][list(categorical)].astype(str)).toarray())
            B.append(enc.transform(d.iloc[te][list(categorical)].astype(str)).toarray())
        if numeric:
            sc = StandardScaler().fit(d.iloc[tr][list(numeric)])
            A.append(sc.transform(d.iloc[tr][list(numeric)]))
            B.append(sc.transform(d.iloc[te][list(numeric)]))
        m = LogisticRegression(class_weight="balanced", max_iter=1000).fit(np.hstack(A), yy[tr])
        pred[te] = m.predict_proba(np.hstack(B))[:, 1]
    out[use] = pred
    return out


def audit(df, label, prob, participant, categorical=(), numeric=(), tolerance=3.0, n_boot=1000, seed=0):
    """one row per check"""
    y, p, g = df[label].astype(int).to_numpy(), df[prob].to_numpy(float), df[participant].to_numpy()
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    rows = []
    auc, lo, hi, n = matched_auc(y, p, g, None, n_boot, seed)
    rows.append(dict(check="model, all pairs", confounder="", auc=auc, ci_lo=lo, ci_hi=hi, pairs=n, balanced_accuracy=balanced_accuracy(y, p)))
    masks = {}
    for c in [*categorical, *numeric]:
        masks[c] = _match(df[c], i1, i0, tolerance if c in numeric else None)
        a, lo, hi, n = matched_auc(y, p, g, masks[c], n_boot, seed)
        rows.append(dict(check="model, matched pairs", confounder=c, auc=a, ci_lo=lo, ci_hi=hi, pairs=n))
        b = confounder_baseline(df, y, g, [c] if c in categorical else [], [c] if c in numeric else [], seed)
        ok = ~np.isnan(b)
        ab, bb = matched_auc(y[ok], b[ok], g[ok], None, n_boot, seed), balanced_accuracy(y[ok], b[ok])
        am, bm = matched_auc(y[ok], p[ok], g[ok], None, 2, seed)[0], balanced_accuracy(y[ok], p[ok])
        rows.append(dict(check="confounder only, all pairs", confounder=c, auc=ab[0], ci_lo=ab[1], ci_hi=ab[2], pairs=ab[3], balanced_accuracy=bb,
                         share_of_auc=(ab[0] - 0.5) / (am - 0.5), share_of_balanced_accuracy=(bb - 0.5) / (bm - 0.5)))
    if len(masks) > 1:
        a, lo, hi, n = matched_auc(y, p, g, np.logical_and.reduce(list(masks.values())), n_boot, seed)
        rows.append(dict(check="model, matched pairs", confounder=" + ".join(masks), auc=a, ci_lo=lo, ci_hi=hi, pairs=n))
    return pd.DataFrame(rows)


def per_category(df, label, prob, category, threshold=0.5):
    """class counts and accuracy in each category, beside the accuracy of always predicting the larger class overall"""
    major = int(df[label].mean() >= 0.5)
    hit = (df[prob] >= threshold).astype(int) == df[label]
    return df.assign(_hit=hit, _maj=df[label] == major).groupby(category).agg(
        positives=(label, "sum"), negatives=(label, lambda s: int((s == 0).sum())), accuracy=("_hit", "mean"), majority_accuracy=("_maj", "mean")).reset_index()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Confound-controlled evaluation from a table of predictions")
    ap.add_argument("csv")
    ap.add_argument("--label", required=True)
    ap.add_argument("--prob", required=True)
    ap.add_argument("--participant", required=True)
    ap.add_argument("--categorical", nargs="*", default=[])
    ap.add_argument("--numeric", nargs="*", default=[])
    ap.add_argument("--tolerance", type=float, default=3.0, help="largest difference that counts as a match for numeric confounders")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    if not a.categorical and not a.numeric:
        ap.error("name at least one confounder with --categorical or --numeric")
    data = pd.read_csv(a.csv)
    print(audit(data, a.label, a.prob, a.participant, a.categorical, a.numeric, a.tolerance, a.boot).round(3).to_string(index=False))
    for c in a.categorical:
        print(f"\nPer category of {c}")
        print(per_category(data, a.label, a.prob, c).round(3).to_string(index=False))
