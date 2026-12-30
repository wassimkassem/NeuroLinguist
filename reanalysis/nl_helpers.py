
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

LING = ['syntactic_complexity','pronoun_noun_ratio','repetition_rate','word_frequency_index','content_function_ratio']
ACOU = ['mean_pause_duration','speech_time_ratio','pitch_range','pitch_variability','intensity_range','jitter','shimmer']
SEMA = ['semantic_coherence','information_unit_coverage','story_recall_similarity','global_semantic_drift']
DISF = ['filler_rate','unfilled_pause_rate','repetition_rate_bio','revision_rate','fragment_rate','utterance_rate','words_per_utterance']
ORIG16 = LING + ACOU + SEMA
TASKDEP = ['information_unit_coverage','story_recall_similarity','syntactic_complexity','semantic_coherence']
TASKZ = [f+'_task_z' for f in TASKDEP]
TASKS = ['cookie','fluency','recall','sentence']; TASKCOLS = ['task_'+t for t in TASKS]
ENH28 = ORIG16 + DISF + TASKZ + ['word_count']                    # numeric features of the submitted model
NC24 = [f for f in ENH28 if f not in ('information_unit_coverage','story_recall_similarity','information_unit_coverage_task_z','story_recall_similarity_task_z')]
SEMA_CK = ['semantic_coherence','information_unit_coverage','global_semantic_drift']   # story_recall_similarity is constant 0 on Cookie-Theft
CK23 = LING + ACOU + SEMA_CK + DISF + ['word_count']              # non-redundant Cookie-Theft feature set
MODELS = ['xgboost','rf','svm','lr','ensemble']
METS = ['accuracy','balanced_acc','macro_f1','auc','sensitivity','specificity']

def add_task_z(train, test):
    """task-wise z-scores fitted on training rows only"""
    tr, te = train.copy(), test.copy()
    for f in TASKDEP:
        st = tr.groupby('task_folder')[f].agg(['mean','std'])
        for d in (tr, te):
            mu = d['task_folder'].map(st['mean']).fillna(0.0); sd = d['task_folder'].map(st['std']).fillna(0.0).clip(lower=1e-6)
            d[f+'_task_z'] = (d[f]-mu)/sd
    return tr, te

def make_models(y, seed=42, which=('xgboost','rf','svm','lr')):
    n0, n1 = (y==0).sum(), (y==1).sum()
    allm = {
      'xgboost': lambda: XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.1, scale_pos_weight=n0/max(n1,1), random_state=seed, eval_metric='logloss', verbosity=0, n_jobs=2),
      'rf': lambda: RandomForestClassifier(n_estimators=500, class_weight='balanced', min_samples_leaf=3, random_state=seed, n_jobs=2),
      'svm': lambda: SVC(class_weight='balanced', kernel='rbf', probability=True, random_state=seed),
      'lr': lambda: LogisticRegression(class_weight='balanced', max_iter=1000, random_state=seed)}
    return {k: allm[k]() for k in which}

def prep(train, test, num_cols, extra_cols=()):
    cols = list(num_cols)+list(extra_cols)
    Xtr = np.nan_to_num(train[cols].values.astype(float)); Xte = np.nan_to_num(test[cols].values.astype(float))
    n = len(num_cols); sc = StandardScaler().fit(Xtr[:, :n])
    Xtr[:, :n] = sc.transform(Xtr[:, :n]); Xte[:, :n] = sc.transform(Xte[:, :n])
    return Xtr, Xte

def fit_predict(train, test, num_cols, extra_cols=(), return_models=False):
    """dict model -> P(dementia) on test; scaler fitted on training rows only"""
    ytr = train['label'].values
    if len(np.unique(ytr)) < 2:
        out = {m: np.full(len(test), float(ytr[0])) for m in MODELS}
        return (out, True, None, None) if return_models else (out, True)
    Xtr, Xte = prep(train, test, num_cols, extra_cols)
    fitted, out = {}, {}
    for name, mdl in make_models(ytr).items():
        fitted[name] = mdl.fit(Xtr, ytr); out[name] = mdl.predict_proba(Xte)[:, 1]
    out['ensemble'] = np.mean([out[m] for m in ['xgboost','rf','svm','lr']], axis=0)
    return (out, False, fitted, (Xtr, Xte)) if return_models else (out, False)

def fmet(y, p, thr=0.5):
    yh = p >= thr; pos = y == 1
    tp = (yh & pos).sum(); tn = (~yh & ~pos).sum(); fp = (yh & ~pos).sum(); fn = (~yh & pos).sum()
    n1, n0 = pos.sum(), (~pos).sum()
    sens, spec = tp/max(n1,1), tn/max(n0,1)
    f1p = 2*tp/max(2*tp+fp+fn, 1); f1n = 2*tn/max(2*tn+fn+fp, 1)
    auc = (rankdata(p)[pos].sum() - n1*(n1+1)/2)/(n1*n0) if n1 and n0 else np.nan
    return dict(accuracy=(tp+tn)/len(y), balanced_acc=(sens+spec)/2, macro_f1=(f1p+f1n)/2, auc=auc, sensitivity=sens, specificity=spec)

def boot(y, g, P, keys, mask=None, B=300, seed=0):
    """participant-cluster bootstrap within each repeat; identical resamples for every key (paired). P: dict key -> repeats x n"""
    if mask is None: mask = np.ones(len(y), bool)
    rng = np.random.default_rng(seed); ug = np.unique(g); idx_by = {q: np.where((g==q)&mask)[0] for q in ug}
    res = {k: [] for k in keys}; R = P[keys[0]].shape[0]
    for r in range(R):
        for b in range(B):
            ii = np.concatenate([idx_by[q] for q in rng.choice(ug, size=len(ug), replace=True)])
            if len(ii)==0 or len(np.unique(y[ii]))<2: continue
            for k in keys: res[k].append(fmet(y[ii], P[k][r, ii]))
    return {k: pd.DataFrame(v) for k, v in res.items()}

def summarize(y, g, P, keys, mask=None, B=300, seed=0, label_col='model'):
    if mask is None: mask = np.ones(len(y), bool)
    bt = boot(y, g, P, keys, mask, B, seed); rows = []
    for k in keys:
        per = pd.DataFrame([fmet(y[mask], P[k][r, mask]) for r in range(P[k].shape[0])])
        for m in METS: rows.append({label_col: k, 'n': int(mask.sum()), 'metric': m, 'mean': per[m].mean(), 'sd_over_repeats': per[m].std(), 'ci_lo': bt[k][m].quantile(.025), 'ci_hi': bt[k][m].quantile(.975)})
    return pd.DataFrame(rows), bt

def show(tab, label_col='model', order=None):
    v = tab.assign(val=tab['mean'].map('{:.3f}'.format)+' ['+tab.ci_lo.map('{:.3f}'.format)+', '+tab.ci_hi.map('{:.3f}'.format)+']').pivot(index=label_col, columns='metric', values='val')[METS]
    return (v.loc[order] if order else v).to_string()
