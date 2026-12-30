"""Draws the six figures of the revised manuscript from the result tables.

Run from the folder that holds the result tables (r1_*.csv ... r8_*.csv, e0_task_by_group.csv).
Fig. 5a also needs the out-of-fold predictions r1_cookie_oof.npz in ../.cache (or $CS_WORKDIR/.cache),
which the evaluation notebook writes. This code was written with Claude (Anthropic); see the paper's declaration.
"""
import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve
try:  # optional style and layout-check helpers; the figures can be drawn without them
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
    def apply_figure_style(sizes=(9, 8, 7)):
        plt.rcParams.update({"font.size": sizes[0], "axes.labelsize": sizes[0], "axes.titlesize": sizes[0], "legend.fontsize": sizes[1],
                             "xtick.labelsize": sizes[2], "ytick.labelsize": sizes[2], "axes.spines.top": False, "axes.spines.right": False,
                             "legend.frameon": False, "savefig.bbox": "tight"})
apply_figure_style(sizes=(9, 8, 7))
DPI = 600
plt.rcParams["savefig.dpi"] = DPI
WD = os.environ.get('CS_WORKDIR', os.path.abspath('..')); CACHE = os.path.join(WD, '.cache')
C_CTRL, C_DEM = '#2F6DB5', '#C4502E'; GREY, DARK = '#7A7A7A', '#3A3A3A'
W = 6.5

plt.rcParams["savefig.bbox"] = "standard"   # Figs. 1 and 6 are saved exactly as wide as drawn
# ---------------- Fig. 1: study design schematic ----------------
from matplotlib.patches import Circle
H1 = 3.0
fig = plt.figure(figsize=(W, H1)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); ax.set_xlim(0, W); ax.set_ylim(0, H1)
def box(x, y, w, h, head, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=DARK, lw=0.8))
    ax.text(x+w/2, y+h-0.11, head, ha='center', va='top', fontsize=8, fontweight='bold', color='black')
    ax.text(x+w/2, y+h-0.32, body, ha='center', va='top', fontsize=7, color='black', linespacing=1.3)
def arr(p0, p1): ax.annotate('', xy=p1, xytext=p0, arrowprops=dict(arrowstyle='-|>', lw=0.9, color=DARK, shrinkA=0, shrinkB=0))
bx, bw, bh = 0.08, 1.62, 0.74
ys = [2.02, 1.07, 0.12]
box(bx, ys[0], bw, bh, 'Recording', 'Transcript (CHAT format)\nAudio (16 kHz mono)', '#F3F3F3')
box(bx, ys[1], bw, bh, 'Interpretable features', 'Linguistic, acoustic,\nsemantic, disfluency', '#E6EEF8')
box(bx, ys[2], bw, bh, 'Standard classifiers', 'LR, SVM, RF, XGBoost\nand soft-vote ensemble', '#E6EEF8')
arr((bx+bw/2, ys[0]-0.02), (bx+bw/2, ys[1]+bh+0.02)); arr((bx+bw/2, ys[1]-0.02), (bx+bw/2, ys[2]+bh+0.02))
rx, rw = 2.62, 3.80
ax.add_patch(FancyBboxPatch((rx, 0.12), rw, 2.64, boxstyle="round,pad=0,rounding_size=0.06", fc='#FBE9E3', ec=DARK, lw=0.8))
ax.text(rx+rw/2, 2.65, 'Confound-controlled evaluation', ha='center', va='top', fontsize=8, fontweight='bold')
steps = [('Confounder-only baseline', 'How far does the task label go without speech?'), ('Matched pairs', 'ROC-AUC between recordings of the same task, age and sex'),
         ('Pooling versus overlap', 'One or four tasks, crossed with grouped or random splits'), ('Like-for-like ablation', 'Task routing with identical training data'), ('Sensitivity', 'No selection, no audio, first visits only')]
for k, (h, q) in enumerate(steps):
    y = 2.21-k*0.44
    ax.add_patch(Circle((rx+0.20, y), 0.105, fc=C_DEM, ec='none')); ax.text(rx+0.20, y-0.005, str(k+1), ha='center', va='center', fontsize=8, color='white', fontweight='bold')
    ax.text(rx+0.40, y+0.085, h, ha='left', va='center', fontsize=8, color='black'); ax.text(rx+0.40, y-0.085, q, ha='left', va='center', fontsize=7, color='#3A3A3A')
arr((bx+bw+0.02, ys[2]+bh/2), (rx-0.02, ys[2]+bh/2)); ax.text((bx+bw+rx)/2, ys[2]+bh/2+0.06, 'out-of-fold\nprobabilities', ha='center', va='bottom', fontsize=7, linespacing=1.2)
fig.savefig('fig1_study_design.png'); check_figure(fig, 'fig1_study_design.png', final_width_in=W, min_pt=7); plt.close(fig)

plt.rcParams["savefig.bbox"] = "tight"
# ---------------- Fig. 2: dataset composition ----------------
e0 = pd.read_csv('e0_task_by_group.csv').set_index('task_folder')
tasks = ['cookie', 'fluency', 'recall', 'sentence']; names = ['Cookie-Theft\npicture description', 'Verbal\nfluency', 'Story\nrecall', 'Sentence\nconstruction']
ctrl = e0.loc[tasks, 'Control'].values; dem = e0.loc[tasks, 'Dementia'].values
print('Fig2 counts control', ctrl, 'dementia', dem)
fig, ax = plt.subplots(figsize=(4.6, 2.9), layout='constrained'); x = np.arange(4); w = 0.38
ax.bar(x-w/2, ctrl, w, color=C_CTRL, hatch='///', edgecolor='white', linewidth=0.5, label='Control')
ax.bar(x+w/2, dem, w, color=C_DEM, edgecolor='white', linewidth=0.5, label='Dementia')
for xi, v in zip(x-w/2, ctrl): ax.text(xi, v+4, str(int(v)), ha='center', va='bottom', fontsize=8)
for xi, v in zip(x+w/2, dem): ax.text(xi, v+4, str(int(v)), ha='center', va='bottom', fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel('Recordings'); ax.set_ylim(0, 290); ax.set_yticks([0, 50, 100, 150, 200, 250])
fig.legend(loc='outside lower center', ncols=2)
# Shows: fig2_dataset_composition.png: Recordings per task and group: grouped bars, task across, recordings up, Control (hatched) and Dementia. Control recordings: 176 in Cookie-Theft, 2 in verbal fluency, 1 in story recall, 1 in sentence construction.
# Methods: fig2_dataset_composition.png
# 1. Counted the 1,107 recordings of the cleaned feature table by cognitive task and by group (Control, Dementia).
# 2. One bar per task and group; the number above each bar is the count.
# 3. No recordings were left out and nothing was normalised.
fig.savefig('fig2_dataset_composition.png'); check_figure(fig, 'fig2_dataset_composition.png', final_width_in=4.6, min_pt=7); plt.close(fig)

# ---------------- Fig. 3: pooled evaluation ----------------
t3 = pd.read_csv('r3_all_tasks_cv.csv'); mp = pd.read_csv('r7_matched_pair_auc.csv')
sub_other = [s for s in t3.subset.unique() if s not in ('all', 'cookie')][0]
def g3(p, s, m):
    r = t3[(t3.pipeline == p) & (t3.subset == s) & (t3.metric == m)].iloc[0]; return r['mean'], r['ci_lo'], r['ci_hi']
PIPE = [('majority', 'Always "Dementia"', 's', GREY), ('task_only', 'Task label only', 'D', DARK), ('global', 'Single model', 'o', C_CTRL), ('routed', 'Task-routed', '^', C_DEM)]
fig, (a, b, c) = plt.subplots(1, 3, figsize=(W, 2.95), layout='constrained', sharey=True, gridspec_kw=dict(width_ratios=[1.12, 1, 1]))
for j, (p, lab, mk, col) in enumerate(PIPE):
    for i, m in enumerate(['accuracy', 'balanced_acc']):
        v, lo, hi = g3(p, 'all', m); a.errorbar(i+(j-1.5)*0.19, v, yerr=[[v-lo], [hi-v]], fmt=mk, color=col, ms=5, lw=1, capsize=2, label=lab if i == 0 else None)
a.set_xticks([0, 1]); a.set_xticklabels(['Accuracy', 'Balanced\naccuracy']); a.set_xlim(-0.55, 1.55); a.set_ylabel('Score'); a.set_title('All recordings')
for j, (p, lab, mk, col) in enumerate(PIPE[1:]):
    pts = [mp[(mp.data == 'pooled') & (mp.pairs == q) & (mp.model == p)].iloc[0] for q in ('all pairs', 'same-task pairs')]; xs = [i+(j-1)*0.13 for i in (0, 1)]
    b.plot(xs, [r.auc for r in pts], color=col, lw=0.9, zorder=1)
    for x, r in zip(xs, pts): b.errorbar(x, r.auc, yerr=[[r.auc-r.ci_lo], [r.ci_hi-r.auc]], fmt=mk, color=col, ms=5, lw=1, capsize=2, zorder=2)
b.axhline(0.5, color='#999999', lw=0.8, ls=':'); b.text(-0.42, 0.508, 'chance', fontsize=7, color='#6B6B6B', ha='left', va='bottom')
b.set_xticks([0, 1]); b.set_xticklabels(['All\npairs', 'Same-task\npairs']); b.set_xlim(-0.45, 1.45); b.set_title('ROC-AUC')
for j, (p, lab, mk, col) in enumerate([PIPE[0], PIPE[2], PIPE[3]]):
    for i, q in enumerate(['cookie', sub_other]):
        v, lo, hi = g3(p, q, 'accuracy'); c.errorbar(i+(j-1)*0.2, v, yerr=[[v-lo], [hi-v]], fmt=mk, color=col, ms=5, lw=1, capsize=2)
c.set_xticks([0, 1]); c.set_xticklabels(['Cookie-\nTheft', 'Other three\ntasks']); c.set_xlim(-0.5, 1.5); c.set_title('Accuracy by task')
for x in (a, b, c): x.set_ylim(0.36, 1.03); x.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); x.grid(axis='y', lw=0.4, color='#DDDDDD'); x.set_axisbelow(True)
panel_letter(a, 'a', dx=-0.24); panel_letter(b, 'b', dx=-0.08); panel_letter(c, 'c', dx=-0.08)
fig.legend(*a.get_legend_handles_labels(), loc='outside lower center', ncols=4)
fig.savefig('fig3_pooled_evaluation.png'); check_figure(fig, 'fig3_pooled_evaluation.png', final_width_in=W, min_pt=7); plt.close(fig)

# ---------------- Fig. 4: task pooling versus participant overlap ----------------
r8 = pd.read_csv('r8_pooling_vs_overlap.csv')
fig, (a, b) = plt.subplots(1, 2, figsize=(6.0, 2.75), layout='constrained')
for ax_, m, t in ((a, 'accuracy', 'Accuracy'), (b, 'auc', 'ROC-AUC')):
    for j, (sp, lab, mk, col, ls) in enumerate([('participant-grouped', 'Split grouped by participant', 'o', C_CTRL, '-'), ('recording-level random', 'Random split, participants overlap', '^', C_DEM, '--')]):
        r = [r8[(r8.data == d) & (r8.split == sp) & (r8.metric == m)].iloc[0] for d in ('Cookie-Theft only', 'four tasks pooled')]; xs = [i+(j-.5)*0.14 for i in (0, 1)]
        ax_.plot(xs, [q['mean'] for q in r], color=col, lw=1, ls=ls, zorder=1)
        for x, q in zip(xs, r): ax_.errorbar(x, q['mean'], yerr=[[q['mean']-q.ci_lo], [q.ci_hi-q['mean']]], fmt=mk, color=col, ms=5.5, lw=1, capsize=2, zorder=2, label=lab if x == xs[0] else None)
    ax_.set_xticks([0, 1]); ax_.set_xticklabels(['Cookie-Theft only', 'Four tasks pooled']); ax_.set_xlim(-0.45, 1.45); ax_.set_ylim(0.6, 1.0); ax_.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0]); ax_.set_ylabel(t); ax_.grid(axis='y', lw=0.4, color='#DDDDDD'); ax_.set_axisbelow(True)
a.axhspan(0.882, 0.922, color='#E3D9C6', lw=0, zorder=0); a.text(-0.42, 0.927, 'published on the pooled counts', fontsize=7, color='#5A4A2A', ha='left', va='bottom')
panel_letter(a, 'a'); panel_letter(b, 'b')
fig.legend(*a.get_legend_handles_labels(), loc='outside lower center', ncols=2)
fig.savefig('fig4_pooling_vs_overlap.png'); check_figure(fig, 'fig4_pooling_vs_overlap.png', final_width_in=6.0, min_pt=7); plt.close(fig)

# ---------------- Fig. 5: Cookie-Theft-only models ----------------
z = np.load(os.path.join(CACHE, 'r1_cookie_oof.npz')); y = z['y']; grid = np.linspace(0, 1, 201)
def mean_roc(P):
    return np.mean([np.interp(grid, *roc_curve(y, P[r])[:2]) for r in range(P.shape[0])], axis=0)
t1 = pd.read_csv('r1_cookie_cv.csv')
def g1(mdl, m):
    r = t1[(t1.model == mdl) & (t1.metric == m)].iloc[0]; return r['mean'], r['ci_lo'], r['ci_hi']
fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.05), layout='constrained', gridspec_kw=dict(width_ratios=[1, 1.25]))
a.plot([0, 1], [0, 1], color='#BBBBBB', lw=0.8, ls=':', label='Chance')
for i, mdl in enumerate(['lr', 'svm', 'rf', 'xgboost']):
    a.plot(grid, mean_roc(z[mdl]), color=GREY, lw=0.8, label='Single classifiers (LR, SVM, RF, XGBoost)' if i == 0 else None)
a.plot(grid, mean_roc(z['iuc_only']), color=C_CTRL, lw=1.3, ls='--', label='Information-unit coverage alone')
a.plot(grid, mean_roc(z['ensemble']), color=C_DEM, lw=2.0, label='Soft-vote ensemble, 23 features')
a.set_xlabel('False positive rate'); a.set_ylabel('True positive rate'); a.set_xlim(0, 1); a.set_ylim(0, 1.005); a.set_aspect('equal')
a.set_xticks([0, 0.25, 0.5, 0.75, 1]); a.set_yticks([0, 0.25, 0.5, 0.75, 1])
rows = [('lr', 'Logistic regression'), ('svm', 'SVM (RBF)'), ('rf', 'Random forest'), ('xgboost', 'XGBoost'), ('ensemble', 'Soft-vote ensemble'), ('iuc_only', 'Information-unit\ncoverage alone')]
for i, (mdl, lab) in enumerate(rows):
    yy = len(rows)-1-i
    v, lo, hi = g1(mdl, 'accuracy'); b.errorbar(v, yy+0.14, xerr=[[v-lo], [hi-v]], fmt='o', color=DARK, ms=4.5, lw=1, capsize=2, label='Accuracy' if i == 0 else None)
    v, lo, hi = g1(mdl, 'auc'); b.errorbar(v, yy-0.14, xerr=[[v-lo], [hi-v]], fmt='^', color=C_DEM, ms=5, lw=1, capsize=2, label='ROC-AUC' if i == 0 else None)
maj = float((y == 1).mean()); b.axvline(maj, color='#999999', lw=0.8, ls=':')
b.text(maj, 1.02, 'always "Dementia"\naccuracy', transform=b.get_xaxis_transform(), ha='center', va='bottom', fontsize=7, color='#6B6B6B')
b.set_yticks(range(len(rows))); b.set_yticklabels([lab for _, lab in rows][::-1]); b.set_xlabel('Score'); b.set_xlim(0.55, 0.9); b.set_ylim(-0.6, len(rows)-0.4)
b.set_xticks([0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]); b.grid(axis='x', lw=0.4, color='#DDDDDD'); b.set_axisbelow(True)
panel_letter(a, 'a', dx=-0.2); panel_letter(b, 'b', dx=-0.42)
ha, la = a.get_legend_handles_labels(); hb, lb = b.get_legend_handles_labels()
fig.legend(ha[::-1]+hb, la[::-1]+lb, loc='outside lower center', ncols=2)
print('Fig4:', {m: (round(g1(m, 'accuracy')[0], 3), round(g1(m, 'auc')[0], 3)) for m, _ in rows}, 'majority', round(maj, 3))
# Shows: fig5_cookie_models.png: Cookie-Theft-only classification: panel a, mean ROC curves (ensemble, four single classifiers, information-unit coverage alone, chance); panel b, accuracy and ROC-AUC with 95% intervals per model. Ensemble accuracy 0.714 and ROC-AUC 0.799; always-Dementia accuracy 0.592.
# Methods: fig5_cookie_models.png
# 1. The 431 Cookie-Theft recordings (246 participants), 23 features; 20 repeats of participant-grouped stratified 5-fold cross-validation.
# 2. Logistic regression, RBF SVM, random forest and XGBoost with class weighting and fixed settings; the ensemble averages their probabilities; threshold 0.5; scaler fitted on training folds only.
# 3. Panel a: ROC curve of the out-of-fold probabilities for each repeat, averaged over the 20 repeats on a common false-positive grid.
# 4. Panel b: means over repeats with 95% participant-cluster bootstrap intervals; the dotted line is the accuracy of always predicting Dementia.
# 5. "Information-unit coverage alone" is a logistic regression on that single feature.
fig.savefig('fig5_cookie_models.png'); check_figure(fig, 'fig5_cookie_models.png', final_width_in=W, min_pt=7); plt.close(fig)

# ---------------- Fig. 6: modality ablation and permutation importance ----------------
plt.rcParams["savefig.bbox"] = "standard"
ab = pd.read_csv('r4_modality_ablation.csv').set_index('feature_set'); im = pd.read_csv('r5_feature_importance_cookie.csv')
GC = {'linguistic': ('#2F6DB5', 'o'), 'acoustic': ('#C4502E', 's'), 'semantic': ('#6A4C93', 'D'), 'disfluency and length': ('#2E8B57', '^')}
NAMES = {'syntactic_complexity': 'Syntactic complexity', 'pronoun_noun_ratio': 'Pronoun-to-noun ratio', 'repetition_rate': 'Lexical repetition rate',
         'word_frequency_index': 'High-frequency word share', 'content_function_ratio': 'Content-to-function ratio', 'mean_pause_duration': 'Mean pause duration',
         'speech_time_ratio': 'Speech time ratio', 'pitch_range': 'Pitch range', 'pitch_variability': 'Pitch variability', 'intensity_range': 'Intensity range',
         'jitter': 'Jitter', 'shimmer': 'Shimmer', 'semantic_coherence': 'Semantic coherence', 'information_unit_coverage': 'Information-unit coverage',
         'global_semantic_drift': 'Global semantic drift', 'filler_rate': 'Filled-pause rate', 'unfilled_pause_rate': 'Unfilled-pause rate',
         'repetition_rate_bio': 'Repetition-marker rate', 'revision_rate': 'Revision rate', 'fragment_rate': 'Word-fragment rate', 'utterance_rate': 'Utterance rate',
         'words_per_utterance': 'Words per utterance', 'word_count': 'Word count'}
fig, (a, b) = plt.subplots(1, 2, figsize=(W, 4.5), layout='constrained', gridspec_kw=dict(width_ratios=[1, 1.05]))
fig.get_layout_engine().set(rect=(0, 0, 0.985, 0.955))
order = [('all 23 features', 'All 23 features', DARK, 'o'),
         ('without linguistic', 'Without linguistic (18)', GC['linguistic'][0], 'o'), ('without acoustic', 'Without acoustic (16)', GC['acoustic'][0], 's'),
         ('without semantic', 'Without semantic (20)', GC['semantic'][0], 'D'), ('without disfluency and length', 'Without disfluency\nand length (15)', GC['disfluency and length'][0], '^'),
         ('linguistic only', 'Linguistic only (5)', GC['linguistic'][0], 'o'), ('acoustic only', 'Acoustic only (7)', GC['acoustic'][0], 's'),
         ('semantic only', 'Semantic only (3)', GC['semantic'][0], 'D'), ('disfluency and length only', 'Disfluency and\nlength only (8)', GC['disfluency and length'][0], '^')]
for i, (k, lab, c, mk) in enumerate(order):
    yy = len(order)-1-i; r = ab.loc[k]
    a.errorbar(r.auc, yy, xerr=[[r.auc-r.auc_ci_lo], [r.auc_ci_hi-r.auc]], fmt=mk, color=c, ms=5, lw=1, capsize=2, mfc=c if 'only' not in k else 'white')
a.set_yticks(range(len(order))); a.set_yticklabels([o[1] for o in order][::-1]); a.set_xlabel('Ensemble ROC-AUC\n(95% confidence interval)'); a.set_xlim(0.58, 0.88); a.set_ylim(-0.6, len(order)-0.4)
a.set_xticks([0.6, 0.7, 0.8]); a.set_xticks([0.65, 0.75, 0.85], minor=True); a.grid(axis='x', which='both', lw=0.4, color='#DDDDDD'); a.set_axisbelow(True)
a.axhline(7.5, color='#CCCCCC', lw=0.6); a.axhline(3.5, color='#CCCCCC', lw=0.6)
imp = im.sort_values('permutation_auc_drop_ensemble', ascending=True).reset_index(drop=True)
for i, r in imp.iterrows():
    c, mk = GC[r.group]; v = r.permutation_auc_drop_ensemble
    b.plot([0, v], [i, i], color='#BBBBBB', lw=0.8, zorder=1)
    b.errorbar(v, i, xerr=r.permutation_auc_drop_sd, fmt=mk, color=c, ms=4.5, lw=0.8, capsize=1.5, zorder=2)
b.axvline(0, color=DARK, lw=0.6)
b.set_yticks(range(len(imp))); b.set_yticklabels([NAMES[f] for f in imp.feature]); b.set_xlabel('Drop in ROC-AUC when\nthe feature is permuted'); b.set_ylim(-0.7, len(imp)-0.3)
b.set_xlim(-0.02, 0.13); b.set_xticks([0, 0.04, 0.08, 0.12]); b.grid(axis='x', lw=0.4, color='#DDDDDD'); b.set_axisbelow(True)
hs = [Line2D([], [], marker=mk, color=c, ls='', ms=5, label=g.capitalize()) for g, (c, mk) in GC.items()]
fig.legend(handles=hs, loc='outside lower center', ncols=4)
fig.canvas.draw(); rend = fig.canvas.get_renderer()
for axx, letter in ((a, 'a'), (b, 'b')):
    x0 = axx.get_tightbbox(rend).x0 / fig.bbox.width
    fig.text(max(x0, 0.005), 0.995, letter, fontsize=10, fontweight='bold', va='top', ha='left')
print('Fig5a AUC:', {k: round(float(ab.loc[k].auc), 3) for k, *_ in order})
print('Fig5b top permutation drops:', [(NAMES[f], round(v, 3)) for f, v in zip(imp.feature[::-1][:5], imp.permutation_auc_drop_ensemble[::-1][:5])])
# Shows: fig6_ablation_importance.png: Cookie-Theft ablation and importance: panel a, ensemble ROC-AUC with 95% intervals for all 23 features, each feature group removed (filled markers) and each group alone (open markers); panel b, drop in ensemble ROC-AUC when each feature is permuted. All features 0.801; single groups 0.662 (acoustic) to 0.737 (semantic); largest permutation drop is information-unit coverage, 0.083.
# Changed: axis labels of both panels wrapped onto two lines so that none is cut off at the figure edge; data unchanged.
# Methods: fig6_ablation_importance.png
# 1. The 431 Cookie-Theft recordings; soft-vote ensemble of logistic regression, RBF SVM, random forest and XGBoost with fixed settings.
# 2. Panel a: the ensemble was retrained with each feature group removed and with each group alone; 10 repeats of participant-grouped stratified 5-fold cross-validation on identical folds; bars are 95% participant-cluster bootstrap intervals.
# 3. Panel b: in each of 15 test folds (3 repeats of 5-fold), one feature at a time was shuffled 5 times and the fall in test ROC-AUC of the ensemble was averaged; bars are the standard deviation over the 15 folds.
# 4. Marker shape and colour give the feature group; numbers in brackets in panel a are feature counts.
fig.savefig('fig6_ablation_importance.png'); check_figure(fig, 'fig6_ablation_importance.png', final_width_in=W, min_pt=7); plt.close(fig)
