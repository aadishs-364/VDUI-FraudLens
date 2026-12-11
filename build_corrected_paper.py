"""Write the IEEE draft and its figures from the saved model reports.

Numbers are filled in from cloud/cache/history_benchmark.json and
cloud/cache/experiments.json. Compile deliverables/paper/main.tex afterwards.
"""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'cloud/cache'
PAPER = ROOT / 'cloud/source/paper'
FIGURES = PAPER / 'figures'
FIGURES.mkdir(parents=True, exist_ok=True)

sampling = json.loads((CACHE / 'experiments.json').read_text())
history = json.loads((CACHE / 'history_benchmark.json').read_text())
candidates = {c['key']: c for c in history['candidates']}
best = candidates[history['best']]
basic, activity = candidates['boosted_basic'], candidates['boosted_history']
forests = {m['key']: m for m in sampling['models']}
default, half = best['test']['operating_point'], best['test_at_half']
seen, unseen = history['test_by_recipient_history']['seen'], history['test_by_recipient_history']['unseen']

pct = lambda x: f'{100 * x:.2f}\\%'
num = lambda x: f'{x:,}'
TEST_ROWS, TEST_FRAUD = history['test_rows'], history['test_fraud']

# Figure: precision-recall curve of the final model on the test period.
scores = pd.read_parquet(CACHE / f"{history['model_schema']}.parquet")
score_column = next(c for c in scores.columns if 'prob' in c or 'score' in c)
labels = pd.read_parquet(CACHE / 'test.parquet', columns=['txn_id', 'isFraud'])
joined = labels.merge(scores[['txn_id', score_column]], on='txn_id', validate='one_to_one')
assert len(joined) == TEST_ROWS and int(joined.isFraud.sum()) == TEST_FRAUD
precision, recall, _ = precision_recall_curve(joined.isFraud, joined[score_column])
plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})
fig, ax = plt.subplots(figsize=(3.4, 2.5))
ax.plot(recall, precision, color='#12897B', lw=1.4)
ax.axhline(TEST_FRAUD / TEST_ROWS, color='#5C677D', lw=.8, ls='--')
ax.text(.98, TEST_FRAUD / TEST_ROWS + .02, 'fraud prevalence', ha='right', fontsize=7, color='#5C677D')
for point, marker, name in [(default, 'o', f"cutoff {default['threshold']:.2f}"), (half, 's', 'cutoff 0.50')]:
    ax.plot(point['recall'], point['precision'], marker, color='#D62839', ms=5)
    ax.annotate(name, (point['recall'], point['precision']), textcoords='offset points', xytext=(6, 4), fontsize=7)
ax.set(xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1.02))
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig(FIGURES / 'pr_curve.png', dpi=300)
plt.close(fig)

# Figure: global SHAP importance of the final model.
top = sorted(history['global_shap'], key=lambda row: row['mean_abs_shap'])[-8:]
fig, ax = plt.subplots(figsize=(3.4, 2.3))
ax.barh([row['feature'].replace('_', ' ') for row in top], [row['mean_abs_shap'] for row in top], color='#14213D')
ax.set_xlabel('Mean |SHAP| (probability scale)')
ax.tick_params(axis='y', labelsize=7)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig(FIGURES / 'shap_importance.png', dpi=300)
plt.close(fig)

shutil.copy2(ROOT / 'cloud/source/outputs/figures/b1_fraud_by_type.png', FIGURES / 'fraud_by_type.png')

row = lambda label, cutoff, point, ap: f"{label} & {cutoff} & {pct(point['precision'])} & {pct(point['recall'])} & {pct(point['f1'])} & {pct(ap)}\\\\"
forest_row = lambda key, label: row(label, '0.50', forests[key]['at_half'], forests[key]['average_precision'])
xgb_row = lambda c, label: row(label, f"{c['test']['operating_point']['threshold']:.2f}", c['test']['operating_point'], c['test']['average_precision'])
SHORT = {'boosted_basic': 'Three inputs', 'boosted_history': 'Account activity',
         'context_matched': '\\textbf{Recipient amounts}', 'context_fine': 'Recipient amounts, finer splits',
         'context_shallow': 'Recipient amounts, shallower'}
selection_rows = '\n'.join(
    f"{SHORT.get(c['key'], c['label'])} & {pct(c['validation_ap_by_half'][0])} & "
    f"{pct(c['validation_ap_by_half'][1])} & {pct(min(c['validation_ap_by_half']))}\\\\"
    for c in history['candidates'])

values = {
    'AP': pct(best['test']['average_precision']), 'AUC': pct(best['test']['roc_auc']),
    'CUTOFF': f"{default['threshold']:.4f}",
    'P': pct(default['precision']), 'R': pct(default['recall']), 'F1': pct(default['f1']),
    'TP': num(default['tp']), 'FP': num(default['fp']), 'FN': num(default['fn']), 'TN': num(default['tn']),
    'P50': pct(half['precision']), 'R50': pct(half['recall']),
    'TP50': num(half['tp']), 'FP50': num(half['fp']),
    'ACC': pct((default['tp'] + default['tn']) / TEST_ROWS), 'BASEACC': pct(1 - TEST_FRAUD / TEST_ROWS),
    'PREV': pct(TEST_FRAUD / TEST_ROWS),
    'AP_RF': pct(forests['weighted']['average_precision']), 'AP_BASIC': pct(basic['test']['average_precision']),
    'AP_ACT': pct(activity['test']['average_precision']),
    'AP_LOW': pct(min(m['average_precision'] for m in forests.values())),
    'SMOTE_R': pct(forests['smote']['at_half']['recall']), 'SMOTE_FP': num(forests['smote']['at_half']['fp']),
    'TRAIN': num(history['train_rows']), 'TRAINF': num(history['train_fraud']),
    'VAL': num(history['validation_rows']), 'VALF': num(history['validation_fraud']),
    'TEST': num(TEST_ROWS), 'TESTF': num(TEST_FRAUD), 'NFEAT': str(len(history['features'])),
    'SHAPN': str(history['shap_sample_rows']),
    'SEEN_ROWS': num(seen['rows']), 'SEEN_AP': pct(seen['average_precision']),
    'UNSEEN_ROWS': num(unseen['rows']), 'UNSEEN_AP': pct(unseen['average_precision']),
    'NOVELTY_AP': pct(history['recipient_novelty_only_test_ap']),
    'VAL_P': pct(best['validation']['operating_point']['precision']), 'VAL_R': pct(best['validation']['operating_point']['recall']),
    'MODEL_ROWS': '\n'.join([
        forest_row('weighted', 'RF, class-weighted'), forest_row('upsampling', 'RF, oversampling'),
        forest_row('smote', 'RF, SMOTE-NC'), xgb_row(basic, 'XGB, three inputs'),
        xgb_row(activity, 'XGB + account activity'), xgb_row(best, '\\textbf{XGB + recipient amounts}')]),
    'SELECTION_ROWS': selection_rows,
}

template = r'''\documentclass[conference]{IEEEtran}
\usepackage{graphicx,amsmath,booktabs,cite}
\usepackage{iftex}
\ifPDFTeX\else\usepackage{fontspec}\setmainfont{texgyretermes}[Extension=.otf,UprightFont=*-regular,BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic]\fi
\graphicspath{{figures/}}
\begin{document}
\title{Explainable Fraud Detection in Mobile-Money Transactions: Visual Analytics After a Feature-Shortcut Audit}
\author{\IEEEauthorblockN{Aadish Sarin, Aditya Shrivastav, Kruthik Reddy S, Sharath H M}
\IEEEauthorblockA{Department of Computer Science and Engineering, PES University, Bengaluru, India\\
PES2UG24CS007, PES2UG24CS036, PES2UG24CS241, PES2UG25CS822}}
\maketitle
\begin{abstract}
Fraud detectors trained on simulated transactions can look unusually accurate when simulator-specific balance fields dominate their predictions. We describe FraudLens, a visual analytics prototype on the PaySim dataset, and an audit that removes every account balance and balance discrepancy from scoring. The final model is a gradient-boosted tree ensemble with @@NFEAT@@ inputs: transaction type, amount, simulated hour, account activity from strictly earlier hours, and the amount relative to earlier amounts received by the same recipient. On a later period of @@TEST@@ transactions containing @@TESTF@@ fraud cases, it reaches @@AP@@ average precision, against @@AP_RF@@ for a class-weighted Random Forest with three inputs. At a cutoff frozen on validation data it obtains @@P@@ precision and @@R@@ recall. The dashboard links population patterns, model errors, cutoff choices and per-transaction feature attributions. The model still misses most fraud, and the findings are limited to one synthetic dataset and one temporal split.
\end{abstract}
\begin{IEEEkeywords}fraud detection, visual analytics, PaySim, class imbalance, gradient boosting, SHAP, temporal evaluation\end{IEEEkeywords}

\section{Introduction}
Rare fraud events make aggregate accuracy a poor measure of a detector. In the PaySim population used here, 8,213 of 6,362,620 transactions are labelled fraudulent. Predicting every transaction legitimate gives about 99.871\% accuracy while detecting no fraud. An analyst needs measured detection quality and a reason for each flag.

Our project combines exploratory visualization, supervised scoring, class-imbalance experiments and interactive investigation. During development, an earlier Random Forest reported 99.98\% precision and 99.82\% recall using account balances and derived balance discrepancies. A shortcut audit removed those fields, because near-perfect scores from a synthetic generator are not evidence of performance on genuine financial activity. This revision is central to the study.

The work contributes (i) an investigation interface that links overview charts, error review and local explanations, (ii) a temporal evaluation without balance inputs, and (iii) a validation-selected model that uses only information available from earlier hours. It applies established methods and does not propose a new detection or explanation algorithm.

\section{Related Work}
Surveys of fraud detection systems describe class imbalance, concept drift and the cost of false alarms as recurring problems \cite{abdallah2016survey}. PaySim simulates mobile-money transactions to support research where real data cannot be shared \cite{lopezrojas2016paysim}; we analyse its public dataset and did not build the simulator. SMOTE generates minority observations between neighbours \cite{chawla2002smote}; our sampling comparison uses its SMOTE-NC variant to keep transaction type and hour categorical. Gradient-boosted trees are implemented with XGBoost \cite{chen2016xgboost}. SHAP provides additive feature attributions \cite{lundberg2017unified}, computed here with the tree-specific algorithm \cite{lundberg2020local}. Isolation Forest \cite{liu2008isolation} supplies a separate unsupervised anomaly flag in the dashboard.

Visual analytics systems such as EVA combine automated scoring with interactive views for fraud analysts \cite{leite2018eva}. Narrative visualization organizes evidence into a sequence \cite{segel2010narrative}; our report moves from population patterns to model errors and case review. Munzner's nested model \cite{munzner2009nested} separates domain needs, task abstraction, visual encoding and algorithm validation, and we use it to state what has and has not been validated.

\section{Dataset and Audit}
PaySim contains 6,362,620 transactions across five types and simulation steps 1--743, where one step is one hour. All 8,213 fraud cases occur in TRANSFER and CASH\_OUT (Fig.~\ref{fig:type}). Amounts are in unspecified PaySim units. The audit and the benchmark do not change any label or transaction.

Full-population charts describe all five types. Supervised evaluation is restricted to TRANSFER and CASH\_OUT. The future test period contains @@TEST@@ rows and @@TESTF@@ fraud cases, a prevalence of @@PREV@@. The Power BI export is an enriched sample that keeps all test fraud and a sample of legitimate rows, so its unweighted counts are not full-test statistics.

The audit excludes current and past balances, balance discrepancies, raw account identifiers, the simulator's rule flag, anomaly outputs and fraud labels from all predictors. Balance patterns remain descriptive findings in the exploratory views and are not presented as drivers of the current models.
\begin{figure}[t]\centering\includegraphics[width=\linewidth]{fraud_by_type.png}\caption{Fraud counts by transaction type in the full population.}\label{fig:type}\end{figure}

\section{Method}
\subsection{Chronological partitions}
Training uses steps 1--260 (@@TRAIN@@ rows, @@TRAINF@@ fraud), validation uses steps 261--323 (@@VAL@@ rows, @@VALF@@ fraud) and test uses steps 324--743. Partitions are disjoint and no validation or test row is resampled.

\subsection{Inputs from earlier hours}
The final model has @@NFEAT@@ inputs in three groups. Three describe the transaction: a TRANSFER indicator, the amount and the hour of day. Twenty describe account activity: for the sender and the recipient, in both the sending and receiving roles, the number of earlier transactions, the number in the previous 24 hours, the hours since the latest one, and the earlier counts of transfers and cash-outs. Three compare the amount with the typical, largest and most recent amount of the same transaction type previously sent to the recipient. Account identifiers are used only to join records. Every historical input is computed from hours strictly earlier than the scoring hour, so events in the same hour never contribute.

\subsection{Model selection}
Five XGBoost candidates are trained on the full training period with 220 trees, learning rate 0.07 and row subsampling 0.9: three inputs only, account activity, and three settings that add recipient amount history. The validation period is split into two windows. The selected candidate has the highest value of its lower-window average precision, which favours a model that is stable across both windows (Table~\ref{tab:select}). The review cutoff maximizes F1 on the complete validation period. Model and cutoff are frozen before the test period is scored.
\begin{table}[t]\caption{Validation average precision by window}\label{tab:select}\centering\footnotesize
\begin{tabular}{@{}lrrr@{}}\toprule XGBoost candidate & Window 1 & Window 2 & Lower\\\midrule
@@SELECTION_ROWS@@
\bottomrule\end{tabular}\end{table}

\subsection{Sampling baselines}
Three Random Forests with the three transaction inputs share one stratified 160,000-row training sample containing 298 fraud cases: class weighting, random oversampling and SMOTE-NC. Forests use 60 trees and maximum depth 16. Oversampling targets a minority-to-majority ratio of 1:10, giving 175,672 rows with 15,970 fraud observations.

\subsection{Metrics and explanations}
We report precision, recall, F1, average precision (AP), ROC-AUC and confusion counts. AP summarizes ranking across all cutoffs, so changing the cutoff of a fixed model cannot change its AP. TreeSHAP gives local explanations on the probability scale and a global summary from @@SHAPN@@ sampled test transactions. For each explanation we check that the reference value plus the contributions reconstructs the model output. A SHAP contribution is not a causal finding.

\section{Visualization and Implementation}
A web frontend and a FastAPI backend connect population aggregates, model evaluation, sampling results and per-transaction explanations. Reviewer notes are stored in a Neon PostgreSQL database, and the application is hosted on Render with liveness and readiness endpoints. These checks indicate availability, not model validity. A five-visual Power BI report is the companion course deliverable.

Unit 1 concepts guide the temporal line chart, length-encoded bars, labelled zero-based axes and consistent colour. Unit 4 concepts guide the display of predicted scores, anomaly flags, feature attributions and uncertainty. Reviewers can inspect false alarms and missed fraud as well as correct flags. In the nested model, the domain task is retrospective fraud review; the abstraction links population patterns to case decisions; the encodings are linked views; and algorithm checks verify counts, score agreement and SHAP additivity. A formal usability study with reviewers has not been carried out.

\section{Results}
\subsection{Model comparison}
Table~\ref{tab:models} reports all models on the same test period. The Random Forest baselines have AP between @@AP_LOW@@ and @@AP_RF@@. SMOTE-NC raises recall to @@SMOTE_R@@ but produces @@SMOTE_FP@@ false alarms, so sampling alone does not give a usable trade-off. XGBoost with the same three inputs reaches @@AP_BASIC@@ AP. Adding earlier account activity gives @@AP_ACT@@, and adding recipient amount history gives @@AP@@ with ROC-AUC @@AUC@@.
\begin{table}[t]\caption{Test-period results (@@TEST@@ rows, @@TESTF@@ fraud)}\label{tab:models}\centering\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrrrr@{}}\toprule Model & Cutoff & Prec. & Recall & F1 & AP\\\midrule
@@MODEL_ROWS@@
\bottomrule\end{tabular}\end{table}

\subsection{Operating points of the final model}
At the validation-selected cutoff of @@CUTOFF@@ the model produces @@TP@@ true positives, @@FP@@ false positives, @@FN@@ false negatives and @@TN@@ true negatives: precision @@P@@, recall @@R@@ and F1 @@F1@@. On validation the same cutoff gave @@VAL_P@@ precision and @@VAL_R@@ recall. At cutoff 0.50 precision rises to @@P50@@ and recall falls to @@R50@@ (@@TP50@@ caught, @@FP50@@ false alarms). Fig.~\ref{fig:pr} shows both points on the precision--recall curve. Accuracy at the default cutoff is @@ACC@@, close to the @@BASEACC@@ obtained by labelling every transaction legitimate, which is why accuracy is not reported as a headline.
\begin{figure}[t]\centering\includegraphics[width=\linewidth]{pr_curve.png}\caption{Precision--recall curve of the final model on the test period, with the two reported cutoffs.}\label{fig:pr}\end{figure}

\subsection{Where the signal comes from}
Fig.~\ref{fig:shap} shows global SHAP importance. Amount and hour contribute most, followed by transaction type and the recipient's earlier incoming activity. For recipients with earlier activity (@@SEEN_ROWS@@ rows) AP is @@SEEN_AP@@; for recipients seen for the first time (@@UNSEEN_ROWS@@ rows) it is @@UNSEEN_AP@@. A rule that uses only whether the recipient is new scores @@NOVELTY_AP@@ AP, so the gain does not reduce to recipient novelty.
\begin{figure}[t]\centering\includegraphics[width=\linewidth]{shap_importance.png}\caption{Global importance of the final model: mean absolute SHAP over @@SHAPN@@ test transactions.}\label{fig:shap}\end{figure}

\subsection{Interpreting the decrease from the earlier model}
The earlier balance-based figures are superseded. Removing balance inputs exposes a harder task, but the earlier and current runs also differ in training size and protocol, so the whole decrease cannot be attributed to feature removal. A controlled ablation would hold every other choice fixed.

\section{Limitations and Conclusion}
The prototype supports transparent investigation and shows a measured improvement after its inputs were audited: average precision rises from @@AP_RF@@ to @@AP@@ on an unchanged test period without any balance field. At the default cutoff the model still misses @@FN@@ of @@TESTF@@ fraud cases.

The findings depend on one synthetic generator and one temporal split. Restricting evaluation to two transaction types narrows applicability. Several candidates are compared on one validation period, and variation across datasets or repeated windows is not estimated. The model scores completed transactions and is a review aid, not a pre-payment blocker. No deployment on real bank data and no completed reviewer study are claimed.

Future work includes additional time-based validation, calibration and cost-sensitive cutoff analysis, and observed tasks with actual reviewers.
\bibliographystyle{IEEEtran}\bibliography{references}
\end{document}
'''
source = template
for key in sorted(values, key=len, reverse=True):
    source = source.replace(f'@@{key}@@', values[key])
assert '@@' not in source.replace('@{}', ''), 'unfilled placeholder'
(PAPER / 'main.tex').write_text(source, encoding='utf-8')

references = r'''@article{abdallah2016survey,author={Abdallah, Aisha and Maarof, Mohd Aizaini and Zainal, Anazida},title={Fraud detection system: A survey},journal={Journal of Network and Computer Applications},volume={68},pages={90--113},year={2016}}
@inproceedings{lopezrojas2016paysim,author={Lopez-Rojas, Edgar Alonso and Elmir, Ahmad and Axelsson, Stefan},title={{PaySim}: A financial mobile money simulator for fraud detection},booktitle={Proceedings of the 28th European Modeling and Simulation Symposium},pages={249--255},year={2016}}
@article{chawla2002smote,author={Chawla, Nitesh V. and Bowyer, Kevin W. and Hall, Lawrence O. and Kegelmeyer, W. Philip},title={{SMOTE}: Synthetic minority over-sampling technique},journal={Journal of Artificial Intelligence Research},volume={16},pages={321--357},year={2002}}
@inproceedings{liu2008isolation,author={Liu, Fei Tony and Ting, Kai Ming and Zhou, Zhi-Hua},title={Isolation Forest},booktitle={Proceedings of the Eighth IEEE International Conference on Data Mining},pages={413--422},year={2008}}
@inproceedings{lundberg2017unified,author={Lundberg, Scott M. and Lee, Su-In},title={A unified approach to interpreting model predictions},booktitle={Advances in Neural Information Processing Systems},volume={30},year={2017}}
@article{lundberg2020local,author={Lundberg, Scott M. and Erion, Gabriel and Chen, Hugh and DeGrave, Alex and Prutkin, Jordan M. and Nair, Bala and Katz, Ronit and Himmelfarb, Jonathan and Bansal, Nisha and Lee, Su-In},title={From local explanations to global understanding with explainable {AI} for trees},journal={Nature Machine Intelligence},volume={2},number={1},pages={56--67},year={2020}}
@inproceedings{chen2016xgboost,author={Chen, Tianqi and Guestrin, Carlos},title={{XGBoost}: A scalable tree boosting system},booktitle={Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},pages={785--794},year={2016}}
@article{segel2010narrative,author={Segel, Edward and Heer, Jeffrey},title={Narrative visualization: Telling stories with data},journal={IEEE Transactions on Visualization and Computer Graphics},volume={16},number={6},pages={1139--1148},year={2010}}
@article{leite2018eva,author={Leite, Roger A. and Gschwandtner, Theresia and Miksch, Silvia and Kriglstein, Simone and Pohl, Margit and Gstrein, Erich and Kuntner, Johannes},title={{EVA}: Visual analytics to identify fraudulent events},journal={IEEE Transactions on Visualization and Computer Graphics},volume={24},number={1},pages={330--339},year={2018}}
@article{munzner2009nested,author={Munzner, Tamara},title={A nested model for visualization design and validation},journal={IEEE Transactions on Visualization and Computer Graphics},volume={15},number={6},pages={921--928},year={2009}}
'''
(PAPER / 'references.bib').write_text(references, encoding='utf-8')
shutil.copytree(PAPER, ROOT / 'deliverables/paper', dirs_exist_ok=True)
print('Wrote paper sources and figures to', ROOT / 'deliverables/paper')
