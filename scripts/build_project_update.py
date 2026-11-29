"""Build the self-contained LaTeX update from measured baseline outputs."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def main():
    root=ROOT
    result=json.loads((root/'reports/baselines/metrics.json').read_text())
    assert not result['final_test_evaluated'] and not result['calibration_season_2020_evaluated']
    assert result['training_matches']==23733 and result['validation_matches']==3551
    m=result['validation_metrics']; lr=m['logistic_regression']; freq=m['training_frequency']
    preds=pd.read_csv(root/'experiments/project_update/validation_predictions.csv')
    hard=preds[['logistic_p_H','logistic_p_D','logistic_p_A']].to_numpy().argmax(axis=1)
    draws=int(preds.target.eq(1).sum()); correct_draws=int(((hard==1)&preds.target.eq(1)).sum())
    assert len(preds)==result['validation_matches']
    rows=[]
    for key,name in [('always_home','Always home'),('training_frequency','Training frequency'),('logistic_regression','Logistic regression')]:
        v=m[key]
        values=[f"{v['accuracy']*100:.2f}",f"{v['macro_f1']:.3f}"]
        values += ['N/A' if v[k] is None else f'{v[k]:.3f}' for k in ['log_loss','brier','rps']]
        rows.append(name+' & '+' & '.join(values)+r' \\')
    tex=r'''\documentclass[11pt,letterpaper]{article}
\usepackage[margin=0.75in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{booktabs}
\usepackage[authoryear,round]{natbib}
\usepackage[hidelinks]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\setlength{\textfloatsep}{7pt}
\setlength{\abovecaptionskip}{2pt}
\setlength{\belowcaptionskip}{4pt}
\renewcommand{\bibsection}{\vspace{3pt}\textbf{References}\vspace{1pt}}
\setlength{\bibsep}{2pt}
\newcommand{\updateheading}[1]{\vspace{5pt}\textbf{#1}\par\vspace{-2pt}}
\hypersetup{pdftitle={CSC 461 Project Update Predicting Soccer Match Outcomes},pdfauthor={Elton Baidoo and Raymond Owusu-Ansah}}
\begin{document}
\begin{center}
{\Large\bfseries Predicting Soccer Match Outcomes with Neural Networks}\par
\vspace{4pt}
{\normalsize CSC 461 Project Update}\par
Elton Baidoo and Raymond Owusu-Ansah \hfill November 18, 2026
\end{center}
\vspace{-5pt}

\updateheading{Project Summary and Changes}
Our project asks whether neural networks can improve three-class soccer forecasts (home win, draw, or away win) over simpler models using only information available before kickoff. Since the proposal, we have completed a five-league data pipeline and trained a logistic-regression baseline, while retaining neural networks as the next comparison. The main refinements are conservative exclusions for ambiguous fixtures and strict separation of bookmaker odds from primary model inputs; the update is now co-authored by Elton Baidoo and Raymond Owusu-Ansah.

\updateheading{Progress So Far}
We obtained all 100 requested league-season CSVs from Football-Data: England, Germany, Italy, Spain, and France from 2005/06 through 2024/25 \citep{footballdata}. The archive contains 36,271 matches; 36,263 remain eligible after excluding four documented resumed fixtures and four records with missing half-time scores. We removed eight blank rows and marked one inconsistent shots and shots-on-target pair as missing. Missing statistics and changing definitions are limitations: the provider flags a Serie A shot-definition change from 2018/19.

The pipeline constructs 130 numeric pre-match features, including five- and ten-match form, venue-specific form, Elo, days since the last retained league match, and season stage. Missingness indicators produce 260 model inputs; ten-match sequences are also prepared. Every contributing match must precede the target date, and same-day results are withheld. Imputation, scaling, and team vocabulary use training data only. These safeguards address chronological leakage, although retrospective source corrections cannot be fully audited.

We trained on 23,733 matches from 2005/06--2017/18 and evaluated on 3,551 matches from 2018/19--2019/20. The remaining 1,826 validation matches in 2020/21 are reserved for calibration; 7,153 matches in 2021/22--2024/25 remain unevaluated final-test data. Logistic regression uses L2 regularization ($C=1$), the L-BFGS solver, no class weighting, tolerance $10^{-4}$, and seed 42. It converged in @@ITER@@ iterations within a 2,000-iteration limit; no hyperparameter search was performed. All 19 checks passed, covering the existing data safeguards and new metric and partition tests.

\updateheading{Preliminary Results}
Table~\ref{tab:results} compares models on the same validation fixtures. Training-frequency probabilities use add-one smoothing of training class counts. Lower log loss, Brier score, and ranked probability score (RPS) are better; Brier sums squared errors over three classes, and RPS averages the two cumulative squared errors in H/D/A order.

\begin{table}[ht]
\centering
\caption{Validation results on 3,551 matches from 2018/19--2019/20. N/A indicates probability scores not reported for the hard-label always-home baseline.}
\label{tab:results}
\small
\setlength{\tabcolsep}{5.5pt}
\begin{tabular}{lrrrrr}
\toprule
Model & Accuracy (\%) $\uparrow$ & Macro F1 $\uparrow$ & Log loss $\downarrow$ & Brier $\downarrow$ & RPS $\downarrow$ \\
\midrule
@@ROWS@@
\bottomrule
\end{tabular}
\end{table}

Logistic regression improves accuracy by @@GAIN@@ percentage points over always-home prediction and lowers log loss from @@FREQLL@@ to @@VALLL@@ relative to training frequencies. However, it correctly identifies only @@DRAW_CORRECT@@ of @@DRAW_TOTAL@@ draws under the maximum-probability decision rule. This weakness motivates per-class evaluation and a future class-weighting comparison; higher overall accuracy does not imply balanced prediction quality.

\newpage
\updateheading{Comparison to Existing Methods}
A relevant published approach is the dynamic Poisson-regression framework of \citet{dixoncoles}, developed for English football scores. We use it as methodological context, not a reproduced numerical benchmark: its historical data and evaluation differ from our five-league chronological split. Our rerun comparisons currently cover always-home, training-frequency, and logistic-regression baselines. Next we will compare an Elo-only model, an MLP, and a GRU on consistent splits, with normalized bookmaker probabilities evaluated separately on fixtures with complete odds. Closing odds contain later information, so that comparison must acknowledge forecast timing. No neural-model, market-benchmark, or final-test performance is claimed yet.

\updateheading{Plan to Finish}
We will complete MLP experiments on November 19--21 and the GRU comparison on November 22--24. On November 25--26, we plan calibration, feature ablations, and league/COVID sensitivity checks; November 27--28 is reserved for locking model choices, evaluating the final test once, and writing. We plan to review and submit the final write-up on November 29. Final outputs will include a model-comparison table, confusion matrix, class-wise calibration and ROC curves, learning curves, and results by season. The largest risk is completing sequence modeling and robustness checks on time. If that work overruns, we will prioritize a reproducible MLP-versus-baseline comparison and clearly identify unfinished experiments. The current code repository is \url{https://github.com/eltonbaidoo/EuroSoccerOutcome}; it is private, so access must be arranged before assessment.

\updateheading{Reflection}
During the small-group discussion, classmates asked how we would detect and address overfitting despite the large Football-Data dataset. We will explicitly monitor training and chronological validation performance, since repeated team histories and changing seasons mean that many records do not guarantee generalization. The current logistic-regression training log loss is @@TRAINLL@@, compared with @@VALLL@@ on validation. This small gap is an initial diagnostic, not proof that overfitting is absent; temporal distribution changes can also affect the comparison. For the neural models, we plan regularization, dropout, and early stopping on validation loss, followed by checks across seasons and leagues.

We also advised a classmate to review and clean her dataset after she presented weak comparison results. The effect of additional cleaning would need to be checked against her original evaluation. That exchange reinforced the importance of investigating data quality alongside model choices, while distinguishing suggested improvements from changes that have actually been tested.

\begin{thebibliography}{2}
\small
\bibitem[Dixon and Coles(1997)]{dixoncoles}
Dixon, M. J., \& Coles, S. G. (1997). Modelling association football scores and inefficiencies in the football betting market. \emph{Journal of the Royal Statistical Society: Series C (Applied Statistics), 46}(2), 265--280. \url{https://doi.org/10.1111/1467-9876.00065}
\bibitem[Football-Data(n.d.)]{footballdata}
Football-Data. (n.d.). \emph{Historical football results and betting odds data}. Retrieved November 18, 2026, from \url{https://football-data.co.uk/data.php}. Data definitions and Serie A caveat: \url{https://football-data.co.uk/notes.txt}; \url{https://football-data.co.uk/italym.php}.
\end{thebibliography}
\end{document}
'''
    tokens={'ITER':str(result['attempts'][-1]['iterations']),'ROWS':'\n'.join(rows),
            'GAIN':f"{100*(lr['accuracy']-m['always_home']['accuracy']):.2f}",
            'FREQLL':f"{freq['log_loss']:.3f}",'VALLL':f"{lr['log_loss']:.3f}",
            'TRAINLL':f"{result['logistic_training_metrics']['log_loss']:.3f}",
            'DRAW_CORRECT':str(correct_draws),'DRAW_TOTAL':str(draws)}
    for k,v in tokens.items():tex=tex.replace('@@'+k+'@@',v)
    assert '@@' not in tex
    folder=root/'output/latex';pdf=root/'output/pdf'
    folder.mkdir(parents=True,exist_ok=True);pdf.mkdir(parents=True,exist_ok=True)
    path=folder/'Elton_Baidoo_CSC461_Project_Update.tex';path.write_text(tex)
    env=os.environ.copy();env['TEXMFVAR']=str(root/'tmp/texmf-var')
    engine=shutil.which('pdflatex')
    if not engine:raise RuntimeError('pdflatex is required to compile the update')
    for _ in range(2):
        run=subprocess.run([engine,'-interaction=nonstopmode','-halt-on-error','-no-shell-escape',f'-output-directory={pdf}',str(path)],cwd=root,env=env,capture_output=True,text=True)
        if run.returncode:raise RuntimeError(run.stdout[-6000:]+'\n'+run.stderr)
    print(path)
    print(pdf/path.with_suffix('.pdf').name)

if __name__=='__main__':main()
