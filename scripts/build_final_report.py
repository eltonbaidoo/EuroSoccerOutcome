"""Build the final paper and presentation PDFs from measured aggregate evidence.

Numbers in the tables are read from reports/final/*.json and substituted into
LaTeX templates (placeholders look like @@NAME@@), so the PDFs always match
the saved results. Output: output/latex/*.tex and output/pdf/*.pdf.
Requires pdflatex.
"""
from pathlib import Path
import json, shutil, subprocess
import numpy as np
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'reports/final'

def read(name):
    """Load one saved JSON result from reports/final/."""
    return json.loads((P/(name+'.json')).read_text())
def table(rows,columns):
    """Format (label, metrics) pairs as LaTeX table rows; accuracy as %, others to 4 d.p."""
    return '\n'.join(name+' & '+' & '.join('N/A' if v.get(k) is None else f"{v[k]*100:.2f}" if k=='accuracy' else f"{v[k]:.4f}" for k in columns)+r' \\' for name,v in rows)
def compile_tex(source):
    """Run pdflatex twice (so references resolve) and raise with the log tail on failure."""
    exe=shutil.which('pdflatex') or '/Library/TeX/texbin/pdflatex'
    dest=ROOT/'output/pdf';dest.mkdir(parents=True,exist_ok=True)
    for _ in range(2):
        run=subprocess.run([exe,'-interaction=nonstopmode','-halt-on-error','-output-directory',str(dest),str(source)],cwd=ROOT,capture_output=True,text=True)
        if run.returncode:raise RuntimeError(run.stdout[-4000:])

def main():
    """Assemble table rows from saved results, fill the templates, and compile both PDFs."""
    # Load saved results: test metrics, selection, seed summary, market and bootstrap intervals.
    m=read('final_metrics');s=read('selection');seed=read('seed_summary');mk=read('market');ci=read('paired_intervals')
    mlp=f"mlp_{s['selected_mlp_variant']}_42"
    rows=[('Always home',m['always_home']),('Training frequency',m['training_frequency']),('Elo mapping',m['elo']),('Logistic regression',m['logistic'])]
    for key,label in [('mlp','MLP'),('mlp_cal','MLP calibrated'),('gru','GRU'),('gru_cal','GRU calibrated')]:rows.append((label,{k:v['mean'] for k,v in seed[key].items()}))
    # Development table: mean log loss and draw recall over three seeds per variant.
    dev=[]
    for name,label in [('plain','MLP ordinary'),('weighted','MLP weighted')]:
        runs=[read(f'mlp_{name}_{seed}') for seed in [42,123,2026]]
        dev.append(f"{label} & {np.mean([r['development']['log_loss'] for r in runs]):.4f} & {np.mean([r['development']['classes']['D']['recall'] for r in runs])*100:.2f} "+r'\\')
    runs=[read(f'gru_{seed}') for seed in [42,123,2026]]
    dev.append(f"GRU ordinary & {np.mean([r['development']['log_loss'] for r in runs]):.4f} & {np.mean([r['development']['classes']['D']['recall'] for r in runs])*100:.2f} "+r'\\')
    # Bootstrap intervals for neural minus logistic log loss.
    crows=[]
    for name,label in [(mlp,'MLP raw'),(mlp+'_cal','MLP calibrated'),('gru_42','GRU raw'),('gru_42_cal','GRU calibrated')]:
        v=ci[name+'_minus_logistic'];crows.append(f"{label} & {v['mean_difference']:.4f} & [{v['lower']:.4f}, {v['upper']:.4f}] "+r'\\')
    # Bookmaker comparison rows, each on its own complete-odds cohort.
    marketrows=[]
    for name,label in [('b365_pre','Bet365 pre-closing'),('pinnacle_close','Pinnacle closing')]:
        d=mk[name];marketrows.append(f"{label} & {d['count']:,} & {d['metrics']['market']['log_loss']:.4f} & {d['metrics']['logistic']['log_loss']:.4f} & {d['metrics'][mlp+'_cal']['log_loss']:.4f} & {d['metrics']['gru_42_cal']['log_loss']:.4f} "+r'\\')
    # Recall per outcome class.
    perclass=[]
    for name,label in [('logistic','Logistic'),(mlp+'_cal','MLP calibrated'),('gru_42_cal','GRU calibrated')]:
        perclass.append(label+' & '+' & '.join(f"{m[name]['classes'][k]['recall']*100:.2f}" for k in ['H','D','A'])+r' \\')
    # Seed variation: mean +/- standard deviation.
    sdrows=[]
    for k,label in [('mlp','MLP'),('mlp_cal','MLP calibrated'),('gru','GRU'),('gru_cal','GRU calibrated')]:
        sdrows.append(f"{label} & {seed[k]['log_loss']['mean']:.4f} $\\pm$ {seed[k]['log_loss']['sd']:.4f} & {seed[k]['accuracy']['mean']*100:.2f} $\\pm$ {seed[k]['accuracy']['sd']*100:.2f} "+r'\\')
    # ---- Report template ----
    tex=r'''\documentclass[11pt,letterpaper]{article}
\usepackage[margin=0.8in]{geometry}
\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{microtype}
\usepackage{graphicx,booktabs,amsmath,float}
\usepackage[authoryear,round]{natbib}\usepackage[hidelinks]{hyperref}
\hypersetup{pdftitle={Predicting Soccer Match Outcomes with Neural Networks},pdfauthor={Elton Baidoo and Raymond Owusu-Ansah}}
\graphicspath{{reports/final/figures/}}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}
\title{Predicting Soccer Match Outcomes with Neural Networks\\\large A Chronological Five-League Evaluation}
\author{Elton Baidoo \and Raymond Owusu-Ansah}
\date{CSC 461 \quad November 29, 2026}
\begin{document}\maketitle
\begin{abstract}
We evaluate whether neural networks improve home-win, draw, and away-win forecasts using historical match information. A reproducible pipeline covers 36,263 eligible matches from five European leagues across 2005/06 to 2024/25. All feature histories precede the target match date, preprocessing is fitted on training data, and bookmaker odds remain outside primary model inputs. We compare logistic regression, an Elo-based classifier, a multilayer perceptron (MLP), and a gated recurrent unit (GRU) network. On 7,153 final-test matches, logistic regression achieves 53.32\% accuracy and 0.9839 log loss. Across three seeds, uncalibrated MLP and GRU log losses average 0.9857 and 0.9835, respectively. For the prespecified seed 42, paired 95\% intervals for each neural model's log-loss difference from logistic regression span zero, both before and after calibration. Bookmaker probabilities outperform these historical-feature models on common cohorts. Draw recall remains poor, and temperature scaling provides mixed out-of-period benefits. The study supports modest predictive signal from match histories but does not establish a reliable neural advantage.
\end{abstract}
\section{Motivation and research questions}
Soccer forecasting is a challenging multiclass probability-estimation task because match outcomes combine team strength, recent performance, home advantage, and substantial uncertainty. Low scoring makes single results noisy: even strong teams frequently draw or lose. A forecast can correctly favor the home team yet consistently underestimate the chance of a draw. Evaluating all three probabilities on later seasons lets us test whether a model captures that uncertainty as team strengths change. The scientific value here is evaluating whether added model complexity helps under an explicit pre-kickoff information constraint, or whether a simpler model remains competitive.

The inputs are historical team summaries or sequences available before the target date; the output is a probability vector $(p_H,p_D,p_A)$ for home win, draw, and away win. We ask: (1) do neural networks improve on simple historical baselines; (2) how does a GRU using ten-match histories compare with an MLP using aggregate form; and (3) how do these forecasts compare with separately evaluated bookmaker probabilities? We evaluate forecasting quality rather than trading profitability and make no betting recommendation.

\section{Introduction and related work}
\citet{dixoncoles} developed a Poisson-regression approach to association-football scores. This motivates comparing structured statistical models with flexible neural models. We cite that work as context, not as a reproduced numerical benchmark: its dataset, task formulation, and evaluation differ from ours. Our direct comparisons rerun logistic regression, a learned Elo mapping, and simple class-frequency baselines on the same chronological cohorts.

Machine-learning approaches have since been compared directly on shared data. \citet{hubacek} won the 2017 Soccer Prediction Challenge, which asked entrants to forecast future matches from past results across many leagues; their best method used gradient-boosted trees on hand-engineered team-strength features (including rating-style features) and outperformed their relational learning approach. This supports our emphasis on engineered historical features and strong non-neural baselines. For evaluation, \citet{constantinou} argued that football forecasts should be scored with the ranked probability score (RPS) because home win, draw, and away win are ordered outcomes. We therefore report RPS alongside log loss and Brier score rather than relying on accuracy.

\citet{guo} study confidence calibration and show that scalar temperature scaling can improve neural probability estimates. We apply that technique using a reserved calibration season. Their evidence concerns other prediction settings, so improvement on soccer data is an empirical question, not an assumption.

\section{Data description}
Football-Data supplies the 100 league-season CSVs for England (E0), Germany (D1), Italy (I1), Spain (SP1), and France (F1), covering 2005/06 through 2024/25 \citep{football}. The cleaned archive has 36,271 match records; eight ambiguous fixtures are excluded from both targets and histories, leaving 36,263 eligible matches. Four exclusions concern documented resumed fixtures and four concern missing half-time scores (a conservative rule for possibly administrative results). Eight blank input rows were removed; one inconsistent shots/shots-on-target pair was marked missing.

Schema variation is retained through missingness indicators rather than interpreting missing statistics as measured zeros. The provider flags a Serie A shot-definition change from 2018/19. Raw files, hashes, schema coverage, exclusions, and missingness summaries are retained locally. Because the source review did not establish a permissive redistribution license, the repository shares scripts and aggregate findings rather than third-party match records.

The 130 numeric pre-match features include five- and ten-match form, goals, points, shots, shots on target, same-venue summaries, Elo, rest, and season stage. Adding 130 missingness flags produces 260 MLP/logistic inputs. Elo starts at 1500, uses $K=20$, home offset 60, and annual retention 0.75. Rest means days since the last retained domestic top-flight match, not all competitions. Every contributing history date is strictly earlier than the forecast date, so even same-day results are withheld. Training-only imputation, scaling, and team vocabulary prevent information from evaluation cohorts fitting preprocessing.

\begin{table}[H]\centering\small
\caption{Chronological cohorts and their distinct roles.}
\begin{tabular}{llrl}\toprule
Cohort & Seasons & Matches & Use\\\midrule
Training & 2005/06 to 2017/18 & 23,733 & Fit preprocessing and weights\\
Development & 2018/19 to 2019/20 & 3,551 & Selection and early stopping\\
Calibration & 2020/21 & 1,826 & Scalar temperatures only\\
Final test & 2021/22 to 2024/25 & 7,153 & Frozen final comparison\\\bottomrule
\end{tabular}\end{table}
The evaluation is rolling one-match-ahead: previously observed test-period results may contribute to a later match's features, but trained model parameters remain fixed. It is not a forecast of all four test seasons made at their start. Retrospective CSV corrections and an incomplete historical suspension audit limit claims about the original availability time of every statistic.

\section{Methods}
\textbf{Baselines.} Always-home prediction supplies a hard-label accuracy reference. An add-one-smoothed training class prior supplies meaningful probability scores. Logistic regression uses all 260 inputs with L2 regularization, $C=1$, L-BFGS, tolerance $10^{-4}$, and a 2,000-iteration cap. The Elo classifier uses the same logistic mapping on standardized home Elo, away Elo, and their difference. Neither baseline is tuned on the test set.

\textbf{MLP.} The network has hidden widths 128 and 64, ReLU activations, dropout 0.2, and three output logits. We compare ordinary cross-entropy with inverse-training-class-frequency-weighted cross-entropy. Both use Adam with learning rate 0.001, weight decay $10^{-4}$, batch size 256, at most 100 epochs, and patience 10 based on unweighted development log loss. The best checkpoint is restored. Batch normalization and team embeddings are not used in this implementation.

\textbf{GRU.} A shared 32-unit encoder processes each team's last ten matches, oldest first. Each step has ten scaled measurements and ten observation indicators. Sequence lengths exclude trailing padding; a team with no history receives a zero representation. The two 32-unit representations are combined with home/away Elo, home/away rest, and season day, then passed through a 64-unit ReLU layer, dropout 0.2, and three logits. Training follows the MLP schedule with ordinary cross-entropy.

\begin{figure}[H]\centering\includegraphics[width=\linewidth]{architecture.pdf}
\caption{Two tested neural representations under the same chronological information contract. GRU inputs also include five scalar summaries. Odds enter neither path.}\end{figure}

\textbf{Selection and calibration.} Seeds 42, 123, and 2026 are used for each primary neural configuration. We select the MLP loss variant by mean development log loss, then freeze model hashes and the evaluation protocol before final scoring. Seed 42 is the predeclared representative for figures and paired comparisons, not a test-selected winner. Each selected neural run receives a positive scalar temperature fitted only on 2020/21, bounded between $e^{-3}$ and $e^3$, with identity fallback if optimization fails or does not improve calibration loss. Both raw and calibrated test results are reported.

\textbf{Metrics and uncertainty.} Primary selection uses natural-log multiclass log loss. We also report accuracy, macro F1, per-class recall, one-vs-rest AUROC, multiclass Brier score (sum over three classes), and RPS (the mean squared error between cumulative predicted and observed probabilities at the home-win and home-win-or-draw cutoffs). Hard always-home forecasts have no assigned probability scores. Paired log-loss differences use 1,000 fixed-seed bootstrap resamples of complete match-date blocks. These intervals reflect sampling variation conditional on the fitted models; they do not eliminate dependence across dates or capture all model-selection uncertainty.

\section{Experiments and analysis}
\subsection{Development decisions}
\begin{table}[H]\centering\small
\caption{Development means across three seeds. Draw recall is measured under argmax classification.}
\begin{tabular}{lrr}\toprule Model & Log loss & Draw recall (\%)\\\midrule
@@DEV@@
\bottomrule\end{tabular}\end{table}
Ordinary MLP loss was selected because its mean development log loss was lower than the weighted variant. Weighting encourages draw predictions but trades away probability quality under the predeclared metric. The three ordinary MLP checkpoints were selected at epochs 6, 4, and 6; GRU checkpoints were selected at epochs 6, 4, and 7. These early best epochs show why an epoch cap alone would be an inadequate overfitting control.

\begin{figure}[H]\centering\includegraphics[width=\linewidth]{learning_curves.pdf}
\caption{Training (dashed) and development (solid) unweighted loss. Dots mark restored checkpoints. Training loss is computed in evaluation mode with dropout disabled.}\end{figure}

\subsection{Frozen final comparison}
\begin{table}[H]\centering\small
\caption{All 7,153 final-test matches. Neural rows are means across three seeds, not ensembles. Lower log loss, Brier, and RPS are better.}
\begin{tabular}{lrrrrr}\toprule
Model & Accuracy (\%) & Macro F1 & Log loss & Brier & RPS\\\midrule
@@MAIN@@
\bottomrule\end{tabular}\end{table}
Logistic regression improves accuracy by 9.90 percentage points over always-home prediction. Its test log loss is competitive with both neural families. The uncalibrated GRU has a slightly lower mean log loss than logistic regression, while the MLP has a higher mean loss. These small differences do not support a broad claim that neural forecasting is superior.

\begin{table}[H]\centering\small
\caption{Seed variation: mean $\pm$ sample standard deviation over three runs. This dispersion measures variation across training runs.}\label{tab:seeds}
\begin{tabular}{lrr}\toprule Model & Log loss & Accuracy (\%)\\\midrule
@@SD@@
\bottomrule\end{tabular}\end{table}
\begin{table}[H]\centering\small
\caption{Seed-42 neural log loss minus logistic log loss, before and after calibration. Positive differences favor logistic regression. The paired 95\% bootstrap intervals resample 737 test dates.}
\begin{tabular}{lrr}\toprule Model & Difference & Interval\\\midrule
@@CI@@
\bottomrule\end{tabular}\end{table}
All four intervals include zero. They describe uncertainty across match dates for the seed-42 fits. Table~\ref{tab:seeds} separately shows how the scores vary across training seeds. The GRU had lower mean raw log loss than the MLP (0.9835 versus 0.9857). Because the models also differ in architecture and input features, this comparison cannot isolate the contribution of match order.

\subsection{Draw prediction and calibration}
\begin{table}[H]\centering\small
\caption{Final-test recall by outcome for the predeclared representative runs.}
\begin{tabular}{lrrr}\toprule Model & Home (\%) & Draw (\%) & Away (\%)\\\midrule
@@CLASS@@
\bottomrule\end{tabular}\end{table}
\begin{figure}[H]\centering\includegraphics[width=\linewidth]{confusion.pdf}
\caption{Counts on the final test; color intensity is normalized by the observed class. Poor draw recall is visible despite reasonable overall accuracy.}\end{figure}
Temperature scaling preserves argmax labels and therefore cannot repair draw recall by itself. Mean MLP test log loss improves from 0.9857 to 0.9845 after calibration, while mean GRU loss worsens from 0.9835 to 0.9839. Improving the reserved calibration season does not guarantee improvement under later temporal shifts.

\begin{figure}[H]\centering\includegraphics[width=\linewidth]{calibration.pdf}
\caption{Class-wise reliability on the final test, using ten equal-width probability bins. Bins with fewer than 20 observations are omitted. Deviations from the diagonal show empirical miscalibration; these curves are descriptive, not tuning targets.}\end{figure}
\begin{figure}[H]\centering\includegraphics[width=\linewidth]{roc.pdf}
\caption{One-vs-rest ROC curves and AUROC for representative models. Ranking discrimination does not ensure useful draw classification or calibrated probabilities.}\end{figure}

\subsection{Market comparison and temporal variation}
\begin{table}[H]\centering\small
\caption{Log loss on each exact complete-odds cohort. Neural columns use calibrated seed-42 runs. Closing quotes and pre-closing fields are reported separately.}
\begin{tabular}{lrrrrr}\toprule Market & Matches & Market & Logistic & MLP & GRU\\\midrule
@@MARKET@@
\bottomrule\end{tabular}\end{table}
Bookmaker probabilities are stronger than these historical-feature forecasts. Odds are normalized within one complete bookmaker triplet and are never model inputs. Quote times are not precisely recorded in the source, and closing odds can incorporate later news, so this is a benchmark with an information-timing caveat, not proof of identical-information superiority. We did not evaluate financial returns or construct an odds-input model.

\begin{figure}[H]\centering\includegraphics[width=\linewidth]{slices.pdf}
\caption{Descriptive test-season and league breakdowns. These are within-provider slices, not held-out-league retraining experiments or independent-source validation.}\end{figure}

\subsection{Development ablation and interpretation}
Removing shots and shots-on-target features and their missingness indicators increases the seed-42 MLP development log loss from @@FULLDEV@@ to @@NOSHOT@@. This is one seeded development comparison, not a conclusive estimate of shot-feature value. We did not use this ablation to select a test-specific model.
\begin{figure}[H]\centering\includegraphics[width=.8\linewidth]{importance.pdf}
\caption{Grouped permutation importance on development data for the ordinary seed-42 MLP, with three shuffles and standard-deviation bars. Elo has the largest measured loss increase. Correlated features and unrealistic permuted combinations limit causal interpretation.}\end{figure}

\section{Discussion and limitations}
\textbf{Answer to the main question.} Historical performance supplies useful signal beyond always-home and class-frequency baselines, but model complexity does not reliably improve on logistic regression here. Draws show what the overall accuracy conceals. Of 1,815 draws in the final test, logistic regression correctly classified 15. The seed-42 MLP classified zero correctly and the seed-42 GRU classified one correctly. A model can assign probability to a draw even when it ranks a home or away win higher.

\textbf{Overfitting response.} Classmates asked how a large dataset would protect against overfitting. It does not: repeated teams and shifting seasons reduce the independence and stability of examples. We addressed this with chronological development data, dropout, weight decay, early stopping, three seeds, and a separate calibration period. Learning curves show training loss continuing to fall after validation improvements flatten. Passing leakage checks and a small train-validation gap do not prove universal generalization.

\textbf{Scope and limitations.} The study uses one retrospective source and one final chronological holdout. Domestic fixtures omit cups, European matches, injuries, lineups, and lower-division history. The calibration season overlaps COVID-related disruptions; no COVID-free history rebuild or attendance-based causal analysis was performed. We did not complete XGBoost, learned team embeddings, expanding-fold selection, five excluded-league retrainings, or burn-in sensitivity. These proposal extensions are explicitly deferred. League summaries do not substitute for excluded-league testing, and no Kaggle/UCI merge or external validation is claimed.

\textbf{Practical interpretation.} Accuracy alone hides the difficulty of identifying draws. Future work should evaluate draw-sensitive decision rules and class-weighting tradeoffs on fresh development data, rather than adjusting the present test results. A new evaluation period is needed before making further model-selection claims. A useful future hypothesis is that new information such as lineups, injuries, or player-level data could improve forecasts. This study did not test those inputs or compare their value with deeper architectures.

\section{Conclusion and reproducibility}
This project delivers a reusable, leakage-conscious soccer forecasting study with classical and neural comparisons. Logistic regression remains a strong reference, neural advantages are not established, and market probabilities remain better on the measured cohorts. The strongest lesson is methodological: preserve temporal boundaries, separate information sources, measure uncertainty, and report failure modes alongside headline accuracy.

Code and aggregate evidence are available at the following project-branch URL.
\begin{center}\small\url{https://github.com/eltonbaidoo/EuroSoccerOutcome/tree/feat/project-update}\end{center}
The frozen pre-test protocol is commit \texttt{62c4f99}; \texttt{reports/final/selection.json} and the evaluation receipt link model/input hashes to the final results. Source records, record-level predictions, and weights are not redistributed. Python dependency pins, scripts, tests, and instructions support reproduction after downloading the source data.

The pipeline, evaluation, sequence-padding, calibration, and saved-artifact checks are recorded in \texttt{reports/final/test\_results.txt}.

\begin{thebibliography}{5}\small
\bibitem[Constantinou and Fenton(2012)]{constantinou} Constantinou, A. C., \& Fenton, N. E. (2012). Solving the problem of inadequate scoring rules for assessing probabilistic football forecast models. \emph{Journal of Quantitative Analysis in Sports, 8}(1). \url{https://doi.org/10.1515/1559-0410.1418}
\bibitem[Dixon and Coles(1997)]{dixoncoles} Dixon, M. J., \& Coles, S. G. (1997). Modelling association football scores and inefficiencies in the football betting market. \emph{Journal of the Royal Statistical Society: Series C (Applied Statistics), 46}(2), 265--280. \url{https://doi.org/10.1111/1467-9876.00065}
\bibitem[Guo et al.(2017)]{guo} Guo, C., Pleiss, G., Sun, Y., \& Weinberger, K. Q. (2017). On calibration of modern neural networks. In \emph{Proceedings of the 34th International Conference on Machine Learning} (Vol. 70, pp. 1321--1330). PMLR. \url{https://proceedings.mlr.press/v70/guo17a.html}
\bibitem[Hub\'{a}\v{c}ek et al.(2019)]{hubacek} Hub\'{a}\v{c}ek, O., \v{S}ourek, G., \& \v{Z}elezn\'{y}, F. (2019). Learning to predict soccer results from relational data with gradient boosted trees. \emph{Machine Learning, 108}(1), 29--47. \url{https://doi.org/10.1007/s10994-018-5704-6}
\bibitem[Football-Data(n.d.)]{football} Football-Data. (n.d.). \emph{Historical football results and betting odds data}. Retrieved November 18, 2026, from \url{https://football-data.co.uk/data.php}. Definitions and source caveats: \url{https://football-data.co.uk/notes.txt} and \url{https://football-data.co.uk/italym.php}.
\end{thebibliography}
\clearpage
\section{Overlap statement}
This project was completed jointly by Elton Baidoo and Raymond Owusu-Ansah for CSC 461. It is not part of either author's thesis research and does not overlap with a project submitted for another course by either author.

\section{Reflection}
\subsection*{Feedback received}
During our small-group progress discussion, classmates asked how we would detect and handle overfitting given the large Football-Data dataset. This question prompted us to examine whether our evaluation could distinguish fitting historical matches from generalizing to later seasons. Repeated teams and changing playing conditions mean that a large match count alone does not guarantee generalization.

\subsection*{How we responded}
We used chronological training, development, calibration, and test periods, with features built from strictly earlier match dates and preprocessing fitted on training data. Our neural experiments used dropout, weight decay, and early stopping on development log loss. We restored the best checkpoints and compared three random seeds. The learning curves showed training loss continuing to decrease after development performance stopped improving, reinforcing the need for early stopping.

We froze model choices before evaluating the final test and reported uncertainty alongside overall and class-wise metrics. Logistic regression achieved 53.32\% test accuracy, compared with three-seed means of 52.81\% for the MLP and 52.94\% for the GRU. These results did not establish a clear neural advantage. Weak draw recall also showed why overall accuracy was insufficient to judge prediction quality.

\subsection*{Feedback we gave}
We advised a classmate to review and clean her dataset after she presented weak model-comparison results. We suggested investigating data quality before drawing conclusions about the models. We did not observe a follow-up evaluation, so we cannot claim that further cleaning improved her results. Any changes would need to be compared with her original evaluation using a consistent procedure.

\subsection*{What we learned}
The discussion reinforced the need to separate dataset size from evidence of generalization. We learned to inspect training and validation behavior, preserve temporal boundaries, and report class-specific failures. Giving feedback also reminded us that both data-cleaning decisions and model changes need measured comparisons. A simpler model remaining competitive is a meaningful finding when the evaluation is fair and the limitations are explicit.
\end{document}
'''
    # Fill every @@PLACEHOLDER@@ and make sure none are left (and no em dashes).
    tokens={'DEV':'\n'.join(dev),'MAIN':table(rows,['accuracy','macro_f1','log_loss','brier','rps']),'SD':'\n'.join(sdrows),'CI':'\n'.join(crows),'CLASS':'\n'.join(perclass),'MARKET':'\n'.join(marketrows),'FULLDEV':f"{read(mlp)['development']['log_loss']:.4f}",'NOSHOT':f"{read('mlp_no_shots_42')['development']['log_loss']:.4f}"}
    for key,value in tokens.items():tex=tex.replace('@@'+key+'@@',value)
    assert '@@' not in tex and '\u2014' not in tex
    out=ROOT/'output/latex';out.mkdir(parents=True,exist_ok=True)
    source=out/'CSC461_Final_Report.tex';source.write_text(tex);compile_tex(source)
    # ---- Slide template (beamer) ----
    slides=r'''\documentclass[aspectratio=169,10pt]{beamer}
\usetheme{Madrid}\usecolortheme{seahorse}\setbeamertemplate{navigation symbols}{}
\usepackage{booktabs}\graphicspath{{reports/final/figures/}}
\title{Predicting Soccer Match Outcomes}\subtitle{Neural networks versus historical baselines}
\author{Elton Baidoo \and Raymond Owusu-Ansah}\date{CSC 461 \quad November 29, 2026}
\begin{document}
\begin{frame}\titlepage\end{frame}
\begin{frame}{Question and information boundary}
\begin{itemize}\item Predict home win, draw, or away win before kickoff.
\item Do MLP and GRU models improve on logistic regression?
\item Five leagues, 20 seasons, 36,263 eligible matches.
\item Prior-date histories only; training-only preprocessing; odds separate.
\end{itemize}\end{frame}
\begin{frame}{Data: Football-Data, 2005/06 to 2024/25}
\begin{columns}[T]\begin{column}{.48\textwidth}\small
\begin{tabular}{lr}\toprule League & Matches\\\midrule
England (Premier League) & 7,600\\Spain (La Liga) & 7,600\\Italy (Serie A) & 7,594\\France (Ligue 1) & 7,350\\Germany (Bundesliga) & 6,119\\\midrule Total eligible & 36,263\\\bottomrule\end{tabular}
\end{column}\begin{column}{.48\textwidth}\small
\textbf{Outcome mix (all eligible matches)}
\begin{itemize}\item Home win 45.2\%, draw 25.6\%, away win 29.2\%.
\item Imbalanced classes: draws are hardest.
\end{itemize}
\textbf{Inputs}
\begin{itemize}\item 130 engineered pre-match features: 5/10-match form, goals, shots, venue form, Elo, rest, season stage.
\item Plus 130 missingness flags (260 inputs).
\item GRU: each team's last 10 matches as a sequence.
\item Odds kept out of inputs; used only as a benchmark.
\end{itemize}\end{column}\end{columns}\end{frame}
\begin{frame}{Chronological experiment}
\begin{tabular}{lll}\toprule Training & 2005/06 to 2017/18 & 23,733\\Development & 2018/19 to 2019/20 & 3,551\\Calibration & 2020/21 & 1,826\\Final test & 2021/22 to 2024/25 & 7,153\\\bottomrule\end{tabular}
\vspace{1em}\begin{itemize}\item Three neural seeds; early stopping and regularization.
\item Model selection frozen before final scoring.
\item Primary metric: log loss. Accuracy and class-wise metrics supplement it.
\end{itemize}\end{frame}
\begin{frame}{Two neural representations}\centering\includegraphics[width=\linewidth]{architecture.pdf}
\begin{itemize}\item MLP: 260 inputs, hidden layers 128/64, dropout 0.2.
\item GRU: shared 32-unit encoder; masks exclude padding and track missing values.
\item Weighted MLP loss lost on development log loss and was not selected.
\end{itemize}\end{frame}
\begin{frame}{Overfitting: size is not protection}\centering\includegraphics[width=\linewidth,height=.68\textheight,keepaspectratio]{learning_curves.pdf}
\small Dashed: training. Solid: development. Restore the best checkpoint, not the last epoch.
\end{frame}
\begin{frame}{Final results: no clear neural advantage}
\centering\small\begin{tabular}{lrrr}\toprule Model & Accuracy (\%) & Log loss & Macro F1\\\midrule
Always home & 43.42 & N/A & 0.202\\Logistic & 53.32 & 0.9839 & 0.401\\MLP, three-seed mean & 52.81 & 0.9857 & 0.391\\GRU, three-seed mean & 52.94 & 0.9835 & 0.394\\\bottomrule\end{tabular}
\vspace{1em}\begin{itemize}\item Representative neural-versus-logistic uncertainty intervals include zero.
\item Bet365 and Pinnacle probability log losses: 0.9689 and 0.9660 on their common cohorts.
\item Quote timing differs; market comparison is not an identical-information test.
\end{itemize}\end{frame}
\begin{frame}{Draws remain the main failure mode}\centering\includegraphics[width=\linewidth]{confusion.pdf}
\small Temperature scaling preserves argmax labels, so it cannot fix draw recall by itself.
\end{frame}
\begin{frame}{Calibration helps inconsistently}\centering\includegraphics[width=\linewidth]{calibration.pdf}
\small Mean MLP log loss improves after scaling; mean GRU loss slightly worsens on later seasons.
\end{frame}
\begin{frame}{What we learned and what remains}
\begin{itemize}\item Historical signal beats trivial baselines; complexity alone does not beat logistic regression.
\item Future hypothesis: evaluate new information (lineups, injuries); its benefit was not tested here.
\item Strongest measured development permutation effect: Elo features.
\item Retrospective source, incomplete histories, source-definition changes, and weak draw recall limit conclusions.
\item Deferred: XGBoost, embeddings, excluded-league retraining, and COVID-history sensitivity.
\item Code and aggregate evidence: \url{https://github.com/eltonbaidoo/EuroSoccerOutcome}.
\end{itemize}\end{frame}
\begin{frame}{References and questions}\small
Dixon, M. J., \& Coles, S. G. (1997). Modelling association football scores and inefficiencies in the football betting market. \emph{JRSS C, 46}(2), 265--280.\\[1em]
Guo, C., Pleiss, G., Sun, Y., \& Weinberger, K. Q. (2017). On calibration of modern neural networks. \emph{PMLR, 70}, 1321--1330.\\[1em]
Football-Data. Historical football results and betting odds data. \url{https://football-data.co.uk/data.php}.
\end{frame}\end{document}
'''
    source=out/'CSC461_Final_Presentation.tex';source.write_text(slides);compile_tex(source)
    print('Built final report and presentation PDFs.')
if __name__=='__main__':main()
