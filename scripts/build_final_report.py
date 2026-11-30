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
We investigate whether neural networks predict soccer match outcomes more effectively than simpler models using information from previous matches. We prepare 36,263 eligible matches from five European leagues, covering the 2005/06 to 2024/25 seasons. Each forecast assigns probabilities to a home win, a draw, and an away win. Features use earlier match dates, and all preprocessing is fitted on the training period. We compare logistic regression, an Elo-based classifier, a multilayer perceptron (MLP), and a gated recurrent unit (GRU) network. On 7,153 final-test matches, logistic regression achieves 53.32\% accuracy and a log loss of 0.9839. Across three training seeds, the MLP and GRU achieve mean accuracies of 52.81\% and 52.94\%, with mean uncalibrated log losses of 0.9857 and 0.9835. The paired uncertainty intervals for the representative neural models span zero when compared with logistic regression. Draw prediction remains a major weakness. Bookmaker probabilities, evaluated separately from model inputs, achieve lower log loss on the same eligible comparison matches. These findings show that historical match records provide useful predictive information, while the added complexity of the tested neural models produces limited improvement.
\end{abstract}
\section{Motivation and research questions}
Soccer results are uncertain even when one team appears stronger. A single goal can change the result, and team performance can change across seasons. This makes soccer a useful setting for studying whether machine-learning models can turn historical information into reliable forecasts. Our motivation is to measure how much we can predict from past matches and whether the extra complexity of a neural network improves those predictions.

The task is multiclass classification with three possible outcomes: home win (H), draw (D), and away win (A). For each match, the model returns probabilities $(p_H,p_D,p_A)$ that sum to one. A forecast such as $(0.50,0.30,0.20)$ favors the home team while still assigning substantial probability to a draw. We evaluate these probabilities as well as the single outcome selected by choosing the largest probability. Inputs include recent form, past goals and shots, team-strength ratings, and rest between recorded matches.


We investigate three questions. First, do the MLP and GRU improve on logistic regression and other simple baselines? Second, how does a GRU that processes a team's last ten matches compare with an MLP that uses numerical summaries of past performance? Third, how do our forecasts compare with probabilities derived from bookmaker odds? Answering these questions requires testing on later matches and keeping each forecast's inputs within the information available before its match date.

\section{Introduction and related work}
Statistical football forecasting provides a foundation for this project. \citet{dixoncoles} developed a Poisson-regression approach to modeling soccer scores. Their study motivates the use of structured statistical models as a reference for more flexible approaches. Our experiments compare models trained on the same five-league dataset and chronological splits. Differences in data and evaluation prevent a direct numerical comparison with their published results.

Earlier machine-learning work also shows the importance of strong baselines. \citet{hubacek} won the 2017 Soccer Prediction Challenge using gradient-boosted trees with engineered team-strength features. Their feature-based model outperformed their relational approach. This result motivates our comparison between neural models and simpler models built from historical features. For probability evaluation, \citet{constantinou} advocated the ranked probability score (RPS), which accounts for the ordering of home win, draw, and away win. We include RPS alongside log loss, Brier score, and classification metrics.

Probability calibration concerns whether predicted chances agree with observed frequencies. For example, among many events assigned a 30\% probability, a calibrated model should observe the event about 30\% of the time. \citet{guo} showed that temperature scaling can improve neural probability estimates. We apply this method using a season reserved for calibration and measure its performance on later seasons.

\section{Data description}
We use 100 league-season CSV files from Football-Data for England (E0), Germany (D1), Italy (I1), Spain (SP1), and France (F1), spanning 2005/06 through 2024/25 \citep{football}. After removing eight blank rows, the cleaned archive contains 36,271 matches. We exclude eight ambiguous fixtures from both prediction targets and team histories. Four were documented resumed matches, and four lacked half-time scores. This conservative rule leaves 36,263 eligible matches. We also mark one inconsistent shots/shots-on-target pair as missing.

Data availability varies across leagues and seasons. Missingness flags tell the models when a statistic was unavailable. The provider also identifies a change in Serie A shot definitions beginning in 2018/19, which may affect comparisons over time. We retain raw files, checksums, exclusions, and data-quality summaries locally. Our source review did not establish a permissive redistribution license, so the shared repository contains code and aggregate findings.

We construct 130 numerical features from earlier matches. These include form over five and ten matches, goals scored and conceded, points earned, shots, shots on target, home/away summaries, Elo ratings, rest, and season stage. A corresponding missingness flag for each feature produces 260 inputs for logistic regression and the MLP. Elo summarizes team strength through a running rating, initialized at 1500 with update factor $K=20$, home offset 60, and annual retention 0.75. Rest is measured from the last retained domestic top-flight match.


To prevent data leakage, every match used in a feature history must have an earlier calendar date than the match being predicted. Same-day results are withheld. We estimate imputation values and scaling parameters using the training period only, then apply them to later periods. Table~\ref{tab:partitions} gives the four chronological partitions. Development data guide training choices, calibration data fit probability scaling, and final-test data measure performance after those choices are fixed.

\begin{table}[H]\centering\small
\caption{Chronological partitions and their roles.}\label{tab:partitions}
\begin{tabular}{llrl}\toprule
Cohort & Seasons & Matches & Use\\\midrule
Training & 2005/06 to 2017/18 & 23,733 & Fit preprocessing and weights\\
Development & 2018/19 to 2019/20 & 3,551 & Selection and early stopping\\
Calibration & 2020/21 & 1,826 & Scalar temperatures only\\
Final test & 2021/22 to 2024/25 & 7,153 & Frozen final comparison\\\bottomrule
\end{tabular}\end{table}
We evaluate one match at a time using the history available before that date. As the test period advances, an earlier test match can become part of a later match's history. Model weights remain fixed throughout this process. Because the source files are retrospective, we cannot fully verify when every corrected statistic originally became available. The register of resumed fixtures may also omit historical exceptions.

\section{Methods}
\textbf{Baseline models.} Always predicting a home win gives a simple accuracy reference. A second baseline assigns probabilities from training outcome frequencies, adding one to each class count before normalization. Logistic regression learns a relationship between all 260 inputs and the three outcome probabilities. It uses L2 regularization with $C=1$, the L-BFGS solver, tolerance $10^{-4}$, and a maximum of 2,000 iterations. The Elo-only baseline fits the same type of classifier using home Elo, away Elo, and their difference.

\textbf{Multilayer perceptron.} The MLP learns nonlinear relationships among the 260 summary inputs. Its two hidden layers contain 128 and 64 units, with ReLU activations and dropout of 0.2. The final layer produces three scores that are converted into outcome probabilities. We compare ordinary cross-entropy training with a weighted version that gives more weight to less frequent training classes. Both use Adam with learning rate 0.001, weight decay $10^{-4}$, batch size 256, and a maximum of 100 epochs. Training stops after ten epochs without sufficient improvement in unweighted development log loss, and we restore the best checkpoint. This implementation uses neither batch normalization nor team embeddings.

\textbf{Gated recurrent unit.} The GRU processes each team's ten most recent matches in chronological order. Each match contains ten scaled measurements and ten flags indicating which measurements were observed. A shared 32-unit encoder produces a representation for each team. Sequence lengths exclude padding, and teams with no history receive a zero representation. We combine the two team representations with five summary values: home and away Elo, home and away rest, and season day. A 64-unit ReLU layer, dropout of 0.2, and an output layer produce the three scores. Training uses ordinary cross-entropy and the same optimization and early-stopping settings as the MLP.

\begin{figure}[H]\centering\includegraphics[width=\linewidth]{architecture.pdf}
\caption{Two tested neural representations under the same chronological information contract. GRU inputs also include five scalar summaries. Odds enter neither path.}\end{figure}

\textbf{Model selection and calibration.} We train each primary neural configuration with random seeds 42, 123, and 2026 to measure variation between runs. We choose the MLP loss variant using average development log loss, then record the selected models and freeze the evaluation protocol. Seed 42 is selected in advance for representative figures and paired comparisons. Temperature scaling divides each model's output scores by a positive fitted value before converting them to probabilities. We fit that value using only 2020/21, within bounds $e^{-3}$ and $e^3$. A value of one is retained if optimization fails or does not improve calibration loss. We report performance before and after scaling.

\textbf{Evaluation metrics.} Our primary metric is log loss, which penalizes assigning low probability to the outcome that occurs. Lower values indicate better probability forecasts. We also report accuracy, macro F1, and recall for each class. Recall measures the fraction of actual outcomes of a class that the model correctly identifies. Macro F1 gives each of the three classes equal weight. Brier score sums squared probability errors over the classes. RPS averages squared cumulative probability errors at the H and H-or-D cutoffs. Both are lower when forecasts are better. One-vs-rest AUROC measures how well each class's probabilities rank its outcomes above other outcomes. Probability scores are omitted for the hard-label always-home baseline.


\textbf{Uncertainty.} We estimate uncertainty in paired log-loss differences by resampling whole match dates 1,000 times with a fixed seed. Each resample retains both models' predictions for the same matches. The resulting 95\% intervals describe variation across dates for the fitted models. Matches involving the same team can remain dependent across dates, and this procedure does not include all uncertainty from model selection. We report variation across training seeds separately.

\section{Experiments and analysis}
\subsection{Development decisions}
\begin{table}[H]\centering\small
\caption{Development means across three seeds. Draw recall is measured under argmax classification.}
\begin{tabular}{lrr}\toprule Model & Log loss & Draw recall (\%)\\\midrule
@@DEV@@
\bottomrule\end{tabular}\end{table}
The ordinary MLP achieved lower average development log loss than the weighted version, so we selected ordinary training for the final comparison. Weighted training increased draw recall but worsened the probability metric used for selection. The best ordinary MLP checkpoints occurred at epochs 6, 4, and 6 for the three seeds. The GRU checkpoints occurred at epochs 6, 4, and 7. Continuing until the maximum epoch count would have retained models with worse development performance.

\begin{figure}[H]\centering\includegraphics[width=\linewidth]{learning_curves.pdf}
\caption{Training (dashed) and development (solid) unweighted loss. Dots mark restored checkpoints. Training loss is computed in evaluation mode with dropout disabled.}\end{figure}

\subsection{Frozen final comparison}
\begin{table}[H]\centering\small
\caption{All 7,153 final-test matches. Neural rows are means across three seeds, not ensembles. Lower log loss, Brier, and RPS are better.}
\begin{tabular}{lrrrrr}\toprule
Model & Accuracy (\%) & Macro F1 & Log loss & Brier & RPS\\\midrule
@@MAIN@@
\bottomrule\end{tabular}\end{table}
Logistic regression achieved 53.32\% test accuracy, an improvement of 9.90 percentage points over always predicting a home win. MLP and GRU accuracy averaged 52.81\% and 52.94\% across three seeds. On log loss, the uncalibrated GRU mean was slightly lower than logistic regression, while the MLP mean was higher. These differences are small, so we examine uncertainty before drawing conclusions about model superiority.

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
All four paired intervals include zero. Under this date-resampling procedure, the representative neural fits do not show a clear log-loss improvement over logistic regression. Table~\ref{tab:seeds} gives the separate variation across training seeds. The GRU's mean raw log loss was lower than the MLP's, at 0.9835 versus 0.9857. However, their architecture and input features differ as well as their treatment of match order, limiting what this comparison tells us about the value of sequences alone.

\subsection{Draw prediction and calibration}
\begin{table}[H]\centering\small
\caption{Final-test recall by outcome for the predeclared representative runs.}
\begin{tabular}{lrrr}\toprule Model & Home (\%) & Draw (\%) & Away (\%)\\\midrule
@@CLASS@@
\bottomrule\end{tabular}\end{table}
\begin{figure}[H]\centering\includegraphics[width=\linewidth]{confusion.pdf}
\caption{Counts on the final test; color intensity is normalized by the observed class. Poor draw recall is visible despite reasonable overall accuracy.}\end{figure}
The confusion matrices show that draws are rarely selected as the most likely outcome. Temperature scaling changes the probability values but preserves their ranking within each match, so it leaves the predicted class unchanged. Across three seeds, scaling improved MLP test log loss from 0.9857 to 0.9845. GRU mean loss rose from 0.9835 to 0.9839. A calibration method fitted successfully on one season can therefore perform differently on later seasons.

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
Bookmaker probabilities achieved lower log loss than the historical-feature models on the comparison matches. We convert decimal odds to probabilities by taking their reciprocals and normalizing each complete home/draw/away triplet. Each comparison uses exactly the same matches for the bookmaker and models. Pre-closing and closing prices are reported separately because closing prices may include later news. The source does not give precise quote timestamps, which limits claims about equal information availability. Our evaluation measures forecast quality and does not measure betting returns.

\begin{figure}[H]\centering\includegraphics[width=\linewidth]{slices.pdf}
\caption{Descriptive test-season and league breakdowns. These are within-provider slices, not held-out-league retraining experiments or independent-source validation.}\end{figure}

\subsection{Development ablation and interpretation}
To examine the role of shot statistics, we trained a seed-42 MLP after removing shots, shots on target, and their missingness indicators. Development log loss increased from @@FULLDEV@@ to @@NOSHOT@@. This single-run comparison suggests that those inputs helped under the tested configuration, although more runs would be needed to estimate the effect reliably. We also shuffled feature groups on the development data and measured the increase in loss. Elo produced the largest increase among the groups tested.
\begin{figure}[H]\centering\includegraphics[width=.8\linewidth]{importance.pdf}
\caption{Grouped permutation importance on development data for the ordinary seed-42 MLP, with three shuffles and standard-deviation bars. Elo has the largest measured loss increase. Correlated features and unrealistic permuted combinations limit causal interpretation.}\end{figure}

\section{Discussion and limitations}
\textbf{What the comparison shows.} Historical match information improves predictions relative to trivial baselines. Logistic regression remains competitive with both neural models, and the results provide limited evidence that added complexity helps with these inputs. The GRU's small average log-loss advantage is insufficient to establish a general benefit for sequence modeling under the available comparisons.

\textbf{Why draw prediction matters.} Of 1,815 draws in the final test, logistic regression correctly classified 15, the seed-42 MLP classified zero, and the seed-42 GRU classified one. Each model still assigns some probability to a draw, but home or away wins usually receive a higher probability. This explains how a model can exceed 50\% overall accuracy while identifying almost none of the draws. Evaluating both probability quality and class-wise recall makes this failure visible.

\textbf{Limits of the evidence.} Our study uses one retrospective data provider and one final chronological holdout. Domestic league histories omit cups, European matches, injuries, lineups, and lower-division play. The calibration period overlaps COVID-related disruptions. We did not rebuild histories to remove those seasons or perform an attendance-based analysis. XGBoost, team embeddings, expanding development folds, excluded-league retraining, and burn-in sensitivity remain unfinished proposal extensions. Results broken down by league describe performance within this dataset, while generalization to an independent source remains untested.

\textbf{Next research questions.} The poor draw recall motivates testing decision rules and training objectives that place greater emphasis on draws. The development weighting experiment shows that this can involve a tradeoff with probability quality. Further choices should use fresh development data and a new evaluation period. Adding lineup, injury, or player-level information is another hypothesis to test. The present experiments do not establish how much those inputs would help.

\section{Conclusion and reproducibility}
We built a reproducible study of soccer outcome prediction using chronological data and strictly earlier match histories. The results show that logistic regression is a strong reference for this feature set. MLP and GRU models achieve similar overall performance, while draw recall remains weak and bookmaker probabilities achieve better log loss on the measured cohorts. The project demonstrates why forecasts should be assessed using temporal holdouts, probability scores, class-wise results, and uncertainty estimates together.

Code and aggregate evidence are available at the following project-branch URL.
\begin{center}\small\url{https://github.com/eltonbaidoo/EuroSoccerOutcome/tree/feat/project-update}\end{center}
We froze the evaluation protocol at commit \texttt{62c4f99}. The selection manifest and evaluation receipt record the input and model hashes associated with the results. The repository includes scripts, dependency versions, tests, aggregate results, and a notebook covering the workflow. Raw records, record-level predictions, and weights are retained locally. Reproduction instructions explain how to acquire the source data and rerun the fixed experiment.

All 27 checks passed in the local data-backed run. They cover temporal histories, training-only preprocessing, sequence padding, calibration, checkpoint selection, and independent verification of saved prediction metrics. The recorded output is available in \texttt{reports/final/test\_results.txt}.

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
During the small-group progress discussion, classmates asked how we would detect and address overfitting despite having a large dataset. Their question made us focus on the evidence needed to show that a model could predict later matches. The same teams appear repeatedly, and their performance changes over time, so the number of records alone is an incomplete measure of how much independent information the model receives.

\subsection*{How we responded}
We addressed this concern through chronological splits, training-only preprocessing, dropout, weight decay, and early stopping. We compared three training seeds and restored the best development checkpoint for each run. The learning curves showed training loss continuing to fall after development performance stopped improving. This helped us explain why training for longer can produce a worse forecast.

We fixed our model choices before final-test evaluation and reported uncertainty alongside accuracy and class-wise metrics. Logistic regression achieved 53.32\% accuracy, compared with three-seed averages of 52.81\% for the MLP and 52.94\% for the GRU. Accepting this outcome required us to judge the models by their measured performance. The weak draw recall also made us look beyond overall accuracy.

\subsection*{Feedback we gave}
We suggested that a classmate review and clean her dataset after she presented weak model-comparison results. Our feedback was to investigate the quality of the inputs before deciding that the models were the main problem. We did not observe a later evaluation of her changes. Any improvement would need to be measured using a consistent comparison with her original results.

\subsection*{What we learned}
We learned that a convincing prediction study depends on careful evaluation as much as model choice. The classroom feedback led us to examine training behavior, temporal boundaries, uncertainty, and failures for individual classes. Giving feedback reinforced the same principle for data cleaning. A proposed change needs a measured comparison before we can say it helped. Our final results also showed that a simpler model remaining competitive is a meaningful answer to the research question.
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
