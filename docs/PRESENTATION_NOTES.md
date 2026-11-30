# Presentation guide and Q&A

Elton Baidoo and Raymond Owusu-Ansah. Use the generated eleven-slide PDF for a roughly 7-9 minute presentation, adjusting to the instructor's assigned duration. Decide speaking responsibilities yourselves; no individual contribution is inferred.

1. Title, 15 seconds: introduce the question and both authors.
2. Question, 45 seconds: three outcomes; historical inputs; odds are separate.
3. Data, 45 seconds: five leagues, 20 seasons, 36,263 matches. Outcome mix is 45% home, 26% draw, 29% away, so draws are the hardest class. 130 engineered features plus missingness flags; odds are only a benchmark.
4. Evaluation, 60 seconds: explain training, development, calibration and final test. Earlier test games may inform later histories; model parameters never update.
5. Models, 60 seconds: MLP uses summaries; GRU reads ordered histories. Padding is not a played match.
6. Overfitting, 60 seconds: point to validation flattening while training improves. This directly answers classroom feedback. Best checkpoints, dropout and weight decay reduce risk without guaranteeing generalization.
7. Results, 75 seconds: logistic accuracy 53.32%, MLP mean 52.81%, GRU mean 52.94%. Small log-loss differences do not establish a neural advantage. Bookmaker probabilities perform better with a timing caveat.
8. Draws, 45 seconds: among 1,815 test draws, logistic finds 15, seed-42 MLP finds none, and seed-42 GRU finds one. Argmax accuracy can hide class failures.
9. Calibration, 45 seconds: temperatures use 2020/21 only. MLP mean test log loss improves, GRU mean slightly worsens. Calibration does not change predicted classes.
10. Takeaways, 60 seconds: simpler models are competitive; the implication is that better information (lineups, injuries) likely matters more than deeper models; Elo is useful in the tested development permutation analysis; explain incomplete proposal extensions without claiming them done.
11. References and questions: cited methods support the context, not a same-dataset reproduction of their results.

## Likely questions

**Did the large dataset prevent overfitting?** No. Teams recur across rows and seasons shift. Training curves, chronological development data, regularization and early stopping provide evidence and controls, not immunity.

**Why did you not select a better test seed?** Seed 42 was fixed for representative figures before scoring; all three seeds are reported. Choosing a test winner would leak test information into selection.

**Why not use odds as inputs?** The primary question concerns historical performance information. Odds reflect a different information source and are separate benchmarks with quote-time limitations.

**Why are draws so poorly classified?** A draw often has substantial probability without being the largest of the three probabilities. Weighted loss improved development draw recall but worsened the predeclared probability objective. We did not tune decision thresholds using test outcomes.

**Did GRU outperform MLP?** Its average uncalibrated test loss was lower, but the architectures differ in more than sequence order, and this single-source experiment does not isolate a universal sequence benefit.

**Do confidence intervals prove equivalence?** No. The representative neural-versus-logistic intervals include zero, indicating insufficient evidence for a clear difference under this bootstrap. Date blocks still omit some serial dependence.

**What is incomplete from the proposal?** XGBoost, team embeddings, expanding folds, excluded-league retraining, burn-in sensitivity and COVID-history rebuilding. The completed paper addresses the core neural/classical question and discloses these limits.

**Can we bet profitably using this?** No profitability experiment was performed. Probability scoring does not establish profitable trading after margins, timing or costs.

**What does “calibrated” mean?** A scalar temperature is fitted on the reserved season. This is the name of the procedure, not a guarantee that the forecasts are perfectly calibrated on later data.
