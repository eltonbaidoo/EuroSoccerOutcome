# Project reflection

**Project:** Predicting Soccer Match Outcomes with Neural Networks  
**Authors:** Elton Baidoo and Raymond Owusu-Ansah  
**Course:** CSC 461

## Feedback received

During our small-group progress discussion, classmates asked how we would detect and handle overfitting given the large Football-Data dataset. This was a useful question because a large number of matches does not automatically make a model generalize. The same teams appear repeatedly, and team strength and playing conditions change across seasons.

## How we responded

We used chronological training, development, calibration and test periods. Features use only matches from earlier dates, and preprocessing is fitted on training data. For the neural models, we used dropout, weight decay and early stopping on development log loss. We restored the best checkpoint and compared three random seeds rather than relying on one run.

The learning curves showed training loss continuing to decrease after development performance stopped improving. This reinforced the need for early stopping. We froze our choices before final-test evaluation and reported uncertainty rather than assuming a small performance difference was meaningful. Logistic regression achieved 53.32% test accuracy, while MLP and GRU accuracy averaged 52.81% and 52.94% across three seeds. These results did not establish a clear neural advantage. The controls reduce overfitting risk, but they do not prove that overfitting or temporal distribution changes are absent.

## Feedback we gave

We advised a classmate to review and clean her dataset after she presented weak model-comparison results. Our suggestion was to investigate data quality before drawing conclusions about the models. We did not observe a follow-up evaluation, so we cannot claim that further cleaning improved her results. Any changes would need to be compared against her original evaluation using a consistent procedure.

## What we learned

The discussion helped us separate dataset size from evidence of generalization. We learned to inspect training and validation behavior, preserve temporal boundaries, and report class-specific failures alongside overall accuracy. Our models still struggled to identify draws, which accuracy alone would have hidden.

Giving feedback also reminded us that data cleaning is a hypothesis about how to improve a project, not a guaranteed solution. Both cleaning decisions and model changes need measured comparisons. A simpler model remaining competitive is a useful finding when the evaluation is fair and the limitations are explicit.

## Assignment alignment

The supplied progress-update template explicitly requires a reflection after the presentation, worth five points. It asks for feedback received, changes in response, and feedback given to others. This file covers those three items using the classroom experience reported by the authors.

The supplied final-report/presentation rubric does not list a separate feedback section for the final report. It separately assesses discussion, presentation Q&A and attendance at others' presentations on December 1 and December 8. This reflection does not claim that those attendance requirements have been completed. Any additional instructor instructions may specify where this file should be submitted.
