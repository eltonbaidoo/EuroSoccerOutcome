# Source usage, provenance and references

Reviewed November 18, 2026. This records the provider's published policy and the choices made for this course project; it does not assign a new license to third-party data.

## Usage review

Football-Data's contact page describes the free CSVs as intended for private individuals' personal use and academic research, and permits manual or light automated downloading, capped at twice weekly. Its data page discourages commercial/data-training products using bots or scraping. We interpreted this CSC 461 individual research project as academic research, retrieved a single cached historical snapshot using 20 sequential seasonal archives, and provided an offline rebuild. No commercial service, recurring scraper or public dataset upload was created.

No standard permissive license, such as CC0 or CC BY, was found on the pages reviewed. Free access does not establish unrestricted redistribution rights. Do not attach an open-data license to the downloaded records. Share code and aggregate findings publicly; keep source/row-level derivatives within the academic project unless additional reuse permission is established. Review the live policy again before a new use.

Raw archives were supplied by Football-Data and include other divisions; only E0, D1, I1, SP1 and F1 are extracted and modeled. The source acknowledges external result/statistics/odds providers. Preserve that attribution through Football-Data's notes. The separate live-score service has its own terms and was not used.

## Source evidence

- Football-Data. (n.d.). *Contacting Football-Data: Fair data usage policy*. Retrieved November 18, 2026, from https://football-data.co.uk/contact.php
- Football-Data. (n.d.). *Historical football results and betting odds data*. Retrieved November 18, 2026, from https://football-data.co.uk/data.php
- Football-Data. (n.d.). *Data files: All countries*. Retrieved November 18, 2026, from https://football-data.co.uk/downloadm.php
- Football-Data. (n.d.). *Notes for Football Data*. Retrieved November 18, 2026, from https://football-data.co.uk/notes.txt
- Football-Data. (n.d.). *Italy football results and betting odds*. Retrieved November 18, 2026, from https://football-data.co.uk/italym.php

The Italy page warns that Serie A shot counts from 2018/19 are inconsistent with earlier seasons, apparently because of blocked-shot inclusion. The notes distinguish pre-closing odds from closing fields with the extra C marker. The data page dates broad opening/closing coverage to 2019/20 and Pinnacle closing 1X2 coverage to 2012/13. Actual completeness is measured in `reports/odds_coverage.csv`, rather than assumed.

## Proposal alignment

*CSC 461 Final Project Proposal: Predicting Soccer Match Outcomes with Neural Networks* (user-supplied PDF, `Soccer_Match_Outcome_Proposal-2.pdf`, no author/date stated in the document). Pages 1-3 supply the purpose, data scope, features, split periods, model set, evaluation metrics and external-validation ambitions. The original proposal remains a local reference and is not redistributed in this repository. No course submission or professor approval was performed.

## Manually reviewed temporal exceptions

These four source records use the date on which a previously started fixture continued. Treating them as ordinary new kickoffs could use information after their original kickoff. The pipeline conservatively excludes them from both model targets and history instead of fabricating a historical feature snapshot.

| Source fixture | Source date | Evidence |
|---|---|---|
| Roma-Sampdoria, 2008/09 | 2009-01-14 | UEFA. (2009, January 14). *Roma resume Serie A advance*. https://www.uefa.com/news-media/news/01d5-0f85a6a55612-6bf3058a8538-1000--roma-resume-serie-a-advance/ |
| Catania-Roma, 2011/12 | 2012-02-08 | Lega Serie A. (2012, February 3). *Comunicato ufficiale n. 142: Variazione prosecuzione gara Catania-Roma*. https://img.legaseriea.it/vimages/16fdc2e878411e67/cu_142.pdf |
| Udinese-Roma, 2023/24 | 2024-04-25 | Udinese Calcio. (2024, April 19). *Date confirmed for resumption of Udinese v Roma*. https://www.udinese.it/news/squad/date-confirmed-for-resumption-of-udinese-v-roma |
| Fiorentina-Inter, 2024/25 | 2025-02-06 | FC Internazionale Milano. (2025). *Fiorentina vs. Inter, the complete guide*. https://www.inter.it/en/news/fiorentina-inter-complete-guide-serie-a-2024-25 |

Separately, four rows lack half-time scores and are excluded by a general ambiguity rule: Cagliari-Roma (2012-09-23), Sassuolo-Pescara (2016-08-28), Bastia-Lyon (2017-04-16), and Union Berlin-Bochum (2024-12-14). The pipeline does not need to infer a result-availability date for those fixtures. This is a conservative eligibility decision, not a claim that missing half-time data always implies an administrative result.

No Kaggle data were downloaded or licensed in this delivery. The Kaggle European Soccer Database remains a stretch milestone requiring separate terms review, identity matching and overlap detection.
