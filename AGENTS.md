# Agent collaboration guide

## Start small

Read this file and `docs/STATUS.md` first. Read only the files relevant to the assigned task. `docs/PROJECT_PLAN.md` gives the methodology; `docs/RUBRIC_ALIGNMENT.md` maps deliverables to grading. Do not reload all docs, raw data, notebooks or past chats on each turn. Repository state is authoritative; verify the branch and working tree before editing.

## Token and compute discipline

- Default to one agent for a small task. Use multiple agents only when the user explicitly requests delegation for that task; this file does not itself authorize spawning agents.
- When delegation is authorized, give each agent one bounded task, exact file ownership, acceptance criteria and a short output limit. Use at most two workers unless asked otherwise.
- Send paths, key facts and a focused question instead of whole documents. Search first; read relevant sections. Summarize large outputs locally and return counts or actionable errors.
- Do not repeat passed tests or reread unchanged sources without a reason. Do not launch training, broad hyperparameter searches or repeat downloads just to explore.
- Keep progress updates brief. End with changed files, relevant verification, unresolved decisions and the next step. Record durable handoffs in `docs/STATUS.md`, not long chat transcripts.

## Ownership and review

One coordinator owns scope and integration. Humans choose research priorities; agents implement bounded tasks and explain evidence. If parallel work is requested, assign disjoint files or separate Git worktrees. Never have two agents edit the same file simultaneously. Do not revert another contributor's work. Report collisions to the coordinator.

Use a short task branch and a focused PR for ordinary collaboration. A direct commit/push is appropriate when explicitly requested by the user. Never force-push or change repository visibility without authorization. Do not add co-author trailers. Read `CONTRIBUTING.md` for the human workflow.

## Scientific invariants

- Labels: H=0, D=1, A=2. Features use strictly earlier calendar dates; same-day results are withheld. No current-match results or statistics enter that match's inputs.
- Odds stay separate from primary features. Use an explicit input allowlist, never every numeric column in a results table.
- Chronological split: train 2005/06-2017/18; validate 2018/19-2020/21; test 2021/22-2024/25. Refit scalers, imputation and team vocabulary inside every fold/league holdout.
- Do not tune on final-test results. Historical test results may enter later covariates only under the documented rolling one-match-ahead protocol.
- Preserve raw files and provenance. Log cleaning/exclusion changes; rebuild affected histories and reports when those rules change. Retain sequence padding and measurement masks.
- Do not claim models are trained, results reproduced or coursework submitted without evidence. The current dataset is retrospective and cannot prove the original publication time of every statistic.

## Scope and publishing

The proposal describes an individual course project. Do not silently alter authorship, invent feedback or claim group submissions. A friend's review/collaboration does not by itself change the academic submission description; follow the user's stated scope.

Do not commit raw/processed match records, odds, weights, credentials, provider-page copies or local course PDFs. `.gitignore` is a guard, not a license: inspect staged files before publishing. Commit scripts, configs, output-cleared notebooks, concise docs and aggregate reports. Source usage notes are in `docs/USAGE_AND_PROVENANCE.md`.

## Verification

Run `python -m unittest discover -s tests -v` for relevant pipeline changes. Without local generated data, built-data tests deliberately skip; report that distinction. With the cached build, the current baseline is 12 passing tests. Run the pipeline/notebook only when the changed behavior requires it. Each PR states what changed, why, actual checks and material limitations.
