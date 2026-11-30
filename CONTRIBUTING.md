# Working together

This repository is the shared source of truth for the project. Start with `docs/STATUS.md`, then select one concrete item from `docs/PROJECT_PLAN.md`. The core final study is complete; inspect `docs/STATUS.md` before choosing further work. Do not tune new models on the published final-test outcomes. Research decisions should be discussed with Elton before expanding the scope.

## Small, reviewable changes

1. Pull the latest `main` and check for local changes.
2. Create a branch such as `feat/metrics-baselines` or `docs/background-research`.
3. Agree on task scope, file ownership and acceptance criteria in a GitHub issue or PR description. Do not assign a collaborator without agreement.
4. Implement the bounded change. Reuse cached data and keep notebooks' outputs cleared before committing.
5. Run relevant checks and inspect the staged diff for data files, credentials and unrelated edits.
6. Open a PR describing the problem, resulting behavior, checks and any scientific limitations. Ask the other collaborator to review before merging.
7. Update `docs/STATUS.md` when a milestone or decision changes. Keep only the current state and a short decision log.

Example branch workflow:

```sh
git switch main
git pull --ff-only
git switch -c feat/metrics-baselines
# Make changes and run the checks relevant to them.
git add <specific-files>
git diff --cached
git commit -m "Add forecasting metrics and baseline evaluation"
git push -u origin feat/metrics-baselines
```

## Keep costs and context small

Use one agent for a small task. Follow `AGENTS.md` when asking for AI help. A useful task brief is:

```text
Task: [one concrete change]
Read: [two or three relevant paths]
Own: [files this contributor may edit]
Acceptance: [observable behavior and checks]
Budget: [optional token/compute limit supplied by the user]
Return: concise result, changed paths, checks, open questions
```

Do not download again for routine tests. A fresh collaborator should follow README setup and review source usage terms. Source data and generated model inputs are local, ignored files; don't bypass ignore rules with `git add -f`.

## GitHub access

The repository was private at this handoff. A private link alone does not grant access. The owner can invite the friend's GitHub account through **Settings → Collaborators**; the friend must accept. Do not make the repository public merely to share it. The rubric asks for a GitHub or other public code link in the final report, so decide the final publication/access arrangement with the owner before submission.
