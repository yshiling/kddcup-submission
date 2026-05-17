# kddcup-submission

Private build workspace for the KDD Cup 2026 DataAgent-Bench submission.

`submission_20260517_v4/` is a verbatim copy of the v4 submission directory.
The GitHub Actions workflow at `.github/workflows/build.yml` builds the
Docker image on `ubuntu-latest`, runs `docker save | gzip`, and uploads the
resulting `team1317_v4.tar.gz` as a workflow artifact.

To rebuild: push to `main` (auto-triggers) or use the Actions tab → "Build
submission image" → "Run workflow".
