# Missing information and evidence (SAGE technical report, 6 Dec 2026)

Items the report could not support with original evidence. Nothing below was invented to fill the gap.

## Screenshots
- **No terminal screenshots were taken during the project** (28 Nov - 6 Dec 2026). Terminal evidence in the report is
  given as verbatim log excerpts (`runs/*/train.log`) and console output re-captured on 6 Dec 2026 (`report/evidence/`).
  To add real screenshots: re-run the verification commands in Appendix C and screenshot the terminal, or take
  screenshots of a future training run.
- No application screenshots exist, because no application (Pi client, backend or dashboard) has been built yet.
- The diagram screenshots in the report (architecture, use case, DFD, sequence) come from the SRS Claude Doc of 29 Nov 2026.
  They are design diagrams, not screenshots of a working system.

## Laptop-era work (before 26 Nov 2026)
- The laptop scripts, the old `data\splits.csv` and the laptop logs were never copied to the GPU PC.
  **The root cause of the original `FileNotFoundError` is therefore not verified.** It was resolved by rewriting the pipeline.
- Hardware details of the laptop: not available.
- FloodImageDataset (laptop source `s1`) was not found; the original download source is unknown.

## Commands not preserved verbatim
- The exact Kaggle retry command used after HTTP 429 rate limiting (28 Nov).
- The exact commands for the MEDIC Zenodo streaming and the CrisisMMD download (the scripts were run inline; only their
  results are recorded in `prep_report.json` and the session summary).
- The step-by-step build commands of dataset versions v1-v3 (the numbers come from the notes recorded after each build;
  only the v4 outputs are still on disk, because every build overwrites `data/`).

## Results not produced yet
- SigLIP baseline evaluation on our test set (test T10).
- Raspberry Pi 3 measurements: latency, CPU, RAM, temperature, power (test T11).
- Seed-repeat runs (variance of the benchmark).
- Effect of the "3 consecutive frames" rule on false alarms.
- Manual review of the 770 held-back images (`manual_decisions: 0`).
- Whether ONNX Runtime 1.32 actually applied Entropy calibration (it gave results identical to MinMax): not verified.
- The visual judgement of label noise in the error galleries was made by one person and has not been checked by a second reviewer.

## Security housekeeping
- The Kaggle API token was pasted into an earlier chat and should be revoked and replaced on kaggle.com (not done).
