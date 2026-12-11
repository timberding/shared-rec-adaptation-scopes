# Reviewer quickstart

From the repository root, run `python3 -B scripts/reproduce_results.py`.
A successful run ends with `PASS` and reports the eight-candidate SASRec
decisions alongside the original seven-candidate comparisons. The default
path checks the pairing, weighted seed differences and cohort counts of
the bootstrap inputs. It reports the saved crossed intervals.

To recompute those crossed intervals, install NumPy 2.5.2 in a Python
environment supported by that release. The reference run used Python 3.14.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install numpy==2.5.2
.venv/bin/python -B scripts/reproduce_results.py --bootstrap --write
```

The bootstrap step runs on CPU and may take up to a minute. It takes
100,000 draws per contrast, keeping the checkpoint, validation decision
and test window fixed. It resamples covered users and the five matched
seeds independently with replacement, using the same draw for both
methods in a contrast. The rows are unique five-seed difference vectors
and their frequency counts. They carry no identifiers or request order.
The script checks 16 intervals, four for the original compact versus
Head + Time contrast and twelve for the LoRA contrasts in the four targets.

The default command also checks [all 32 test rows](records/test_all_scopes.csv),
the [Figure 3 contrasts](records/selected_returns.csv) and the
[ten-epoch comparison](records/video_games_protocol_scores.csv) against
their per-seed inputs. To write fresh copies into a directory of your choice:

```bash
python3 -B scripts/manuscript_tables.py --export outputs
```

With `--write`, the main checker produces `recomputed_results.json` in the current
directory. Its `manuscript` key contains the Figure 2 series, Figure 3 contrasts,
all-candidate test outcomes and time-split scores. Historical output keys are
retained for existing readers of the archive.

Reproducing these summaries requires no source reviews or checkpoints.
The score-preservation counts refer to request–model comparisons across
seeds and adaptation targets. They summarize the archived GPU scoring
checks. The commands above recompute decisions and statistics from those
records. See the [data guide](DATA.md) for the inputs needed to train or
rescore the models.
