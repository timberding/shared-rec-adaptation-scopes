# Shared recommender adaptation scopes

Code and experiment records for *Choosing Adaptation Scopes for Dormant-User
Recovery in Shared Recommenders*. Updating a recommender for returning users
in one domain can change the lists it serves in others. The study compares which
components to update under constraints on list stability and saved update size.

## Recompute the manuscript results

Run the following command from the repository root with Python 3.9 or later.
It takes a few seconds on a CPU and uses the standard library.

```bash
python3 -B scripts/reproduce_results.py
```

The checker prints `[eight scopes]` for the main four-target SASRec comparison.
Under exact non-target preservation and a 1 MiB limit, validation selects
Additive Time for Video Games and Shopping, and LoRA + Time for CDs & Vinyl
and Restaurants. Without the limit, it selects Head + Time for all four
targets. The printed test contrasts use the same five seeds and target requests
after gaps over 365 days, with the observed item in the training catalog.

The `[original]` lines cover the seven-candidate archive: four SASRec settings,
two GRU settings and one SSD4Rec BiSSD setting, with 10-, 50- and 100-epoch
adaptation limits. The additional LoRA fit uses the 50-epoch limit on SASRec.
Its configuration was fixed after the historical test windows had been studied.
The eight-candidate decisions were locked on validation before scoring LoRA
on those test windows.

See the [quickstart](ARTIFACT_QUICKSTART.md) to regenerate the 16 crossed
user-by-seed intervals and save the recomputed result file.

## Find the evidence

| In the manuscript | Records and code |
| --- | --- |
| Table 1 and §4, update scopes | [Original model definitions](reference_source/experiments/ipm_global_time_20261111/train.py), [LoRA module](reference_source/experiments/ipm_routed_lora_20261210/routed_lora.py) and [fixed LoRA configuration](configs/routed_lora.json) |
| Table 2 and §5, chronological evaluation | [Data guide](DATA.md) and [original experiment configuration](configs/experiment.json) |
| Tables 4–6 and Figure 5, policy choices and subsequent test outcomes | [Selection policy](scripts/scope_policy.py), [original per-seed metrics](records/paired_records.json) and [LoRA per-seed metrics, selection curves and preservation checks](records/routed_lora.json) |
| Table A.1B and A.1D, paired uncertainty | [Paired frequency counts](records/paired_bootstrap.json) and [resampling code](scripts/resampling.py) |
| §8, selection across time | [Fixed-checkpoint validation windows](records/validation_windows.json) using the four original exact-preserving candidates |
| Figure 3 and Table C.1A, matched label replay and score distillation | [Original per-seed metrics](records/paired_records.json) under `sasrec-video_games`, budget `50`. `Distill_1` and `Distill_4` use replay weights 1 and 4 |
| Supplementary Data S1, temporal and continued-training controls | [Video Games controls](records/video_games_controls.csv). Seven rows on 2,986 covered long-gap test returns, with the training stage and epoch limit in each row |
| Table B.2, recovery by inactivity interval | [Video Games return-interval scores](records/video_games_return_intervals.json), on all eligible and catalog-covered test requests using fixed 50-epoch-budget checkpoints |
| Table D.1, independent Base variation | [Non-target list comparisons across Base fits](records/video_games_base_variation.csv). All ten seed pairs per validation or test split and non-target domain in BF16 and FP32 |

The scope codes are `S0` (Base), `S4a` (Additive Time), `S5` (DeltaGate),
`S6` (Head + Time), `S7` (Regularized Shared), `S8` (Shared FT), `Replay`
(Label Replay) and `LoRA` (LoRA + Time). Distillation and the additional games
regularization calibration are reported separately from the main candidate pool.

## Inspect training and evaluation

The [LoRA runner](reference_source/experiments/ipm_routed_lora_20261210/run.py)
shows the original Base loading, two-epoch checkpoint selection, validation
lock, test scoring, and non-target identity test. It uses the archived
[adaptation training loop](reference_source/experiments/ipm_horizon_100_20261115/fit_adaptation.py).
The recorded 90,485-byte export includes both low-rank factors and the learned
time projection. Non-target verification compares item scores with the frozen
Base and ordered Top-10 lists with its saved outputs.

The reference training entry points require reconstructed model inputs,
runtime paths and run manifests. Scoring also requires the corresponding
weights. See [DATA.md](DATA.md) for the preprocessing sources and protocol,
and [THIRD_PARTY.md](THIRD_PARTY.md) for the environments. The CPU commands
start from the included metrics and anonymous frequency counts. Raw reviews,
user identifiers, request-level predictions and trained weights are omitted.

The [MIT License](LICENSE) covers the study code and documentation. Datasets
and third-party components retain their respective terms.
