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

| Paper | Evidence in this archive |
| --- | --- |
| Figure 1 and Table 2. Calendar and catalog reach | [Split builders and eligibility](DATA.md), [cohort sizes and dates](configs/experiment.json) and the `long_all` and `long_known` counts in the [per-seed records](records/paired_records.json) |
| Table 1. Eight candidates and the matched replay comparison | [Model definitions](reference_source/experiments/ipm_global_time_20261111/train.py), [target-routed LoRA](reference_source/experiments/ipm_routed_lora_20261210/routed_lora.py), [fixed configuration](configs/routed_lora.json) and [replay losses](reference_source/experiments/ipm_global_time_20261111/replay_vg_20261111/replay.py) |
| §5.3. Two time-split protocols | [Ten-epoch Video Games scores](records/video_games_protocol_scores.csv) for the six scopes available under both protocols, with [per-user scores by seed](records/video_games_per_user_scores.csv). The cohorts and catalogs differ. |
| Figure 2 and §6. Non-target hits and lists | [Paired records](records/paired_records.json), group `sasrec-video_games`, test, 50 epochs, field `retained`. [Analysis](scripts/reproduce_selected.py) recomputes both panels. `Distill_1` is the equal-weight comparison. The GRU and BiSSD groups contain the separate label-replay checks. |
| Table 3. Four validation policies | [Selection rules](scripts/scope_policy.py), [original per-seed validation records](records/paired_records.json) and [LoRA records and locked choices](records/routed_lora.json) |
| Table 4. Test outcomes | [Complete held-out results for all eight candidates across four targets](records/test_all_scopes.csv). Each row gives target NDCG@10 and Hit@10, plus the hit change and deep-replacement rate in each other domain. |
| Figure 3. Selected compact update versus Head + Time | [Four plotted contrasts and intervals](records/selected_returns.csv), [paired frequency counts](records/paired_bootstrap.json) and [user-by-seed resampling](scripts/resampling.py) |
| §8. Scope selection across time | [Counts, scores and winners by validation half](records/validation_windows.json) at fixed full-window checkpoints for the four original fixed-path candidates |

The [CSV generator](scripts/manuscript_tables.py) rebuilds the test table, figure
data and time-split comparison on CPU. Test accuracy is the five-seed mean on
catalog-covered first returns after more than 365 days. Each non-target column
uses all eligible requests in the named domain. Hit changes are percentage
points relative to the corresponding seed's Base. Deep replacement is the
percentage of lists missing at least five original Top-10 items. The uncertainty
in Figure 3 conditions on the validation choices. Table 4's intervals for the
selected update versus Base use five paired seeds.

Additional records include [independent Base comparisons](records/video_games_base_variation.csv),
[time and continued-training controls](records/video_games_controls.csv) and
[return-interval scores](records/video_games_return_intervals.json).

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
