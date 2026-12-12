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

The four-target SASRec comparison uses nine candidates and four release
policies. Under exact non-target preservation and a 1 MiB limit, validation
selects Additive Time for Video Games and Shopping, and LoRA + Time for CDs &
Vinyl and Restaurants. Without the limit it selects Head + Time in all four
targets. Adding unit-weight Distillation Replay changes the joint hit-and-list
choice for Restaurants from Head + Time to Distillation Replay.

The historical seven-candidate archive covers four SASRec settings, two GRU
settings and one SSD4Rec BiSSD setting. Its main adaptation limit is 50 epochs,
with 100 epochs for a training-horizon check and a separate ten-epoch protocol
diagnostic. The LoRA and matched replay extensions use SASRec at 50 epochs on
the same calendar windows. The Amazon limits were set retrospectively after
the original test comparison was archived. Yelp inherited them before its
original test scoring. Each new configuration and its validation choices were
fixed before scoring the corresponding new checkpoints on test.

See the [quickstart](ARTIFACT_QUICKSTART.md) for the paired intervals and
CSV export commands.

## Find the evidence

| Paper | Evidence in this archive |
| --- | --- |
| Figure 1 and Table 2. Calendar and catalog reach | [Split builders and eligibility](DATA.md), [cohort sizes and dates](configs/experiment.json) and the `long_all` and `long_known` counts in the [per-seed records](records/paired_records.json) |
| Table 1. Nine candidates and replay objectives | [Model definitions](reference_source/experiments/ipm_global_time_20261111/train.py), [target-routed LoRA](reference_source/experiments/ipm_routed_lora_20261210/routed_lora.py), [fixed configuration](configs/routed_lora.json) and [replay losses](reference_source/experiments/ipm_global_time_20261111/replay_vg_20261111/replay.py) |
| §5.3. Two time-split protocols | [Ten-epoch Video Games scores](records/video_games_protocol_scores.csv) for the six scopes available under both protocols, with [per-user scores by seed](records/video_games_per_user_scores.csv). The cohorts and catalogs differ. |
| §6.1. Label replay and shared fine-tuning | [Paired records](records/paired_records.json), with the three-encoder check restricted to the Video Games update. The earlier Video Games plot also used the weight-4 distillation diagnostic. |
| Figure 2 and §6.2. Replay supervision | [Eight domain pairs](records/matched_replay.csv) and [per-seed distillation records](records/matched_distillation.json), with Label Replay from the [original records](records/paired_records.json). Both replay arms use weight 1. |
| Table 3. Validation evidence | [All validation scores and non-target limits](records/validation_all_scopes.csv), [16 choices](records/validation_choices.csv) and [selection rules](scripts/scope_policy.py). |
| Table 4. Subsequent test outcomes | [All 36 candidate results](records/test_all_scopes.csv), [test outcomes and capped-versus-Base intervals](records/validation_choices.csv) and [Restaurants model checks](records/restaurants_model_checks.csv). |
| Figure 3. Selected compact update versus Head + Time | [Four plotted contrasts and intervals](records/selected_returns.csv), [paired frequency counts](records/paired_bootstrap.json) and [user-by-seed resampling](scripts/resampling.py). |
| §8. Scope selection across time | [Counts, scores and winners by validation half](records/validation_windows.json) at fixed full-window checkpoints for the four original fixed-path candidates |

The [CSV generator](scripts/manuscript_tables.py) rebuilds the validation and test tables, figure
series, model checks and time-split comparison on CPU. Test accuracy is the five-seed mean on
catalog-covered first returns after more than 365 days. Each non-target column
uses all eligible requests in the named domain. Hit changes are percentage
points relative to the corresponding seed's Base. Deep replacement is the
percentage of lists missing at least five original Top-10 items. The uncertainty
in Figure 3 conditions on the validation choices. Figure 2 and Table 4's
capped-versus-Base intervals use five paired seeds. The Restaurants joint choice
meets both limits in both windows when averaged over the five models. The
per-model check finds two passes on validation, three on test and none in both.
The test contrast against Head + Time has a seed-paired and a crossed interval.

Additional records include [independent Base comparisons](records/video_games_base_variation.csv),
[time and continued-training controls](records/video_games_controls.csv) and
[return-interval scores](records/video_games_return_intervals.json).

The scope codes are `S0` (Base), `S4a` (Additive Time), `S5` (DeltaGate),
`S6` (Head + Time), `S7` (Regularized Shared), `S8` (Shared FT), `Replay`
(Label Replay), `LoRA` (LoRA + Time) and `Distill_1` (Distillation Replay).
The weight-4 Video Games run and the additional regularization calibration
remain separate historical diagnostics.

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
