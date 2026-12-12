# Data construction and provenance

Original review collections are available from
[Amazon Review Data (2018)](https://nijianmo.github.io/amazon/index.html) and the
[Yelp Open Dataset](https://www.yelp.com/dataset). Obtain the reviews from the
providers under their respective terms.

- Amazon trains through September 8, 2015, validates September 9, 2015 through
  August 15, 2016, and tests from August 16, 2016 onward. See the
  [Amazon builder](reference_source/experiments/ipm_global_time_20261111/build_data.py)
  and its [5-core source preparation](reference_source/paper-tois-revision/post-rejection/ipm_20261111/b0_audit/audit_amazon.py).
- Yelp trains through December 31, 2019, validates in 2020, and tests in
  2021. See the [Yelp chronological builder](reference_source/paper-tois-revision/qa/20261112_ipm_yelp_replication/build_yelp.py).
  It uses the category assignment helper from
  [the shared-backbone data script](reference_source/scripts/build_yelp_shared_backbone_split.py).
  The standalone entry point of that helper uses an older protocol.

Models train on prefixes of all gap lengths. For the primary target metric, a
request is the first recorded date for a user in a domain inside the window.
The gap runs from the most recent prior interaction recorded in that domain.
The main NDCG@10 comparisons use gaps over 365 days and items in the fixed
training catalog. Non-target checks use all eligible requests. The builders
specify prefix length, eligibility, same-date ordering and catalog rules.

[Original configuration](configs/experiment.json) records the chronological
input hashes and covered counts. The [LoRA configuration](configs/routed_lora.json)
inherits the same splits, targets and paired Base families. The
[validation-window record](records/validation_windows.json) splits the original
validation windows by calendar date, with each date kept together. It reuses
the full-window checkpoints for Base, Additive Time, DeltaGate and Head + Time.
It is a retrospective scope-choice diagnostic, conditional on those checkpoints.

[The metrics archive](records/paired_records.json) contains aggregated
measurements from the seven-candidate experiment. [The LoRA record](records/routed_lora.json)
adds twenty fits at 50 epochs, including checkpoint-selection scores, target
metrics, export sizes and per-domain non-target match counts. The
[paired bootstrap record](records/paired_bootstrap.json) contains frequency
counts of distinct paired NDCG@10 difference vectors. Each vector has one
entry per seed, in the order listed in the record. The entries are in
percentage points. User identifiers, dates, item identifiers and request
order are absent from the bootstrap inputs.

[Matched replay records](records/matched_distillation.json) add the unit-weight
Distillation Replay fits for all four SASRec targets. Per-seed entries give
validation and test aggregates, selected epochs and matched sample counts. Each
target records the locked validation choices. The test contrast for the
Restaurants joint-policy choice uses frequency counts of the difference from
Head + Time in the same format. The reference
[adaptation loop](reference_source/experiments/ipm_horizon_100_20261115/fit_adaptation.py)
loads the fixed Base teacher and the replay kernel.

Byte-identical reconstruction of model arrays and training runs also
requires the original data release, the preprocessing environment, binding
manifests and the relevant checkpoints. They are outside this reviewer
package. For a CPU replay of the reported comparisons, see the
[quickstart](ARTIFACT_QUICKSTART.md).

For the ten-epoch protocol comparison in §5.3, the
[per-user input](records/video_games_per_user_scores.csv) contains the original
aggregate Hit@10 and NDCG@10 fractions for six scopes and five seeds, each on
10,596 long-gap Video Games test returns. The common-calendar scores come from
the ten-epoch entries for the same scopes and seeds on 2,986 covered returns.
The data preparation, available catalog and test requests also differ between
protocols. The CSV files identify the two populations separately.
