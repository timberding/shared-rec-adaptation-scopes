"""Recompute validation choices and seed-paired contrasts from included records."""
import argparse
import ast
import csv
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path
from statistics import mean, median
from manuscript_tables import check_tables, tables
from scope_policy import policy
from reproduce_selected import bootstrap_summary, pair_by_seed, phase_metrics, replay_figure, selected_results

ROOT = Path(__file__).resolve().parents[1]
read = lambda name: json.loads((ROOT / name).read_text())
records = read('records/paired_records.json')
expected = read('records/expected_results.json')
SEEDS = list(map(str, records['seeds']))
checks = 0
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--bootstrap", action="store_true", help="rerun all 17 user-by-seed intervals (requires NumPy)")
parser.add_argument("--write", action="store_true", help="write recomputed_results.json")
args = parser.parse_args()
if args.bootstrap:
    try:
        import numpy
    except ImportError:
        parser.error("--bootstrap needs NumPy. Install the version in ARTIFACT_QUICKSTART.md.")


def close(a, b):
    global checks
    if isinstance(a, dict):
        assert set(a) == set(b), (set(a), set(b))
        for k in a: close(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b): close(x, y)
    elif isinstance(a, (int, float)):
        assert math.isfinite(a) and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12), (a, b)
    else:
        assert a == b, (a, b)
    checks += 1


def paired(values):
    return pair_by_seed(values, SEEDS)


def return_interval_results(video_games):
    saved = read('records/video_games_return_intervals.json')
    close(saved['max_adaptation_epochs'], 50)
    close(saved['seeds'], records['seeds'])
    cohorts = saved['cohorts']
    full_test = video_games[SEEDS[0]]['test']['50']['S0']['domains']['video_games']['metrics']
    close(sum(c['eligible'] for c in cohorts.values()), full_test['all']['n'])
    close(cohorts['gt365']['covered'], full_test['long_known']['n'])

    output = {'cohorts': cohorts}
    names = [('additive_minus_base', 'S4a', 'S0'), ('head_minus_base', 'S6', 'S0'),
             ('additive_minus_head', 'S4a', 'S6')]
    for panel, bins in saved['ndcg10_pct'].items():
        population = {'covered': 'long_known', 'all_eligible': 'long_all'}[panel]
        for method, scores in bins['gt365'].items():
            close(scores, [100 * video_games[s]['test']['50'][method]['domains']
                           ['video_games']['metrics'][population]['ndcg10'] for s in SEEDS])
        contrasts = {gap: {name: paired([a - b for a, b in zip(scores[first], scores[second])])
                           for name, first, second in names} for gap, scores in bins.items()}
        output[panel] = {
            'contrasts_pp': contrasts,
            'gt365_minus_shorter_gain_pp': {
                short: {name: paired([contrasts['gt365'][name]['by_seed'][s]
                                      - contrasts[short][name]['by_seed'][s] for s in SEEDS])
                        for name, _, _ in names}
                for short in ('le90', '91to365')
            },
        }
    return output


def base_variation_results(video_games):
    with (ROOT / 'records/video_games_base_variation.csv').open(newline='') as stream:
        pairs = list(csv.DictReader(stream))
    expected_pairs = sorted(tuple(sorted(pair)) for pair in combinations(SEEDS, 2))
    summary = {}
    for phase in ('validation', 'test'):
        summary[phase] = {}
        for domain in ('cds_vinyl', 'movies_tv'):
            rows = [r for r in pairs if (r['phase'], r['domain']) == (phase, domain)]
            close(sorted(tuple(sorted((r['seed_a'], r['seed_b']))) for r in rows), expected_pairs)
            n = video_games[SEEDS[0]][phase]['50']['S0']['domains'][domain]['metrics']['all']['n']
            close([int(r['n']) for r in rows], [n] * len(rows))
            summary[phase][domain] = {'n': n, 'pairs': len(rows)}
            for precision in ('bf16', 'fp32'):
                scores = {}
                for metric in ('deep_pct', 'rbo'):
                    values = [float(r[f'{precision}_{metric}']) for r in rows]
                    scores[metric] = {'median': median(values), 'min': min(values), 'max': max(values)}
                summary[phase][domain][precision] = scores
    return summary


close(paired([0]*5)['ci95'], [0, 0])
close(paired([-2,-1,0,1,2])['mean'], 0)
output = {}
for group, row in records['groups'].items():
    target = row['recipe']['target']
    output[group] = {}
    for horizon in map(str, records['horizons']):
        chosen = policy([row['seeds'][s]['validation'][horizon] for s in SEEDS])
        close(chosen, row['expected_decisions'][horizon])
        truth = expected['groups'][group]['horizons'][horizon]
        def score(s, method):
            return 100*row['seeds'][s]['test'][horizon][method]['domains'][target]['metrics']['long_known']['ndcg10']
        def contrast(a, b): return paired([score(s,a)-score(s,b) for s in SEEDS])
        scopes = {}
        for method, ref in truth['scopes'].items():
            effect = contrast(method, 'S0')
            close(effect, ref['ndcg_minus_base_pp'])
            close(mean(score(s,method) for s in SEEDS), ref['test_ndcg_pct'])
            scopes[method] = effect
        compact = contrast(chosen['capped'], chosen['exact'])
        close(compact, truth['capped_minus_exact_pp'])
        for pair, ref in truth['replay_and_distillation'].items():
            a,b = pair.split('_minus_')
            close(contrast(a,b), ref['ndcg_pp'])
            for domain, metrics in ref['retained'].items():
                for metric, val in metrics.items():
                    scale=100 if metric in ('delta_hit','deep','top1_changed') else 1
                    differences=[scale*(row['seeds'][s]['test'][horizon][a]['retained'][domain][metric]-row['seeds'][s]['test'][horizon][b]['retained'][domain][metric]) for s in SEEDS]
                    close(paired(differences), val)
        output[group][horizon]={'choices':{k:chosen[k] for k in ('unrestricted','joint','exact','capped')},'compact_minus_exact_pp':compact,'scope_minus_base_pp':scopes,'replay_and_distillation':truth['replay_and_distillation']}
    c=output[group]['50'];e=c['compact_minus_exact_pp']
    print(f"[original] {group}: exact={c['choices']['exact']}, 1MiB={c['choices']['capped']}; compact-exact={e['mean']:+.6f} pp [{e['ci95'][0]:+.6f}, {e['ci95'][1]:+.6f}]")
# The secondary L2 calibration is separate from the original seven-scope policy.
l2=read('records/l2_analysis.json')
for phase in ('validation','test'):
    rows=[read(f'records/precision/l2/1e-2/runs/sasrec-video_games/{s}/S7/{phase}.json') for s in SEEDS]
    def score_l2(r): return r['selected']['val']['long_known']['ndcg10'] if phase=='validation' else r['domains']['video_games']['scores']['long_known']['ndcg10']
    for method, ref in l2['phases'][phase]['target_contrasts'].items():
        def before(s):
            r=records['groups']['sasrec-video_games']['seeds'][s][phase]['50'][method]
            return r['selection_ndcg'] if phase=='validation' else r['domains']['video_games']['metrics']['long_known']['ndcg10']
        values=[100*(score_l2(r)-before(s)) for s,r in zip(SEEDS,rows)]
        got=paired(values)
        close(got['mean'],ref['mean']);close(got['ci95'],[ref['lo'],ref['hi']])
video_games = records['groups']['sasrec-video_games']['seeds']
output['sasrec-video_games']['50']['return_intervals'] = return_interval_results(video_games)
output['sasrec-video_games']['50']['base_list_variation'] = base_variation_results(video_games)
print('Recomputed Video Games return-interval contrasts and BF16/FP32 Base seed-pair summaries.')
output["sasrec_video_games_replay_figure_3"] = replay_figure(records["groups"]["sasrec-video_games"], SEEDS, paired)
extended = selected_results(records, read, close, paired, args.bootstrap)
output["sasrec_50_epoch_with_lora"] = extended
for target, row in extended["targets"].items():
    panel = row["figure_5"]
    effect = panel["capped_minus_uncapped"]
    print(f"[eight-scope archive] {target}: exact={panel['choices']['exact']}, 1MiB={panel['choices']['capped']}; "
          f"capped minus exact, five-seed t interval={effect['mean']:+.6f} pp [{effect['low']:+.6f}, {effect['high']:+.6f}]")
distill = read("records/matched_distillation.json")
generated = tables(records, read("records/routed_lora.json"), read("records/paired_bootstrap.json"), distill)
check_tables(generated)
joint_row, = (row for row in generated["validation_choices.csv"]
              if row["target"] == "Restaurants" and row["policy"] == "joint")
close(joint_row["scope_id"], "Distill_1")
restaurant = records["groups"]["sasrec-restaurants"]
fits = distill["targets"]["restaurants"]["by_seed"]
joint_test = {
    "Distill_1": [100 * fits[seed]["test"]["ndcg10"] for seed in SEEDS],
    "S6": [100 * phase_metrics(restaurant, seed, "test", "S6", "restaurants")["ndcg10"] for seed in SEEDS],
}
joint_bootstrap = distill["restaurants_joint_bootstrap"]
close(joint_bootstrap["draws"], 100_000)
recompute_joint = None
if args.bootstrap:
    from resampling import crossed_interval

    def recompute_joint(bins):
        return crossed_interval(bins, joint_bootstrap["draws"], joint_bootstrap["rng_seed"])

contrast_name = "Distill_1_minus_S6"
joint_interval = bootstrap_summary(
    {contrast_name: joint_bootstrap}, joint_test, fits[SEEDS[0]]["test"]["n"],
    {contrast_name}, paired, close, recompute_joint,
)[contrast_name]
output["manuscript"] = {
    "validation_all_scopes": generated["validation_all_scopes.csv"],
    "validation_choices": generated["validation_choices.csv"],
    "figure_2": generated["matched_replay.csv"],
    "figure_3": generated["selected_returns.csv"],
    "test_all_scopes": generated["test_all_scopes.csv"],
    "restaurants_model_checks": generated["restaurants_model_checks.csv"],
    "restaurants_joint_distill_minus_head_pp": joint_interval,
    "video_games_protocol_scores": generated["video_games_protocol_scores.csv"],
}
print("Verified nine candidates per target: 36 validation scores, 36 held-out scores and 16 policy choices.")
print("Verified eight matched Figure 2 domain pairs, four Figure 3 contrasts and the Restaurants model checks.")
counts = extended["non_target_request_model_comparisons"]
print(f"LoRA preservation records: {counts['validation']:,} validation and {counts['test']:,} test request–model comparisons.")
if args.bootstrap:
    print("Recomputed 17 crossed user-by-seed intervals from frequency counts, including Figure 3 and the Restaurants joint-policy contrast.")
for name, digest in read("file_hashes.json").items():
    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
for entry in read('source_manifest.json'):
    p=ROOT/entry['path']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==entry['package_sha256'], entry['path']
    if p.suffix=='.py': ast.parse(p.read_text(), filename=entry['path'])
print(f'PASS: {checks} numeric/structural comparisons. Original seven-scope results plus the four-target, '
      'nine-candidate, 50-epoch SASRec comparison. Evidence starts from saved records.')
# Writing is opt-in to keep an extracted reviewer package immutable by default.
if args.write:
    Path('recomputed_results.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
