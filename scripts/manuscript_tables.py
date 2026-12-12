"""Rebuild Tables 3–4, Figures 2–3 and model checks from archived metrics."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
from statistics import mean

from reproduce_selected import choices, pair_by_seed
from scope_policy import EXACT, PLAN, policy

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {"video_games": "Video Games", "cds_vinyl": "CDs & Vinyl",
           "shopping": "Shopping", "restaurants": "Restaurants"}
DOMAINS = {**TARGETS, "movies_tv": "Movies & TV", "beauty_spas": "Beauty & Spas"}
SCOPES = {"S0": "Base", "S4a": "Additive Time", "S5": "DeltaGate",
          "LoRA": "LoRA + Time", "S6": "Head + Time", "S8": "Shared FT",
          "S7": "Regularized Shared", "Replay": "Label Replay", "Distill_1": "Distillation Replay"}
PHASES = ("validation", "test")
FLOOR, LIMIT = (PLAN["thresholds"][key] for key in ("delta_hit", "deep"))


def single_count(values):
    counts = set(values)
    if len(counts) != 1:
        raise ValueError(f"Different request counts across matched seeds: {counts}")
    return counts.pop()


def phase_input(group, lora_fit, distill_fit, seed, phase, target, domains):
    historical = group["seeds"][seed][phase]["50"]
    base = historical["S0"]
    requests = {d: base["domains"][d]["metrics"]["all"]["n"] for d in domains}
    lora_retained = {}
    for domain, n in requests.items():
        assert lora_fit["non_target_identity"][phase][domain] == {
            "requests": n, "ordered_top10_equal": True, "score_mismatch_rows": 0,
            "max_abs_score_difference": 0,
        }
        lora_retained[domain] = {"delta_hit": 0, "deep": 0, "rbo": 1}
        assert distill_fit[phase]["retained"][domain]["n"] == n
    rows = {
        method: {**run["domains"][target]["metrics"]["long_known"],
                 "update_bytes": run["update_bytes"], "retained": run["retained"]}
        for method, run in historical.items() if method in SCOPES
    }
    rows["LoRA"] = {**lora_fit[phase], "update_bytes": lora_fit["update_bytes"],
                    "retained": lora_retained}
    rows["Distill_1"] = dict(distill_fit[phase])
    assert set(rows) == set(SCOPES)
    for row in rows.values():
        assert row["n"] == rows["S0"]["n"]
        assert 0 <= row["ndcg10"] <= row["hit10"] <= 1
        row["selection_ndcg"] = row["ndcg10"]
    return rows


def replay_rows(phase, seeds, target, counts):
    for domain, n in counts.items():
        row = {"target": TARGETS[target], "non_target": DOMAINS[domain], "requests": n}
        for key, factor in (("deep", 100), ("delta_hit", 100), ("rbo", 1)):
            label = [factor * run["Replay"]["retained"][domain][key] for run in phase]
            distill = [factor * run["Distill_1"]["retained"][domain][key] for run in phase]
            paired = pair_by_seed((a - b for a, b in zip(distill, label)), seeds)
            row.update({key + "_label": mean(label), key + "_distill": mean(distill),
                        key + "_diff": paired["mean"], key + "_lo": paired["ci95"][0],
                        key + "_hi": paired["ci95"][1]})
        yield row


def model_checks(observations, seeds, target):
    for phase, runs in observations.items():
        for seed, run in zip(seeds, runs):
            retained = run["Distill_1"]["retained"]
            model_pass = all(value["delta_hit"] >= FLOOR and value["deep"] <= LIMIT
                             for value in retained.values())
            for domain, value in sorted(retained.items()):
                n = value["n"]
                net_hits = round(n * value["delta_hit"])
                assert math.isclose(net_hits / n, value["delta_hit"], abs_tol=1e-12)
                yield {"target": TARGETS[target], "seed": seed, "window": phase,
                       "non_target": DOMAINS[domain], "requests": n, "net_hits_vs_base": net_hits,
                       "delta_hit_pp": 100 * value["delta_hit"], "deep_pct": 100 * value["deep"],
                       "hit_pass": value["delta_hit"] >= FLOOR, "list_pass": value["deep"] <= LIMIT,
                       "model_pass": model_pass}


def tables(records, routed, bootstrap, distill):
    seeds = list(map(str, records["seeds"]))
    assert records["seeds"] == distill["seeds"]
    assert set(distill["targets"]) == set(TARGETS)
    assert (distill["backbone"], distill["candidate"], distill["epochs"]) == ("SASRec", "Distill_1", 50)
    assert (distill["replay_weight"], distill["temperature"], distill["learning_rate"]) == (1, 2, 0.001)
    assert distill["batch_size"] == PLAN["batch_size"]
    validation_table, test_table, policy_choices, figure2, figure3, restaurants = [], [], [], [], [], []
    for target, label in TARGETS.items():
        group = records["groups"]["sasrec-" + target]
        lora = routed["targets"][target]
        matched = distill["targets"][target]
        assert set(matched["by_seed"]) == set(seeds)
        for seed in seeds:
            fit = matched["by_seed"][seed]
            assert fit["selected_epoch"] in range(2, 51, 2)
            assert fit["matched_label_epoch"] == group["seeds"][seed]["test"]["50"]["Replay"]["epoch"]
            samples = fit["last_epoch_samples_by_domain"]
            assert sum(samples.values()) == 2 * samples[target]
        others = sorted(group["seeds"][seeds[0]]["test"]["50"]["S0"]["retained"])
        assert len(others) == 2
        observations = {
            phase: [phase_input(group, lora["by_seed"][seed], matched["by_seed"][seed],
                                seed, phase, target, others) for seed in seeds]
            for phase in PHASES
        }
        validation, test = (observations[phase] for phase in PHASES)
        decision = policy(validation, extra_exact=("LoRA",), extra_candidates=("Distill_1",))
        chosen = choices(decision)
        assert choices(policy(validation, extra_exact=("LoRA",))) == lora["locked_choices"]
        assert chosen == matched["locked_choices"]
        means = decision["validation_means"]
        test_scores = {method: [100 * r[method]["ndcg10"] for r in test] for method in SCOPES}
        n_test = {domain: single_count(
            group["seeds"][seed]["test"]["50"]["S0"]["domains"][domain]["metrics"]["all"]["n"]
            for seed in seeds) for domain in others}
        for method, name in SCOPES.items():
            val = means[method]
            low_hit = min(row["delta_hit"] for row in val["retained"].values())
            high_deep = max(row["deep"] for row in val["retained"].values())
            validation_table.append({
                "target": label, "scope_id": method, "scope": name,
                "target_covered_returns": single_count(r[method]["n"] for r in validation),
                "target_ndcg10_pct": 100 * val["ndcg"],
                "worst_delta_hit_pp": 100 * low_hit, "max_deep_pct": 100 * high_deep,
                "hit_pass": low_hit >= FLOOR, "list_pass": high_deep <= LIMIT,
                "joint_pass": method in decision["joint_feasible"],
                "exact_preservation": method in (*EXACT, "LoRA"), "update_bytes": val["bytes"],
            })
            result = {"target": label, "scope_id": method, "scope": name,
                      "target_covered_returns": single_count(r[method]["n"] for r in test),
                      "target_ndcg10_pct": mean(test_scores[method]),
                      "target_hit10_pct": 100 * mean(r[method]["hit10"] for r in test)}
            for index, domain in enumerate(others, start=1):
                retained = [r[method]["retained"][domain] for r in test]
                prefix = f"non_target_{index}_"
                result[prefix + "domain"] = DOMAINS[domain]
                result[prefix + "requests"] = n_test[domain]
                result[prefix + "delta_hit_pp"] = 100 * mean(r["delta_hit"] for r in retained)
                result[prefix + "deep_pct"] = 100 * mean(r["deep"] for r in retained)
            test_table.append(result)
        for rule, method in chosen.items():
            gain = pair_by_seed((a - b for a, b in zip(test_scores[method], test_scores["S0"])), seeds)
            policy_choices.append({
                "target": label, "policy": rule, "scope_id": method, "scope": SCOPES[method],
                "validation_ndcg10_pct": 100 * means[method]["ndcg"],
                "test_ndcg10_pct": mean(test_scores[method]), "update_bytes": means[method]["bytes"],
                "test_minus_base_pp": gain["mean"], "paired_95_low_pp": gain["ci95"][0],
                "paired_95_high_pp": gain["ci95"][1],
            })
        figure_domains = test[0]["Distill_1"]["retained"]
        figure2.extend(replay_rows(test, seeds, target, {d: n_test[d] for d in figure_domains}))
        cap, head = chosen["capped"], chosen["exact"]
        effect = mean(a - b for a, b in zip(test_scores[cap], test_scores[head]))
        interval = bootstrap["targets"][target][f"{cap}_minus_{head}"]
        assert math.isclose(effect, interval["mean_pp"], abs_tol=1e-12)
        low, high = interval["crossed_percentile95_pp"]
        figure3.append({"target": label, "selected": SCOPES[cap],
                        "validation_pp": 100 * (means[cap]["ndcg"] - means[head]["ndcg"]),
                        "test_pp": effect, "low_pp": low, "high_pp": high})
        if target == "restaurants":
            restaurants = list(model_checks(observations, seeds, target))
            passed = [{r["seed"] for r in restaurants if r["window"] == phase and r["model_pass"]}
                      for phase in PHASES]
            assert list(map(len, passed)) == [2, 3] and not passed[0] & passed[1]
    with (ROOT / "records/video_games_per_user_scores.csv").open(newline="") as stream:
        legacy = list(csv.DictReader(stream))
    group = records["groups"]["sasrec-video_games"]
    protocols = []
    for method in ("S0", "S4a", "S5", "S6", "S7", "S8"):
        rows = [row for row in legacy if row["scope_id"] == method]
        assert len(rows) == len(seeds) and {row["seed"] for row in rows} == set(seeds)
        calendar = [run["test"]["10"][method]["domains"]["video_games"]["metrics"]["long_known"]
                    for run in (group["seeds"][seed] for seed in seeds)]
        for protocol, stats, count_field in [("per-user", rows, "requests"),
                                               ("common-calendar", calendar, "n")]:
            protocols.append({"protocol": protocol, "scope_id": method, "scope": SCOPES[method],
                              "covered_test_returns": single_count(int(m[count_field]) for m in stats),
                              "test_ndcg10_pct": 100 * mean(float(m["ndcg10"]) for m in stats),
                              "test_hit10_pct": 100 * mean(float(m["hit10"]) for m in stats)})
    return {"validation_all_scopes.csv": validation_table, "test_all_scopes.csv": test_table,
            "validation_choices.csv": policy_choices, "matched_replay.csv": figure2,
            "selected_returns.csv": figure3, "restaurants_model_checks.csv": restaurants,
            "video_games_protocol_scores.csv": protocols}


def as_csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    # Decimal serialization keeps the export stable across Python versions.
    for row in rows:
        writer.writerow({key: f"{value:.12f}" if isinstance(value, float) else value
                         for key, value in row.items()})
    return stream.getvalue()


def check_tables(generated):
    for name, rows in generated.items():
        saved = (ROOT / "records" / name).read_text()
        if saved != as_csv(rows):
            raise ValueError(f"Saved {name} differs from the per-seed reconstruction.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="write CSVs into this directory")
    args = parser.parse_args()
    inputs = [json.loads((ROOT / "records" / f).read_bytes())
              for f in ("paired_records.json", "routed_lora.json", "paired_bootstrap.json",
                        "matched_distillation.json")]
    generated = tables(*inputs)
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
        for name, rows in generated.items():
            (args.export / name).write_text(as_csv(rows))
    else:
        check_tables(generated)
        print("Verified Tables 3–4, Figures 2–3, Restaurants model checks and protocol scores.")
