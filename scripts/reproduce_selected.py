"""Recompute the routed LoRA comparison, split-window diagnostic, and replay plot data."""
from datetime import date, timedelta
from math import fsum, isfinite, sqrt
from statistics import mean, stdev

from scope_policy import EXACT, PLAN, policy, select_from_means


def pair_by_seed(values, seeds):
    values = list(values)
    assert len(seeds) == len(values) == 5 and all(isfinite(value) for value in values)
    center = mean(values)
    half_width = 2.7764451051977987 * stdev(values) / sqrt(len(seeds))
    return {"mean": center, "ci95": [center - half_width, center + half_width],
            "by_seed": dict(zip(seeds, values))}


def phase_metrics(group, seed, phase, method, domain, population="long_known"):
    return group["seeds"][seed][phase]["50"][method]["domains"][domain]["metrics"][population]


def choices(decision):
    return {key: decision[key] for key in ("unrestricted", "joint", "exact", "capped")}


def interval(result):
    return {"mean": result["mean"], "low": result["ci95"][0], "high": result["ci95"][1]}


def validation_windows(data, validation_means, old_choices, close):
    windows = data["conditional_windows"]
    close(set(windows), {"full", "early", "late"})
    scores = {key: window["mean_ndcg_pct"] for key, window in windows.items()}
    head = old_choices["exact"]
    compact = old_choices["capped"]
    counts = {key: window["users"] for key, window in windows.items()}
    close(counts["full"], counts["early"] + counts["late"])
    start, early_end, late_start, end = [date.fromisoformat(v) for v in data["validation_dates"]]
    close(late_start, early_end + timedelta(days=1))
    train_cutoff = start - timedelta(days=1)
    close(early_end, train_cutoff + (end - train_cutoff) // 2)
    for method in EXACT:
        close(scores["full"][method], 100 * validation_means[method]["ndcg"])
        close(scores["full"][method] * counts["full"],
              sum(scores[phase][method] * counts[phase] for phase in ("early", "late")))
    for key, window in windows.items():
        close(set(scores[key]), set(EXACT))
        means = {m: dict(validation_means[m], ndcg=scores[key][m] / 100) for m in EXACT}
        decision = select_from_means(means, EXACT)
        close(window["exact"], decision["exact"])
        close(window["capped"], decision["capped"])
        close(window["locked_compact_minus_head_pp"], scores[key][compact] - scores[key][head])
    close(windows["full"]["exact"], head)
    close(windows["full"]["capped"], compact)
    return data


def bootstrap_summary(saved, test, n, comparison_keys, paired, close, recompute):
    close(set(saved), comparison_keys)
    summary = {}
    for name, values in saved.items():
        first, second = name.split("_minus_")
        close(values["users"], n)
        bins = values["histogram"]
        assert all(isinstance(k, int) and k > 0 and len(v) == 5 for k, v in bins), name
        assert all(isfinite(x) and abs(x) <= 100 for _, vector in bins for x in vector), name
        close(sum(k for k, _ in bins), n)
        scores = [fsum(k * v[i] for k, v in bins) / n for i in range(5)]
        close(scores, [a - b for a, b in zip(test[first], test[second])])
        seed_interval = paired(scores)
        close(seed_interval["mean"], values["mean_pp"])
        close(seed_interval["ci95"], values["seed_t95_pp"])
        lo, hi = values["crossed_percentile95_pp"]
        assert lo <= hi and isfinite(lo) and isfinite(hi), name
        if recompute:
            close(recompute(bins), [lo, hi])
        summary[name] = {k: values[k] for k in ("mean_pp", "seed_t95_pp", "crossed_percentile95_pp")}
    return summary


def selected_results(records, read, close, paired, full_bootstrap=False):
    config = read("configs/routed_lora.json")
    lora = read("records/routed_lora.json")
    split = read("records/validation_windows.json")
    bootstrap = read("records/paired_bootstrap.json")
    for item in (config, lora, split, bootstrap):
        close(item["seeds"], records["seeds"])
    close(set(lora["targets"]), set(config["targets"]))
    close(set(split["targets"]), set(config["targets"]))
    close(set(bootstrap["targets"]), set(config["targets"]))
    close(bootstrap["draws"], 100_000)
    close(bootstrap["rng"], "NumPy PCG64")
    close(split["exact_candidates"], list(EXACT))
    close(split["epochs"], config["epochs"])
    close(config["epochs"], 50)
    close(config["validation_interval"], PLAN["validation_interval"])
    close(config["batch_size"], PLAN["batch_size"])
    close(config["eval_batch_size"], PLAN["eval_batch_size"])
    close(config["trainable_parameters"], 20672)
    seeds = [str(seed) for seed in records["seeds"]]
    ref_checks = dict.fromkeys(("validation", "test"), 0)
    output = {}
    for index, target in enumerate(config["targets"]):
        group = records["groups"]["sasrec-" + target]
        cohort = PLAN["data"][group["recipe"]["source"]]
        stored = lora["targets"][target]
        close(set(stored["by_seed"]), set(seeds))
        by_seed = []
        lora_test = []
        lora_hit = []
        for seed in seeds:
            row = stored["by_seed"][seed]
            curve = {int(epoch): score for epoch, score in row["validation_curve"].items()}
            close(sorted(curve), list(range(config["validation_interval"], config["epochs"] + 1, config["validation_interval"])))
            selected = max(curve, key=lambda epoch: (curve[epoch], -epoch))
            close(row["selected_epoch"], selected)
            close(row["validation"]["ndcg10"], curve[selected])
            close(row["update_bytes"], 90485)
            assert row["update_bytes"] < PLAN["thresholds"]["bytes"]
            exact_retained = {}
            for phase in ("validation", "test"):
                close(row[phase]["n"], cohort["long_covered_" + phase][target])
                assert 0 <= row[phase]["ndcg10"] <= row[phase]["hit10"] <= 1
                base = group["seeds"][seed][phase]["50"]["S0"]
                expected = set(base["domains"]) - {target}
                close(set(row["non_target_identity"][phase]), expected)
                for domain in sorted(expected):
                    identity = row["non_target_identity"][phase][domain]
                    close(identity, {"requests": base["domains"][domain]["metrics"]["all"]["n"],
                                     "score_mismatch_rows": 0, "max_abs_score_difference": 0,
                                     "ordered_top10_equal": True})
                    ref_checks[phase] += identity["requests"]
                if phase == "validation":
                    exact_retained = {d: {"delta_hit": 0, "deep": 0} for d in expected}
            by_seed.append(dict(group["seeds"][seed]["validation"]["50"],
                                LoRA={"selection_ndcg": curve[selected], "update_bytes": row["update_bytes"],
                                      "retained": exact_retained}))
            lora_test.append(100 * row["test"]["ndcg10"])
            lora_hit.append(100 * row["test"]["hit10"])
        current = policy(by_seed, extra_exact=("LoRA",))
        close(choices(current), stored["locked_choices"])
        old = group["expected_decisions"]["50"]
        old_choices = choices(old)
        close(old_choices["exact"], "S6")
        windows = validation_windows(split["targets"][target], old["validation_means"], old_choices, close)
        close(windows["conditional_windows"]["full"]["users"], cohort["long_covered_validation"][target])
        test = {
            m: [100 * phase_metrics(group, seed, "test", m, target)["ndcg10"] for seed in seeds]
            for m in old["validation_means"]
        }
        test["LoRA"] = lora_test

        def contrast(a, b):
            return paired([x - y for x, y in zip(test[a], test[b])])

        compact = old_choices["capped"]
        pair_names = {f"{compact}_minus_S6", "LoRA_minus_S0", "LoRA_minus_S6", f"LoRA_minus_{compact}"}
        recompute = None
        if full_bootstrap:
            from resampling import crossed_interval

            def recompute(bins):
                return crossed_interval(bins, bootstrap["draws"], bootstrap["rng_seed_base"] + index)

        boot = bootstrap_summary(bootstrap["targets"][target], test, cohort["long_covered_test"][target],
                                 pair_names, paired, close, recompute)
        selections = list(dict.fromkeys([*choices(current).values(), "LoRA"]))
        cap, uncapped = current["capped"], current["exact"]
        effects = {
            "choices": choices(current),
            "vs_base": {m: interval(contrast(m, "S0")) for m in selections},
            "capped_minus_uncapped": interval(contrast(cap, uncapped)),
        }
        output[target] = {
            "lora_means": {"validation_ndcg10_pct": 100 * current["validation_means"]["LoRA"]["ndcg"],
                            "test_ndcg10_pct": mean(lora_test), "test_hit10_pct": mean(lora_hit)},
            "figure_5": effects,
            "capped_update_bytes": current["validation_means"][cap]["bytes"],
            "uncapped_update_bytes": current["validation_means"][uncapped]["bytes"],
            "bootstrap": boot, "validation_windows": windows,
        }
    return {"targets": output, "non_target_request_model_comparisons": ref_checks,
            "bootstrap_rerun": full_bootstrap}


def replay_figure(group, seeds, paired):
    """Return the score and list-drift series rendered in the earlier Video Games figure."""
    methods = ("S4a", "S7", "S8", "Replay", "Distill_1", "Distill_4")
    return {
        domain: {
            m: {name: paired([100 * group["seeds"][s]["test"]["50"][m]["retained"][domain][metric] for s in seeds])
                for name, metric in (("hit_shift_pp", "delta_hit"), ("deep_pct", "deep"))}
            for m in methods
        } for domain in ("cds_vinyl", "movies_tv")
    }
