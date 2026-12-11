"""Generate the single-manuscript tables from the saved per-seed CPU records."""
import argparse
import csv
import io
import json
from pathlib import Path
from statistics import mean

from reproduce_selected import phase_metrics

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {"video_games": "Video Games", "cds_vinyl": "CDs & Vinyl",
           "shopping": "Shopping", "restaurants": "Restaurants"}
DOMAINS = {**TARGETS, "movies_tv": "Movies & TV", "beauty_spas": "Beauty & Spas"}
SCOPES = {"S0": "Base", "S4a": "Additive Time", "S5": "DeltaGate",
          "LoRA": "LoRA + Time", "S6": "Head + Time", "S8": "Shared FT",
          "S7": "Regularized Shared", "Replay": "Label Replay"}


def single_count(values):
    counts = set(values)
    if len(counts) != 1:
        raise ValueError(f"Different request counts across matched seeds: {counts}")
    return counts.pop()


def tables(records, routed, bootstrap):
    seeds = [str(value) for value in records["seeds"]]
    scores = []
    contrasts = []
    for target, label in TARGETS.items():
        group = records["groups"]["sasrec-" + target]
        lora = routed["targets"][target]
        runs = [group["seeds"][s] for s in seeds]
        others = sorted(runs[0]["test"]["50"]["S0"]["retained"])
        assert len(others) == 2
        validation, test = {}, {}
        for method, name in SCOPES.items():
            if method == "LoRA":
                fits = [lora["by_seed"][s] for s in seeds]
                measure = [fit["test"] for fit in fits]
                validation[method] = mean(100 * fit["validation"]["ndcg10"] for fit in fits)
            else:
                measure = [phase_metrics(group, s, "test", method, target) for s in seeds]
                validation[method] = 100 * mean(phase_metrics(group, s, "validation", method, target)["ndcg10"] for s in seeds)
            test[method] = [100 * m["ndcg10"] for m in measure]
            row = {"target": label, "scope_id": method, "scope": name,
                   "target_covered_returns": single_count(m["n"] for m in measure),
                   "target_ndcg10_pct": mean(test[method]),
                   "target_hit10_pct": 100 * mean(m["hit10"] for m in measure)}
            for index, domain in enumerate(others, start=1):
                n = single_count(phase_metrics(group, s, "test", "S0", domain, "all")["n"] for s in seeds)
                if method == "LoRA":
                    for fit in fits:
                        identity = fit["non_target_identity"]["test"][domain]
                        assert identity == {"requests": n, "ordered_top10_equal": True,
                                            "score_mismatch_rows": 0, "max_abs_score_difference": 0}
                    delta_hit, deep = 0.0, 0.0
                else:
                    retained = [run["test"]["50"][method]["retained"][domain] for run in runs]
                    delta_hit = 100 * mean(m["delta_hit"] for m in retained)
                    deep = 100 * mean(m["deep"] for m in retained)
                prefix = f"non_target_{index}_"
                row[prefix + "domain"] = DOMAINS[domain]
                row[prefix + "requests"] = n
                row[prefix + "delta_hit_pp"] = delta_hit
                row[prefix + "deep_pct"] = deep
            scores.append(row)
        chosen = lora["locked_choices"]
        cap, head = chosen["capped"], chosen["exact"]
        difference = mean(a - b for a,b in zip(test[cap], test[head]))
        interval = bootstrap["targets"][target][f"{cap}_minus_{head}"]
        assert abs(difference - interval["mean_pp"]) < 1e-12
        lower, upper = interval["crossed_percentile95_pp"]
        contrasts.append({"target": label, "selected": SCOPES[cap],
                          "validation_pp": validation[cap] - validation[head], "test_pp": difference,
                          "low_pp": lower, "high_pp": upper})
    with (ROOT / "records/video_games_per_user_scores.csv").open(newline="") as stream:
        legacy = list(csv.DictReader(stream))
    group = records["groups"]["sasrec-video_games"]
    protocols = []
    for method in ("S0", "S4a", "S5", "S6", "S7", "S8"):
        rows = [row for row in legacy if row["scope_id"] == method]
        assert len(rows) == len(seeds) and {row["seed"] for row in rows} == set(seeds)
        calendar = [s["test"]["10"][method]["domains"]["video_games"]["metrics"]["long_known"]
                    for s in (group["seeds"][seed] for seed in seeds)]
        for protocol, stats, count_field in [("per-user", rows, "requests"),
                                               ("common-calendar", calendar, "n")]:
            protocols.append({"protocol": protocol, "scope_id": method, "scope": SCOPES[method],
                              "covered_test_returns": single_count(int(m[count_field]) for m in stats),
                              "test_ndcg10_pct": 100 * mean(float(m["ndcg10"]) for m in stats),
                              "test_hit10_pct": 100 * mean(float(m["hit10"]) for m in stats)})
    return {"test_all_scopes.csv": scores, "selected_returns.csv": contrasts,
            "video_games_protocol_scores.csv": protocols}


def as_csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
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
              for f in ("paired_records.json", "routed_lora.json", "paired_bootstrap.json")]
    generated = tables(*inputs)
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
        for name, rows in generated.items():
            (args.export / name).write_text(as_csv(rows))
    else:
        check_tables(generated)
        print("Verified the 32 test rows, four paired figure rows and twelve protocol rows.")
