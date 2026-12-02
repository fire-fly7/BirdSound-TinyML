"""Summarize existing paired reports without retraining or selecting a model.

Run from any directory. Uses only the Python standard library. Reported deltas
are INT8 minus FP32 in percentage points, never adaptation versus zero-shot.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "zero_shot": "ZeroShot_strict_INT8_quantization_8class/summary.csv",
    "db3v_adapted": "DB3V_strict_INT8_quantization_8class/summary.csv",
    "birdset_adapted": "BirdSet_strict_INT8_quantization_8class/summary.csv",
}
METRICS = {
    "xeno_macro_f1": ("xeno_fp32_macro_f1", "xeno_int8_macro_f1"),
    "db3v_macro_f1": ("db3v_fp32_macro_f1", "db3v_int8_macro_f1"),
    "birdset_top1": ("birdset_fp32_top1", "birdset_int8_top1"),
    "birdset_singleton_macro_f1": (
        "birdset_fp32_singleton_macro_f1", "birdset_int8_singleton_macro_f1"
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs/research_next/audit")
    args = parser.parse_args()
    records, provenance, seen = [], [], set()
    groups = defaultdict(list)
    scopes = defaultdict(set)
    counts = Counter()
    for source_family, relative in SOURCES.items():
        path = ROOT / "src/experiments" / relative
        provenance.append({"path": path.relative_to(ROOT).as_posix(),
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        expected = 3 if source_family == "zero_shot" else 27
        if len(rows) != expected:
            raise ValueError(f"{path}: expected {expected} models, got {len(rows)}")
        for row in rows:
            chain = row["chain_id"]
            if chain in seen:
                raise ValueError(f"Duplicate chain: {chain}")
            seen.add(chain)
            if row["strict_int8"].lower() != "true" or int(row["floating_point_tensor_count"]) != 0:
                raise ValueError(f"Non-integer model reported: {chain}")
            counts[source_family] += 1
            scopes[source_family].add((row["db3v_scope"], row["db3v_metric_level"], row["birdset_scope"]))
            record = {"chain_id": chain, "family": source_family, "feature": row["feature"],
                      "shots": row["requested_shots"], "policy": row["policy"], "seed": row["seed"],
                      "db3v_scope": row["db3v_scope"], "db3v_metric_level": row["db3v_metric_level"],
                      "birdset_scope": row["birdset_scope"]}
            for metric, (fp_key, int_key) in METRICS.items():
                fp, integer = float(row[fp_key]), float(row[int_key])
                if not all(math.isfinite(v) and 0 <= v <= 1 for v in (fp, integer)):
                    raise ValueError(f"Invalid metric in {chain}: {metric}")
                delta = (integer - fp) * 100
                # Check existing delta field too, so a stale summary cannot pass silently.
                delta_key = {"xeno_macro_f1": "xeno_macro_f1_delta", "db3v_macro_f1": "db3v_macro_f1_delta",
                             "birdset_top1": "birdset_top1_delta",
                             "birdset_singleton_macro_f1": "birdset_singleton_macro_f1_delta"}[metric]
                if not math.isclose(delta / 100, float(row[delta_key]), abs_tol=1e-10):
                    raise ValueError(f"Inconsistent delta: {chain}/{metric}")
                record[f"{metric}_fp32_pct"] = fp * 100
                record[f"{metric}_int8_pct"] = integer * 100
                record[f"{metric}_delta_pp"] = delta
                groups[(source_family, row["feature"], metric)].append(delta)
            for domain in ("xeno", "db3v", "birdset"):
                saturation = float(row[f"{domain}_input_saturation"])
                if not math.isfinite(saturation) or not 0 <= saturation <= 1:
                    raise ValueError(f"Invalid saturation: {chain}/{domain}")
                record[f"{domain}_input_saturation_pct"] = saturation * 100
            records.append(record)
    stats = [{"family": family, "feature": feature, "metric": metric, "n": len(values),
              "mean_delta_pp": statistics.mean(values), "min_delta_pp": min(values),
              "max_delta_pp": max(values), "negative_delta_models": sum(v < 0 for v in values)}
             for (family, feature, metric), values in sorted(groups.items())]
    report = {
        "schema_version": 1, "kind": "derived_existing_report_audit_not_new_experiment",
        "model_counts": dict(counts), "source_reports": provenance,
        "scopes": {k: [list(v) for v in sorted(vals)] for k, vals in scopes.items()},
        "comparison_guard": "Only same-model FP32/INT8 pairs. Do not subtract adapted held-out DB3V from full-set zero-shot DB3V.",
        "statistical_guard": "Group means describe selected models across shots/policies/seeds; they are not confidence intervals or independent replications.",
        "diagnostic_guard": "Low input saturation does not exclude internal activation, BN folding or weight quantization errors.",
        "group_statistics": stats,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "paired_models.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# 既有 INT8 配对结果诊断", "", "本报告仅重算已有结果，不包含新训练或新实板测量。差值为 INT8 − FP32，单位为百分点。", "",
             "| 家族 | 特征 | 指标 | 模型数 | 平均差值 pp | 最小差值 pp | 最大差值 pp |",
             "|---|---|---|---:|---:|---:|---:|"]
    for g in stats:
        lines.append(f"| {g['family']} | {g['feature']} | {g['metric']} | {g['n']} | {g['mean_delta_pp']:.3f} | {g['min_delta_pp']:.3f} | {g['max_delta_pp']:.3f} |")
    lines += ["", "同家族同特征中可能混合 shot/策略；以上均值只描述已选模型，不用于方法排名。",
              "DB3V 零样本完整集与适配公共 held-out 的分母不同，不能据此计算适配收益。",
              "输入饱和率不是内部层量化误差的充分诊断。逐模型输入饱和率见 paired_models.csv。", ""]
    (args.output_dir / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"models": len(records), "counts": dict(counts), "output_dir": str(args.output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
