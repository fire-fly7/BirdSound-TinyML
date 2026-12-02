"""Build paper tables and class diagnostics from existing results, without training."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper/evidence"
SEEDS = (42, 123, 2026)
METRICS = ("xeno_macro_f1", "db3v_macro_f1", "ssw_top1", "ssw_singleton_macro_f1")
ARMS = dict(logmel="LogMel", pcen="PCEN", logmel_pcen="Raw fusion",
            early_same="Standardized same-frame fusion", early_temporal="Three-frame early fusion",
            residual_same="Same-frame residual", residual_temporal="Three-frame residual")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files, summaries, diagnostics = {}, [], []
    for arm, title in ARMS.items():
        root = ROOT / "exports" / ("channel_fusion_8class_v1" if arm in ("logmel", "pcen", "logmel_pcen")
                                   else "pcen_temporal_fusion_v1")
        for precision in ("FP32", "INT8"):
            values = []
            for seed in SEEDS:
                path = root / f"{arm}_{seed}" / f"{precision}.json"
                data = json.loads(path.read_text(encoding="utf-8"))
                files[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
                row = data["summary"]
                assert row["seed"] == seed and row["arm"] == arm and row["precision"] == precision
                values.append(row)
                for dataset, metric in (("Xeno validation", data["xeno"]["recording_level"]),
                                        ("DB3V source", data["db3v"]["pooled"]["source_recording_level"])):
                    for species, score in metric["per_class"].items():
                        diagnostics.append(dict(arm=arm, model_precision=precision, seed=seed,
                            dataset=dataset, species=species, **score))
            summaries.append(dict(arm=arm, title=title, precision=precision, seeds=list(SEEDS),
                parameters=values[0]["parameters"], int8_bytes=values[0].get("int8_bytes"),
                metrics={key: dict(mean=mean(v[key] for v in values),
                                   sd=stdev(v[key] for v in values)) for key in METRICS}))
    expected = json.loads((ROOT / "exports/pcen_temporal_fusion_v1/summary.json").read_text())
    for row in summaries:
        old = next(g for g in expected["groups"] if (g["arm"], g["precision"]) == (row["arm"], row["precision"]))
        for key in METRICS:
            for stat in ("mean", "sd"):
                assert abs(row["metrics"][key][stat] - old["metrics"][key][stat]) < 1e-10
    table = ["# Existing eight-class development results", "",
             "Percent; mean ± sample SD over three training seeds. External recordings are shared across seeds.", "",
             "| Method | Precision | Xeno Macro-F1 | DB3V Macro-F1 | SSW Top-1 | SSW singleton Macro-F1 |",
             "|---|---|---:|---:|---:|---:|"]
    for row in summaries:
        cells = [f"{100 * row['metrics'][m]['mean']:.2f} ± {100 * row['metrics'][m]['sd']:.2f}" for m in METRICS]
        table.append("| " + " | ".join([row["title"], row["precision"], *cells]) + " |")
    (OUT / "main_results.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    with (OUT / "class_diagnostics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(diagnostics[0]))
        writer.writeheader()
        writer.writerows(diagnostics)
    diagnosis = ["# 源录音级物种诊断（INT8）", "",
        "三种子 F1 均值，单位 %。这是描述性诊断，不包含独立确认或显著性检验。", "",
        "| 数据集 | 物种 | LogMel | 标准化同帧融合 | 差值（百分点） |",
        "|---|---|---:|---:|---:|"]
    for dataset in ("Xeno validation", "DB3V source"):
        species_names = sorted({r["species"] for r in diagnostics if r["dataset"] == dataset})
        rows = []
        for species in species_names:
            scores = [mean(r["f1"] for r in diagnostics if r["dataset"] == dataset
                           and r["species"] == species and r["arm"] == arm and r["model_precision"] == "INT8")
                      for arm in ("logmel", "early_same")]
            rows.append((species, *scores))
        for species, baseline, fusion in sorted(rows, key=lambda r: r[2]):
            diagnosis.append(f"| {dataset} | {species} | {100*baseline:.2f} | {100*fusion:.2f} | {100*(fusion-baseline):+.2f} |")
    diagnosis += ["", "听审应按类别与源录音平衡抽样，包含改善、退化及共同失败；",
                  "需核验片段中的目标声、混合物种、背景及标注。仅凭 F1 无法判定噪声或地域差异是原因。"]
    (OUT / "class_diagnosis.md").write_text("\n".join(diagnosis) + "\n", encoding="utf-8")
    payload = dict(status="eight_class_development_evidence_only", groups=summaries,
                   source_report_sha256=files,
                   limitations=["No verified nine-class training results", "No independent confirmation cohort",
                                "Normalization/capacity controls incomplete", "No current board evidence",
                                "Seed SD is not recording-level statistical uncertainty"])
    (OUT / "evidence.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(reports=len(files), summary_groups=len(summaries),
                          class_rows=len(diagnostics), output=str(OUT))))


if __name__ == "__main__":
    main()
