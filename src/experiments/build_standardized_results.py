"""Build an explicit dataset/baseline/generalization/comparison ledger.

Historical reports remain immutable. Legacy scopes stay separate; missing
identity evidence never becomes a verified paired adaptation gain.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "src/experiments"
OUT = EXP / "Standardized_8class_v1"
FEATURES = ("MFCC", "LogMel", "PCEN")
FAMILIES = {
    "zero_shot": "ZeroShot_strict_INT8_quantization_8class",
    "db3v_adaptation": "DB3V_strict_INT8_quantization_8class",
    "birdset_adaptation": "BirdSet_strict_INT8_quantization_8class",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    provenance = {}
    def track(path):
        relative = path.relative_to(ROOT).as_posix()
        provenance[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        return relative
    records, original = [], []
    def add(chain, family, feature, shots, policy, seed, precision, dataset, split, metric, level, n, value, evidence, identity, source):
        value = float(value)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid score {chain}/{metric}: {value}")
        records.append(dict(chain_id=chain, family=family, architecture="DS_CNN_Model", feature=feature,
                            requested_shots=shots, policy=policy, training_seed=seed, precision=precision,
                            dataset=dataset, split_id=split, metric=metric, aggregation=level, evaluation_items=n,
                            value=value, evidence=evidence, sample_identity_sha256=identity, source_report=source))
    for family, directory in FAMILIES.items():
        path = EXP / directory / "summary.csv"
        source = track(path)
        rows = read_csv(path)
        assert len(rows) == (3 if family == "zero_shot" else 27)
        for r in rows:
            original.append((family, r))
            assert r["strict_int8"].lower() == "true" and int(r["floating_point_tensor_count"]) == 0
            for precision, suffix in [("FP32", "fp32"), ("INT8", "int8")]:
                common = [r["chain_id"], family, r["feature"], r["requested_shots"], r["policy"], r["seed"], precision]
                add(*common, "Xeno-canto", "xeno_session_validation_480", "macro_f1", "recording", 480,
                    r[f"xeno_{suffix}_macro_f1"], "historical_report", "", source)
                db_common = r["db3v_scope"] == "common_source_grouped_20shot_heldout"
                add(*common, "DB3V", "db3v_common_source_grouped_20shot_heldout" if db_common else "db3v_full_1363_sources",
                    "macro_f1", "original_source_recording", 970 if db_common else 1363,
                    r[f"db3v_{suffix}_macro_f1"], "historical_report", "", source)
                for metric, column, n in [("top1_any_target", f"birdset_{suffix}_top1", 18265),
                                           ("singleton_supported_macro_f1", f"birdset_{suffix}_singleton_macro_f1", 9626)]:
                    add(*common, "BirdSet_SSW", r["birdset_scope"], metric, "clip_5s", n,
                        r[column], "historical_report", "", source)
    # Fresh reports contain model, input-array, runtime and sample-identity hashes.
    fresh = {}
    for folder in ("baselines", "adaptation_rechecks"):
        for path in sorted((OUT / folder).glob("*.json")):
            report = load(path); p = report["provenance"]
            assert report["status"] == "completed_desktop_inference"
            assert report["sample_counts"]["source_recordings"] == 970
            source = track(path)
            adaptation = p.get("adaptation")
            family = "db3v_adaptation_rechecked" if adaptation else "zero_shot_rechecked"
            chain = adaptation["chain_id"] if adaptation else f"zero_shot_{p['feature'].lower()}"
            add(chain, family, p["feature"], adaptation["requested_shots"] if adaptation else 0,
                adaptation["policy"] if adaptation else "baseline", adaptation["seed"] if adaptation else "",
                p["precision"], "DB3V", p["scope"], "macro_f1", "original_source_recording", 970,
                report["source_recording_metrics"]["macro_f1"], "new_desktop_inference", p["sample_identity_sha256"], source)
            fresh[(chain, p["precision"])] = (report, path)
    keys = [(r["chain_id"], r["precision"], r["dataset"], r["split_id"], r["metric"], r["evidence"]) for r in records]
    assert len(keys) == len(set(keys)), "Duplicate normalized result keys"
    write_csv(OUT / "results_long.csv", records)
    baseline = {r["feature"]: r for family, r in original if family == "zero_shot"}
    lines = ["# 规范化实验结果", "", "机读分数为 0–1，下表为百分数。v1 保留旧结果并补算公共 DB3V 基线；不包含新训练或新硬件实验。", "",
             "## Baseline 与外部零样本泛化", "",
             "| 前端 | 精度 | Xeno 验证 F1 | DB3V full 来源 F1（历史） | DB3V common 来源 F1（新补算） | BirdSet common Top-1 | BirdSet 纯单物种支持类 F1 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for feature in FEATURES:
        r = baseline[feature]
        for precision, suffix in [("FP32", "fp32"), ("INT8", "int8")]:
            item = fresh.get((r["chain_id"], precision))
            score = f"{item[0]['source_recording_metrics']['macro_f1']*100:.2f}" if item else "待补算"
            lines.append(f"| {feature} | {precision} | {float(r[f'xeno_{suffix}_macro_f1'])*100:.2f} | {float(r[f'db3v_{suffix}_macro_f1'])*100:.2f} | {score} | {float(r[f'birdset_{suffix}_top1'])*100:.2f} | {float(r[f'birdset_{suffix}_singleton_macro_f1'])*100:.2f} |")
    lines += ["", "Xeno 是选型验证集；DB3V full 与 common 不同分母；BirdSet 是多标签 Top-1，不能与单标签 Macro-F1 相减。",
              "BirdSet common 无 Setophaga_ruticilla 正例，支持类 F1 只覆盖有正例的类别。", "",
              "## 既有预选策略的适配结果", "", "只列原流程预先选中的策略，不按外部 test 重新选最大值。历史报告缺少当前样本身份 hash，此表为范围匹配的描述性并列，不计算未经身份复核的适配增益。", "",
              "| 适配域 | 前端 | shot | 策略 | seed数 | FP32 目标指标 | INT8 目标指标 | INT8 Xeno验证 F1 |",
              "|---|---|---:|---|---:|---:|---:|---:|"]
    groups = defaultdict(list)
    for family, r in original:
        if family != "zero_shot":
            groups[(family, r["feature"], int(r["requested_shots"]), r["policy"])].append(r)
    def fmt(values):
        return f"{statistics.mean(values)*100:.2f} ± {statistics.stdev(values)*100:.2f}" if len(values) > 1 else f"{values[0]*100:.2f}"
    for (family, feature, shot, policy), rows in sorted(groups.items()):
        assert len(rows) == 3 and {r["seed"] for r in rows} == {"42", "123", "2026"}
        domain = "db3v" if family == "db3v_adaptation" else "birdset"
        target = "macro_f1" if domain == "db3v" else "top1"
        lines.append(f"| {domain} | {feature} | {shot} | {policy} | 3 | {fmt([float(r[f'{domain}_fp32_{target}']) for r in rows])} | {fmt([float(r[f'{domain}_int8_{target}']) for r in rows])} | {fmt([float(r['xeno_int8_macro_f1']) for r in rows])} |")
    lines += ["", "± 为训练 seed 的样本 SD，不是 support 重采样方差或来源 bootstrap CI。DB3V 指标为源录音 Macro-F1，BirdSet 指标为五秒 Top-1。", ""]
    # Fully matched rechecks allow actual source-level paired uncertainty.
    paired = []
    for (chain, precision), (report, path) in sorted(fresh.items()):
        if not report["provenance"].get("adaptation"):
            continue
        p = report["provenance"]
        base_key = (f"zero_shot_{p['feature'].lower()}", precision)
        if base_key not in fresh:
            continue
        base, base_path = fresh[base_key]
        assert p["sample_identity_sha256"] == base["provenance"]["sample_identity_sha256"]
        assert p["dataset_hashes"] == base["provenance"]["dataset_hashes"]
        for key in ("runtime", "batch_size", "tensorflow_version", "scope"):
            assert p[key] == base["provenance"][key]
        a = read_csv(path.with_suffix(".source_predictions.csv"))
        b = read_csv(base_path.with_suffix(".source_predictions.csv"))
        track(path.with_suffix(".source_predictions.csv"))
        track(base_path.with_suffix(".source_predictions.csv"))
        assert len(a) == len(b) == 970
        assert [(x["source_id"], x["label"]) for x in a] == [(x["source_id"], x["label"]) for x in b]
        y = np.array([int(x["label"]) for x in a])
        pa = np.array([[float(x[f"p{k}"]) for k in range(8)] for x in a]).argmax(axis=1)
        pb = np.array([[float(x[f"p{k}"]) for k in range(8)] for x in b]).argmax(axis=1)
        def f1(pred, idx):
            cm = np.bincount(y[idx]*8+pred[idx], minlength=64).reshape(8,8)
            den = cm.sum(0)+cm.sum(1)
            return np.divide(2*np.diag(cm),den,out=np.zeros(8),where=den!=0).mean()
        assert math.isclose(f1(pa, np.arange(len(y))), report["source_recording_metrics"]["macro_f1"], abs_tol=1e-12)
        assert math.isclose(f1(pb, np.arange(len(y))), base["source_recording_metrics"]["macro_f1"], abs_tol=1e-12)
        rng = np.random.default_rng(20261023)
        strata = [np.flatnonzero(y == k) for k in range(8)]
        deltas = []
        for _ in range(2000):
            idx = np.concatenate([rng.choice(s,len(s),replace=True) for s in strata])
            deltas.append((f1(pa,idx)-f1(pb,idx))*100)
        lo, hi = np.quantile(deltas,[.025,.975])
        paired.append(dict(chain_id=chain,precision=precision,baseline_macro_f1=base["source_recording_metrics"]["macro_f1"],
                           adapted_macro_f1=report["source_recording_metrics"]["macro_f1"],
                           delta_pp=(report["source_recording_metrics"]["macro_f1"]-base["source_recording_metrics"]["macro_f1"])*100,
                           paired_source_bootstrap_ci95_low_pp=float(lo),paired_source_bootstrap_ci95_high_pp=float(hi),
                           n_sources=970,bootstrap_seed=20261023,bootstrap_replicates=2000))
    write_csv(OUT / "verified_adaptation_deltas.csv", paired)
    lines += ["## 新补算：同模型、同 query、同运行时的适配对照", "",
              "代表组为历史预选的 LogMel 20-shot bn_head_replay，按既有推荐事先确定，不是本轮按 test 选择。区间只反映固定模型的来源抽样，不覆盖训练、support 或地点不确定性。", "",
              "| 链路 | 精度 | 零样本 F1 | 适配 F1 | 差值 pp | 配对来源 bootstrap 95% CI（pp） |",
              "|---|---|---:|---:|---:|---|"]
    for r in paired:
        lines.append(f"| {r['chain_id']} | {r['precision']} | {r['baseline_macro_f1']*100:.2f} | {r['adapted_macro_f1']*100:.2f} | {r['delta_pp']:+.2f} | [{r['paired_source_bootstrap_ci95_low_pp']:+.2f}, {r['paired_source_bootstrap_ci95_high_pp']:+.2f}] |")
    for precision in ("FP32", "INT8"):
        matched = [r for r in paired if r["precision"] == precision]
        if len(matched) == 3:
            mean = statistics.mean(r["adapted_macro_f1"] for r in matched) * 100
            sd = statistics.stdev(r["adapted_macro_f1"] for r in matched) * 100
            delta = statistics.mean(r["delta_pp"] for r in matched)
            lines.append(f"\n{precision} 三 seed 适配均值 {mean:.2f}% ± {sd:.2f}%，相对固定零样本差值均值 {delta:+.2f} pp。")
    if paired and all(r["paired_source_bootstrap_ci95_low_pp"] <= 0 <= r["paired_source_bootstrap_ci95_high_pp"] for r in paired):
        lines.append("\n以上各 seed 的配对来源区间均包含零，不能据此宣称已确认适配收益或显著退化；不能把未显著差异解释为等价。")
    if not paired:
        lines += ["| 待完整补算 | — | — | — | — | — |"]
    manifest_path = ROOT / "src/dataset_processing/output/LogMel_DB3V_external_split_20shot_8class/manifest.json"
    manifest = load(manifest_path); track(manifest_path)
    sources = {str(r["source_recording_id"]): (int(r["region"]),int(r["label"])) for r in manifest}
    coverage = []
    for region in (1,2,3):
        c = Counter(label for reg,label in sources.values() if reg==region)
        coverage.append(dict(region=region,independent_sources=sum(c.values()),positive_classes=len(c),class_counts=[c[k] for k in range(8)]))
    bird_path = EXP / "BirdSet_common_test_8class/test_protocol.json"
    bird = load(bird_path); track(bird_path)
    gaps = [
        dict(id="G01",priority="P0",status="completed" if sum(1 for (c,_) in fresh if c.startswith('zero_shot_'))==6 else "partial",item="三前端两精度 DB3V common 同口径基线",evidence="baselines/*.json"),
        dict(id="G02",priority="P0",status="completed" if len(paired)==6 else "partial",item="LogMel 20-shot 三 seed 适配配对复验及来源 CI",evidence="verified_adaptation_deltas.csv"),
        dict(id="G03",priority="P0",status="needs_new_independent_data",item="DB3V region 2 common 仅 3 条来源且仅 1 类，不能证明八类地区泛化",evidence="coverage.json"),
        dict(id="G04",priority="P0",status="needs_new_independent_data",item="BirdSet common 缺少 Setophaga_ruticilla 正例",evidence=bird_path.relative_to(ROOT).as_posix()),
        dict(id="G05",priority="P1",status="requires_new_training",item="三前端 baseline 多个独立训练 seed；公平架构对照尚未形成",evidence="现有 Feature_comparison_8class 每前端一个模型，不用置信区间替代训练方差"),
        dict(id="G06",priority="P1",status="requires_new_split_and_training",item="重复 support draw，独立盲测与跨地点/时间复验",evidence="现有三 seed 共享外部 support；重新分割已见 test 不能使其成为盲测"),
        dict(id="G07",priority="P1",status="requires_hardware_measurement",item="新版模型/前端实板一致性、麦克风、峰值 RAM、连续实时性和功耗",evidence="历史实板结果和 GIF 回放不替代新模型实测"),
        dict(id="G08",priority="P1",status="remaining_rechecks",item="其余前端/shot 的适配配对来源置信区间",evidence="历史均值/SD 仍可描述，精确身份配对区间需逐模型重新推理"),
    ]
    (OUT / "coverage.json").write_text(json.dumps({"db3v_common":coverage,"birdset_common":bird["sample_specification"]},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    legacy = []
    for feature in FEATURES:
        path = EXP / f"Feature_comparison_8class/{feature}/DB3V_common_20shot_heldout_evaluation_summary.csv"
        old = read_csv(path)
        pooled = [r for r in old if r["scope"] == "pooled" and r["level"] == "recording_level"]
        assert len(pooled) == 1
        blocks = int(pooled[0]["recordings"])
        legacy.append({"report":track(path),"feature":feature,"observed_blocks":blocks,"expected_current_blocks":7660,
                       "has_source_recording_level":any(r["level"] == "source_recording_level" for r in old),
                       "excluded_from_current_comparison":blocks != 7660 or not any(r["level"] == "source_recording_level" for r in old)})
    (OUT / "legacy_report_audit.json").write_text(json.dumps(legacy,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    protocol = {"protocol_id":"standardized_8class_v1","date":"2026-10-23",
                "training_database":"Xeno-canto","training_recordings":1920,"validation_recordings":480,
                "baseline_architecture":"DS_CNN_Model","primary_feature":"LogMel",
                "primary_selection_rule":"Xeno source-grouped validation only; never external query",
                "label_contract":"shared/deployment_contract.json","features":["MFCC","LogMel","PCEN"],
                "external_partitions":["db3v_full_1363_sources","db3v_common_source_grouped_20shot_heldout","common_20shot_heldout_197_recordings"],
                "result_key":["chain_id","precision","dataset","split_id","metric","evidence"],
                "score_units":"fraction_0_1","display_units":"percent","difference_units":"percentage_points",
                "pairing_requirements":["sample_identity_sha256","dataset_hashes","precision","feature","metric","aggregation","label_coverage","runtime"],
                "historical_inference_status":"report-only unless explicitly rechecked",
                "scope":"Desktop experiment normalization; no claims of new training or hardware completion"}
    (OUT / "protocol.json").write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (OUT / "gaps.json").write_text(json.dumps(gaps,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (OUT / "provenance.json").write_text(json.dumps({"protocol_id":"standardized_8class_v1","source_report_sha256":provenance,"normalized_rows":len(records)},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    lines += ["", "## 数据覆盖与尚缺实验", "", "| 缺口 | 优先级 | 状态 | 内容 |", "|---|---|---|---|"]
    lines += [f"| {g['id']} | {g['priority']} | {g['status']} | {g['item']} |" for g in gaps]
    lines += ["", "DB3V common 各地区来源/类别计数：", ""]
    lines += [f"- region {r['region']}: {r['independent_sources']} 条独立来源，{r['positive_classes']}/8 类，类别计数 {r['class_counts']}" for r in coverage]
    lines += ["", "相同 query 上，适配结果可以低于零样本；本台账不将已完成适配等同于已证实收益。", ""]
    (OUT / "RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps({"rows":len(records),"new_verified_reports":len(fresh),"verified_adaptation_pairs":len(paired),"output":str(OUT)},ensure_ascii=False))


if __name__ == "__main__":
    main()
