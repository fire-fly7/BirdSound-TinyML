"""Summarize bounded pilots without promoting exploratory findings to paper claims."""
import argparse
import csv
from pathlib import Path
import numpy as np
from research_pipeline import ROOT, digest, read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "paper/evidence/dynamic_fusion")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    text = ["# 动态融合开发筛选与机制诊断", "",
        "所有数字都是八类、单种子、小数据子集上的 FP32 开发结果，不是九类、外部泛化或最终模型排名。", "",
        "## 首轮短训练及归一化诊断", "",
        "首轮每组最多五轮，BN momentum=0.99。多数模型出现单类别预测；不能据此给特征排名。",
        "对相同检查点，只用训练子集分层重估 BN 统计，保留卷积、分类头与门控权重。",
        "以下为源验证录音级 Macro-F1（%）。BN 诊断本身不是正式训练协议。", "",
        "| 第二特征 | 门控 | 原始 | 训练数据重估 BN 后 | 固定训练平均门控 |",
        "|---|---|---:|---:|---:|"]
    hashes = {}
    initial = ROOT / "exports/dynamic_fusion_pilot_v1"
    bn = initial / "bn_diagnostic/summary.json"
    if bn.exists():
        hashes[str(bn.relative_to(ROOT))] = digest(bn)
        for row in read(bn)["rows"]:
            text.append(f"| {row['feature']} | {row['mode']} | {100*row['original_macro_f1']:.2f} | "
                        f"{100*row['recalibrated_macro_f1']:.2f} | {100*row['frozen_mean_macro_f1']:.2f} |")
    text += ["", "## 第二轮训练稳定性复核", "",
        "保留相同 96/48 条训练/验证源录音；最多 20 轮，BN momentum=0.9，早停耐心六轮。",
        "v2 复核 PCEN/MFCC；v3 在相同抽样、归一化、种子和训练预算下补 Delta/Median/重复 LogMel。",
        "所有组分配参数均为 59,466；有效门控自由度仍不同。原单 DS-CNN 预算不同。", "",
        "| 第二特征 | 门控 | 源验证 F1 | 固定训练均值 F1 | 录音平均门控 F1 | 置乱录音门控 F1 | 门控标准差 |",
        "|---|---|---:|---:|---:|---:|---:|"]
    latest = ROOT / "exports/dynamic_fusion_pilot_v2"
    extension = ROOT / "exports/dynamic_fusion_pilot_v3"
    if (extension / "protocol.json").exists():
        a, b = read(latest / "protocol.json"), read(extension / "protocol.json")
        for key in ("prepared_sha256", "normalization", "selection", "seed", "epochs", "bn_momentum", "patience", "implementation_sha256"):
            if a[key] != b[key]:
                raise ValueError(f"Incomparable pilot extensions: {key}")
    reports = sorted((latest / "runs").glob("*/results.json")) + sorted((extension / "runs").glob("*/results.json"))
    perturbations, coverage = [], []
    for path in reports:
        report = read(path)
        if report["model_sha256"] != digest(path.parent / "model.keras"):
            raise ValueError("Model identity changed")
        hashes[str(path.relative_to(ROOT))] = digest(path)
        m = report["metrics"]
        std = report["gate_std"][0]
        text.append(f"| {report['feature']} | {report['mode']} | {100*m['clean']['macro_f1']:.2f} | "
                    f"{100*m['train_mean']['macro_f1']:.2f} | {100*m['recording_mean']['macro_f1']:.2f} | "
                    f"{100*np.mean(report['shuffled_macro_f1']):.2f} | {std:.4f} |")
        scores = np.load(path.parent / "validation_scores.npy")
        coverage.append(dict(feature=report["feature"], mode=report["mode"],
                             predicted_window_classes=int(len(np.unique(scores.argmax(axis=1))))))
        for condition, values in report["perturbations"].items():
            perturbations.append(dict(feature=report["feature"], mode=report["mode"], condition=condition,
                live_macro_f1=values["live"]["macro_f1"],
                frozen_clean_gate_macro_f1=values["clean_gates_frozen"]["macro_f1"],
                live_minus_frozen=values["live"]["macro_f1"]-values["clean_gates_frozen"]["macro_f1"],
                corrupted_branch_gate_change=values["branch_weight_change"]))
    if perturbations:
        with (args.output / "feature_perturbations.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(perturbations[0]))
            writer.writeheader()
            writer.writerows(perturbations)
    text += ["", "## 同检查点门控变化发生在哪个尺度", "",
        "差值单位为百分点。均值/置乱列使用同一动态模型；不跨模型归因。", "",
        "| 特征 | 动态减固定融合 | 动态减本录音平均门控 | 本录音平均减置乱录音平均门控 |",
        "|---|---:|---:|---:|"]
    loaded = [read(p) for p in reports]
    for feature in sorted({r["feature"] for r in loaded}):
        dynamic = next((r for r in loaded if r["feature"] == feature and r["mode"] == "dynamic"), None)
        uniform = next((r for r in loaded if r["feature"] == feature and r["mode"] == "uniform"), None)
        if dynamic is None or uniform is None:
            continue
        m = dynamic["metrics"]
        cross_model = 100*(m["clean"]["macro_f1"]-uniform["metrics"]["clean"]["macro_f1"])
        within = 100*(m["clean"]["macro_f1"]-m["recording_mean"]["macro_f1"])
        across = 100*(m["recording_mean"]["macro_f1"]-np.mean(dynamic["shuffled_macro_f1"]))
        text.append(f"| {feature} | {cross_model:+.2f} | {within:+.2f} | {across:+.2f} |")
    text += ["", "## 如何判断机制", "",
        "1. 动态组胜过相同双编码器静态组，才能初步支持动态计算具有价值；单种子差值不能证明稳定收益。",
        "2. 同一检查点替换成训练平均门控后仍相当，说明逐窗门控变化未被证明必要。",
        "3. 置乱应对比录音平均门控，避免把移除窗内变化造成的影响混入。",
        "4. feature_perturbations.csv 比较特征受扰后的重算/冻结门控；特征扰动不是波形噪声。",
        "5. 门控偏向某分支既可能来自可靠性、分支特征幅度，也可能来自背景捷径；不能仅凭权重大小解释。", "",
        f"稳定性复核与补充已完成 {len(reports)}/15 组。还缺全数据三种子、独立确认、单特征训练及严格 INT8 机制实验。",
        "本报告不报告显著性、真实噪声 SNR 或当前板端性能。"]
    (args.output / "RESULTS.md").write_text("\n".join(text)+"\n", encoding="utf-8")
    write(args.output / "provenance.json", dict(source_sha256=hashes, second_round_completed=len(reports),
        expected=15, prediction_class_counts=coverage, status="exploratory_not_confirmatory"))
    print(dict(second_round_completed=len(reports), output=str(args.output)))


if __name__ == "__main__":
    main()
