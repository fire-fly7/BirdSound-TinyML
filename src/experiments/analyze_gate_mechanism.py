"""Exact gate-logit decomposition and source-referenced norm intervention, FP32 pilot only."""
from pathlib import Path
import numpy as np
import tensorflow as tf
from run_dynamic_fusion import (ROOT, FeatureGate, WeightedConcat, encode, predict_head,
                                recording_metrics, CONTRACT, read, write, digest)


def norm_context(embeddings, references):
    return np.concatenate([h * r / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-8)
                           for h, r in zip(embeddings, references)], axis=1)


def main():
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    pilot = ROOT / "exports/dynamic_fusion_pilot_v2"
    directory = pilot / "dataset"
    output = ROOT / "paper/evidence/dynamic_fusion"
    output.mkdir(parents=True, exist_ok=True)
    protocol = read(pilot / "protocol.json")
    for filename, sha in protocol["prepared_sha256"].items():
        if digest(directory / filename) != sha:
            raise ValueError("Pilot data identity changed")
    y = np.load(directory / "validation_label.npy")
    index = np.load(directory / "validation_index.npy")
    def score(p):
        return recording_metrics(y, p, index, CONTRACT["labels"])["macro_f1"]
    all_rows = []
    text = ["# 动态门控的幅度响应诊断", "",
        "仅针对第二轮八类小数据 FP32 开发模型；特征空间扰动，不是物理声学噪声。",
        "将门控分支的 logit 差变化精确分解为相对干净嵌入的径向与正交方向项。",
        "径向项不等同于音量，正交项不等同于语义。使用训练嵌入平均范数作额外门控干预，不改变分类分支嵌入。", "",
        "| 特征 | 受损分支 | 扰动标准差 | 受损权重变化 | logit变化 | 径向项 | 方向项 | 活门控F1 | 冻结F1 | 范数固定门控F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for feature in ("PCEN", "MFCC", "DeltaLogMel"):
        model_pilot = ROOT / "exports/dynamic_fusion_pilot_v3" if feature == "DeltaLogMel" else pilot
        if read(model_pilot / "protocol.json")["prepared_sha256"] != protocol["prepared_sha256"]:
            raise ValueError("Incomparable mechanism pilot arrays")
        path = model_pilot / "runs" / f"LogMel_{feature}_dynamic"
        report = read(path / "results.json")
        if report["protocol_sha256"] != digest(model_pilot / "protocol.json"):
            raise ValueError("Protocol identity changed")
        if digest(path / "model.keras") != report["model_sha256"]:
            raise ValueError("Model identity changed")
        tf.keras.backend.clear_session()
        model = tf.keras.models.load_model(path / "model.keras", compile=False)
        gate = next(layer for layer in model.layers if isinstance(layer, FeatureGate))
        mix = next(layer for layer in model.layers if isinstance(layer, WeightedConcat))
        probe = tf.keras.Model(model.inputs, [model.output, gate.output, *mix.input[:2]])
        head = model.get_layer("head")
        arrays = {s: [np.load(directory / f"{s}_{f}.npy") for f in ("LogMel", feature)]
                  for s in ("train", "validation")}
        p, clean_gates, h1, h2 = encode(probe, *arrays["validation"])
        train_embeddings = encode(probe, *arrays["train"])[2:]
        references = [float(np.linalg.norm(h, axis=1).mean()) for h in train_embeddings]
        normalized_clean = gate(norm_context((h1, h2), references)).numpy()
        clean = dict(feature=feature, source_reference_norms=references, clean_f1=score(p),
                     normalized_gate_clean_f1=score(predict_head(head, h1, h2, normalized_clean)))
        source_gates = np.stack([clean_gates[index == i].mean(axis=0) for i in np.unique(index)])
        source_labels = np.array([y[index == i][0] for i in np.unique(index)])
        variance = float(np.sum((source_gates[:, 0]-source_gates[:, 0].mean())**2))
        between = sum(np.sum(source_labels == c) *
            (source_gates[source_labels == c, 0].mean()-source_gates[:, 0].mean())**2 for c in range(8))
        clean["gate_class_eta_squared"] = float(between/variance) if variance > 1e-12 else None
        clean["per_class_left_gate"] = {name: float(source_gates[source_labels == c, 0].mean())
                                         for c, name in enumerate(CONTRACT["labels"])}
        weights, _ = gate.projection.get_weights()
        rng = np.random.default_rng(20261113)
        for _ in range(20):
            rng.permutation(len(np.unique(index)))
        for side in (0, 1):
            h = (h1, h2)[side]
            coefficient = weights[side*128:(side+1)*128, side] - weights[side*128:(side+1)*128, 1-side]
            for strength in (.5, 1.0):
                values = [x.copy() for x in arrays["validation"]]
                values[side] += rng.normal(0, strength, values[side].shape).astype(np.float32)
                changed, new_gates, a, b = encode(probe, *values)
                difference = (a, b)[side] - h
                radial = h * (np.sum(difference*h, axis=1, keepdims=True) /
                              np.maximum(np.sum(h*h, axis=1, keepdims=True), 1e-8))
                radial_logit = radial @ coefficient
                angular_logit = (difference-radial) @ coefficient
                delta_logit = difference @ coefficient
                np.testing.assert_allclose(radial_logit+angular_logit, delta_logit, atol=1e-4, rtol=1e-4)
                alternative = gate(norm_context((a, b), references)).numpy()
                row = dict(corrupted_branch=side, feature_noise_std=strength,
                    gate_weight_change=float((new_gates[:, side]-clean_gates[:, side]).mean()),
                    logit_change=float(delta_logit.mean()), radial_logit=float(radial_logit.mean()),
                    angular_logit=float(angular_logit.mean()),
                    embedding_norm_ratio=float(np.mean(np.linalg.norm((a,b)[side], axis=1) /
                                                        np.maximum(np.linalg.norm(h, axis=1), 1e-8))),
                    live_f1=score(changed), frozen_f1=score(predict_head(head,a,b,clean_gates)),
                    norm_gate_f1=score(predict_head(head,a,b,alternative)), **clean,
                    model_sha256=report["model_sha256"], source_protocol_sha256=digest(model_pilot / "protocol.json"))
                all_rows.append(row)
                text.append(f"| {feature} | {side} | {strength} | {row['gate_weight_change']:+.3f} | "
                    f"{row['logit_change']:+.3f} | {row['radial_logit']:+.3f} | {row['angular_logit']:+.3f} | "
                    f"{100*row['live_f1']:.2f} | {100*row['frozen_f1']:.2f} | {100*row['norm_gate_f1']:.2f} |")
    increasing = sum(r["gate_weight_change"] > 0 for r in all_rows)
    directional = sum(abs(r["angular_logit"]) > abs(r["radial_logit"]) for r in all_rows)
    text += ["", "## 当前支持与不支持的解释", "",
             f"{len(all_rows)} 个受扰条件中，{increasing} 个出现受损分支平均权重增加；门控并未一致学习可靠性。",
             f"{directional}/{len(all_rows)} 个条件的平均 logit 变化中，方向项绝对值大于径向项；纯幅度增长解释不充分。",
             "固定训练参考范数的门控有时恢复分数、有时降低分数，不能据此宣称范数归一化解决问题。",
             "来源级门控的类别间方差占比及每类权重另存 JSON；它们仅描述相关性，不证明类别捷径。", "",
             "这是固定模型内部的计算分解，不是环境或生物机制证明。",
             "范数干预是事后诊断，不能替代重训的归一化门控对照。",
             "应在真实波形扰动、多个训练种子与独立录音上确认门控是否错误追随激活幅度。"]
    (output / "GATE_MECHANISM.md").write_text("\n".join(text)+"\n", encoding="utf-8")
    write(output / "gate_mechanism.json", dict(status="posthoc_local_computational_diagnostic", rows=all_rows,
        protocol_sha256=digest(pilot / "protocol.json"), implementation_sha256=digest(Path(__file__))))
    print(dict(conditions=len(all_rows), output=str(output)))


if __name__ == "__main__":
    main()
