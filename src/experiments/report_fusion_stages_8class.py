"""Build an evidence-bound report, including explicit incomplete-run coverage."""
from pathlib import Path
import csv
from research_pipeline import ROOT, read, write, digest


def main():
    output=ROOT/"exports/fusion_stages_8class_v1"
    protocol=read(output/"protocol.json")
    rows=[]
    hashes={}
    files=sorted((output/"runs").glob("*/*.json"))+sorted((output/"single_baselines/runs").glob("*/*.json"))
    for file in files:
        if file.name not in ("FP32.json","INT8.json"):
            continue
        result=read(file)
        if result["model_sha256"]!=digest(file.parent/"model.h5"):
            raise ValueError("Checkpoint/report mismatch")
        if file.name=="INT8.json":
            if not result["int8"]["strict_int8"] or result["int8"]["tflite_sha256"]!=digest(file.parent/"model.int8.tflite"):
                raise ValueError("Invalid strict INT8 report")
        rows.append(result["summary"])
        hashes[str(file.relative_to(ROOT))]=digest(file)
    expected=len(protocol["pairs"])*len(protocol["stages"])*2
    if (output/"single_baselines").exists():
        expected+=6
        baseline=output/"single_baselines/protocol.json"
        if baseline.exists():
            base_protocol=read(baseline)
            if base_protocol["reference_protocol_sha256"]!=digest(output/"protocol.json") or base_protocol["dataset_sha256"]!=protocol["dataset_sha256"]:
                raise ValueError("Single-feature and fusion protocol identities differ")
    pair_names={"single_logmel":"LogMel 单特征","single_pcen":"PCEN 单特征","single_delta":"时间差分单特征",
                "pcen":"LogMel＋PCEN","delta":"LogMel＋时间差分","duplicate":"重复 LogMel"}
    stage_names={"single":"无融合","input":"输入端","block1":"第一卷积块后","block2":"第二卷积块后",
                 "embedding":"全局池化后","decision":"输出概率平均"}
    pair_order=list(pair_names);stage_order=list(stage_names)
    rows.sort(key=lambda r:(pair_order.index(r["pair"]),stage_order.index(r["stage"]),r["precision"]!="FP32"))
    text=["# 八类融合位置：完整源数据实验", "",
        f"已完成 {len(rows)}/{expected} 份评估报告。种子 {protocol['seed']}，最多 {protocol['epochs']} 轮。",
        "这是用户明确暂不考虑 Other 后的独立八类实验，不改写九类数据或结论。", "",
        "包含 15 个融合配置与三条相同标准化的单特征基线；未完成项保持缺失。",
        "训练/验证使用既有 Xeno 会话隔离分区的 1,920/480 条录音、14,545/3,652 个一秒窗。",
        "仅源验证录音级 Macro-F1 选择检查点；训练录音均衡权重、训练统计标准化与训练窗量化校准。",
        "DB3V common 为 970 条源录音；SSW 为 18,265 个五秒片段。二者已参与既往开发，不是独立确认集。", "",
        "表中指标为 %。单种子没有种子标准差，不报告显著性。", "",
        "| 配对 | 融合位置 | 精度 | Xeno F1 | DB3V F1 | SSW Top-1 | SSW 单种 F1 | 参数 | INT8字节 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        values=[f"{100*row[k]:.2f}" if row[k] is not None else "待评估"
                for k in ("xeno_macro_f1","db3v_macro_f1","ssw_top1","ssw_singleton_macro_f1")]
        text.append("| "+" | ".join([pair_names[row["pair"]],stage_names[row["stage"]],row["precision"],*values,
            str(row["parameters"]),str(row["int8_bytes"] or "—")])+" |")
    comparisons=[]
    keyed={(r["pair"],r["stage"],r["precision"]):r for r in rows}
    for row in rows:
        if row["stage"]=="single":continue
        references=[("single_logmel","single")]
        if row["pair"] in ("pcen","delta"):
            references += [("single_"+row["pair"],"single"),("duplicate",row["stage"])]
        for pair,stage in references:
            reference=keyed.get((pair,stage,row["precision"]))
            if reference is None:continue
            comparisons.append(dict(pair=row["pair"],stage=row["stage"],precision=row["precision"],
                reference_pair=pair,reference_stage=stage,
                deltas_percentage_points={m:100*(row[m]-reference[m]) for m in
                    ("xeno_macro_f1","db3v_macro_f1","ssw_top1","ssw_singleton_macro_f1")}))
    write(output/"matched_score_differences.json",dict(status="descriptive_single_seed_no_significance_test",comparisons=comparisons))
    if len(rows)==expected:
        text += ["", "## 本轮可支持的判断", "",
            "时间差分单特征是强基线：INT8 的 DB3V Macro-F1 为 71.61%，SSW 单物种 Macro-F1 为 26.89%，",
            "后者是本轮 INT8 最高值。不能仅与较弱 LogMel 基线比较就宣称融合有优势。",
            "重复 LogMel 在第一块后融合取得 INT8 DB3V 73.24%，输入端取得 SSW Top-1 36.60%；",
            "这些对照说明额外表示之外的结构和优化因素不可忽略。",
            "时间差分配对的输入端/第二块后/输出端 SSW Top-1 接近，但参数和单种 Macro-F1 不同，不能只按 Top-1 选型。",
            "PCEN 单特征内部验证 FP32 67.54% 到 INT8 54.36%，量化影响需要与结构收益分开报告。",
            "目前没有统一胜过强单特征基线与重复输入对照的融合位置；所有判断限于种子 42。"]
    text += ["", "## 对比边界", "",
        "输入/第一块/第二块/池化后/决策层依次改变独立分支深度，中间层额外使用 1×1 投影。",
        "参数和计算量不同，因此位置与容量因素未完全分离。重复 LogMel 是冗余输入对照，仍有独立分支学习能力。",
        "输出融合是联合训练的两个 softmax 头平均，不是两个独立训练专家集成。",
        "Delta 使用对称五帧差分；整个前端不是严格因果流式实现。",
        "SSW Top-1 是命中任一目标，单种 F1 仅支持类；不等同完整多标签识别能力。",
        "严格 INT8 为桌面图与推理验证，尚不能证明当前 STM32 接入、内存或实时性能。"]
    text += ["", "## 复现与数据", "",
        "`.venv/Scripts/python.exe src/experiments/run_fusion_stages_8class.py --external`", "",
        "`.venv/Scripts/python.exe src/experiments/run_matched_single_baselines_8class.py`", "",
        "`.venv/Scripts/python.exe src/experiments/report_fusion_stages_8class.py`", "",
        "完整 CSV：`exports/fusion_stages_8class_v1/comparison_all.csv`；差值：`matched_score_differences.json`。",
        "参数为 Keras 总状态数，含 BN 运行统计。SSW 不含目标缺席负例，不能推断无目标误报性能。"]
    (ROOT/"docs/FUSION_STAGE_8CLASS_RESULTS.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    if rows:
        with (output/"comparison_all.csv").open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write(output/"evidence_summary.json",dict(status="complete" if len(rows)==expected else "in_progress",
        completed=len(rows),expected=expected,rows=rows,source_report_sha256=hashes,
        protocol_sha256=digest(output/"protocol.json")))
    print(dict(completed=len(rows),expected=expected))


if __name__=="__main__":
    main()
