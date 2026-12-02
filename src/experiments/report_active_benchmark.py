"""Report measured active-cohort baselines without importing training runtimes."""
import csv
import argparse
from pathlib import Path
from research_pipeline import ROOT,read,write,digest
from training_dataset_registry import load_profile
from published_latency import timing_for

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-profile',default=None)
    parser.add_argument('--folder',type=Path)
    args=parser.parse_args();profile=load_profile(args.dataset_profile)
    folder=args.folder or ROOT/"exports"/(profile["dataset_id"]+"_performance_v1")
    folder=folder.resolve()
    protocol=read(folder/"protocol.json");rows=[];evidence={}
    for feature in protocol["features"]:
        for precision in ("FP32","INT8"):
            path=folder/"runs"/feature/(precision+".json")
            if not path.exists():continue
            result=read(path);model=path.parent/"model.h5"
            if result["model_sha256"]!=digest(model) or result["protocol_sha256"]!=digest(folder/"protocol.json"):
                raise ValueError("Report identity mismatch")
            if precision=="INT8":
                if not result["int8"]["strict_int8"] or result["int8"]["tflite_sha256"]!=digest(path.parent/"model.int8.tflite"):
                    raise ValueError("INT8 evidence mismatch")
            row=dict(result['summary']);timing=timing_for(result)
            if timing:
                row.update(host_batch1_median_ms=timing['median_ms'],host_batch1_p95_ms=timing['p95_ms'])
            rows.append(row);evidence[str(path.relative_to(ROOT))]=digest(path)
    expected=len(protocol["features"])*2
    engineering_only=protocol['epochs']<30
    if rows:
        with (folder/"results.csv").open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    source_profile=protocol.get('profile',profile)
    if source_profile['dataset_id']!=profile['dataset_id']:raise ValueError('Report/profile data versions differ')
    coverage=read(ROOT/source_profile['feature_dirs']['LogMel']/'split_manifest.json')["coverage"]
    text=["# BirdSet 主训练集性能测试", "",
        f"状态：{'完成' if len(rows)==expected else '进行中'}，{len(rows)}/{expected} 份评估。数据版本 `{profile['dataset_id']}`，seed {protocol['seed']}，最多 {protocol['epochs']} 轮。", "",
        f"训练 {coverage['train']['recordings']} 条录音 / {coverage['train']['windows']} 窗口；验证 {coverage['validation']['recordings']} 条录音 / {coverage['validation']['windows']} 窗口；按录音者隔离。",
        "固定 DS-CNN；各特征仅用训练窗全局均值/标准差归一化，类别与源录音均衡权重。内部录音级 Macro-F1 早停，外部数据不用于选检查点。",
        "DB3V 按 970 条源录音评分；SSW 按 18,265 个五秒片段评分。外部集合此前已观察，属于开发评估。", "",
        "| 特征 | 精度 | 内部 F1 % | DB3V F1 % | SSW Top-1 % | SSW 单种 F1 % | 参数 | 文件 KiB | 主机单窗中位 ms | P95 ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        scores=[f"{100*row[key]:.2f}" for key in ("source_macro_f1","db3v_macro_f1","ssw_top1","ssw_singleton_macro_f1")]
        text.append("| "+" | ".join([row["feature"],row["precision"],*scores,str(row["parameters"]),
            f"{row['model_bytes']/1024:.2f}",f"{row['host_batch1_median_ms']:.3f}",f"{row['host_batch1_p95_ms']:.3f}"])+" |")
    int8rows=[r for r in rows if r["precision"]=="INT8"]
    if len(rows)==expected and not engineering_only:
        text += ["", "## 本轮判断", ""]
        for metric,title in (("db3v_macro_f1","DB3V F1"),("ssw_top1","SSW Top-1"),("ssw_singleton_macro_f1","SSW 单种 F1")):
            best=max(int8rows,key=lambda r:r[metric])
            text.append(f"本轮 INT8 的 {title} 最高为 {best['feature']}：{100*best[metric]:.2f}%。不同外部指标没有同一胜出特征。")
        pcen_path=folder/"runs/PCEN/INT8.json"
        if pcen_path.exists():
            pcen=read(pcen_path)
            text += ["",f"PCEN INT8 输入饱和比例：DB3V {pcen['db3v']['inference']['input_saturation_fraction']:.3g}，SSW {pcen['ssw']['inference']['input_saturation_fraction']:.3g}。",
                "PCEN 在 SSW 的 FP32 已表现较低，不能把外部下降单独解释为 INT8 输入截断；尚未通过受控消融证明具体机制。"]
    oldfolder=ROOT/"exports/fusion_stages_8class_v1/single_baselines/runs"
    deltas=[];skipped_historical=[]
    for row in rows:
        name={"LogMel":"logmel","PCEN":"pcen","DeltaLogMel":"delta"}.get(row["feature"])
        if not name:continue
        oldpath=oldfolder/name/(row["precision"]+".json")
        if not oldpath.exists():continue
        old=read(oldpath)
        if old["model_sha256"]!=digest(oldpath.parent/"model.h5"):raise ValueError("Historical model identity changed")
        old_protocol=read(oldfolder.parent.parent/"protocol.json")
        base="LogMel" if row["feature"]=="DeltaLogMel" else row["feature"]
        compatible=all(current_sha==old_protocol['dataset_sha256'][dataset][filename][base]
            for dataset in ('db3v','ssw') for filename,current_sha in protocol['dataset_sha256'][row['feature']][dataset].items())
        if not compatible or engineering_only:
            skipped_historical.append(dict(feature=row['feature'],precision=row['precision'],reason='external feature protocol differs or engineering-only budget'))
            continue
        deltas.append(dict(feature=row["feature"],precision=row["precision"],
            db3v_change_pp=100*(row["db3v_macro_f1"]-old["summary"]["db3v_macro_f1"]),
            ssw_top1_change_pp=100*(row["ssw_top1"]-old["summary"]["ssw_top1"]),
            ssw_singleton_change_pp=100*(row["ssw_singleton_macro_f1"]-old["summary"]["ssw_singleton_macro_f1"])))
    if deltas:
        text += ["", "## 与旧主训练集的描述性对比", "",
            "下表为新减旧，单位百分点。两版源录音、验证划分、事件窗口和权重均变化，不能把差异单独归因于 BirdSet 来源；内部验证集不同，不横向计算其增益。MFCC 无相同标准化的旧对照，省略。", "",
            "| 特征 | 精度 | DB3V Δ | SSW Top-1 Δ | SSW 单种 F1 Δ |", "|---|---|---:|---:|---:|"]
        for row in deltas:
            text.append(f"| {row['feature']} | {row['precision']} | {row['db3v_change_pp']:+.2f} | {row['ssw_top1_change_pp']:+.2f} | {row['ssw_singleton_change_pp']:+.2f} |")
        if len(rows)==expected and all(r["db3v_change_pp"]<0 and r["ssw_top1_change_pp"]<0 for r in deltas):
            text += ["", "匹配的三种旧对照均出现外部分数下降，本轮不支持主训练集迁移带来性能提升。建议保留原性能基线，并用相同源录音/相同录音者划分对照事件窗口与均匀窗口，再区分训练规模、类别覆盖和筛选策略的影响；当前不能确定单一原因。"]
    text += ["", "## 解释范围", "",
        "仅单 seed，未做显著性检验；焦点录音和自动事件提议为弱标签，未人工逐秒核验。",
        "SSW Top-1 表示命中任一目标，单种 F1 仅覆盖实际支持类别；不等于完整八类多标签表现，不含无目标误报验证。",
        "模型文件 FP32 为 HDF5（含容器/元数据），INT8 为 TFLite，字节数不是纯权重大小。参数含 BN 非训练状态。",
        "主机时延：10 次预热、100 次 batch=1，FP32 Keras CPU 8 线程、INT8 TFLite CPU 4 线程，含特征数组变换/归一化及调用开销；不含音频解码和 LogMel/PCEN/MFCC 提取。宿主和线程不同，不推断 INT8 比 FP32 在板上更快。",
        "本轮未运行 STM32 固件、板端 RAM/Flash/功耗和端到端实时测试；严格 INT8 图通过不等同板端部署通过。", "",
        f"原始报告、训练曲线、模型与 CSV：`{folder.relative_to(ROOT).as_posix()}`。"]
    if engineering_only:text.insert(2,'**仅工程验证：训练预算不足，不进入论文性能比较；主机时延可能受并行检查影响。**')
    if rows and timing_for(result):
        text=[line.replace('主机时延：10 次预热、100 次 batch=1','主机时延：50 次预热、3 轮各 200 次、batch=1') for line in text]
        text.insert(2,'时延使用模型与评估协议一致的统一复测，原始 JSON 的初测值保留。')
    text.insert(2,f"PCEN 模式：`{source_profile.get('pcen_mode','per_window_reset')}`。")
    target=folder/'RESULTS.md';target.write_text("\n".join(text)+"\n",encoding="utf-8")
    write(folder/"evidence_summary.json",dict(status="complete" if len(rows)==expected else "in_progress",completed=len(rows),expected=expected,
        rows=rows,historical_descriptive_deltas=deltas,skipped_historical_comparisons=skipped_historical,
        engineering_only=engineering_only,source_report_sha256=evidence,protocol_sha256=digest(folder/"protocol.json")))
    print(dict(completed=len(rows),expected=expected,report=str(target)))

if __name__=="__main__":main()
