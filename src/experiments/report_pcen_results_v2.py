"""Publish only completed full-budget v2 evaluations, with paired reset controls and provenance."""
import csv
from pathlib import Path
import numpy as np
from research_pipeline import ROOT,read,write,digest
from training_dataset_registry import load_profile
from frontend_runtime import load_contract
from report_birdset_fusion import per_class_rows

OUT=ROOT/'exports/pcen_results_update_v2'
METRICS=('source_macro_f1','db3v_macro_f1','ssw_top1','ssw_singleton_macro_f1')
STAGES=('input','block1','block2','embedding','decision')
def csv_write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def collect():
    rows=[];class_rows=[];evidence={};reuse=[]
    timings=read(OUT/'host_latency.json');assert timings['status']=='complete'
    timed={(r['mode'],r['family'],r['name'],r['stage'],r['precision']):r for r in timings['rows']}
    for mode,path in [('stateful','active'),('reset','configs/datasets/pcen_reset_v2.json')]:
        profile=load_profile(path)
        single=ROOT/'exports'/(profile['dataset_id']+'_performance_v1')
        fusion=ROOT/profile['experiment_output']
        jobs=[]
        for study in (single,fusion):
            protocol=read(study/'protocol.json')
            assert protocol['epochs']==30 and protocol['seed']==42
            assert read(study/'progress.json')['status']=='complete' and not (study/'.run.lock').exists()
            if study==single:
                jobs.extend(('single',f,'single',study/'runs'/f,study,protocol) for f in protocol['features'])
            else:
                jobs.extend(('fusion',p,s,study/'runs'/f'{p}_{s}_42',study,protocol) for p in protocol['pairs'] for s in protocol['stages'])
        for family,name,stage,folder,study,protocol in jobs:
            model=folder/'model.h5';training=read(folder/'training.json');runtime=load_contract(model)
            assert runtime is not None and training['model_sha256']==digest(model)
            actual_kinds=[s['kind'] for s in runtime['feature_specs']]
            if name in ('PCEN','pcen'):
                assert ('PCENStateful' if mode=='stateful' else 'PCEN') in actual_kinds
            if training.get('checkpoint_reuse'):
                origin=ROOT/training['checkpoint_reuse']['origin']
                assert digest(origin/'model.h5')==training['model_sha256']
                assert digest(origin/'training.json')==training['checkpoint_reuse']['origin_training_sha256']
                reuse.append(dict(destination=str(folder.relative_to(ROOT)),origin=str(origin.relative_to(ROOT))))
            for precision in ('FP32','INT8'):
                path=folder/(precision+'.json');report=read(path)
                assert report['model_sha256']==training['model_sha256'] and report['protocol_sha256']==digest(study/'protocol.json')
                if precision=='INT8':
                    assert report['int8']['strict_int8'] and report['int8']['tflite_sha256']==digest(folder/'model.int8.tflite')
                    assert report['int8']['frontend_runtime']==runtime
                scores=dict(report['summary'])
                if 'xeno_macro_f1' in scores:scores['source_macro_f1']=scores.pop('xeno_macro_f1')
                assert all(np.isfinite(scores[m]) and 0<=scores[m]<=1 for m in METRICS)
                if precision=='FP32':
                    assert abs(scores['source_macro_f1']-max(training['history']['val_recording_macro_f1']))<1e-6,(folder,'best checkpoint mismatch')
                timing=timed[mode,family,name,stage,precision]
                assert timing['model_sha256']==report['model_sha256'] and timing['protocol_sha256']==report['protocol_sha256']
                row=dict(pcen_mode=mode,family=family,feature_pair=name,stage=stage,precision=precision,seed=42,
                    epochs_limit=30,epochs_completed=len(training['history']['loss']),checkpoint_reused=bool(training.get('checkpoint_reuse')),
                    parameters=training['parameters'],macs=training['macs'],
                    model_file_bytes=(folder/('model.int8.tflite' if precision=='INT8' else 'model.h5')).stat().st_size,
                    **{m:scores[m] for m in METRICS},host_batch1_median_ms=timing['median_ms'],host_batch1_p95_ms=timing['p95_ms'],
                    model_sha256=report['model_sha256'],tflite_sha256=report['int8']['tflite_sha256'] if precision=='INT8' else '',
                    report=str(path.relative_to(ROOT)))
                rows.append(row)
                for r in per_class_rows(report,profile['labels'],family,name,stage,precision):
                    class_rows.append(dict(pcen_mode=mode,**r))
                evidence[str(path.relative_to(ROOT))]=digest(path)
    assert len(rows)==50 and len(timings['rows'])==50
    return rows,class_rows,evidence,reuse

def main():
    rows,classes,evidence,reuse=collect()
    prior=read(OUT/'prior_baseline.json');assert prior['status']=='passed'
    csv_write(OUT/'benchmark.csv',rows);csv_write(OUT/'per_class_benchmark.csv',classes)
    keyed={(r['pcen_mode'],r['family'],r['feature_pair'],r['stage'],r['precision']):r for r in rows}
    differences=[]
    for name,stage,family in [('PCEN','single','single'),*[('pcen',s,'fusion') for s in STAGES]]:
        for precision in ('FP32','INT8'):
            new=keyed['stateful',family,name,stage,precision];old=keyed['reset',family,name,stage,precision]
            assert new['parameters']==old['parameters'] and new['macs']==old['macs']
            differences.append(dict(family=family,name=name,stage=stage,precision=precision,
                **{m+'_change_pp':100*(new[m]-old[m]) for m in METRICS},
                model_bytes_change=new['model_file_bytes']-old['model_file_bytes'],
                host_median_ms_change=new['host_batch1_median_ms']-old['host_batch1_median_ms']))
    csv_write(OUT/'paired_reset_stateful_differences.csv',differences)
    comparisons=[]
    for row in rows:
        if row['pcen_mode']!='stateful' or row['family']!='fusion':continue
        singles=['LogMel']+({'pcen':['PCEN'],'delta':['DeltaLogMel'],'duplicate':[]}[row['feature_pair']])
        duplicate=keyed['stateful','fusion','duplicate',row['stage'],row['precision']]
        comparisons.append(dict(pair=row['feature_pair'],stage=row['stage'],precision=row['precision'],
            **{m+'_vs_strongest_single_pp':100*(row[m]-max(keyed['stateful','single',f,'single',row['precision']][m] for f in singles)) for m in METRICS},
            **{m+'_vs_duplicate_pp':100*(row[m]-duplicate[m]) for m in METRICS}))
    csv_write(OUT/'fusion_vs_baselines.csv',comparisons)
    quantization=[]
    for row in rows:
        if row['precision']!='INT8':continue
        fp=keyed[row['pcen_mode'],row['family'],row['feature_pair'],row['stage'],'FP32']
        raw=read(ROOT/row['report'])
        raw_fp=read(ROOT/fp['report'])
        prior_class=prior['selected_class_index']
        matrix=np.asarray(raw['ssw']['globally_singleton_clip_level']['confusion_matrix'])
        matrix_fp=np.asarray(raw_fp['ssw']['globally_singleton_clip_level']['confusion_matrix'])
        quantization.append(dict(mode=row['pcen_mode'],family=row['family'],name=row['feature_pair'],stage=row['stage'],
            input_scale=raw['int8']['input']['scale'],input_zero_point=raw['int8']['input']['zero_point'],
            db3v_input_saturation_fraction=raw['db3v']['inference']['input_saturation_fraction'],
            ssw_input_saturation_fraction=raw['ssw']['inference']['input_saturation_fraction'],
            ssw_singleton_majority_prediction_fraction_fp32=float(matrix_fp[:,prior_class].sum()/matrix_fp.sum()),
            ssw_singleton_majority_prediction_fraction_int8=float(matrix[:,prior_class].sum()/matrix.sum()),
            **{m+'_int8_minus_fp32_pp':100*(row[m]-fp[m]) for m in METRICS}))
    csv_write(OUT/'quantization_differences.csv',quantization)
    text=['# 连续 PCEN：正式实验结果更新','',
        f'完成 {len(rows)}/50 份评估：4 种当前单特征基线、3 种配对 × 5 个融合位置，以及重置 PCEN 单特征与 5 位置对照，均含 FP32/严格 INT8。',
        f'共 25 个模型：{len(reuse)} 个通过数据/结构核验的既有正式权重重新评估，{25-len(reuse)} 个连续 PCEN 中间/晚期融合模型新增训练。所有模型 seed=42、最多 30 轮、源验证录音 Macro-F1 早停，patience=8。工程 smoke 模型未纳入。','',
        '训练 1,254 条、验证 424 条录音，8,430 / 2,991 个一秒窗口，录音者隔离。DB3V 为 970 个来源录音；SSW 为 18,265 个五秒片段，单种子集 9,626 段。外部集合已经被观察，仅作为开发评估。',
        '所有对照使用相同原始波形、标签、选窗、权重及训练预算。源/SSW 内连续更新 PCEN，DB3V 每个实际 8 秒文件重置；STFT 仍每秒独立生成 32 帧。','',
        '## 单特征 INT8','',
        '| 特征 | PCEN 模式 | 源 F1 % | DB3V F1 % | SSW Top-1 % | SSW 单种 F1 % | KiB | 主机 ms |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    def scores(r):return [f'{100*r[m]:.2f}' for m in METRICS]
    for r in rows:
        if r['family']=='single' and r['precision']=='INT8':
            text.append('| '+' | '.join([r['feature_pair'],r['pcen_mode'],*scores(r),f"{r['model_file_bytes']/1024:.2f}",f"{r['host_batch1_median_ms']:.3f}"] )+' |')
    text+=['', '### 类别先验检查', '',
        f"只根据源训练录音数量选择常量预测 `{prior['selected_class']}`，不使用外部标签选择类别：SSW Top-1 为 {100*prior['ssw_top1']:.2f}%，SSW 单种支持类 Macro-F1 为 {100*prior['ssw_globally_singleton']['macro_f1']:.2f}%。",
        f"均匀随机选择一个目标类别的 SSW Top-1 理论期望为 {100*prior['ssw_uniform_random_expected_top1']:.2f}%（片段内目标类别数除以 8 后取均值）；这是理论参考，不是随机模型实测。",
        '这条无声学输入的对照仅用于揭示类别分布影响，不计入 25 个神经网络模型。Top-1 必须结合 Macro-F1 与逐类结果解读；没有因此更改冻结的评分指标或样本。类别计数另存 class_distribution.csv。']
    text+=['','## 连续减重置：同结构差值（百分点）','',
        '| 位置 | 精度 | 源 F1 Δ | DB3V F1 Δ | SSW Top-1 Δ | SSW 单种 F1 Δ |','|---|---|---:|---:|---:|---:|']
    for r in differences:text.append('| '+' | '.join([r['stage'],r['precision'],*[f"{r[m+'_change_pp']:+.2f}" for m in METRICS]])+' |')
    text+=['','## 当前融合矩阵 INT8','',
        '| 配对 | 位置 | 源 F1 % | DB3V F1 % | SSW Top-1 % | SSW 单种 F1 % | 参数 | MACs | KiB | 主机 ms |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['pcen_mode']=='stateful' and r['family']=='fusion' and r['precision']=='INT8':
            text.append('| '+' | '.join([r['feature_pair'],r['stage'],*scores(r),str(r['parameters']),str(r['macs']),
                f"{r['model_file_bytes']/1024:.2f}",f"{r['host_batch1_median_ms']:.3f}"] )+' |')
    text+=['','## 结果解读','']
    single=next(r for r in differences if r['family']=='single' and r['precision']=='INT8')
    text.append(f"PCEN 单特征：连续状态的 DB3V F1 变化 {single['db3v_macro_f1_change_pp']:+.2f} 个百分点，SSW Top-1 变化 {single['ssw_top1_change_pp']:+.2f} 个百分点。")
    fusion_rows=[r for r in rows if r['pcen_mode']=='stateful' and r['family']=='fusion' and r['precision']=='INT8']
    for metric,title in [('db3v_macro_f1','DB3V F1'),('ssw_top1','SSW Top-1'),('ssw_singleton_macro_f1','SSW 单种 F1')]:
        best=max(fusion_rows,key=lambda r:r[metric]);base=max(r[metric] for r in rows if r['pcen_mode']=='stateful' and r['family']=='single' and r['precision']=='INT8')
        text.append(f"当前融合组 {title} 最高为 {best['feature_pair']} / {best['stage']}，{100*best[metric]:.2f}%；相对当前四种单特征中最高值变化 {100*(best[metric]-base):+.2f} 个百分点。该排名为已观察开发集上的描述性比较。")
    best_top=max(r['ssw_top1'] for r in fusion_rows)
    text.append(f"融合组最高 SSW Top-1 相对训练类别先验常量对照变化 {100*(best_top-prior['ssw_top1']):+.2f} 个百分点；不能仅凭相对较弱神经网络的提升证明识别有效性。")
    text+=['','### 输入量化诊断','']
    for mode in ('reset','stateful'):
        q=[r for r in quantization if r['mode']==mode and r['family']=='fusion' and r['name']=='pcen']
        scales={r['input_scale'] for r in q};assert len(scales)==1
        text.append(f"{mode} 的五个 PCEN 融合位置使用相同输入量化尺度 {q[0]['input_scale']:.8f}；SSW 输入饱和比例为 {q[0]['ssw_input_saturation_fraction']:.3g}，DB3V 为 {q[0]['db3v_input_saturation_fraction']:.3g}。")
    text.append('同一模式下输入量化器相同而位置间结果不同，且 FP32 中也存在位置差异；不能将结果简单归因于输入截断。内部激活量化、特征互补性与训练变化仍需独立消融验证。')
    text.append('quantization_differences.csv 另列出单种子集上 FP32/INT8 预测为源多数类的比例，用于检查预测分布是否偏向常见类；该子集频数不代表全部声景片段的机制证明。')
    text+=['','## 证据边界','',
        '仅单 seed，尚无跨 seed 置信区间或显著性结论；融合位置的参数量不同。重复输入对照用于部分区分容量影响，不能完全隔离结构和特征贡献。',
        'MFCC 输入为 32×13，其余单特征为 32×40；它们使用相同 DS-CNN 架构，但并非等维或等 MAC 比较，不能把跨特征差异单独归因于特征变换类型。',
        '连续状态不保证所有融合位置都提升。FP32 与 INT8 差值以及同结构重置对照分开提供；不能仅凭相关性认定量化、背景抑制或门控是因果机制。',
        'SSW Top-1 为命中任一目标；单种 F1 只覆盖有正例的七类，不是完整八类多标签 F1。Other 未听审，本轮不训练真实九类、不报告无目标误报率。',
        '主机时延在训练/评估结束后统一重测：50 次预热、3 轮各 200 次、batch=1，FP32 8 线程、INT8 4 线程。包含特征数组变换、归一化、拼接和模型调用，不含声学前端、音频 IO；不等于 STM32 时延。',
        'FP32 使用 Keras，INT8 使用 TFLite；两者的时延差也包含运行框架、调用封装和线程配置差异，不解释为量化本身的纯加速比。',
        '模型与当前固件尚未完成适配/实板验收。FP32 字节数为 HDF5 容器，INT8 为 TFLite，不能将容器差异解释为纯权重压缩率。','',
        '完整数据见本目录 benchmark.csv、per_class_benchmark.csv、paired_reset_stateful_differences.csv、fusion_vs_baselines.csv、quantization_differences.csv。']
    (OUT/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    write(OUT/'validation_summary.json',dict(status='passed',evaluations=len(rows),models=25,reused_models=len(reuse),
        newly_trained_models=25-len(reuse),engineering_smoke_included=False,seed=42,epochs_limit=30,
        source_report_sha256=evidence,checkpoint_reuse_sha256=digest(OUT/'checkpoint_reuse.json'),
        timing_sha256=digest(OUT/'host_latency.json'),implementation_sha256=digest(Path(__file__)),
        prior_baseline_sha256=digest(OUT/'prior_baseline.json'),
        csv_sha256={p.name:digest(p) for p in OUT.glob('*.csv')},firmware_validated=False,other_class_evaluated=False))
    print(dict(status='passed',evaluations=len(rows),per_class_rows=len(classes),report=str(OUT/'RESULTS.md')))

if __name__=='__main__':main()
