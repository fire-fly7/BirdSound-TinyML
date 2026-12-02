"""Build a local listening pack and import explicit human Other annotations."""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from research_pipeline import ROOT, audit, digest, load_config, project_path, read, write


def build(config, destination, per_recording=8):
    import librosa
    import soundfile as sf
    sys.path.insert(0, str(ROOT / "src/dataset_processing"))
    from data_sugment_MFCC import load_metadata, session_key
    if destination.exists():
        raise ValueError("Listening pack exists; preserve it and use a new directory")
    rows = [json.loads(line) for line in project_path(config["annotation_manifest"]).read_text(
        encoding="utf-8").splitlines() if line.strip()]
    candidates = [r for r in rows if r["label"] == "Other" and r["annotation"] == "pending"]
    if not candidates:
        raise ValueError("No pending Other candidates")
    records = []
    existing_groups = {}
    for row in rows:
        if row["split"] in ("train", "validation", "test") and row.get("session_id"):
            if row["session_id"] in existing_groups and existing_groups[row["session_id"]] != row["split"]:
                raise ValueError("Existing target session leakage")
            existing_groups[row["session_id"]] = row["split"]
    for row in candidates:
        path = project_path(row["path"])
        metadata = load_metadata(path.parent).get(path.name, {})
        identity = str(metadata.get("id") or path.stem)
        group = session_key(metadata, identity)
        records.append(dict(path=str(path), original_sha256=digest(path), recording_id=identity,
            session_id=group, session_metadata_missing=group.startswith("recording:"),
            species=path.parent.name, source="Xeno-canto", source_url=f"https://xeno-canto.org/{identity}",
            license=metadata.get("lic", "unknown; check before redistribution"),
            metadata={k:metadata.get(k) for k in ("cnt", "loc", "date", "lat", "lng", "en")}))
    groups = sorted({r["session_id"] for r in records if r["session_id"] not in existing_groups})
    rng = np.random.default_rng(42)
    rng.shuffle(groups)
    if len(groups) < 3:
        raise ValueError("Insufficient independent Other session groups for a three-way proposal")
    test_count = max(1, round(len(groups)*.2))
    val_count = max(1, round(len(groups)*.2))
    proposed = {group:("test" if i < test_count else "validation" if i < test_count+val_count else "train")
                for i, group in enumerate(groups)}
    proposed.update(existing_groups)
    destination.mkdir(parents=True)
    (destination / "audio").mkdir()
    windows = []
    for record in records:
        wave, _ = librosa.load(record["path"], sr=16000, mono=True)
        seconds = len(wave)//16000
        if seconds < 1:
            continue
        selected = np.unique(np.linspace(0, seconds-1, min(seconds, per_recording), dtype=int))
        record["proposed_split"] = proposed[record["session_id"]]
        record["duration_seconds"] = len(wave)/16000
        for second in selected:
            window_id = hashlib.sha256(f"{record['original_sha256']}:{second}".encode()).hexdigest()[:16]
            clip = f"audio/{window_id}.wav"
            context = f"audio/{window_id}_context.wav"
            start, end = max(0, int(second)-1), min(seconds, int(second)+2)
            sf.write(destination / clip, wave[second*16000:(second+1)*16000], 16000, subtype="PCM_16")
            sf.write(destination / context, wave[start*16000:end*16000], 16000, subtype="PCM_16")
            windows.append(dict(window_id=window_id, second=int(second), context_start_second=start,
                context_target_offset=int(second)-start, clip=clip, context=context,
                clip_sha256=digest(destination / clip), context_sha256=digest(destination / context), **record))
    if not windows:
        raise ValueError("No full-second review windows")
    manifest = dict(protocol_id=config["protocol_id"], annotation_manifest=str(project_path(config["annotation_manifest"])),
        original_annotation_sha256=digest(project_path(config["annotation_manifest"])),
        labels=config["labels"][:-1], windows=windows, records=records,
        definition="Other means none of the eight targets occurs in the selected one-second window",
        split_role=config.get("test_role", "unspecified"), status="pending_human_review")
    write(destination / "pack.json", manifest)
    pack_sha = digest(destination / "pack.json")
    export = dict(pack_sha256=pack_sha, reviewer="", reviewed_at="",
        decisions=[dict(window_id=r["window_id"], decision="pending", verified_absent_targets=[], note="") for r in windows])
    write(destination / "review_template.json", export)
    data = json.dumps(dict(pack_sha256=pack_sha, labels=manifest["labels"], windows=windows), ensure_ascii=True).replace("</", "<\\/")
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Other 听审包</title>
<style>body{font:16px system-ui;max-width:1050px;margin:30px auto;padding:16px;background:#f6f7f8;color:#172a32}header{position:sticky;top:0;background:#fff;padding:15px;border:1px solid #ddd;z-index:2}.card{background:white;margin:12px 0;padding:16px;border-radius:8px}audio{width:350px;max-width:100%}label{display:block;margin:8px 0}input[type=text]{min-width:260px}button,select{padding:8px;margin:4px}small{display:block;color:#52616a}#targets{font-size:13px}</style>
<header><b>Other 核验：所选一秒中八个目标种均未出现</b><p>前后文仅帮助辨认。只凭主物种、文件名或模型预测不能确认 Other；不确定请标不确定。音频无音量标准化，请先调低播放音量。</p>
<div id="targets"></div><label>核验人 <input id="reviewer" type="text"></label><button id="download">导出核验 JSON</button><span id="progress"></span></header><main id="cards"></main>
<script>const DATA=__DATA__;const key='other-review-'+DATA.pack_sha256;let state={reviewer:'',decisions:{}};try{state=JSON.parse(localStorage.getItem(key))||state}catch(e){};
document.getElementById('targets').textContent='八个目标种：'+DATA.labels.join('；');const reviewer=document.getElementById('reviewer');reviewer.value=state.reviewer||'';
function save(){state.reviewer=reviewer.value;try{localStorage.setItem(key,JSON.stringify(state))}catch(e){};document.getElementById('progress').textContent=Object.values(state.decisions).filter(d=>d.decision!=='pending').length+'/'+DATA.windows.length+' 已处理'}reviewer.oninput=save;
for(const r of DATA.windows){const d=state.decisions[r.window_id]||(state.decisions[r.window_id]={decision:'pending',confirmed:false,note:''});const card=document.createElement('section');card.className='card';
const title=document.createElement('b');title.textContent=r.species+' | '+r.recording_id+' | 第 '+r.second+'–'+(r.second+1)+' 秒 | 建议 '+r.proposed_split;card.append(title);
const info=document.createElement('small');info.textContent='一秒片段与前后文；前后文起点 '+r.context_start_second+' 秒，待审片段在其中第 '+r.context_target_offset+'–'+(r.context_target_offset+1)+' 秒。来源 '+r.source_url;card.append(info);
for(const field of ['clip','context']){const a=document.createElement('audio');a.controls=true;a.preload='none';a.src=r[field];card.append(a)}
const select=document.createElement('select');for(const [value,label] of [['pending','待核验'],['absent','确认无八个目标种'],['present','存在目标种，不纳入 Other'],['uncertain','不确定，不纳入训练']]){const op=document.createElement('option');op.value=value;op.textContent=label;select.append(op)}select.value=d.decision;select.onchange=()=>{d.decision=select.value;save()};card.append(select);
const label=document.createElement('label');const check=document.createElement('input');check.type='checkbox';check.checked=!!d.confirmed;check.onchange=()=>{d.confirmed=check.checked;save()};label.append(check,document.createTextNode('已逐一核对上方八个目标种，所选一秒中均未出现（确认无目标时必须勾选）'));card.append(label);
const note=document.createElement('input');note.type='text';note.placeholder='备注：混合鸟声、弱声、核验依据等';note.value=d.note;note.oninput=()=>{d.note=note.value;save()};card.append(note);document.getElementById('cards').append(card)}save();
document.getElementById('download').onclick=()=>{if(!reviewer.value.trim()){alert('请填写核验人');return}const decisions=DATA.windows.map(r=>{const d=state.decisions[r.window_id];return{window_id:r.window_id,decision:d.decision,verified_absent_targets:d.confirmed?DATA.labels:[],note:d.note}});if(decisions.some(d=>d.decision==='absent'&&d.verified_absent_targets.length!==8)){alert('确认无目标的片段还需勾选八目标缺席核验');return}const result={pack_sha256:DATA.pack_sha256,reviewer:reviewer.value.trim(),reviewed_at:new Date().toISOString(),decisions};const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)],{type:'application/json'}));a.download='other_review_decisions.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
</script></html>'''
    (destination / "index.html").write_text(html.replace("__DATA__", data), encoding="utf-8")
    (destination / "README.md").write_text(
        "# Other 听审\n\n打开 index.html，分别播放一秒片段与前后文，填写核验人并逐片标注。默认均为待核验。\n\n"
        "仅对所选一秒确认八个目标种缺席，不能据此认证整条原录音。存在目标或不确定均排除。\n\n"
        "导出的 other_review_decisions.json 可通过 other_review.py import 导入；不会自动训练。\n\n"
        "建议分区按会话组固定，目标历史会话优先保持原集合；样本少且只有两种非目标鸟，不能代表完整 Other 分布。\n\n"
        "包内保留各录音来源与许可证，仅供当前研究内部核验，公开分发前逐条核对许可。\n", encoding="utf-8")
    return dict(records=len(records), windows=len(windows), pack_sha256=pack_sha,
        page=str(destination / "index.html"), session_groups=len({r["session_id"] for r in records}),
        missing_session_metadata=sum(r["session_metadata_missing"] for r in records))


def import_review(config, pack, decisions_path):
    output = project_path(config["output"])
    if (output / "dataset").exists() or (output / "runs").exists():
        raise ValueError("Frozen dataset/runs exist; import into a new protocol version")
    manifest = read(pack / "pack.json")
    decisions = read(decisions_path)
    if (manifest["protocol_id"] != config["protocol_id"] or decisions.get("pack_sha256") != digest(pack / "pack.json")
            or manifest["annotation_manifest"] != str(project_path(config["annotation_manifest"]))):
        raise ValueError("Review pack or protocol identity mismatch")
    if not str(decisions.get("reviewer", "")).strip() or not decisions.get("reviewed_at"):
        raise ValueError("Named human reviewer and review timestamp required")
    available = {r["window_id"]:r for r in manifest["windows"]}
    accepted, seen, counts = defaultdict(list), set(), defaultdict(int)
    for decision in decisions["decisions"]:
        identity = decision["window_id"]
        if identity not in available or identity in seen:
            raise ValueError("Duplicate or unknown review window")
        seen.add(identity)
        status = decision["decision"]
        if status not in ("pending", "absent", "present", "uncertain"):
            raise ValueError("Unknown annotation decision")
        counts[status] += 1
        if status != "absent":
            continue
        row = available[identity]
        if set(decision.get("verified_absent_targets", [])) != set(config["labels"][:-1]):
            raise ValueError("Absent annotation must explicitly verify all eight targets")
        if row["session_metadata_missing"]:
            raise ValueError("Resolve missing session metadata before accepting this recording")
        for field, expected in (("clip", "clip_sha256"), ("context", "context_sha256")):
            if digest(pack / row[field]) != row[expected]:
                raise ValueError("Reviewed audio changed")
        if digest(Path(row["path"])) != row["original_sha256"]:
            raise ValueError("Original reviewed audio changed")
        accepted[row["path"]].append(row)
    if not accepted:
        raise ValueError("No human-verified target-absent windows; manifest unchanged")
    import_id = digest(decisions_path)
    evidence = output / "review_imports" / f"{import_id}.json"
    write(evidence, decisions)
    path = project_path(config["annotation_manifest"])
    before = path.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in before.splitlines() if line.strip()]
    pack_paths = {project_path(r["path"]) for r in manifest["windows"]}
    rows = [r for r in rows if not (r["label"] == "Other" and project_path(r["path"]) in pack_paths)]
    for source, windows in accepted.items():
        row = windows[0]
        seconds = sorted({r["second"] for r in windows})
        rows.append(dict(sample_id="Other_"+row["original_sha256"][:16], path=source,
            source=row["source"], recording_id=row["recording_id"], session_id=row["session_id"],
            split=row["proposed_split"], label="Other", slice_indices=seconds,
            annotation="verified_target_absence", verified_absent_targets=config["labels"][:-1],
            source_focal_species=row["species"],
            reviewed_slice_indices=seconds, reviewer=decisions["reviewer"],
            review_evidence=dict(path=str(evidence), sha256=digest(evidence), pack=str(pack / "pack.json"),
                                 pack_sha256=digest(pack / "pack.json"))))
    backup = output / "review_imports" / f"{import_id}_before.jsonl"
    if not backup.exists():
        backup.write_text(before, encoding="utf-8")
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows), encoding="utf-8")
    temporary.replace(path)
    result = audit(config)
    write(output / "readiness.json", result)
    return dict(imported_recordings=len(accepted), imported_windows=sum(len(v) for v in accepted.values()),
        decisions=dict(counts), ready=result["ready"], remaining_issues=result["errors"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "import"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments/birdsound9_dimensions_v1.json")
    parser.add_argument("--pack", type=Path, default=ROOT / "outputs/other_review_9class_v1")
    parser.add_argument("--decisions", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    output = project_path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".pipeline.lock"
    import os
    handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(handle)
    try:
        if args.stage == "build":
            result = build(config, args.pack.resolve())
        else:
            if args.decisions is None:
                raise ValueError("--decisions is required")
            result = import_review(config, args.pack.resolve(), args.decisions.resolve())
    finally:
        lock.unlink()
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
