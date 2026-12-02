"""Describe class-conditioned feature shifts using recording-level units."""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from birdset_test_protocol import audit_dataset, canonical_dataset_dir

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "src/dataset_processing/output"
FEATURES = ("LogMel", "MFCC", "PCEN")
DOMAINS = ("Xeno validation", "DB3V common", "SSW singleton")
DESCRIPTORS = ("feature_mean", "mean_temporal_std")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def recording_stats(path, ids):
    x = np.load(path, mmap_mode="r")
    if len(ids) != len(x):
        raise ValueError(f"Identity count mismatch: {path}")
    sums = defaultdict(lambda: np.zeros(2))
    counts = defaultdict(int)
    for i in range(0, len(x), 512):
        batch = x[i:i + 512]
        descriptors = np.stack((batch.mean(axis=(1, 2)),
                                batch.std(axis=1).mean(axis=1)), axis=1)
        if not np.isfinite(descriptors).all():
            raise ValueError(f"Non-finite descriptors: {path}")
        for key, value in zip(ids[i:i + 512], descriptors, strict=True):
            if key is not None:
                sums[key] += value
                counts[key] += 1
    return {key: (sums[key], counts[key]) for key in sums}


def distribution(feature, labels):
    xeno = DATA / f"{feature}_dataset_A_8class"
    db = DATA / f"{feature}_DB3V_external_split_20shot_8class"
    bird = canonical_dataset_dir(DATA, feature)
    if any(load(d / "label_map.json") != dict(zip(labels, range(8))) for d in (xeno, db, bird)):
        raise ValueError("Label map mismatch")
    audit_dataset(bird, require_canonical=True)
    recs = load(xeno / "split_manifest.json")["validation"]
    xi = np.load(xeno / "validation_recording_index.npy")
    xy = np.load(xeno / "validation_label.npy")
    xids = [(int(recs[i]["label"]), str(recs[i]["recording_id"])) for i in xi]
    if not np.array_equal(xy, [x[0] for x in xids]):
        raise ValueError("Xeno validation manifest alignment differs")
    xstats = recording_stats(xeno / "validation_data.npy", xids)
    manifest = load(db / "manifest.json")
    dstats = {}
    for region in (1, 2, 3):
        ids = [(int(r["label"]), str(r["source_recording_id"]))
               for r in manifest if int(r["region"]) == region for _ in range(8)]
        if not np.array_equal(np.load(db / f"region_{region}_label.npy"), [x[0] for x in ids]):
            raise ValueError("DB3V manifest alignment differs")
        stats = recording_stats(db / f"region_{region}_data.npy", ids)
        if dstats.keys() & stats.keys():
            raise ValueError("DB3V source repeated across regions")
        dstats.update(stats)
    clips = load(bird / "manifest.json")["clips"]
    keys = [
        (int(c["labels"][0]), re.sub(r"_\d+_\d+\.ogg$", "", c["filepath"]))
        if c["is_globally_singleton"] else None for c in clips
    ]
    bi = np.load(bird / "test_clip_index.npy")
    bstats = recording_stats(bird / "test_data.npy", [keys[i] for i in bi])
    if len(xstats) != 480 or len(dstats) != 970:
        raise ValueError("Unexpected Xeno or DB3V recording count")
    result = {}
    for domain, stats in zip(DOMAINS, (xstats, dstats, bstats)):
        by_label = defaultdict(list)
        for (label, _), (total, n) in stats.items():
            by_label[label].append(total / n)
        result[domain] = {k: np.asarray(v) for k, v in by_label.items()}
    return result


def plot_svg(panels, path):
    """Plot class-balanced relative-frequency histograms on shared bins."""
    width, height = 1020, 870
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="Arial, sans-serif" fill="#17263a">',
             '<text x="48" y="38" font-size="24" font-weight="bold">Class-balanced feature distributions</text>',
             '<text x="48" y="65" font-size="14">Equal class weights over classes present in all three domains; one unit per recording and class.</text>']
    colors = ["#2756a5", "#b04626", "#087a62"]
    for i, (domain, color) in enumerate(zip(DOMAINS, colors)):
        x = 50 + 220 * i
        parts.append(f'<path d="M{x} 91 h22" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{x+29}" y="96" font-size="14">{domain}</text>')
    for i, panel in enumerate(panels):
        x, y = 58 + (i % 2) * 497, 152 + (i // 2) * 238
        w, h = 403, 148
        bins, counts = panel["bins"], panel["relative_frequency"]
        ymax = max(max(v) for v in counts.values()) * 1.05
        parts.append(f'<text x="{x}" y="{y-14}" font-size="16" font-weight="bold">{panel["feature"]} / {panel["descriptor"].replace("_", " ")}</text>')
        parts.append(f'<path d="M{x} {y} v{h} h{w}" fill="none" stroke="#536477"/>')
        parts.append(f'<text x="{x-4}" y="{y+5}" font-size="11" text-anchor="end">{ymax:.2f}</text>')
        parts.append(f'<text x="{x-4}" y="{y+h}" font-size="11" text-anchor="end">0</text>')
        for n in (0, 1, 2, 3, 4):
            xx = x + w*n/4
            value = bins[0] + (bins[-1]-bins[0])*n/4
            parts.append(f'<text x="{xx}" y="{y+h+19}" font-size="12" text-anchor="middle">{value:.3g}</text>')
        for domain, color in zip(DOMAINS, colors):
            values = counts[domain]
            line = f'M{x} {y+h}'
            for j, val in enumerate(values):
                line += f' V{y+h-h*val/ymax:.2f} H{x+w*(j+1)/len(values):.2f}'
            parts.append(f'<path d="{line} V{y+h}" fill="none" stroke="{color}" stroke-width="2"/>')
    parts.append("</g></svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    labels = load(ROOT / "shared/deployment_contract.json")["labels"]
    rows, panels, coverage = [], [], {}
    for feature in FEATURES:
        dist = distribution(feature, labels)
        shared = sorted(set.intersection(*(set(dist[d]) for d in DOMAINS)))
        coverage[feature] = {d: {labels[k]: len(v) for k, v in dist[d].items()} for d in DOMAINS}
        if not shared:
            raise ValueError("No shared classes")
        for i, name in enumerate(DESCRIPTORS):
            values = {d: np.concatenate([dist[d][k][:, i] for k in shared]) for d in DOMAINS}
            bins = np.linspace(min(v.min() for v in values.values()), max(v.max() for v in values.values()), 31)
            curves = {}
            for domain in DOMAINS:
                curves[domain] = np.mean([
                    np.histogram(dist[domain][k][:, i], bins)[0] / len(dist[domain][k])
                    for k in shared
                ], axis=0).tolist()
            panels.append(dict(feature=feature, descriptor=name, bins=bins.tolist(),
                               relative_frequency=curves, shared_classes=[labels[k] for k in shared]))
            for k in shared:
                source = dist[DOMAINS[0]][k][:, i]
                q = np.linspace(0, 1, 101)
                scale = float(np.quantile(source, .75)-np.quantile(source, .25))
                for domain in DOMAINS[1:]:
                    target = dist[domain][k][:, i]
                    delta = float(np.mean(abs(np.quantile(source, q) - np.quantile(target, q))))
                    rows.append(dict(feature=feature, descriptor=name, species=labels[k],
                                     target=domain, source_n=len(source), target_n=len(target),
                                     quantile_distance=delta, source_iqr=scale,
                                     distance_over_source_iqr=delta / scale if scale > 0 else None))
    with (args.output / "distances.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "distributions.json").write_text(json.dumps(dict(
        scope="descriptive; not a causal or dialect analysis",
        coverage=coverage, panels=panels), indent=2) + "\n", encoding="utf-8")
    plot_svg(panels, args.output / "domain_shift.svg")
    print(f"Wrote {len(rows)} class-conditioned comparisons")


if __name__ == "__main__":
    main()
