"""Evaluate the published EfficientNet-B1-XCL on the local BirdSet SSW common manifest."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
from time import perf_counter

import numpy as np
import soundfile as sf
import torch
import torchaudio
import transformers
from transformers import EfficientNetForImageClassification

from birdset_test_protocol import audit_dataset, canonical_dataset_dir
from evaluate_birdset_ssw import multilabel_metrics, singleton_metrics

ROOT = Path(__file__).resolve().parents[2]
REVISION = "2db0607ef5c950f7d1a679663c0f4b89d029db6a"
CONFIG_REVISION = "86a0777cae76f26d278391e63a6ae4da1bdec772"
EBIRD = ("rewbla", "norcar", "brncre", "amecro", "yelwar", "amered", "amegfi", "amerob")
NAMES = ("Agelaius_phoeniceus", "Cardinalis_cardinalis", "Certhia_americana",
         "Corvus_brachyrhynchos", "Setophaga_aestiva", "Setophaga_ruticilla",
         "Spinus_tristis", "Turdus_migratorius")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Predictor:
    def __init__(self, model_dir):
        self.model, loading = EfficientNetForImageClassification.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True, output_loading_info=True)
        if any(loading[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Checkpoint was not loaded exactly: {loading}")
        self.model.eval().to(memory_format=torch.channels_last)
        self.indices = [self.model.config.label2id[name] for name in EBIRD]
        if len(set(self.indices)) != 8:
            raise ValueError("Expected eight distinct target class IDs")
        self.spectrogram = torchaudio.transforms.Spectrogram(n_fft=2048, hop_length=256, power=2.0)
        self.mel = torchaudio.transforms.MelScale(n_mels=256, n_stft=1025, sample_rate=32000)
        self.resamplers = {}

    def decode(self, stream):
        audio, rate = sf.read(io.BytesIO(stream.read()), dtype="float32", always_2d=True)
        mono = torch.from_numpy(audio.mean(axis=1))
        if rate != 32000:
            if rate not in self.resamplers:
                self.resamplers[rate] = torchaudio.transforms.Resample(rate, 32000)
            mono = self.resamplers[rate](mono)
        mono = mono[:160000]
        return torch.nn.functional.pad(mono, (0, 160000 - mono.numel()))

    @torch.inference_mode()
    def predict(self, waveforms):
        x = torch.stack(waveforms)
        x = 10 * self.mel(self.spectrogram(x)).clamp_min(1e-10).log10()
        # Each clip has its own dB floor, including when evaluated in batches.
        x = torch.maximum(x, x.amax(dim=(1, 2), keepdim=True) - 80)
        x = ((x + 4.268) / 4.569).unsqueeze(1).contiguous(memory_format=torch.channels_last)
        logits = self.model(x).logits
        return logits[:, self.indices].sigmoid().numpy()


def process_shard(path, expected, predictor, batch):
    indices, probabilities, waveform, seen = [], [], [], set()
    start = perf_counter()
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if not member.isfile() or name not in expected:
                continue
            if name in seen:
                raise ValueError(f"Duplicate audio clip in {path.name}: {name}")
            seen.add(name)
            indices.append(expected[name])
            with archive.extractfile(member) as audio:
                waveform.append(predictor.decode(audio))
            if len(waveform) == batch:
                probabilities.append(predictor.predict(waveform))
                waveform.clear()
                if len(indices) % (batch * 64) == 0:
                    print(f"{path.name}: {len(indices)}/{len(expected)} clips", flush=True)
    if seen != set(expected):
        raise ValueError(f"{path.name} is missing {len(set(expected) - seen)} expected clips")
    if waveform:
        probabilities.append(predictor.predict(waveform))
    return np.array(indices), np.concatenate(probabilities), perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if min(args.threads, args.batch) < 1:
        parser.error("Threads and batch size must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    dirs = canonical_dataset_dir(ROOT / "src/dataset_processing/output", "LogMel")
    label_map = load_json(dirs / "label_map.json")
    if tuple(sorted(label_map, key=label_map.get)) != NAMES:
        raise ValueError("Class order changed")
    specification = audit_dataset(dirs)
    clips = load_json(dirs / "manifest.json")["clips"]
    labels = np.load(dirs / "test_clip_multilabel.npy")
    singleton = np.asarray([row["is_globally_singleton"] for row in clips])
    if len(clips) != 18265 or len({row["filepath"] for row in clips}) != len(clips):
        raise ValueError("Expected 18,265 unique common clips")
    model_dir = args.assets / "efficientnet"
    ssw = args.assets / "ssw"
    predictor = Predictor(model_dir)
    protocol = dict(model="DBD-research-group/EfficientNet-B1-BirdSet-XCL", revision=REVISION,
                    frontend_revision=CONFIG_REVISION, audio_revision=(ssw / "revision.txt").read_text().strip(),
                    sample_identity=specification["sample_identity_sha256"], label_codes=EBIRD,
                    class_indices=predictor.indices, checkpoint_sha256=sha(model_dir / "model.safetensors"),
                    model_config_sha256=sha(model_dir / "config.json"), script_sha256=sha(Path(__file__)),
                    frontend=dict(sample_rate=32000, samples=160000, fft=2048, hop=256, mels=256,
                                  top_db=80, mean=-4.268, std=4.569),
                    torch=torch.__version__, torchaudio=torchaudio.__version__,
                    transformers=transformers.__version__, threads=args.threads, batch=args.batch,
                    overlap_status="Pretraining recording-level overlap not verified")
    protocol_file = args.output / "protocol.json"
    protocol = json.loads(json.dumps(protocol))
    if protocol_file.exists() and load_json(protocol_file) != protocol:
        raise ValueError("Checkpoint, configuration or sample identity changed")
    protocol_file.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    scores = np.full((len(clips), 8), np.nan, dtype=np.float32)
    shard_info = []
    for shard in range(1, 5):
        expected = {row["filepath"]: i for i, row in enumerate(clips) if row["shard"] == shard}
        path = ssw / f"SSW_test5s_shard_{shard:04d}.tar.gz"
        artifact = args.output / f"shard_{shard}.npz"
        archive_hash = sha(path)
        if not artifact.exists():
            indices, p, elapsed = process_shard(path, expected, predictor, args.batch)
            temporary = artifact.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, indices=indices, probabilities=p, elapsed=elapsed,
                                archive_sha256=archive_hash)
            os.replace(temporary, artifact)
        with np.load(artifact) as result:
            indices, p = result["indices"], result["probabilities"]
            if (str(result["archive_sha256"]) != archive_hash or set(indices) != set(expected.values())
                    or len(indices) != len(expected) or p.shape != (len(indices), 8)
                    or not np.isfinite(p).all()):
                raise ValueError(f"Invalid shard result: {artifact}")
            scores[indices] = p
            shard_info.append(dict(shard=shard, clips=len(indices), sha256=archive_hash,
                                   seconds=float(result["elapsed"])))
    if not np.isfinite(scores).all():
        raise ValueError("Missing predictions in the common split")
    np.save(args.output / "scores.npy", scores)
    result = dict(protocol=protocol, sample_specification=specification,
                  model_parameters=sum(x.numel() for x in predictor.model.parameters()),
                  checkpoint_bytes=(model_dir / "model.safetensors").stat().st_size,
                  shards=shard_info, clip_level=multilabel_metrics(labels, scores, list(NAMES)),
                  globally_singleton_clip_level=singleton_metrics(labels, scores, list(NAMES), singleton))
    (args.output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result["clip_level"]["top1_any_target_accuracy"],
          result["globally_singleton_clip_level"]["supported_macro_f1"], flush=True)


if __name__ == "__main__":
    main()
