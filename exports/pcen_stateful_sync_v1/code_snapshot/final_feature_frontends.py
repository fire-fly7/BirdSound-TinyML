"""Versioned feature dimensions without modifying the historical MCU frontend."""
from __future__ import annotations
import hashlib
import json
import re
import numpy as np
from shared.deployment_contract import CONTRACT, CONTRACT_SHA256

KINDS = ("LogMel", "PCEN", "PCENStateful", "MFCC", "DeltaLogMel", "MedianLogMel")


def resolve(config, name):
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise ValueError("Unsafe feature identifier")
    supplied = config.get("feature_specs", {}).get(name, {})
    kind = supplied.get("kind", name)
    if kind not in KINDS or set(supplied) - {"kind", "mel_bands", "coefficients"}:
        raise ValueError(f"Invalid feature specification: {name}")
    bands = supplied.get("mel_bands", 128 if kind == "MFCC" else 40)
    coefficients = supplied.get("coefficients", 13) if kind == "MFCC" else None
    if type(bands) is not int or not 12 <= bands <= 128:
        raise ValueError("Mel bands must be an integer from 12 to 128")
    if coefficients is not None and (type(coefficients) is not int or not 12 <= coefficients <= bands):
        raise ValueError("MFCC coefficients must be between 12 and mel_bands for this backbone")
    if kind != "MFCC" and "coefficients" in supplied:
        raise ValueError("Only MFCC has a coefficient dimension")
    specification = dict(kind=kind, mel_bands=bands, coefficients=coefficients,
        shape=[CONTRACT["stft"]["frames"], coefficients or bands],
        base_frontend_sha256=CONTRACT_SHA256, revision=1)
    if kind=="PCENStateful":
        specification.update(revision=2,state_policy="carry_iir_delay_within_recording",gap_policy="process_context_or_reset",
            stft_policy="legacy_window_local_32_frames",initialization="librosa_default_zi")
    specification["sha256"] = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
    return specification


def resolved(config):
    return {name: resolve(config, name) for recipe in config["recipes"].values() for name in recipe["features"]}


def extract(segments, specification):
    import librosa
    from scipy.fft import dct
    from scipy.signal import savgol_filter
    if segments.ndim != 2 or segments.shape[1] != 16000 or not np.isfinite(segments).all():
        raise ValueError("Expected finite one-second 16-kHz mono segments")
    kind = specification["kind"]
    if kind=="PCENStateful":
        raise ValueError("Stateful PCEN requires extract_recording or StatefulPCEN with explicit recording/time boundaries")
    stft, mel, pcen = CONTRACT["stft"], CONTRACT["mel"], CONTRACT["pcen"]
    from pcen_stateful import mel_spectrogram
    values = mel_spectrogram(segments,specification)
    if kind == "PCEN":
        values = np.stack([librosa.pcen(v*pcen["input_scale"], sr=16000, hop_length=stft["hop_length"],
            gain=pcen["gain"], bias=pcen["bias"], power=pcen["power"],
            time_constant=pcen["time_constant"], eps=pcen["eps"], max_size=pcen["max_size"]) for v in values])
    else:
        values = np.stack([librosa.power_to_db(v, ref=1.0 if kind == "MFCC" else np.max,
            amin=CONTRACT["db"]["amin"], top_db=CONTRACT["db"]["top_db"]) for v in values])
        if kind == "MFCC":
            values = dct(values, type=2, axis=1, norm="ortho")[:, :specification["coefficients"]]
    values = values.transpose(0, 2, 1).astype(np.float32)
    if kind == "DeltaLogMel":
        values = savgol_filter(values, 5, 2, deriv=1, axis=1, mode="nearest").astype(np.float32)
    elif kind == "MedianLogMel":
        values = values-np.median(values, axis=1, keepdims=True)
    if list(values.shape[1:]) != specification["shape"] or not np.isfinite(values).all():
        raise ValueError("Extracted features violate their dimension contract")
    return values


def extract_recording(wave,specification,selected_slice_indices,*,recording_id="recording"):
    """Extract selected seconds while consuming every preceding/context second.

    Selection must be chronological. Each call starts a new recording state.
    Never concatenate sparse selected windows and pretend they are contiguous.
    """
    from pcen_stateful import StatefulPCEN,mel_spectrogram
    indices=list(selected_slice_indices)
    if wave.ndim!=1 or not np.isfinite(wave).all():raise ValueError("Expected finite mono recording")
    if any(isinstance(i,(bool,np.bool_)) or not isinstance(i,(int,np.integer)) for i in indices):raise ValueError("Integer window indices required")
    if not indices or indices!=sorted(set(indices)) or indices[0]<0 or indices[-1]>=len(wave)//16000:
        raise ValueError("Window indices must be nonempty, unique, chronological and within complete seconds")
    if specification["kind"]!="PCENStateful":
        return extract(np.stack([wave[i*16000:(i+1)*16000] for i in indices]),specification)
    processor=StatefulPCEN(specification);wanted=set(indices);outputs=[]
    for start in range(0,indices[-1]+1,16):
        stop=min(start+16,indices[-1]+1)
        segments=wave[start*16000:stop*16000].reshape(-1,16000)
        mels=mel_spectrogram(segments,specification)
        for offset,mel in enumerate(mels):
            second=start+offset
            value=processor.process_mel(mel,recording_id=recording_id,second=second)
            if second in wanted:outputs.append(value)
    return np.stack(outputs)
