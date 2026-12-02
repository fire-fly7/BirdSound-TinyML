"""Archived per-window PCEN v1. New recordings must use StatefulPCEN instead."""
import numpy as np
from shared.deployment_contract import CONTRACT

def from_mel(mel, *, max_axis=None):
    """Preserve the original librosa initialization, scale, dtype and compression exactly."""
    import librosa
    p=CONTRACT['pcen']
    kwargs=dict(sr=CONTRACT['audio']['sample_rate_hz'],hop_length=CONTRACT['stft']['hop_length'],
        gain=p['gain'],bias=p['bias'],power=p['power'],time_constant=p['time_constant'],
        eps=p['eps'],max_size=p['max_size'])
    if max_axis is not None:kwargs['max_axis']=max_axis
    return librosa.pcen(np.asarray(mel)*p['input_scale'],**kwargs)
