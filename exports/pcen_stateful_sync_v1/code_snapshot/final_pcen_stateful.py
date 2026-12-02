"""Recording-scoped PCEN filter state on the legacy one-second Mel frame grid."""
import numpy as np
from shared.deployment_contract import CONTRACT


def mel_spectrogram(segments, specification):
    import librosa
    stft,mel,pcen=CONTRACT["stft"],CONTRACT["mel"],CONTRACT["pcen"]
    power=pcen["magnitude_power"] if specification["kind"] in ("PCEN","PCENStateful") else 2.
    return librosa.feature.melspectrogram(y=segments,sr=16000,n_fft=stft["fft_size"],
        hop_length=stft["hop_length"],window=stft["window"],center=stft["center"],
        pad_mode=stft["pad_mode"],fmin=mel["fmin"],fmax=mel["fmax"],htk=mel["htk"],
        norm=mel["norm"],power=power,n_mels=specification["mel_bands"])


class StatefulPCEN:
    """Carry librosa's IIR delay, resetting on recording changes or missing seconds.

    The delay is zf from scipy.signal.lfilter, not the last normalized output.
    STFT boundaries remain window-local for compatibility with the 32x40 grid.
    """
    def __init__(self,specification):
        if specification["kind"]!="PCENStateful":raise ValueError("A PCENStateful specification is required")
        self.specification=dict(specification)
        self.reset()

    def reset(self):
        self._zi=None;self.recording_id=None;self.last_second=None;self.was_reset=True

    @property
    def state(self):
        return None if self._zi is None else self._zi.copy()

    def process_mel(self,mel,*,recording_id,second):
        import librosa
        if not isinstance(recording_id,str) or not recording_id.strip():raise ValueError("Supply a recording ID")
        if isinstance(second,(bool,np.bool_)) or not isinstance(second,(int,np.integer)) or second<0:
            raise ValueError("Second must be a nonnegative integer")
        expected=(self.specification["mel_bands"],CONTRACT["stft"]["frames"])
        if mel.shape!=expected or not np.isfinite(mel).all() or np.any(mel<0):raise ValueError("Invalid Mel window")
        changed=recording_id!=self.recording_id or self.last_second is None or second!=self.last_second+1
        zi=None if changed else self._zi
        pcen=CONTRACT["pcen"]
        result,zf=librosa.pcen(mel*pcen["input_scale"],sr=16000,hop_length=CONTRACT["stft"]["hop_length"],
            gain=pcen["gain"],bias=pcen["bias"],power=pcen["power"],time_constant=pcen["time_constant"],
            eps=pcen["eps"],max_size=pcen["max_size"],zi=zi,return_zf=True)
        output=result.T.astype(np.float32)
        if not np.isfinite(output).all() or not np.isfinite(zf).all():raise ValueError("Nonfinite PCEN state/output")
        self._zi=zf.copy();self.recording_id=recording_id;self.last_second=int(second);self.was_reset=changed
        return output

    def process_window(self,pcm,*,recording_id,second):
        if pcm.shape!=(16000,) or not np.isfinite(pcm).all():raise ValueError("Expected a finite one-second mono window")
        mel=mel_spectrogram(pcm[None,:],self.specification)[0]
        return self.process_mel(mel,recording_id=recording_id,second=second)
