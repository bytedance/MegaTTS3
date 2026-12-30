import io as _io
import sys
import warnings

import numpy as np
import pytest
from scipy.io import wavfile

from tts.utils.audio_utils import io as audio_io
from tts.utils.audio_utils.io import (
    combine_audio_segments,
    latent_path_for_wav,
    to_wav_bytes,
    warn_if_ffmpeg_missing,
)


def _decode(wav_bytes):
    _, data = wavfile.read(_io.BytesIO(wav_bytes))
    return data


def test_to_wav_bytes_sanitizes_nan_inf_and_overflow():
    wav = np.array([0.0, 0.5, -0.5, np.nan, np.inf, -np.inf, 5.0, -5.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = _decode(to_wav_bytes(wav, 24000))
    assert [str(w.message) for w in caught if "invalid value" in str(w.message)] == []
    assert out[0] == 0
    assert out[3] == 0  # NaN -> silence, not garbage
    assert out[4] == 32767  # +inf clipped
    assert out[5] == -32767  # -inf clipped
    assert out[6] == 32767  # overshoot clipped instead of int16 wraparound
    assert out[7] == -32767


def test_to_wav_bytes_silence():
    out = _decode(to_wav_bytes(np.zeros(100), 24000))
    assert np.all(out == 0)


def test_to_wav_bytes_norm_silent_input_stays_finite():
    pytest.importorskip("pyloudnorm")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = _decode(to_wav_bytes(np.zeros(2400), 24000, norm=True))
    assert np.all(out == 0)


def test_combine_empty_and_single():
    assert combine_audio_segments([]).size == 0
    seg = np.ones(1000)
    assert np.array_equal(combine_audio_segments([seg]), seg)


def test_combine_normal_segments_length():
    sr = 24000
    window = int(sr * 0.16)
    a = np.ones(24000)
    b = np.ones(24000)
    out = combine_audio_segments([a, b], sr=sr)
    assert len(out) == len(a) + len(b) - window


def test_combine_short_segment_does_not_crash():
    # segment shorter than the 0.16s crossfade window (3840 samples @24k)
    a = np.ones(10000)
    b = np.ones(100)
    sr = 24000
    out = combine_audio_segments([a, b], sr=sr)
    assert len(out) == len(a) + len(b) - 100  # effective window shrinks to 100
    assert np.all(np.isfinite(out))


def test_combine_skips_empty_segments():
    out = combine_audio_segments([np.ones(5000), np.array([]), np.ones(5000)], sr=24000)
    assert np.all(np.isfinite(out))
    assert len(out) > 0


def test_latent_path_for_wav():
    assert latent_path_for_wav("a/b.wav") == "a/b.npy"
    assert latent_path_for_wav("dir.wav/file.WAV") == "dir.wav/file.npy"
    assert latent_path_for_wav("noext") == "noext.npy"


def test_warn_if_ffmpeg_missing(monkeypatch):
    monkeypatch.setattr(audio_io.shutil, "which", lambda name: None)
    monkeypatch.delenv("FFMPEG_PATH", raising=False)
    monkeypatch.delenv("FFPROBE_PATH", raising=False)
    assert warn_if_ffmpeg_missing() is False


def test_warn_if_ffmpeg_env_override(monkeypatch):
    exe = sys.executable
    monkeypatch.setenv("FFMPEG_PATH", exe)
    monkeypatch.setenv("FFPROBE_PATH", exe)
    monkeypatch.setattr(audio_io.AudioSegment, "converter", "orig", raising=False)
    monkeypatch.setattr(audio_io.AudioSegment, "ffprobe_path", "orig", raising=False)
    assert warn_if_ffmpeg_missing() is True
    assert audio_io.AudioSegment.converter == exe
    assert audio_io.AudioSegment.ffprobe_path == exe
