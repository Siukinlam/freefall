"""Audio: sources (WAV, mic), energy VAD, pluggable STT, voice pipeline."""
from .sources import mic_chunks, read_wav, wav_chunks, write_wav
from .stt import DeepSeekTranscription, FakeSTT, make_stt, resolve_stt
from .vad import EnergyVAD, rms_dbfs
from .voice import VoiceEvent, VoicePipeline

__all__ = [
    "DeepSeekTranscription", "EnergyVAD", "FakeSTT", "VoiceEvent", "VoicePipeline",
    "make_stt", "mic_chunks", "read_wav", "resolve_stt", "rms_dbfs", "wav_chunks", "write_wav",
]
