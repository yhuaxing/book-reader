from book_reader.config import AudioConfig, F5Config, EdgeConfig
from book_reader.tts.base import TTSEngine


def create_engine(
    name: str,
    device: str,
    audio_config: AudioConfig,
    edge_config: EdgeConfig | None = None,
    f5_config: F5Config | None = None,
) -> TTSEngine:
    if name == "edge":
        from book_reader.tts.edge import EdgeTTSEngine
        return EdgeTTSEngine(edge_config or EdgeConfig(), audio_config)
    elif name == "f5":
        from book_reader.tts.f5 import F5TTSEngine
        return F5TTSEngine(f5_config or F5Config(), audio_config, device)
    else:
        raise ValueError(f"Unknown TTS engine: {name}")
