import pytest

from book_reader.tts.base import TTSEngine
from book_reader.tts import create_engine
from book_reader.config import EdgeConfig, AudioConfig


def test_tts_engine_is_abstract():
    with pytest.raises(TypeError):
        TTSEngine()


def test_create_engine_edge():
    engine = create_engine(
        name="edge",
        device="cpu",
        audio_config=AudioConfig(),
        edge_config=EdgeConfig(),
    )
    assert engine is not None


def test_create_engine_unknown():
    with pytest.raises(ValueError, match="Unknown TTS engine"):
        create_engine(name="unknown", device="cpu", audio_config=AudioConfig())
