# book-reader Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a CLI tool that converts Chinese novel TXT files to audio with multi-character voice support, using LM Studio for text preprocessing and F5-TTS / Edge TTS for speech synthesis.

**Architecture:** Pipeline architecture — TXT → LLM preprocessing (character extraction, emotion annotation, text cleanup) → TTS synthesis (pluggable engine, emotion-aware reference audio selection) → audio post-processing → MP3/WAV. Each stage is a separate module with defined data types flowing between them.

**Tech Stack:** Python 3.12+, click (CLI), PyYAML (config), openai SDK (LM Studio), f5-tts (offline TTS), edge-tts (cloud TTS), pydub + ffmpeg (audio), pytest (testing), uv (package manager)

---

## File Structure

```
book-reader/
├── pyproject.toml
├── configs/
│   └── default.yaml
├── src/book_reader/
│   ├── __init__.py
│   ├── cli.py              # click CLI entry point
│   ├── config.py           # YAML config loading + dataclasses
│   ├── models.py           # Segment, SegmentType data types
│   ├── preprocessor.py     # LM Studio text preprocessing
│   ├── tts/
│   │   ├── __init__.py     # engine registry + factory
│   │   ├── base.py         # TTSEngine ABC
│   │   ├── f5.py           # F5-TTS implementation
│   │   └── edge.py         # Edge TTS implementation
│   └── audio.py            # concatenation, normalization, export
├── tests/
│   ├── __init__.py
│   ├── test_models.py
│   ├── test_config.py
│   ├── test_preprocessor.py
│   ├── test_tts_base.py
│   ├── test_tts_edge.py
│   ├── test_tts_f5.py
│   ├── test_audio.py
│   └── test_cli.py
└── voices/                  # reference audio files (user-provided)
```

---

### Task 1: Project Scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `src/book_reader/__init__.py`
- Create: `configs/default.yaml`
- Create: `.gitignore`

- [ ] **Step 1: Initialize git repo**

```bash
cd /Users/yanhuaxing/workspace/self/book-reader
git init
```

- [ ] **Step 2: Create pyproject.toml**

```toml
[project]
name = "book-reader"
version = "0.1.0"
description = "Convert Chinese novel TXT files to audio with multi-character voices"
requires-python = ">=3.12"
dependencies = [
    "click>=8.1",
    "pyyaml>=6.0",
    "openai>=1.0",
    "edge-tts>=6.1",
    "pydub>=0.25",
    "f5-tts>=1.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.23",
]

[project.scripts]
book-reader = "book_reader.cli:main"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/book_reader"]

[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"
```

- [ ] **Step 3: Create package init**

Create `src/book_reader/__init__.py`:

```python
"""book-reader: Convert Chinese novel TXT files to audio."""
```

- [ ] **Step 4: Create default config**

Create `configs/default.yaml`:

```yaml
llm:
  base_url: "http://localhost:1234/v1"
  model: ""

tts:
  engine: "f5"
  device: "cuda"

f5:
  voices_dir: "voices"
  narration_ref: "narration"
  male_emotions:
    neutral: "male_neutral"
    angry: "male_angry"
    excited: "male_excited"
    sad: "male_sad"
  female_emotions:
    neutral: "female_neutral"
    gentle: "female_gentle"
    excited: "female_excited"
    sad: "female_sad"

edge:
  narration_voice: "zh-CN-XiaoxiaoNeural"
  male_voices:
    - "zh-CN-YunjianNeural"
    - "zh-CN-YunxiNeural"
  female_voices:
    - "zh-CN-XiaoxiaoNeural"
    - "zh-CN-XiaohanNeural"

audio:
  format: "mp3"
  sample_rate: 24000
  pause_between_paragraphs: 0.8
```

- [ ] **Step 5: Create .gitignore**

```
__pycache__/
*.pyc
.venv/
dist/
*.egg-info/
output/
pretrained_models/
voices/
.env
```

- [ ] **Step 6: Install dependencies and commit**

```bash
uv venv && uv pip install -e ".[dev]"
git add pyproject.toml src/book_reader/__init__.py configs/default.yaml .gitignore
git commit -m "feat: project scaffolding with pyproject.toml and default config"
```

---

### Task 2: Data Models

**Files:**
- Create: `src/book_reader/models.py`
- Create: `tests/__init__.py`
- Create: `tests/test_models.py`

- [ ] **Step 1: Write failing tests**

Create `tests/__init__.py` (empty).

Create `tests/test_models.py`:

```python
from book_reader.models import Segment, SegmentType


def test_narration_segment():
    seg = Segment(type=SegmentType.NARRATION, text="他推开门。")
    assert seg.type == SegmentType.NARRATION
    assert seg.text == "他推开门。"
    assert seg.speaker is None
    assert seg.gender is None
    assert seg.emotion == "neutral"


def test_dialogue_segment():
    seg = Segment(
        type=SegmentType.DIALOGUE,
        text="你好。",
        speaker="张三",
        gender="male",
        emotion="angry",
    )
    assert seg.speaker == "张三"
    assert seg.gender == "male"
    assert seg.emotion == "angry"


def test_segment_from_dict():
    data = {"type": "narration", "text": "沉默。"}
    seg = Segment.from_dict(data)
    assert seg.type == SegmentType.NARRATION
    assert seg.emotion == "neutral"


def test_dialogue_from_dict():
    data = {"type": "dialogue", "text": "走吧。", "speaker": "李雪", "gender": "female", "emotion": "gentle"}
    seg = Segment.from_dict(data)
    assert seg.type == SegmentType.DIALOGUE
    assert seg.speaker == "李雪"
    assert seg.gender == "female"
    assert seg.emotion == "gentle"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_models.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement models**

Create `src/book_reader/models.py`:

```python
from dataclasses import dataclass
from enum import Enum


class SegmentType(Enum):
    NARRATION = "narration"
    DIALOGUE = "dialogue"


@dataclass
class Segment:
    type: SegmentType
    text: str
    speaker: str | None = None
    gender: str | None = None
    emotion: str = "neutral"

    @classmethod
    def from_dict(cls, data: dict) -> "Segment":
        return cls(
            type=SegmentType(data["type"]),
            text=data["text"],
            speaker=data.get("speaker"),
            gender=data.get("gender"),
            emotion=data.get("emotion", "neutral"),
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_models.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/book_reader/models.py tests/__init__.py tests/test_models.py
git commit -m "feat: add Segment and SegmentType data models with emotion field"
```

---

### Task 3: Config Loading

**Files:**
- Create: `src/book_reader/config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_config.py`:

```python
import tempfile
from pathlib import Path

import yaml

from book_reader.config import Config, load_config


def test_load_config_from_file():
    data = {
        "llm": {"base_url": "http://localhost:1234/v1", "model": "test-model"},
        "tts": {"engine": "edge", "device": "cpu"},
        "edge": {
            "narration_voice": "zh-CN-XiaoxiaoNeural",
            "male_voices": ["zh-CN-YunjianNeural"],
            "female_voices": ["zh-CN-XiaoxiaoNeural"],
        },
        "audio": {"format": "mp3", "sample_rate": 24000, "pause_between_paragraphs": 0.8},
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(data, f)
        path = f.name

    config = load_config(Path(path))
    assert config.llm.base_url == "http://localhost:1234/v1"
    assert config.tts.engine == "edge"
    assert config.audio.format == "mp3"


def test_load_default_config():
    config = load_config()
    assert config.llm.base_url == "http://localhost:1234/v1"
    assert config.tts.engine == "f5"


def test_config_override():
    config = load_config()
    config.tts.engine = "edge"
    assert config.tts.engine == "edge"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement config loading**

Create `src/book_reader/config.py`:

```python
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent.parent / "configs" / "default.yaml"


@dataclass
class LLMConfig:
    base_url: str = "http://localhost:1234/v1"
    model: str = ""


@dataclass
class TTSConfig:
    engine: str = "f5"
    device: str = "cuda"


@dataclass
class F5Config:
    voices_dir: str = "voices"
    narration_ref: str = "narration"
    male_emotions: dict[str, str] = field(default_factory=lambda: {"neutral": "male_neutral"})
    female_emotions: dict[str, str] = field(default_factory=lambda: {"neutral": "female_neutral"})


@dataclass
class EdgeConfig:
    narration_voice: str = "zh-CN-XiaoxiaoNeural"
    male_voices: list[str] = field(default_factory=list)
    female_voices: list[str] = field(default_factory=list)


@dataclass
class AudioConfig:
    format: str = "mp3"
    sample_rate: int = 24000
    pause_between_paragraphs: float = 0.8


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    f5: F5Config = field(default_factory=F5Config)
    edge: EdgeConfig = field(default_factory=EdgeConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)


def _dict_to_dataclass(cls, data: dict):
    fieldnames = {f.name for f in cls.__dataclass_fields__.values()}
    return cls(**{k: v for k, v in data.items() if k in fieldnames})


def load_config(path: Path | None = None) -> Config:
    config_path = path or _DEFAULT_CONFIG
    with open(config_path) as f:
        raw = yaml.safe_load(f)

    return Config(
        llm=_dict_to_dataclass(LLMConfig, raw.get("llm", {})),
        tts=_dict_to_dataclass(TTSConfig, raw.get("tts", {})),
        f5=_dict_to_dataclass(F5Config, raw.get("f5", {})),
        edge=_dict_to_dataclass(EdgeConfig, raw.get("edge", {})),
        audio=_dict_to_dataclass(AudioConfig, raw.get("audio", {})),
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_config.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add src/book_reader/config.py tests/test_config.py
git commit -m "feat: add YAML config loading with dataclasses"
```

---

### Task 4: Text Preprocessor (LM Studio Integration)

**Files:**
- Create: `src/book_reader/preprocessor.py`
- Create: `tests/test_preprocessor.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_preprocessor.py`:

```python
import json
from unittest.mock import MagicMock, patch

from book_reader.models import Segment, SegmentType
from book_reader.preprocessor import preprocess_text


def _mock_llm_response(content: str) -> MagicMock:
    choice = MagicMock()
    choice.message.content = content
    response = MagicMock()
    response.choices = [choice]
    return response


@patch("book_reader.preprocessor.openai.OpenAI")
def test_preprocess_simple_text(mock_openai_cls):
    llm_output = json.dumps([
        {"type": "narration", "text": "他走进房间。", "emotion": "neutral"},
        {"type": "dialogue", "speaker": "张三", "gender": "male", "text": "你怎么在这里？", "emotion": "angry"},
    ], ensure_ascii=False)

    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _mock_llm_response(llm_output)
    mock_openai_cls.return_value = mock_client

    segments = preprocess_text(
        "他走进房间。\n张三说："你怎么在这里？"",
        base_url="http://localhost:1234/v1",
        model="test",
    )

    assert len(segments) == 2
    assert segments[0].type == SegmentType.NARRATION
    assert segments[0].emotion == "neutral"
    assert segments[1].type == SegmentType.DIALOGUE
    assert segments[1].speaker == "张三"
    assert segments[1].emotion == "angry"


@patch("book_reader.preprocessor.openai.OpenAI")
def test_preprocess_long_text_batches(mock_openai_cls):
    batch1 = json.dumps([
        {"type": "narration", "text": "第一段。", "emotion": "neutral"},
    ], ensure_ascii=False)
    batch2 = json.dumps([
        {"type": "narration", "text": "第二段。", "emotion": "neutral"},
    ], ensure_ascii=False)

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        _mock_llm_response(batch1),
        _mock_llm_response(batch2),
    ]
    mock_openai_cls.return_value = mock_client

    segments = preprocess_text(
        "第一段。\n第二段。",
        base_url="http://localhost:1234/v1",
        model="test",
        batch_size=10,
    )

    assert len(segments) == 2
    assert mock_client.chat.completions.create.call_count == 2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_preprocessor.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement preprocessor**

Create `src/book_reader/preprocessor.py`:

```python
import json

import openai

from book_reader.models import Segment

_SYSTEM_PROMPT = """\
你是一个中文小说文本分析助手。请将输入的小说文本转换为结构化 JSON 数组。

规则：
1. 将文本拆分为旁白和对话段落
2. 对话段落需要识别说话人姓名和性别（male/female）
3. 标注每段的语气情感，可选值：neutral/angry/gentle/excited/sad/fearful/happy
4. 去除广告、排版符号、乱码等无关内容
5. 将数字转为中文读法（如 3000 → 三千）
6. 保持原文内容，不要改写或缩写

输出格式（严格 JSON 数组，不要输出其他内容）：
[
  {"type": "narration", "text": "旁白内容", "emotion": "neutral"},
  {"type": "dialogue", "speaker": "角色名", "gender": "male或female", "text": "对话内容", "emotion": "angry"}
]"""


def _split_into_batches(text: str, batch_size: int) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    batches: list[str] = []
    current: list[str] = []
    current_len = 0

    for para in paragraphs:
        if current_len + len(para) > batch_size and current:
            batches.append("\n".join(current))
            current = []
            current_len = 0
        current.append(para)
        current_len += len(para)

    if current:
        batches.append("\n".join(current))

    return batches


def preprocess_text(
    text: str,
    base_url: str,
    model: str,
    batch_size: int = 2000,
) -> list[Segment]:
    client = openai.OpenAI(base_url=base_url, api_key="not-needed")
    batches = _split_into_batches(text, batch_size)
    all_segments: list[Segment] = []

    for batch in batches:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": batch},
            ],
            temperature=0.1,
        )
        content = response.choices[0].message.content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()

        raw_segments = json.loads(content)
        all_segments.extend(Segment.from_dict(s) for s in raw_segments)

    return all_segments
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_preprocessor.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add src/book_reader/preprocessor.py tests/test_preprocessor.py
git commit -m "feat: add LLM-based text preprocessor with emotion annotation"
```

---

### Task 5: TTS Engine Base Class and Registry

**Files:**
- Create: `src/book_reader/tts/__init__.py`
- Create: `src/book_reader/tts/base.py`
- Create: `tests/test_tts_base.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_tts_base.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_tts_base.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement base class and registry**

Create `src/book_reader/tts/base.py`:

```python
from abc import ABC, abstractmethod

from pydub import AudioSegment

from book_reader.models import Segment


class TTSEngine(ABC):
    @abstractmethod
    def synthesize(self, segments: list[Segment]) -> AudioSegment:
        ...

    @abstractmethod
    def assign_voice(self, speaker: str, gender: str | None) -> None:
        ...
```

Create `src/book_reader/tts/__init__.py`:

```python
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
```

Create stub `src/book_reader/tts/edge.py`:

```python
from pydub import AudioSegment

from book_reader.config import AudioConfig, EdgeConfig
from book_reader.models import Segment
from book_reader.tts.base import TTSEngine


class EdgeTTSEngine(TTSEngine):
    def __init__(self, edge_config: EdgeConfig, audio_config: AudioConfig):
        self.edge_config = edge_config
        self.audio_config = audio_config
        self._voice_map: dict[str, str] = {}
        self._male_idx = 0
        self._female_idx = 0

    def synthesize(self, segments: list[Segment]) -> AudioSegment:
        raise NotImplementedError

    def assign_voice(self, speaker: str, gender: str | None) -> None:
        raise NotImplementedError
```

Create stub `src/book_reader/tts/f5.py`:

```python
from pydub import AudioSegment

from book_reader.config import AudioConfig, F5Config
from book_reader.models import Segment
from book_reader.tts.base import TTSEngine


class F5TTSEngine(TTSEngine):
    def __init__(self, f5_config: F5Config, audio_config: AudioConfig, device: str):
        self.f5_config = f5_config
        self.audio_config = audio_config
        self.device = device
        self._voice_map: dict[str, str] = {}
        self._male_idx = 0
        self._female_idx = 0

    def synthesize(self, segments: list[Segment]) -> AudioSegment:
        raise NotImplementedError

    def assign_voice(self, speaker: str, gender: str | None) -> None:
        raise NotImplementedError
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_tts_base.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add src/book_reader/tts/ tests/test_tts_base.py
git commit -m "feat: add TTS engine base class, registry, and stubs"
```

---

### Task 6: Edge TTS Implementation

**Files:**
- Modify: `src/book_reader/tts/edge.py`
- Create: `tests/test_tts_edge.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_tts_edge.py`:

```python
import pytest

from book_reader.config import AudioConfig, EdgeConfig
from book_reader.models import Segment, SegmentType
from book_reader.tts.edge import EdgeTTSEngine


@pytest.fixture
def engine():
    return EdgeTTSEngine(
        edge_config=EdgeConfig(
            narration_voice="zh-CN-XiaoxiaoNeural",
            male_voices=["zh-CN-YunjianNeural", "zh-CN-YunxiNeural"],
            female_voices=["zh-CN-XiaoxiaoNeural", "zh-CN-XiaohanNeural"],
        ),
        audio_config=AudioConfig(),
    )


def test_assign_voice_male(engine):
    engine.assign_voice("张三", "male")
    assert engine._voice_map["张三"] == "zh-CN-YunjianNeural"


def test_assign_voice_female(engine):
    engine.assign_voice("李雪", "female")
    assert engine._voice_map["李雪"] == "zh-CN-XiaoxiaoNeural"


def test_assign_voice_round_robin(engine):
    engine.assign_voice("男A", "male")
    engine.assign_voice("男B", "male")
    assert engine._voice_map["男A"] == "zh-CN-YunjianNeural"
    assert engine._voice_map["男B"] == "zh-CN-YunxiNeural"


def test_assign_voice_same_speaker_reuses(engine):
    engine.assign_voice("张三", "male")
    engine.assign_voice("张三", "male")
    assert engine._voice_map["张三"] == "zh-CN-YunjianNeural"


def test_get_voice_narration(engine):
    seg = Segment(type=SegmentType.NARRATION, text="旁白")
    voice = engine._get_voice_for_segment(seg)
    assert voice == "zh-CN-XiaoxiaoNeural"


def test_get_voice_dialogue(engine):
    seg = Segment(type=SegmentType.DIALOGUE, text="你好", speaker="张三", gender="male")
    engine.assign_voice("张三", "male")
    voice = engine._get_voice_for_segment(seg)
    assert voice == "zh-CN-YunjianNeural"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_tts_edge.py -v`
Expected: FAIL — `NotImplementedError` or `AttributeError`

- [ ] **Step 3: Implement Edge TTS engine**

Replace `src/book_reader/tts/edge.py` with:

```python
import asyncio
import io
import tempfile
from pathlib import Path

import edge_tts
from pydub import AudioSegment

from book_reader.config import AudioConfig, EdgeConfig
from book_reader.models import Segment, SegmentType
from book_reader.tts.base import TTSEngine


class EdgeTTSEngine(TTSEngine):
    def __init__(self, edge_config: EdgeConfig, audio_config: AudioConfig):
        self.edge_config = edge_config
        self.audio_config = audio_config
        self._voice_map: dict[str, str] = {}
        self._male_idx = 0
        self._female_idx = 0

    def assign_voice(self, speaker: str, gender: str | None) -> None:
        if speaker in self._voice_map:
            return
        if gender == "female":
            voices = self.edge_config.female_voices
            idx = self._female_idx % len(voices)
            self._voice_map[speaker] = voices[idx]
            self._female_idx += 1
        else:
            voices = self.edge_config.male_voices
            idx = self._male_idx % len(voices)
            self._voice_map[speaker] = voices[idx]
            self._male_idx += 1

    def _get_voice_for_segment(self, segment: Segment) -> str:
        if segment.type == SegmentType.NARRATION:
            return self.edge_config.narration_voice
        if segment.speaker and segment.speaker in self._voice_map:
            return self._voice_map[segment.speaker]
        return self.edge_config.narration_voice

    async def _synthesize_one(self, text: str, voice: str) -> bytes:
        communicate = edge_tts.Communicate(text, voice)
        buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])
        return buf.getvalue()

    def synthesize(self, segments: list[Segment]) -> AudioSegment:
        for seg in segments:
            if seg.type == SegmentType.DIALOGUE and seg.speaker:
                self.assign_voice(seg.speaker, seg.gender)

        pause = AudioSegment.silent(
            duration=int(self.audio_config.pause_between_paragraphs * 1000)
        )
        combined = AudioSegment.empty()

        for seg in segments:
            voice = self._get_voice_for_segment(seg)
            audio_bytes = asyncio.run(self._synthesize_one(seg.text, voice))

            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                f.write(audio_bytes)
                tmp_path = f.name

            chunk = AudioSegment.from_file(tmp_path, format="mp3")
            Path(tmp_path).unlink()

            if len(combined) > 0:
                combined += pause
            combined += chunk

        return combined
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_tts_edge.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add src/book_reader/tts/edge.py tests/test_tts_edge.py
git commit -m "feat: implement Edge TTS engine with multi-voice support"
```

---

### Task 7: F5-TTS Implementation

**Files:**
- Modify: `src/book_reader/tts/f5.py`
- Create: `tests/test_tts_f5.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_tts_f5.py`:

```python
import pytest
from pathlib import Path

from book_reader.config import AudioConfig, F5Config
from book_reader.models import Segment, SegmentType
from book_reader.tts.f5 import F5TTSEngine


@pytest.fixture
def config():
    return F5Config(
        voices_dir="voices",
        narration_ref="narration",
        male_emotions={
            "neutral": "male_neutral",
            "angry": "male_angry",
        },
        female_emotions={
            "neutral": "female_neutral",
            "gentle": "female_gentle",
        },
    )


def _make_engine(config):
    engine = F5TTSEngine.__new__(F5TTSEngine)
    engine.f5_config = config
    engine.audio_config = AudioConfig()
    engine.device = "cpu"
    engine._voice_map = {}
    engine._male_idx = 0
    engine._female_idx = 0
    engine._model = None
    return engine


def test_assign_voice_male(config):
    engine = _make_engine(config)
    engine.assign_voice("张三", "male")
    assert engine._voice_map["张三"] == "male"


def test_assign_voice_female(config):
    engine = _make_engine(config)
    engine.assign_voice("李雪", "female")
    assert engine._voice_map["李雪"] == "female"


def test_assign_voice_same_speaker_reuses(config):
    engine = _make_engine(config)
    engine.assign_voice("张三", "male")
    engine.assign_voice("张三", "male")
    assert engine._voice_map["张三"] == "male"


def test_get_ref_for_narration(config):
    engine = _make_engine(config)
    seg = Segment(type=SegmentType.NARRATION, text="旁白", emotion="neutral")
    ref_name = engine._get_ref_name(seg)
    assert ref_name == "narration"


def test_get_ref_for_dialogue_with_emotion(config):
    engine = _make_engine(config)
    engine.assign_voice("张三", "male")
    seg = Segment(type=SegmentType.DIALOGUE, text="你好", speaker="张三", gender="male", emotion="angry")
    ref_name = engine._get_ref_name(seg)
    assert ref_name == "male_angry"


def test_get_ref_fallback_to_neutral(config):
    engine = _make_engine(config)
    engine.assign_voice("张三", "male")
    seg = Segment(type=SegmentType.DIALOGUE, text="你好", speaker="张三", gender="male", emotion="sad")
    ref_name = engine._get_ref_name(seg)
    assert ref_name == "male_neutral"


def test_ref_paths(config):
    engine = _make_engine(config)
    wav, txt = engine._ref_paths("male_neutral")
    assert wav == Path("voices/male_neutral.wav")
    assert txt == Path("voices/male_neutral.txt")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_tts_f5.py -v`
Expected: FAIL — `AttributeError`

- [ ] **Step 3: Implement F5-TTS engine**

Replace `src/book_reader/tts/f5.py` with:

```python
import re
import tempfile
from pathlib import Path

from pydub import AudioSegment

from book_reader.config import AudioConfig, F5Config
from book_reader.models import Segment, SegmentType
from book_reader.tts.base import TTSEngine

_MAX_CHARS_PER_CHUNK = 400


class F5TTSEngine(TTSEngine):
    def __init__(self, f5_config: F5Config, audio_config: AudioConfig, device: str):
        self.f5_config = f5_config
        self.audio_config = audio_config
        self.device = device
        self._voice_map: dict[str, str] = {}  # speaker -> gender
        self._male_idx = 0
        self._female_idx = 0

        from f5_tts.api import F5TTS
        self._model = F5TTS(device=device)

    def assign_voice(self, speaker: str, gender: str | None) -> None:
        if speaker in self._voice_map:
            return
        self._voice_map[speaker] = gender or "male"

    def _get_ref_name(self, segment: Segment) -> str:
        if segment.type == SegmentType.NARRATION:
            return self.f5_config.narration_ref

        gender = self._voice_map.get(segment.speaker, "male") if segment.speaker else "male"
        emotion = segment.emotion or "neutral"

        if gender == "female":
            emotions = self.f5_config.female_emotions
        else:
            emotions = self.f5_config.male_emotions

        return emotions.get(emotion, emotions.get("neutral", "male_neutral"))

    def _ref_paths(self, ref_name: str) -> tuple[Path, Path]:
        base = Path(self.f5_config.voices_dir)
        return base / f"{ref_name}.wav", base / f"{ref_name}.txt"

    def _split_long_text(self, text: str) -> list[str]:
        if len(text) <= _MAX_CHARS_PER_CHUNK:
            return [text]
        chunks: list[str] = []
        sentences = re.split(r"(?<=[。！？；\n])", text)
        current = ""
        for sentence in sentences:
            if not sentence:
                continue
            if len(current) + len(sentence) > _MAX_CHARS_PER_CHUNK and current:
                chunks.append(current)
                current = ""
            current += sentence
        if current:
            chunks.append(current)
        return chunks

    def synthesize(self, segments: list[Segment]) -> AudioSegment:
        for seg in segments:
            if seg.type == SegmentType.DIALOGUE and seg.speaker:
                self.assign_voice(seg.speaker, seg.gender)

        pause = AudioSegment.silent(
            duration=int(self.audio_config.pause_between_paragraphs * 1000)
        )
        combined = AudioSegment.empty()

        for seg in segments:
            ref_name = self._get_ref_name(seg)
            ref_wav, ref_txt = self._ref_paths(ref_name)
            ref_text = ref_txt.read_text(encoding="utf-8").strip() if ref_txt.exists() else ""

            chunks = self._split_long_text(seg.text)
            seg_parts: list[str] = []

            for chunk in chunks:
                wav, sr, _ = self._model.infer(
                    ref_file=str(ref_wav),
                    ref_text=ref_text,
                    gen_text=chunk,
                )
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    import soundfile as sf
                    sf.write(f.name, wav, sr)
                    seg_parts.append(f.name)

            for tmp_path in seg_parts:
                chunk_audio = AudioSegment.from_file(tmp_path, format="wav")
                Path(tmp_path).unlink()
                if len(combined) > 0:
                    combined += pause
                combined += chunk_audio

        return combined
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_tts_f5.py -v`
Expected: 7 passed

Note: These tests only test voice assignment and ref lookup logic — they bypass `__init__` (no model loading). Full integration requires F5-TTS model on target machine.

- [ ] **Step 5: Commit**

```bash
git add src/book_reader/tts/f5.py tests/test_tts_f5.py
git commit -m "feat: implement F5-TTS engine with emotion-aware reference audio"
```

---

### Task 8: Audio Post-Processing

**Files:**
- Create: `src/book_reader/audio.py`
- Create: `tests/test_audio.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_audio.py`:

```python
from pydub import AudioSegment
from pydub.generators import Sine
from pathlib import Path
import tempfile

from book_reader.audio import normalize_audio, export_audio


def _make_tone(duration_ms=500, freq=440, volume=-20):
    return Sine(freq).to_audio_segment(duration=duration_ms) + volume


def test_normalize_audio():
    quiet = _make_tone(volume=-40)
    normalized = normalize_audio(quiet, target_dbfs=-20.0)
    assert abs(normalized.dBFS - (-20.0)) < 1.0


def test_export_mp3():
    audio = _make_tone()
    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "test.mp3"
        export_audio(audio, out, fmt="mp3")
        assert out.exists()
        assert out.stat().st_size > 0


def test_export_wav():
    audio = _make_tone()
    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "test.wav"
        export_audio(audio, out, fmt="wav")
        assert out.exists()
        assert AudioSegment.from_file(str(out), format="wav").duration_seconds > 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_audio.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement audio post-processing**

Create `src/book_reader/audio.py`:

```python
from pathlib import Path

from pydub import AudioSegment


def normalize_audio(audio: AudioSegment, target_dbfs: float = -20.0) -> AudioSegment:
    if audio.dBFS == float("-inf"):
        return audio
    return audio.apply_gain(target_dbfs - audio.dBFS)


def export_audio(audio: AudioSegment, output_path: Path, fmt: str = "mp3") -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audio.export(str(output_path), format=fmt)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_audio.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add src/book_reader/audio.py tests/test_audio.py
git commit -m "feat: add audio normalization and export"
```

---

### Task 9: CLI

**Files:**
- Create: `src/book_reader/cli.py`
- Create: `tests/test_cli.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_cli.py`:

```python
import pytest
from unittest.mock import patch, MagicMock

from click.testing import CliRunner
from pydub.generators import Sine

from book_reader.cli import main
from book_reader.models import Segment, SegmentType


@pytest.fixture
def runner():
    return CliRunner()


def _fake_segments():
    return [
        Segment(type=SegmentType.NARRATION, text="他走进房间。", emotion="neutral"),
        Segment(type=SegmentType.DIALOGUE, text="你好。", speaker="张三", gender="male", emotion="angry"),
    ]


def _fake_audio():
    return Sine(440).to_audio_segment(duration=1000)


def _mock_config():
    cfg = MagicMock()
    cfg.llm.base_url = "http://localhost:1234/v1"
    cfg.llm.model = "test"
    cfg.tts.engine = "edge"
    cfg.tts.device = "cpu"
    cfg.audio.format = "mp3"
    cfg.audio.sample_rate = 24000
    cfg.edge = MagicMock()
    cfg.f5 = MagicMock()
    return cfg


@patch("book_reader.cli.preprocess_text", return_value=_fake_segments())
@patch("book_reader.cli.create_engine")
@patch("book_reader.cli.load_config")
def test_convert_single_file(mock_config, mock_create_engine, mock_preprocess, runner, tmp_path):
    mock_config.return_value = _mock_config()
    mock_engine = MagicMock()
    mock_engine.synthesize.return_value = _fake_audio()
    mock_create_engine.return_value = mock_engine

    txt = tmp_path / "chapter01.txt"
    txt.write_text("他走进房间。\n张三说："你好。"", encoding="utf-8")
    out_dir = tmp_path / "output"

    result = runner.invoke(main, ["convert", str(txt), "-o", str(out_dir)])
    assert result.exit_code == 0
    mock_engine.synthesize.assert_called_once()


@patch("book_reader.cli.preprocess_text", return_value=_fake_segments())
@patch("book_reader.cli.create_engine")
@patch("book_reader.cli.load_config")
def test_convert_directory(mock_config, mock_create_engine, mock_preprocess, runner, tmp_path):
    mock_config.return_value = _mock_config()
    mock_engine = MagicMock()
    mock_engine.synthesize.return_value = _fake_audio()
    mock_create_engine.return_value = mock_engine

    input_dir = tmp_path / "novel"
    input_dir.mkdir()
    (input_dir / "ch01.txt").write_text("第一章", encoding="utf-8")
    (input_dir / "ch02.txt").write_text("第二章", encoding="utf-8")
    out_dir = tmp_path / "output"

    result = runner.invoke(main, ["convert", str(input_dir), "-o", str(out_dir)])
    assert result.exit_code == 0
    assert mock_engine.synthesize.call_count == 2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_cli.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement CLI**

Create `src/book_reader/cli.py`:

```python
from pathlib import Path

import click

from book_reader.audio import export_audio, normalize_audio
from book_reader.config import load_config
from book_reader.preprocessor import preprocess_text
from book_reader.tts import create_engine


def _convert_file(txt_path: Path, output_dir: Path, config, engine, fmt: str) -> None:
    click.echo(f"Processing: {txt_path.name}")

    text = txt_path.read_text(encoding="utf-8")
    click.echo("  Preprocessing text...")
    segments = preprocess_text(
        text,
        base_url=config.llm.base_url,
        model=config.llm.model,
    )
    click.echo(f"  Got {len(segments)} segments")

    click.echo("  Synthesizing audio...")
    audio = engine.synthesize(segments)
    audio = normalize_audio(audio)

    out_path = output_dir / f"{txt_path.stem}.{fmt}"
    export_audio(audio, out_path, fmt=fmt)
    click.echo(f"  Saved: {out_path}")


@click.group()
def main():
    """book-reader: Convert Chinese novel TXT files to audio."""
    pass


@main.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("-o", "--output", "output_dir", required=True, type=click.Path())
@click.option("--engine", "engine_name", default=None)
@click.option("--format", "fmt", default=None)
@click.option("--config", "config_path", default=None, type=click.Path(exists=True))
def convert(input_path: str, output_dir: str, engine_name: str | None, fmt: str | None, config_path: str | None):
    """Convert TXT file(s) to audio."""
    config = load_config(Path(config_path) if config_path else None)

    if engine_name:
        config.tts.engine = engine_name
    if fmt:
        config.audio.format = fmt

    engine = create_engine(
        name=config.tts.engine,
        device=config.tts.device,
        audio_config=config.audio,
        edge_config=config.edge,
        f5_config=config.f5,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    input_p = Path(input_path)
    if input_p.is_file():
        _convert_file(input_p, out, config, engine, config.audio.format)
    elif input_p.is_dir():
        txt_files = sorted(input_p.glob("*.txt"))
        if not txt_files:
            click.echo("No .txt files found in directory.")
            return
        click.echo(f"Found {len(txt_files)} files")
        for txt_file in txt_files:
            _convert_file(txt_file, out, config, engine, config.audio.format)

    click.echo("Done!")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_cli.py -v`
Expected: 2 passed

- [ ] **Step 5: Run all tests**

Run: `uv run pytest -v`
Expected: All tests pass

- [ ] **Step 6: Commit**

```bash
git add src/book_reader/cli.py tests/test_cli.py
git commit -m "feat: add CLI with convert command for single files and directories"
```

---

### Task 10: Integration Smoke Test

**Files:**
- Create: `tests/test_integration.py`

- [ ] **Step 1: Write integration test**

Create `tests/test_integration.py`:

```python
"""Integration smoke test — mocks LLM and TTS network calls, tests full pipeline."""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

from click.testing import CliRunner
from pydub.generators import Sine

from book_reader.cli import main


def _llm_response(segments_json: str) -> MagicMock:
    choice = MagicMock()
    choice.message.content = segments_json
    resp = MagicMock()
    resp.choices = [choice]
    return resp


@patch("book_reader.preprocessor.openai.OpenAI")
@patch("book_reader.tts.edge.edge_tts.Communicate")
def test_full_pipeline_edge(mock_communicate_cls, mock_openai_cls, tmp_path):
    llm_output = json.dumps([
        {"type": "narration", "text": "他走进房间。", "emotion": "neutral"},
        {"type": "dialogue", "speaker": "张三", "gender": "male", "text": "你好。", "emotion": "angry"},
    ], ensure_ascii=False)
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _llm_response(llm_output)
    mock_openai_cls.return_value = mock_client

    tone = Sine(440).to_audio_segment(duration=500)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        tone.export(f.name, format="mp3")
        mp3_bytes = Path(f.name).read_bytes()
        Path(f.name).unlink()

    async def fake_stream():
        yield {"type": "audio", "data": mp3_bytes}

    mock_comm = MagicMock()
    mock_comm.stream = fake_stream
    mock_communicate_cls.return_value = mock_comm

    input_file = tmp_path / "chapter.txt"
    input_file.write_text("他走进房间。\n张三说："你好。"", encoding="utf-8")
    output_dir = tmp_path / "output"

    runner = CliRunner()
    result = runner.invoke(main, [
        "convert", str(input_file),
        "-o", str(output_dir),
        "--engine", "edge",
    ])

    assert result.exit_code == 0, result.output
    mp3_files = list(output_dir.glob("*.mp3"))
    assert len(mp3_files) == 1
    assert mp3_files[0].stat().st_size > 0
```

- [ ] **Step 2: Run integration test**

Run: `uv run pytest tests/test_integration.py -v`
Expected: 1 passed

- [ ] **Step 3: Run full test suite**

Run: `uv run pytest -v`
Expected: All tests pass

- [ ] **Step 4: Commit**

```bash
git add tests/test_integration.py
git commit -m "test: add integration smoke test for full pipeline"
```

---

### Task 11: CLAUDE.md

**Files:**
- Create: `CLAUDE.md`

- [ ] **Step 1: Create CLAUDE.md**

```markdown
# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Chinese novel TXT-to-audio converter with multi-character voice support. Uses LM Studio (local LLM) for text preprocessing (character identification, emotion annotation, text normalization) and pluggable TTS engines (F5-TTS offline, Edge TTS cloud) for speech synthesis. Different characters get different voices based on gender; emotion annotations select matching reference audio for F5-TTS.

## Commands

```bash
# Install
uv venv && uv pip install -e ".[dev]"

# Run all tests
uv run pytest -v

# Run single test
uv run pytest tests/test_models.py::test_narration_segment -v

# Convert single file (default: F5-TTS)
book-reader convert chapter01.txt -o output/

# Convert directory
book-reader convert ./novel/ -o output/

# Use Edge TTS
book-reader convert chapter01.txt -o output/ --engine edge
```

## Architecture

Pipeline: `TXT → preprocessor (LM Studio) → Segment[] → TTS engine → audio post-processing → MP3/WAV`

- **models.py** — `Segment` dataclass with type (narration/dialogue), speaker, gender, emotion fields.
- **preprocessor.py** — Calls LM Studio OpenAI-compatible API. Batches text, returns `Segment[]`. Handles text cleanup, number normalization, character identification, emotion annotation.
- **tts/base.py** — `TTSEngine` ABC. New engines: subclass and register in `tts/__init__.py:create_engine`.
- **tts/f5.py** — F5-TTS flow-matching model. Maps (gender, emotion) → reference audio file. Each ref audio has a `.wav` + `.txt` pair in `voices/` dir. No internal LLM, fast inference.
- **tts/edge.py** — Edge TTS cloud API. Maps speakers to Microsoft voice presets by gender. Async internally, sync interface.
- **audio.py** — pydub-based normalization and export. Requires ffmpeg.
- **cli.py** — click CLI. `convert` command handles single files and directories.
- **config.py** — Loads YAML config into typed dataclasses. Default: `configs/default.yaml`.

## Target Environment

Kubuntu 25.10, AMD Radeon VII (gfx906, 16GB HBM2), ROCm 6.3.3. F5-TTS runs via PyTorch ROCm.
```

- [ ] **Step 2: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: add CLAUDE.md"
```
