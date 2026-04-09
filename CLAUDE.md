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

# Step 1: Preprocess TXT → JSON + characters.json
book-reader preprocess ./novel/ -o ./preprocessed/

# Step 2: Synthesize JSON → audio (loads characters.json for consistent voices)
book-reader synthesize ./preprocessed/ -o ./output/

# One-step convenience
book-reader convert ./novel/ -o ./output/

# Use Edge TTS engine
book-reader convert chapter01.txt -o output/ --engine edge

# Resume after interruption
book-reader synthesize ./preprocessed/ -o ./output/ --skip-existing
```

## Architecture

Two-step pipeline with intermediate JSON: `TXT → preprocess (LM Studio) → JSON + characters.json → synthesize (TTS) → MP3/WAV`. Steps can run independently or combined via `convert`.

- **models.py** — `Segment` dataclass with type (narration/dialogue), speaker, gender, emotion. Supports `to_dict()`/`from_dict()` for JSON serialization.
- **preprocessor.py** — Calls LM Studio OpenAI-compatible API. Batches text by UTF-8 byte length. System prompt is configurable via config (inline, file, or built-in default).
- **characters.py** — Extracts speaker→gender map from preprocessed JSON files. Ensures consistent voice assignment across chapters.
- **tts/base.py** — `TTSEngine` ABC with `load_character_map()` for pre-assigning voices. New engines: subclass and register in `tts/__init__.py:create_engine`.
- **tts/f5.py** — F5-TTS flow-matching model. Maps (gender, emotion) → reference audio file. Each ref needs `.wav` + `.txt` pair in `voices/` dir.
- **tts/edge.py** — Edge TTS cloud API. Concurrent synthesis via `asyncio.gather`. Maps speakers to Microsoft voice presets by gender.
- **audio.py** — pydub-based normalization and export. Requires ffmpeg.
- **cli.py** — click CLI. Three commands: `preprocess`, `synthesize`, `convert`. All support `--skip-existing`.
- **config.py** — Loads YAML config into typed dataclasses. Default: `configs/default.yaml`. LLM prompt configurable via `system_prompt` or `system_prompt_file`.

## Target Environment

Kubuntu 25.10, AMD Radeon VII (gfx906, 16GB HBM2), ROCm 6.3.3. F5-TTS runs via PyTorch ROCm (device="cuda", HIP maps to CUDA interface).
