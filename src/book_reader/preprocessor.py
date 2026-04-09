import json
import re
from pathlib import Path

import openai

from book_reader.models import Segment

DEFAULT_SYSTEM_PROMPT = """\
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


def _byte_len(s: str) -> int:
    return len(s.encode("utf-8"))


def _split_into_batches(text: str, batch_size: int) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    batches: list[str] = []
    current: list[str] = []
    current_len = 0

    for para in paragraphs:
        para_len = _byte_len(para)
        if current_len + para_len > batch_size and current:
            batches.append("\n".join(current))
            current = []
            current_len = 0
        current.append(para)
        current_len += para_len

    if current:
        batches.append("\n".join(current))

    return batches


def _strip_code_fences(content: str) -> str:
    content = re.sub(r"^```\w*\n?", "", content)
    content = re.sub(r"\n?```$", "", content)
    return content.strip()


def resolve_system_prompt(system_prompt: str = "", system_prompt_file: str = "") -> str:
    """Resolve system prompt: file > inline > default."""
    if system_prompt_file:
        path = Path(system_prompt_file)
        if path.exists():
            return path.read_text(encoding="utf-8").strip()
    if system_prompt:
        return system_prompt
    return DEFAULT_SYSTEM_PROMPT


def preprocess_text(
    text: str,
    base_url: str,
    model: str,
    batch_size: int = 2000,
    system_prompt: str = "",
) -> list[Segment]:
    prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
    client = openai.OpenAI(base_url=base_url, api_key="not-needed")
    batches = _split_into_batches(text, batch_size)
    all_segments: list[Segment] = []

    for i, batch in enumerate(batches):
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": batch},
            ],
            temperature=0.1,
        )

        choice = response.choices[0] if response.choices else None
        if not choice or not choice.message.content:
            raise RuntimeError(f"LLM returned empty content for batch {i + 1}/{len(batches)}")

        content = choice.message.content.strip()
        if content.startswith("```"):
            content = _strip_code_fences(content)

        try:
            raw_segments = json.loads(content)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"LLM returned invalid JSON for batch {i + 1}/{len(batches)}: {content[:200]}"
            ) from e

        all_segments.extend(Segment.from_dict(s) for s in raw_segments)

    return all_segments
