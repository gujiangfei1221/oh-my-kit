"""
SRT 字幕翻译脚本
使用本地 Ollama 模型将 SRT 字幕文件翻译为目标语言。

用法:
    python translate_srt.py input.srt -o output.srt -l 中文
    python translate_srt.py input.srt -l English
"""

import argparse
import re
import time
import requests
import sys
from pathlib import Path


def parse_srt(content: str) -> list[dict]:
    """解析 SRT 文件内容，返回字幕条目列表。"""
    entries = []
    blocks = re.split(r"\n\s*\n", content.strip())

    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) < 3:
            continue

        index = lines[0].strip()
        timestamp = lines[1].strip()
        text = "\n".join(lines[2:]).strip()

        entries.append({
            "index": index,
            "timestamp": timestamp,
            "text": text,
        })

    return entries


def build_srt(entries: list[dict]) -> str:
    """将字幕条目列表重新组装为 SRT 格式字符串。"""
    blocks = []
    for entry in entries:
        blocks.append(f"{entry['index']}\n{entry['timestamp']}\n{entry['text']}")
    return "\n\n".join(blocks) + "\n"


def translate_text(text: str, target_lang: str, model: str) -> str:
    """调用本地 Ollama chat API 翻译单条文本。"""
    # 语言映射：让模型更明确目标语言
    lang_map = {
        "中文": "Simplified Chinese (简体中文)",
        "简体中文": "Simplified Chinese (简体中文)",
        "繁体中文": "Traditional Chinese (繁體中文)",
        "English": "English",
        "英文": "English",
        "日语": "Japanese",
        "日文": "Japanese",
        "韩语": "Korean",
        "韩文": "Korean",
    }
    target = lang_map.get(target_lang, target_lang)

    system_prompt = (
        f"You are a professional translator. Translate the user's input into {target}.\n"
        f"\n"
        f"STRICT RULES:\n"
        f"1. Output ONLY the {target} translation. No original text, no explanations, no notes.\n"
        f"2. ALWAYS translate, even if the input is short (e.g. 'あっ' -> '啊', 'おはようございます' -> '早上好').\n"
        f"3. The input may be Japanese, English, or other languages — always convert to {target}.\n"
        f"4. Do NOT mix languages. Output must be 100% in {target}.\n"
        f"5. Keep line breaks if the input has multiple lines."
    )

    # Few-shot 示例：日译中
    if "Chinese" in target:
        examples = [
            ("Hello, how are you?", "你好，你好吗？"),
            ("おはようございます", "早上好"),
            ("ありがとうございます", "非常感谢"),
            ("君が、細田くんね", "你就是细田君吧"),
            ("あっ", "啊"),
        ]
    else:
        examples = [("你好", "Hello"), ("早上好", "Good morning")]

    messages = [{"role": "system", "content": system_prompt}]
    for src, dst in examples:
        messages.append({"role": "user", "content": src})
        messages.append({"role": "assistant", "content": dst})
    messages.append({"role": "user", "content": text})

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.3,
            "num_predict": 200,
        },
    }

    try:
        resp = requests.post(
            "http://localhost:11434/api/chat", json=payload, timeout=120
        )
        if resp.status_code == 404:
            print(f"错误: 模型 '{model}' 不存在，请用 ollama list 确认模型名称")
            sys.exit(1)
        resp.raise_for_status()
        result = resp.json()
        content = result.get("message", {}).get("content", "").strip()

        # 清理可能的 think 标签残留
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

        if content:
            return content
        else:
            print(f"  警告: 翻译为空，保留原文: {text[:40]}")
            return text
    except requests.exceptions.ConnectionError:
        print("错误: 无法连接到 Ollama，请确认 Ollama 正在运行 (ollama serve)")
        sys.exit(1)
    except requests.exceptions.Timeout:
        print(f"  警告: 翻译超时，保留原文: {text[:30]}...")
        return text


def translate_srt(
    input_path: str, output_path: str, target_lang: str, model: str, batch_size: int
):
    """主流程：读取 → 翻译 → 写入。"""
    input_file = Path(input_path)
    if not input_file.exists():
        print(f"错误: 文件不存在 - {input_path}")
        sys.exit(1)

    # 尝试多种编码读取
    content = None
    for encoding in ["utf-8", "utf-8-sig", "gbk", "latin-1"]:
        try:
            content = input_file.read_text(encoding=encoding)
            break
        except (UnicodeDecodeError, ValueError):
            continue

    if content is None:
        print("错误: 无法读取文件，编码不支持")
        sys.exit(1)

    entries = parse_srt(content)
    total = len(entries)

    # 检查是否有已翻译的输出文件（支持断点续传）
    output_file = Path(output_path)
    start_index = 0
    translated_entries = []

    if output_file.exists():
        existing_content = output_file.read_text(encoding="utf-8")
        existing_entries = parse_srt(existing_content)
        # 只有当已有条目有实际翻译内容时才续传
        valid_entries = [e for e in existing_entries if e["text"].strip()]
        if valid_entries:
            start_index = len(valid_entries)
            translated_entries = valid_entries
            print(f"检测到已有翻译 {start_index} 条，从第 {start_index + 1} 条继续...")

    print(f"共 {total} 条字幕，目标语言: {target_lang}，模型: {model}")
    print("-" * 50)

    start_time = time.time()

    for i in range(start_index, total):
        entry = entries[i]
        batch_start = time.time()

        translated_text = translate_text(entry["text"], target_lang, model)

        elapsed_this = time.time() - batch_start

        translated_entries.append({
            "index": entry["index"],
            "timestamp": entry["timestamp"],
            "text": translated_text,
        })

        progress = i + 1
        elapsed = time.time() - start_time
        done_count = progress - start_index
        avg_per_item = elapsed / done_count if done_count > 0 else 0
        remaining = avg_per_item * (total - progress)
        remaining_min = remaining / 60

        print(
            f"[{progress}/{total}] {progress * 100 // total}% | "
            f"{elapsed_this:.1f}s | "
            f"剩余约 {remaining_min:.1f} 分钟 | "
            f"{entry['text'][:20]} → {translated_text[:20]}"
        )

        # 每 5 条保存一次，防止中断丢失
        if done_count % 5 == 0 or progress == total:
            output_content = build_srt(translated_entries)
            output_file.write_text(output_content, encoding="utf-8")

    # 最终保存
    output_content = build_srt(translated_entries)
    output_file.write_text(output_content, encoding="utf-8")

    total_time = time.time() - start_time
    print("-" * 50)
    print(f"翻译完成! 总耗时: {total_time / 60:.1f} 分钟")
    print(f"输出文件: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="使用本地 Ollama 模型翻译 SRT 字幕文件"
    )
    parser.add_argument("input", help="输入的 SRT 字幕文件路径")
    parser.add_argument("-o", "--output", help="输出文件路径 (默认: 输入文件名_目标语言.srt)")
    parser.add_argument("-l", "--lang", default="中文", help="目标语言 (默认: 中文)")
    parser.add_argument(
        "-m", "--model", default="qwen3.5:4b", help="Ollama 模型名称 (默认: qwen3.5:4b)"
    )

    args = parser.parse_args()

    if args.output is None:
        input_path = Path(args.input)
        args.output = str(input_path.stem) + f"_{args.lang}.srt"

    translate_srt(args.input, args.output, args.lang, args.model, batch_size=1)


if __name__ == "__main__":
    main()
