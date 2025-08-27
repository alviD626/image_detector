#!/usr/bin/env python3
"""
Binary clothing detector using a Vision-Language Model served by vLLM (OpenAI-compatible API).

Inputs:
  - A folder of images (jpg/jpeg/png/webp) OR a text/CSV file of URIs/paths
Outputs:
  - CSV with columns: index, image, is_clothing (True/False)

Usage (after starting vLLM server; see read.md):
    python detect_clothing_vllm.py --input input_images --output detections.csv \
        --server http://localhost:8000/v1 --model "Qwen/Qwen2.5-VL-7B-Instruct"

Notes:
  - We bias toward False on uncertainty (safer for your requirement).
  - We intentionally reject anime/cartoon/CG images per your rule.
"""
import argparse, os, base64, mimetypes, sys, csv, re
from typing import List, Iterable, Tuple
from dataclasses import dataclass
from pathlib import Path

# OpenAI client speaks to vLLM's OpenAI-compatible server
try:
    from openai import OpenAI
except Exception as e:
    print("Please `pip install openai` (>=1.40.0).", file=sys.stderr)
    raise

VALID_EXT = {".jpg", ".jpeg", ".png", ".webp"}

PROMPT_TEXT = (
    "Task: Return ONLY True or False to this question:\n"
    "Does this REAL-WORLD photograph contain ANY clothing garment item "
    "(e.g., t-shirt, shirt, top, blouse, dress, skirt, pants, jeans, shorts, pajamas, "
    "palazzo, hoodie, coat, jacket, sweater, cardigan, suit, saree, salwar, kameez, "
    "kurta, abaya, hijab, scarf, shawl, dupatta, lingerie, underwear, socks, gloves, hat, cap)?\n"
    "- Count as clothing even if the item is on a mannequin, hung, flat-lay, or worn by a person.\n"
    "- IGNORE other objects (cars, electronics, trees, etc.).\n"
    "- If the image is anime/cartoon/CG/3D render/drawing, or uncertain, answer False.\n"
    "Answer strictly with one token: True or False."
)

@dataclass
class Args:
    input: str
    output: str
    server: str
    model: str
    max_tokens: int
    timeout: int

def is_url(s: str) -> bool:
    return s.startswith("http://") or s.startswith("https://") or s.startswith("data:image")

def iter_images_from_folder(folder: Path) -> Iterable[str]:
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() in VALID_EXT and p.is_file():
            yield str(p)

def iter_images_from_file(list_file: Path) -> Iterable[str]:
    # accepts .txt (one per line) or .csv (first column or 'image' column)
    text = list_file.read_text(encoding="utf-8", errors="ignore")
    if list_file.suffix.lower() == ".csv":
        import csv
        import io
        rows = csv.DictReader(io.StringIO(text))
        col = "image" if "image" in rows.fieldnames else rows.fieldnames[0]
        return [row[col].strip() for row in rows if row.get(col)]
    else:
        return [line.strip() for line in text.splitlines() if line.strip()]

def to_data_url(path: str) -> str:
    # Convert local image to base64 data URL accepted by vLLM OpenAI server
    mime, _ = mimetypes.guess_type(path)
    if mime is None:
        ext = Path(path).suffix.lower().lstrip(".")
        mime = f"image/{ext or 'jpeg'}"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"

def normalize_answer(text: str) -> bool:
    """
    Map model output to True/False. If ambiguous, return False.
    """
    if text is None:
        return False
    t = text.strip().lower()
    if "true" == t or t.startswith("true"):
        return True
    if "false" == t or t.startswith("false"):
        return False
    # Attempt to extract a boolean-like token
    if re.search(r"\b(yes|present)\b", t):
        return True
    if re.search(r"\b(no|absent)\b", t):
        return False
    # default conservative
    return False

def build_messages(image_ref: str):
    # OpenAI-style multimodal message with image_url
    return [{
        "role": "system",
        "content": "You are a strict binary visual inspector. Reply with only 'True' or 'False'."
    }, {
        "role": "user",
        "content": [
            {"type": "text", "text": PROMPT_TEXT},
        ] + ([{"type": "image_url", "image_url": {"url": image_ref}}])
    }]

def classify_batch(client: OpenAI, model: str, payloads: List[Tuple[int, str, str]], max_tokens=4, timeout=60):
    """
    payloads: list of (idx, display_name, image_ref_url_or_dataurl)
    returns: list of (idx, display_name, bool)
    """
    out = []
    for idx, name, imgref in payloads:
        messages = build_messages(imgref)
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0,
                max_tokens=max_tokens,
                timeout=timeout,
            )
            content = resp.choices[0].message.content if resp and resp.choices else ""
        except Exception as e:
            content = ""
        out.append((idx, name, normalize_answer(content)))
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Folder of images OR a .txt/.csv file of paths/URLs")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--server", default=os.environ.get("VLLM_SERVER", "http://localhost:8000/v1"),
                        help="vLLM OpenAI-compatible server base URL (default: http://localhost:8000/v1)")
    parser.add_argument("--model", default=os.environ.get("VLLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct"))
    parser.add_argument("--max_tokens", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=120)
    args_ns = parser.parse_args()
    args = Args(args_ns.input, args_ns.output, args_ns.server, args_ns.model, args_ns.max_tokens, args_ns.timeout)

    # Instantiate client (vLLM typically ignores the API key, but it must be non-empty)
    api_key = os.getenv("OPENAI_API_KEY", "EMPTY")
    client = OpenAI(base_url=args.server, api_key=api_key)

    # Collect inputs
    inp = Path(args.input)
    if inp.is_dir():
        items = list(iter_images_from_folder(inp))
    else:
        items = list(iter_images_from_file(inp))

    payloads = []
    for i, it in enumerate(items, start=1):
        if is_url(it):
            image_ref = it
            display_name = it
        else:
            image_ref = to_data_url(it)
            display_name = Path(it).name
        payloads.append((i, display_name, image_ref))

    results = classify_batch(client, args.model, payloads, max_tokens=args.max_tokens, timeout=args.timeout)

    # Write CSV
    os.makedirs(Path(args.output).parent, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "image", "is_clothing"])
        for idx, name, flag in results:
            writer.writerow([idx, name, "True" if flag else "False"])

    print(f"Wrote {len(results)} rows to {args.output}")

if __name__ == "__main__":
    main()
