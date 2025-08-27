# #!/usr/bin/env python3
# """
# Clothing detector (CPU-only) using Qwen2-VL-2B-Instruct.

# Given image files in a folder or a CSV of URLs, outputs a CSV with:
# index, image_path_or_url, is_clothing (True/False)

# Anime/cartoon/CGI images are excluded (treated as False).

# Usage examples:
#   python detector.py --input_dir ./input_images --output_csv ./output.csv
#   python detector.py --input_csv urls.csv --images_dir ./downloaded --output_csv ./output.csv
# """
# import argparse
# import io
# import json
# import os
# import re
# import sys
# from pathlib import Path
# from typing import List, Tuple, Optional

# import torch
# from PIL import Image
# import pandas as pd
# from tqdm import tqdm

# from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

# SYSTEM_PROMPT = (
#     "You are a strict binary image classifier for CLOTHING presence. "
#     "Respond with ONLY a compact JSON object using double quotes and lowercase booleans: "
#     '{"is_anime": <true|false>, "is_clothing": <true|false>} '
#     "Interpretation rules: "
#     "1) If the image is an illustration, anime, cartoon, CGI, 3D render, or drawing, set is_anime=true and is_clothing=false. "
#     "2) Otherwise (real photos): set is_clothing=true only if at least one apparel item is clearly visible "
#     "(e.g., dress, top, t-shirt, shirt, blouse, skirt, pants, jeans, pajama, palazzo, sari, salwar kameez, "
#     "abaya, hijab, dupatta, kurta/panjabi, jacket, sweater, hoodie, blazer, coat). "
#     "Ignore shoes, bags, hats, jewelry, watches, belts, socks, and random textiles that are not garments. "
#     "3) If clothing cannot be determined confidently, set is_clothing=false. No extra text, only JSON."
# )

# USER_PROMPT = (
#     'Return only JSON: {"is_anime": <true|false>, "is_clothing": <true|false>} '
#     "Do not add explanations."
# )

# def _load_image(path: str) -> Image.Image:
#     im = Image.open(path).convert("RGB")
#     return im

# def build_inputs(processor, image: Image.Image, prompt: str):
#     messages = [
#         {
#             "role": "system",
#             "content": [{"type": "text", "text": SYSTEM_PROMPT}],
#         },
#         {
#             "role": "user",
#             "content": [
#                 {"type": "image", "image": image},
#                 {"type": "text", "text": USER_PROMPT},
#             ],
#         },
#     ]
#     text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#     # Process images directly without using process_vision_info
#     inputs = processor(text=[text], images=[image], return_tensors="pt")
#     return inputs

# _JSON_RE = re.compile(r'\{[^{}]*\}', re.DOTALL)

# def parse_bool_json(text: str) -> Tuple[bool, bool]:
#     """
#     Parse model output to booleans (is_anime, is_clothing).
#     Falls back to regex JSON block extraction.
#     """
#     block = text
#     m = _JSON_RE.search(text)
#     if m:
#         block = m.group(0)
#     # Normalize true/false capitalization if needed
#     cleaned = block.replace("True", "true").replace("False", "false")
#     try:
#         data = json.loads(cleaned)
#         ia = bool(data.get("is_anime", False))
#         ic = bool(data.get("is_clothing", False))
#         return ia, ic
#     except Exception:
#         # Heuristic: look for explicit tokens
#         t = text.lower()
#         ia = '"is_anime": true' in t or 'is_anime:true' in t
#         ic = '"is_clothing": true' in t or 'is_clothing:true' in t
#         return ia, ic

# def classify_images(
#     input_dir: Optional[str],
#     input_csv: Optional[str],
#     images_dir: Optional[str],
#     output_csv: str,
#     model_name: str = "Qwen/Qwen2-VL-2B-Instruct",
#     device: str = "cpu",
#     max_new_tokens: int = 32,
#     temperature: float = 0.0,
# ):
#     assert input_dir or input_csv, "Provide --input_dir or --input_csv"
#     device_torch = torch.device(device)

#     print(f"Loading model {model_name} on {device} ...")
#     model = Qwen2VLForConditionalGeneration.from_pretrained(
#         model_name, torch_dtype=torch.float32, device_map={"": device}
#     )
#     processor = AutoProcessor.from_pretrained(model_name)

#     paths: List[Tuple[str, str]] = []  # (display_name, local_path)
#     if input_dir:
#         exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
#         for p in sorted(Path(input_dir).glob("**/*")):
#             if p.suffix.lower() in exts:
#                 paths.append((str(p.name), str(p)))
#     else:
#         # CSV with a column `url` or `image`
#         df = pd.read_csv(input_csv)
#         url_col = None
#         for c in df.columns:
#             if c.lower() in {"url", "image", "image_url"}:
#                 url_col = c
#                 break
#         if url_col is None:
#             raise ValueError("Input CSV must have a column named url/image/image_url")
#         # lazy download to images_dir
#         import requests, hashlib
#         Path(images_dir).mkdir(parents=True, exist_ok=True)
#         for idx, row in df.iterrows():
#             url = str(row[url_col])
#             # hash filename
#             name = hashlib.md5(url.encode("utf-8")).hexdigest() + ".jpg"
#             dest = Path(images_dir) / name
#             if not dest.exists():
#                 try:
#                     r = requests.get(url, timeout=15)
#                     r.raise_for_status()
#                     with open(dest, "wb") as f:
#                         f.write(r.content)
#                 except Exception as e:
#                     print(f"[WARN] failed to download {url}: {e}")
#                     continue
#             paths.append((url, str(dest)))

#     records = []
#     for i, (display, local_path) in enumerate(tqdm(paths, desc="Classifying")):
#         try:
#             image = _load_image(local_path)
#             inputs = build_inputs(processor, image, USER_PROMPT)
#             inputs = {k: v.to(device_torch) for k, v in inputs.items()}

#             with torch.no_grad():
#                 generated_ids = model.generate(
#                     **inputs, max_new_tokens=max_new_tokens, temperature=temperature, do_sample=False
#                 )
#             # Only take new tokens
#             gen_text = processor.batch_decode(
#                 generated_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
#             )[0].strip()
#             is_anime, is_clothing = parse_bool_json(gen_text)
#             is_clothing_final = (not is_anime) and is_clothing

#         except Exception as e:
#             print(f"[ERROR] {display}: {e}")
#             is_clothing_final = False

#         records.append({"index": i, "image": display, "is_clothing": bool(is_clothing_final)})

#     out_df = pd.DataFrame(records)
#     out_df.to_csv(output_csv, index=False)
#     print(f"Saved: {output_csv} ({len(out_df)} rows)")

# def main():
#     ap = argparse.ArgumentParser()
#     g = ap.add_mutually_exclusive_group(required=True)
#     g.add_argument("--input_dir", type=str, help="Folder with images")
#     g.add_argument("--input_csv", type=str, help="CSV with a column url/image/image_url")
#     ap.add_argument("--images_dir", type=str, default="./downloaded", help="If using --input_csv, where to store images")
#     ap.add_argument("--output_csv", type=str, required=True)
#     ap.add_argument("--model_name", type=str, default="Qwen/Qwen2-VL-2B-Instruct")
#     ap.add_argument("--device", type=str, default="cpu")
#     ap.add_argument("--max_new_tokens", type=int, default=32)
#     ap.add_argument("--temperature", type=float, default=0.0)
#     args = ap.parse_args()

#     classify_images(
#         input_dir=args.input_dir,
#         input_csv=args.input_csv,
#         images_dir=args.images_dir,
#         output_csv=args.output_csv,
#         model_name=args.model_name,
#         device=args.device,
#         max_new_tokens=args.max_new_tokens,
#         temperature=args.temperature,
#     )

# if __name__ == "__main__":
#     main()


#!/usr/bin/env python3
"""
Clothing detector (CPU-only) using Qwen2-VL-2B-Instruct, with:
- Less strict prompt to reduce false negatives
- Automatic second pass if the first says "no"
- Optional 2x2 tiling for small garments
- Optional CLIP fallback (CPU-fast) for last-resort recall

Outputs a CSV with columns: index, image, is_clothing (True/False)

Usage examples:
  python detector.py --input_dir ./input_images
  python detector.py --input_csv ./urls.csv --images_dir ./downloaded --output_csv ./output.csv
"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import List, Tuple, Optional

import torch
import torch.nn.functional as F
from PIL import Image
import pandas as pd
from tqdm import tqdm

from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, CLIPModel, CLIPProcessor
from qwen_vl_utils import process_vision_info

# --------------------------
# Prompts (updated & friendlier)
# --------------------------
SYSTEM_PROMPT = (
    "You are a binary image classifier for CLOTHING presence. "
    "Return ONLY JSON with lowercase booleans: "
    '{"is_anime": <true|false>, "is_clothing": <true|false>} '
    "Rules: "
    "1) If the image is illustration/anime/cartoon/CGI/3D/drawing: is_anime=true, is_clothing=false. "
    "2) Otherwise for real photos: set is_clothing=true if ANY wearable garment is visible, "
    "even if partially occluded or worn by a person (e.g., shirt, t-shirt, top, blouse, dress, skirt, pants, jeans, pajama, palazzo, sari, salwar kameez, abaya, hijab, dupatta, kurta/panjabi, jacket, sweater, hoodie, blazer, coat). "
    "Ignore shoes, bags, hats, jewelry, belts, socks, towels, curtains, bedsheets, or plain fabric that is not a garment. "
    "3) If a human torso or legs are visible with typical clothing coverage, assume clothing=true unless explicit nudity is shown. "
    "4) Output JSON only; no extra text."
)

USER_PROMPT = 'Return only JSON: {"is_anime": <true|false>, "is_clothing": <true|false>}'

SECOND_PASS_SYSTEM = (
    'Return ONLY JSON: {"is_anime": <true|false>, "is_clothing": <true|false>}. '
    "Assume it is a real photo unless it is clearly anime/cartoon/CGI. "
    "If any wearable garment is visible (even partially), set is_clothing=true."
)
SECOND_PASS_USER = "JSON only. Do not add explanations."

# --------------------------
# JSON parsing
# --------------------------
_JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)

def parse_bool_json(text: str) -> Tuple[bool, bool]:
    """
    Parse model output to booleans (is_anime, is_clothing).
    Robust to extra text: extracts first JSON-like block.
    """
    block = text
    m = _JSON_RE.search(text)
    if m:
        block = m.group(0)
    cleaned = block.replace("True", "true").replace("False", "false")
    try:
        data = json.loads(cleaned)
        ia = bool(data.get("is_anime", False))
        ic = bool(data.get("is_clothing", False))
        return ia, ic
    except Exception:
        t = text.lower()
        ia = '"is_anime": true' in t or 'is_anime:true' in t
        ic = '"is_clothing": true' in t or 'is_clothing:true' in t
        return ia, ic

# --------------------------
# Helpers
# --------------------------
def _load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")

def ask_once(model, processor, device_torch, image: Image.Image, system_prompt: str, user_prompt: str,
             max_new_tokens: int = 16, temperature: float = 0.0, debug: bool = False) -> Tuple[bool, bool]:
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": user_prompt}]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # image_inputs = process_vision_info(messages)
    # inputs = processor(text=[text], images=image_inputs, return_tensors="pt")
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, return_tensors="pt")

    inputs = {k: v.to(device_torch) for k, v in inputs.items()}

    with torch.no_grad():
        out_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, temperature=temperature, do_sample=False
        )
    # Take only the newly generated tokens
    gen = processor.batch_decode(out_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
    if debug:
        print("[DEBUG VLM]", gen)
    return parse_bool_json(gen)

def make_tiles(img: Image.Image, grid: int = 2) -> List[Image.Image]:
    if grid <= 1:
        return [img]
    W, H = img.size
    tiles: List[Image.Image] = []
    w, h = W // grid, H // grid
    for gy in range(grid):
        for gx in range(grid):
            left, top = gx * w, gy * h
            right = (gx + 1) * w if gx < grid - 1 else W
            bottom = (gy + 1) * h if gy < grid - 1 else H
            tiles.append(img.crop((left, top, right, bottom)))
    return tiles

def clip_is_clothing(img: Image.Image, clip_model, clip_proc, device_torch, thresh: float = 0.24, debug: bool = False) -> bool:
    texts = [
        "a photo of clothes, garments, apparel, a person wearing clothing",
        "a photo of non-clothing objects like cars, bikes, electronics, furniture"
    ]
    inputs = clip_proc(text=texts, images=img, return_tensors="pt", padding=True).to(device_torch)
    with torch.no_grad():
        image_emb = clip_model.get_image_features(pixel_values=inputs["pixel_values"])
        text_emb  = clip_model.get_text_features(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        image_emb = F.normalize(image_emb, dim=-1)
        text_emb  = F.normalize(text_emb, dim=-1)
        sims = image_emb @ text_emb.T  # [1,2]
    probs = sims.softmax(dim=-1)[0]
    if debug:
        print("[DEBUG CLIP] clothing_prob:", float(probs[0]))
    return bool(probs[0] > thresh)

# --------------------------
# Main classification
# --------------------------
def classify_images(
    input_dir: Optional[str],
    input_csv: Optional[str],
    images_dir: Optional[str],
    output_csv: str,
    model_name: str = "Qwen/Qwen2-VL-2B-Instruct",
    device: str = "cpu",
    max_new_tokens: int = 16,
    temperature: float = 0.0,
    second_pass: bool = True,
    tiling: bool = True,
    tile_grid: int = 2,
    clip_fallback: bool = False,
    clip_thresh: float = 0.24,
    debug: bool = False,
):
    assert input_dir or input_csv, "Provide --input_dir or --input_csv"
    device_torch = torch.device(device)

    print(f"Loading VLM model {model_name} on {device} ...")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.float32, device_map={"": device}
    )
    # processor = AutoProcessor.from_pretrained(model_name)
    processor = AutoProcessor.from_pretrained(model_name, use_fast=False)


    clip_model = None
    clip_proc = None
    if clip_fallback:
        print("Loading CLIP fallback model (openai/clip-vit-base-patch32) ...")
        clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device_torch)
        clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    # Collect inputs
    paths: List[Tuple[str, str]] = []  # (display_name, local_path)
    if input_dir:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for p in sorted(Path(input_dir).glob("**/*")):
            if p.suffix.lower() in exts:
                paths.append((str(p.name), str(p)))
    else:
        df = pd.read_csv(input_csv)
        url_col = None
        for c in df.columns:
            if c.lower() in {"url", "image", "image_url"}:
                url_col = c
                break
        if url_col is None:
            raise ValueError("Input CSV must have a column named url/image/image_url")
        import requests, hashlib
        Path(images_dir).mkdir(parents=True, exist_ok=True)
        for _, row in df.iterrows():
            url = str(row[url_col])
            name = hashlib.md5(url.encode("utf-8")).hexdigest() + ".jpg"
            dest = Path(images_dir) / name
            if not dest.exists():
                try:
                    r = requests.get(url, timeout=15)
                    r.raise_for_status()
                    with open(dest, "wb") as f:
                        f.write(r.content)
                except Exception as e:
                    print(f"[WARN] failed to download {url}: {e}")
                    continue
            paths.append((url, str(dest)))

    records = []
    for i, (display, local_path) in enumerate(tqdm(paths, desc="Classifying")):
        is_clothing_final = False
        try:
            image = _load_image(local_path)

            # First pass (friendlier SYSTEM_PROMPT)
            is_anime, is_clothing = ask_once(
                model, processor, device_torch, image, SYSTEM_PROMPT, USER_PROMPT,
                max_new_tokens=max_new_tokens, temperature=temperature, debug=debug
            )
            is_clothing_final = (not is_anime) and is_clothing

            # Second pass if needed
            if (not is_clothing_final) and second_pass:
                ia2, ic2 = ask_once(
                    model, processor, device_torch, image, SECOND_PASS_SYSTEM, SECOND_PASS_USER,
                    max_new_tokens=max_new_tokens, temperature=temperature, debug=debug
                )
                is_clothing_final = (not ia2) and ic2

            # Simple tiling (2x2) if still False
            if (not is_clothing_final) and tiling and tile_grid > 1:
                for tile in make_tiles(image, grid=tile_grid):
                    ia_t, ic_t = ask_once(
                        model, processor, device_torch, tile, SECOND_PASS_SYSTEM, SECOND_PASS_USER,
                        max_new_tokens=max_new_tokens, temperature=temperature, debug=debug
                    )
                    if (not ia_t) and ic_t:
                        is_clothing_final = True
                        break

            # CLIP fallback
            if (not is_clothing_final) and clip_fallback and (clip_model is not None):
                if clip_is_clothing(image, clip_model, clip_proc, device_torch, thresh=clip_thresh, debug=debug):
                    is_clothing_final = True

        except Exception as e:
            print(f"[ERROR] {display}: {e}")
            is_clothing_final = False

        records.append({"index": i, "image": display, "is_clothing": bool(is_clothing_final)})

    out_df = pd.DataFrame(records)
    out_df.to_csv(output_csv, index=False)
    print(f"Saved: {output_csv} ({len(out_df)} rows)")

# --------------------------
# CLI
# --------------------------
def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--input_dir", type=str, help="Folder with images")
    g.add_argument("--input_csv", type=str, help="CSV with a column url/image/image_url")
    ap.add_argument("--images_dir", type=str, default="./downloaded", help="If using --input_csv, where to store images")
    ap.add_argument(
        "--output_csv",
        type=str,
        default="./output.csv",
        help="Path to write results CSV (default: ./output.csv)"
    )
    ap.add_argument("--model_name", type=str, default="Qwen/Qwen2-VL-2B-Instruct")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--max_new_tokens", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.0)

    # Boolean toggles (Python 3.9+)
    try:
        bool_action = argparse.BooleanOptionalAction
    except AttributeError:
        # Fallback for very old Python: use store_true/store_false pair
        bool_action = None

    if bool_action:
        ap.add_argument("--second_pass", action=bool_action, default=True, help="Enable/disable second pass (default: enabled)")
        ap.add_argument("--tiling", action=bool_action, default=True, help="Enable/disable 2x2 tiling (default: enabled)")
        ap.add_argument("--clip_fallback", action=bool_action, default=False, help="Enable/disable CLIP fallback (default: disabled)")
    else:
        ap.add_argument("--second_pass", action="store_true", help="Enable second pass")
        ap.add_argument("--no_second_pass", action="store_true", help="Disable second pass")
        ap.add_argument("--tiling", action="store_true", help="Enable tiling")
        ap.add_argument("--no_tiling", action="store_true", help="Disable tiling")
        ap.add_argument("--clip_fallback", action="store_true", help="Enable CLIP fallback")

    ap.add_argument("--tile_grid", type=int, default=2, help="Grid for tiling (default: 2)")
    ap.add_argument("--clip_thresh", type=float, default=0.24, help="CLIP clothing probability threshold (default: 0.24)")
    ap.add_argument("--debug", action="store_true", help="Print debug outputs")

    args = ap.parse_args()

    # Normalize booleans for fallback parser mode
    second_pass = getattr(args, "second_pass", True)
    if hasattr(args, "no_second_pass") and args.no_second_pass:
        second_pass = False
    tiling = getattr(args, "tiling", True)
    if hasattr(args, "no_tiling") and args.no_tiling:
        tiling = False

    classify_images(
        input_dir=args.input_dir,
        input_csv=args.input_csv,
        images_dir=args.images_dir,
        output_csv=args.output_csv,
        model_name=args.model_name,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        second_pass=second_pass,
        tiling=tiling,
        tile_grid=args.tile_grid,
        clip_fallback=args.clip_fallback,
        clip_thresh=args.clip_thresh,
        debug=args.debug,
    )

if __name__ == "__main__":
    main()



# python detector.py --input_dir ".\images" --output_csv ./output.csv --debug