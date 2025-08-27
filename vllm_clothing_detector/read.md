# vLLM Clothing Detector (Binary)

This repo lets you **detect whether an image contains real-world clothing** using a Vision‑Language Model (VLM) served by **vLLM**. It outputs a CSV with three columns: `index, image, is_clothing` where `is_clothing` is `True` or `False`.

## Why this model (default: Qwen/Qwen2.5‑VL‑7B‑Instruct)
- **Industry‑grade & actively maintained**; strong results on diverse vision tasks, Apache‑2.0 license, and first‑class vLLM support.
- **Good accuracy/speed trade‑off** compared to larger 10B–28B models.
- If you need a lighter footprint, swap to `Qwen/Qwen2.5‑VL‑3B‑Instruct`. For max accuracy, consider `OpenGVLab/InternVL2‑8B`.

## What counts as “clothing”?
Any garment item (t‑shirt, shirt, top, blouse, dress, skirt, pants/jeans/shorts, pajamas, palazzo, hoodie, coat/jacket, sweater/cardigan, suit, saree/salwar/kameez/kurta, abaya/hijab/scarf/shawl/dupattas, lingerie/underwear, socks, gloves, hats/caps). It counts if **worn by a human**, **on a mannequin**, **flat‑lay**, or **hanging**.  
**Not allowed**: anime/cartoon/CG renders—these return `False` by policy.

## Quickstart

### 1) Install
```bash
python -m venv .venv && source .venv/bin/activate   # or on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Start vLLM server (choose ONE model)

**Recommended (accuracy/speed balance):**
```bash
vllm serve Qwen/Qwen2.5-VL-7B-Instruct   --trust-remote-code   --max-model-len 4096   --gpu-memory-utilization 0.90   --limit-mm-per-prompt image=1   --dtype auto
```

**Lighter (faster, less VRAM):**
```bash
vllm serve Qwen/Qwen2.5-VL-3B-Instruct   --trust-remote-code --max-model-len 4096 --gpu-memory-utilization 0.90   --limit-mm-per-prompt image=1 --dtype auto
```

**Higher‑accuracy fallback:**
```bash
vllm serve OpenGVLab/InternVL2-8B   --trust-remote-code --max-model-len 4096 --gpu-memory-utilization 0.90   --limit-mm-per-prompt image=1 --dtype auto
```

The server exposes an OpenAI‑compatible endpoint at `http://localhost:8000/v1`.

> Tip: If you hit CUDA OOM, lower `--gpu-memory-utilization`, or switch to the 3B model.

### 3) Run the detector
Put test images in `input_images/` or prepare a `.txt`/`.csv` file listing image URLs/paths.

```bash
python detect_clothing_vllm.py   --input input_images   --output detections.csv   --server http://localhost:8000/v1   --model "Qwen/Qwen2.5-VL-7B-Instruct"
```

The script will save `detections.csv` with columns: `index,image,is_clothing`.

## Prompting policy (built‑in)
We use a conservative prompt that:  
- Accepts clothing seen in photos (worn/flat‑lay/mannequin/hanging).  
- **Rejects anime/cartoon/CG**.  
- **Defaults to False** when uncertain to avoid false positives.

You can modify the `PROMPT_TEXT` inside `detect_clothing_vllm.py` to bias stricter/looser.

## Hardware notes
- Qwen2.5‑VL‑7B typically runs on a single 24GB GPU at useful throughput. 3B variant can fit on 12–16GB. Your exact VRAM need depends on image resolution and batch size.
- For multi‑GPU: add `--tensor-parallel-size N` when serving.

## Troubleshooting
- **500 “Invalid content type image_url”**: ensure the client sends either an HTTP URL or a `data:image/...;base64,...` URL. This project encodes local files automatically.
- **Long prompts / token limits**: increase `--max-model-len` when serving.
- **Cartoon images falsely positive**: strengthen the rule in the prompt (e.g., “If ANY doubt whatsoever, return False”).

## Output schema
- `index` – 1‑based row number in your input order
- `image` – original filename or URL
- `is_clothing` – `True` if model judged a real‑world garment present, else `False`

## License
- Your chosen model’s license applies. Qwen2.5‑VL is Apache‑2.0; InternVL uses its own terms.
