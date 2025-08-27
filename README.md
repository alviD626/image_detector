# CPU Clothing Detector (Qwen2-VL-2B)

This tool classifies whether an image **contains clothing** (True/False). It **ignores anime/cartoon/CGI** by marking those as not clothing.

## Why this model?
- **Qwen2-VL family** is a strong, widely used vision-language model with SOTA results across many visual understanding benchmarks. It also works with **vLLM** if you later deploy a server. For now, we run it **CPU-only** with Hugging Face Transformers for simplicity.

> If you later get access to a GPU or want an even faster CPU path, see the *Alternatives* section at the end for running **microsoft/Phi-3.5-vision-instruct-onnx** via ONNX Runtime GenAI or serving Qwen2-VL with vLLM.

## Setup

1) Python 3.10+ recommended  
2) Create a virtual env and install deps:
```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> First run will download weights (~couple GB). Ensure you have disk space and an internet connection.

## Run

### A) Folder of images
```bash
python detector.py --input_dir ./input_images --output_csv ./output.csv
```

### B) CSV of URLs
`urls.csv` must have a column named `url` or `image` or `image_url`:
```bash
python detector.py --input_csv ./urls.csv --images_dir ./downloaded --output_csv ./output.csv
```

### Output schema
`output.csv` has exactly 3 columns:
- `index` (0-based integer)
- `image` (file name or URL)
- `is_clothing` (True/False)

## Prompting (baked into the script)
- The system prompt forces **JSON-only** output with keys: `is_anime`, `is_clothing`.
- The script post-processes to **False** when `is_anime=true` or when the model isn't confident.

## Performance notes
- CPU inference is slower than GPU. For faster results:
  - Reduce `--max_new_tokens` (e.g., 8–16).
  - Batch fewer images at a time.
  - Consider smaller images (<=1024px max side).

## Alternatives
- **Phi-3.5 Vision (ONNX, CPU-optimized):** Use `microsoft/Phi-3.5-vision-instruct-onnx` with ONNX Runtime GenAI for faster CPU inference.
- **Serve with vLLM:** If you get a server/GPU later, Qwen2-VL and Phi-3.5 Vision can be served with vLLM’s OpenAI-compatible API.

## Troubleshooting
- If you see a `KeyError: 'qwen2_vl'` in Transformers, upgrade: `pip install -U transformers`
- Memory errors: close other apps, add swap, or use a smaller model (e.g., Qwen2-VL-2B vs 7B).
