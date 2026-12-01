#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Editor point 3, step 1: symptom descriptions written by a vision-language
model that sees ONLY the photograph (no class label, no crop name, no
original description).

Model  : Qwen/Qwen2.5-VL-7B-Instruct (open weights; the exact Hugging Face
         commit hash is recorded in the output so the run can be repeated).
Decoding: greedy (do_sample=False), max 120 new tokens, so the output is
         deterministic for a given model revision, precision and GPU.
Images : the original JPEG, passed to the processor with max_pixels =
         768*28*28 (about 0.6 MP), which fits a 16 GB RTX A4000 in bf16 with
         --quant 4bit, or in bf16 without quantisation on a 24 GB GPU.

The prompt is fixed below (PROMPT) and must be quoted verbatim in the paper.

Usage (on the GPU machine, in the folder that holds train_dpdtf_v2.py):
    pip install "transformers>=4.49" accelerate qwen-vl-utils bitsandbytes
    python generate_vlm_descriptions.py --csv data/metadata.csv \
        --out vlm_descriptions.csv --quant 4bit
The script resumes if interrupted (rows already in --out are skipped).
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

PROMPT = (
    "This photograph shows a leaf of a vegetable crop in a farmer's field. "
    "Describe only what you can see on the leaf: its colour, any spots or lesions "
    "(their shape, size, colour, border and position), yellowing or vein patterns, "
    "curling, wilting, powdery or fuzzy coating, holes or other insect damage, and how much "
    "of the leaf is affected. Write two to four plain sentences. Do not name the crop, "
    "any disease, pest, pathogen or nutrient disorder, and do not give a diagnosis."
)
MODEL_ID = 'Qwen/Qwen2.5-VL-7B-Instruct'
MAX_PIXELS = 768 * 28 * 28


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True, help='same metadata.csv as used by train_dpdtf_v2.py')
    ap.add_argument('--out', default='vlm_descriptions.csv')
    ap.add_argument('--model', default=MODEL_ID)
    ap.add_argument('--revision', default='main')
    ap.add_argument('--quant', choices=['none', '4bit'], default='none')
    ap.add_argument('--max_new_tokens', type=int, default=120)
    a = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import train_dpdtf_v2 as T                         # reuse its image-path resolution and sample_id
    tmp = Path('vlm_tmp'); tmp.mkdir(exist_ok=True)
    df, _ = T.load_metadata(a.csv, tmp, Path(a.csv).resolve().parent.parent)

    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    kw = dict(torch_dtype=torch.bfloat16, device_map='auto', revision=a.revision)
    if a.quant == '4bit':
        from transformers import BitsAndBytesConfig
        kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, **kw).eval()
    proc = AutoProcessor.from_pretrained(a.model, revision=a.revision, max_pixels=MAX_PIXELS)
    commit = getattr(model.config, '_commit_hash', None) or a.revision
    info = {'model': a.model, 'commit_hash': commit, 'quantisation': a.quant, 'dtype': 'bfloat16',
            'decoding': f'greedy, max_new_tokens={a.max_new_tokens}', 'max_pixels': MAX_PIXELS,
            'prompt': PROMPT, 'prompt_sha256': hashlib.sha256(PROMPT.encode()).hexdigest(),
            'transformers': __import__('transformers').__version__, 'torch': torch.__version__,
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}
    Path(a.out).with_suffix('.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))

    done = set(pd.read_csv(a.out).sample_id) if Path(a.out).exists() else set()
    rows, t0 = [], time.time()
    for i, r in enumerate(df.itertuples(), 1):
        if r.sample_id in done:
            continue
        img = Image.open(r.resolved_path).convert('RGB')
        msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPT}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        x = proc(text=[text], images=[img], return_tensors='pt').to(model.device)
        with torch.no_grad():
            g = model.generate(**x, max_new_tokens=a.max_new_tokens, do_sample=False)
        desc = proc.batch_decode(g[:, x['input_ids'].shape[1]:], skip_special_tokens=True)[0].strip()
        rows.append({'sample_id': r.sample_id, 'image_path': r.image_path, 'text_vlm': desc})
        if len(rows) >= 20 or i == len(df):
            pd.DataFrame(rows).to_csv(a.out, mode='a', header=not Path(a.out).exists(), index=False)
            rows = []
            print(f'{i}/{len(df)} ({time.time() - t0:.0f}s)  e.g. {desc[:100]}')
    if rows:
        pd.DataFrame(rows).to_csv(a.out, mode='a', header=not Path(a.out).exists(), index=False)
    print('finished:', a.out)


if __name__ == '__main__':
    main()
