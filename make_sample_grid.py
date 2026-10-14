#!/usr/bin/env python3
"""Fig. 1: one REAL ICVDD-5 photograph per class, grouped by crop.
Usage on Paperspace:  python make_sample_grid.py --csv data/metadata.csv --out fig1_samples.png
Pick a different example for a class with e.g.  --pick Okra_Healthy=3  (index within that class)."""
import argparse, re
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

NICE = {'Verticilium': 'Verticillium', 'oxysporium': 'oxysporum', 'Septiria': 'Septoria'}
def nice(label):
    crop, cond = label.split('_', 1)
    cond = cond.replace('_', ' ')
    for a, b in NICE.items(): cond = cond.replace(a, b)
    return crop, cond[0].upper() + cond[1:]

ap = argparse.ArgumentParser()
ap.add_argument('--csv', default='data/metadata.csv'); ap.add_argument('--out', default='fig1_samples.png')
ap.add_argument('--pick', nargs='*', default=[])
a = ap.parse_args()
df = pd.read_csv(a.csv)
root = Path(a.csv).parent / 'images'
def path(p):
    p = Path(str(p))
    return p if p.exists() else root / p.name
pick = dict(x.split('=') for x in a.pick)
crops = ['Brinjal', 'Cabbage', 'Chilli', 'Okra', 'Tomato']
labels = sorted(df.label.unique())
ncol = max(sum(l.startswith(c) for l in labels) for c in crops)
fig, axes = plt.subplots(len(crops), ncol, figsize=(2.1 * ncol, 2.35 * len(crops)))
for r, c in enumerate(crops):
    row = [l for l in labels if l.startswith(c)]
    for k in range(ncol):
        ax = axes[r, k]; ax.axis('off')
        if k >= len(row): continue
        lab = row[k]; sub = df[df.label == lab].reset_index(drop=True)
        im = Image.open(path(sub.image_path[int(pick.get(lab, 0))])).convert('RGB')
        w, h = im.size; s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((400, 400))
        ax.imshow(im); crop, cond = nice(lab)
        ax.set_title(f'{cond}\n(n = {len(sub)})', fontsize=8)
    axes[r, 0].text(-0.08, 0.5, c, transform=axes[r, 0].transAxes, rotation=90, va='center', ha='right', fontsize=10, fontweight='bold')
fig.tight_layout(); fig.savefig(a.out, dpi=300, bbox_inches='tight'); print('saved', a.out)
