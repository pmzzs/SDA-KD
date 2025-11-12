import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path('submission/experiments')
PLOTS = Path('submission/plots')
PLOTS.mkdir(parents=True, exist_ok=True)

def load_result(name):
    with open(ROOT / name, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['accuracy'] * 100

rows = []
experiments = {
    'baseline': {
        'clean': 'resnet18_clean_val.json',
        'corrupted': 'resnet18_clean_target_raw.json',
        'aligned': 'resnet18_clean_target_aligned.json',
    },
    'sda': {
        'clean': 'resnet18_sda_val.json',
        'corrupted': 'resnet18_sda_target_raw.json',
        'aligned': 'resnet18_sda_target_aligned.json',
    },
    'sda_kd': {
        'clean': 'resnet18_sda_kd_val.json',
        'corrupted': 'resnet18_sda_kd_target_raw.json',
        'aligned': 'resnet18_sda_kd_target_aligned.json',
    },
}

for exp, files in experiments.items():
    for domain, filename in files.items():
        acc = load_result(filename)
        rows.append({'model': exp, 'domain': domain, 'accuracy': acc})

df = pd.DataFrame(rows)
df.to_csv('submission/experiments/summary.csv', index=False)

pivot = df.pivot(index='model', columns='domain', values='accuracy').loc[['baseline', 'sda', 'sda_kd']]
print(pivot)

colors = ['#4C78A8', '#F58518', '#54A24B']
ax = pivot.plot(kind='bar', color=['#8da0cb', '#fc8d62', '#66c2a5'], figsize=(8, 4))
ax.set_ylabel('Accuracy (%)')
ax.set_ylim(0, 100)
ax.set_title('SDA Reimplementation Accuracy Overview')
ax.legend(['Clean', 'Corrupted', 'Aligned'], loc='lower right')
plt.tight_layout()
plt.savefig(PLOTS / 'accuracy_overview.png', dpi=200)
print(f"Saved plot to {PLOTS / 'accuracy_overview.png'}")
