from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "results" / "image_quality_report.csv")
print(df[["Width", "Height"]].describe())
df[["Width", "Height"]].value_counts().plot.bar()
plt.title("LFW image sizes")
plt.tight_layout()
plt.savefig(ROOT / "results" / "image_sizes.png")
print("Saved results/image_sizes.png")
