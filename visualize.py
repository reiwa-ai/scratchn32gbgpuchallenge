import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

parser = argparse.ArgumentParser()
parser.add_argument('--row', type=str, help="dataset name", required=True)
parser.add_argument('--out', type=str, help="output file")
args = parser.parse_args()

REFERENCE_SCORE = [
    {"name":"Qwen2-0.2B-it", "size":180_900_352, "CommonsenseQA":0.0, "JCommonsenseQA":0.0, "Perplexity":343985.7156118612},
    {"name":"NanoLM-0.3B-Instruct-v2", "size":451_218_816, "CommonsenseQA":7.403767403767405, "JCommonsenseQA":0.16085790884718498, "Perplexity":6274.504855248977},
    {"name":"granite-4.0-h-350M", "size":417_402_560, "CommonsenseQA":1.0974610974610974, "JCommonsenseQA":0.482573726541555, "Perplexity":35.74101592787873},
    {"name":"Qwen2.5-0.5B-Instruct", "size":630_167_424, "CommonsenseQA":6.912366912366913, "JCommonsenseQA":8.757819481680071, "Perplexity":18.531406827259374},
    {"name":"sarashina2.2-0.5b-instruct-v0.1", "size":793_048_320, "CommonsenseQA":14.70925470925471, "JCommonsenseQA":28.328865058087576, "Perplexity":627.2875850876347},
    {"name":"Qwen3-0.6B", "size":751_632_384, "CommonsenseQA":20.163800163800165, "JCommonsenseQA":48.15013404825737, "Perplexity":394.1611215610587},
    {"name":"Qwen3.5-0.8B", "size":1_006_672_704, "CommonsenseQA":31.80999180999181, "JCommonsenseQA":76.38963360142985, "Perplexity":16.682871768509802},
]

OUR_MODELS = [
    {"name":"PicoPolite240M", "size":236_808_688, "CommonsenseQA":3.1777231777231774, "JCommonsenseQA":8.257372654155496, "Perplexity":161.93788982478415},
]


# 単位を Mega parameters にする
ref_x = np.array([m["size"] for m in REFERENCE_SCORE]) / 1e6
ref_y = np.array([m[args.row] for m in REFERENCE_SCORE])

our_x = np.array([m["size"] for m in OUR_MODELS]) / 1e6
our_y = np.array([m[args.row] for m in OUR_MODELS])


# Referenceモデルのみで回帰
if args.row == "Perplexity":
    coef = np.polyfit(ref_x, np.log(ref_y), 1)

    x_line = np.linspace(
        min(ref_x.min(), our_x.min()),
        max(ref_x.max(), our_x.max()),
        200
    )

    y_line = np.exp(np.polyval(coef, x_line))
else:
    coef = np.polyfit(ref_x, ref_y, 1)
    regression = np.poly1d(coef)

    x_line = np.linspace(
        min(ref_x.min(), our_x.min()),
        max(ref_x.max(), our_x.max()),
        200
    )

    y_line = regression(x_line)

plt.figure(figsize=(10, 6))
plt.gca().xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))

# Reference models
plt.scatter(
    ref_x,
    ref_y,
    s=90,
    label="Open-weight models"
)

# モデル名
for m, x, y in zip(REFERENCE_SCORE, ref_x, ref_y):
    plt.annotate(
        m["name"],
        (x, y),
        xytext=(4, 4),
        textcoords="offset points",
        fontsize=14
    )

# 回帰線
plt.plot(
    x_line,
    y_line,
    linestyle="--",
    label="Regression (open-weight models)"
)

# Our models
plt.scatter(
    our_x,
    our_y,
    s=240,
    marker="*",
    label="Our model",
    zorder=5
)

for m, x, y in zip(OUR_MODELS, our_x, our_y):
    plt.annotate(
        m["name"],
        (x, y),
        xytext=(4, 8),
        textcoords="offset points",
        fontsize=14,
        fontweight="bold"
    )


plt.xlabel("Parameters (M)")
plt.ylabel("Score")
if args.row=="Perplexity":
    plt.yscale('log')
plt.title("Model Size vs Score")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

if args.out:
    plt.savefig(args.out)
else:
    plt.show()