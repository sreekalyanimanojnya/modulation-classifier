"""Run the full experiment: theory check, training, accuracy vs SNR, confusion matrix, constellations."""
import json, pathlib
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from modclass import MODS, frame, cumulants, dataset

DOCS = pathlib.Path(__file__).resolve().parents[1] / "docs"
SNRS = list(range(-10, 22, 2))

print("Theory check (noise-free, 200k symbols):  |C40|/C21^2   C42/C21^2")
rng = np.random.default_rng(0)
for m in MODS:
    _, c40, _, c42 = cumulants(frame(m, 100, n=200000, rng=rng))
    print(f"  {m:6s} {c40:14.3f} {c42:14.3f}")

Xtr, ytr, _ = dataset(SNRS, 150, 0)
Xte, yte, ste = dataset(SNRS, 100, 1)
clf = RandomForestClassifier(300, random_state=0, n_jobs=-1).fit(Xtr, ytr)
p = clf.predict(Xte)
acc = [float((p[ste == s] == yte[ste == s]).mean()) for s in SNRS]
for s, a in zip(SNRS, acc):
    print(f"SNR {s:3d} dB: accuracy {a*100:5.1f}%")
json.dump(dict(snrs=SNRS, acc=acc), open(DOCS / "results.json", "w"))

plt.figure(figsize=(7, 4)); plt.plot(SNRS, np.array(acc) * 100, "o-", color="#0F2B33")
plt.axhline(100 / len(MODS), ls="--", color="#F2604F", label="random guess (20%)")
plt.xlabel("SNR (dB)"); plt.ylabel("Classification accuracy (%)"); plt.grid(alpha=.3); plt.legend()
plt.title("Modulation classification accuracy vs SNR"); plt.tight_layout(); plt.savefig(DOCS / "accuracy_vs_snr.png", dpi=120)

m10 = ste == 10
cm = confusion_matrix(yte[m10], p[m10], normalize="true")
plt.figure(figsize=(5.2, 4.4)); plt.imshow(cm, cmap="Blues", vmin=0, vmax=1)
plt.xticks(range(5), MODS, rotation=45); plt.yticks(range(5), MODS)
for i in range(5):
    for j in range(5):
        plt.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > .5 else "black")
plt.title("Confusion matrix at 10 dB"); plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout()
plt.savefig(DOCS / "confusion_matrix_10dB.png", dpi=120)

fig, ax = plt.subplots(1, 5, figsize=(13, 2.8))
for a, m in zip(ax, MODS):
    x = frame(m, 18, n=800, rng=rng)
    a.scatter(x.real, x.imag, s=3, color="#0F2B33"); a.set_title(m); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
plt.suptitle("Received constellations at 18 dB (random carrier phase)", y=1.02); plt.tight_layout()
plt.savefig(DOCS / "constellations.png", dpi=120, bbox_inches="tight")
