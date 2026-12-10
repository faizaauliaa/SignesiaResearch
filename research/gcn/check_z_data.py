from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "research" / "gcn" / "upper_body_temporal_dataset.pt"

VIDEO = "adaptasi"
NODE = 54  # Slot pergelangan tangan kanan
WINDOW = 5
N_NODES = 75

dataset = torch.load(
    DATASET_PATH,
    map_location="cpu",
    weights_only=False,
)

graphs = sorted(
    [g for g in dataset if g.video == VIDEO],
    key=lambda g: int(g.start_frame),
)

sums = torch.zeros(max(int(g.end_frame) for g in graphs) + 1, 7)
counts = torch.zeros_like(sums)

for graph in graphs:
    features = graph.x.reshape(WINDOW, N_NODES, 8)

    for t in range(WINDOW):
        frame = int(graph.start_frame) + t
        sums[frame, :7] += features[t, NODE, :7]
        counts[frame, :7] += 1

values = sums / counts.clamp_min(1)

print("Video:", VIDEO)
print("Node:", NODE)
print("Jumlah frame:", len(values))
print("\nFrame | x | y | z | dx | dy | dz | confidence")

for i in range(min(20, len(values))):
    row = values[i]
    print(
        f"{i:5d} | "
        + " | ".join(f"{v:.6f}" for v in row.tolist())
    )

valid_z = values[:, 2][counts[:, 2] > 0]

print("\nStatistik Z:")
print("Minimum:", valid_z.min().item())
print("Maksimum:", valid_z.max().item())
print("Rata-rata:", valid_z.mean().item())