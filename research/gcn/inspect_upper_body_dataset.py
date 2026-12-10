import torch

path = "research/gcn/upper_body_temporal_dataset.pt"
dataset = torch.load(path, map_location="cpu", weights_only=False)

print("Jumlah graph:", len(dataset))
graph = dataset[0]

print("\nAtribut graph pertama:")
print(graph)

print("\nMetadata dan shape:")
for key, value in graph:
    if isinstance(value, torch.Tensor):
        print(f"{key}: shape={tuple(value.shape)}, dtype={value.dtype}")
    else:
        print(f"{key}: {value}")

print("\nMetadata seluruh video:")
videos = {}
for i, graph in enumerate(dataset):
    video = getattr(graph, "video", None)
    start_frame = getattr(graph, "start_frame", None)
    videos.setdefault(str(video), []).append(start_frame)

for video, starts in videos.items():
    print(f"{video}: jumlah={len(starts)}, contoh start_frame={starts[:5]}")
