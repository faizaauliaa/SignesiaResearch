import torch

paths = [
    ("GCN baseline", "research/gcn/upper_body_lovo/fold_1_best.pt"),
    ("GCN + GRU", "research/gcn/upper_body_gcn_gru_lovo/fold_1_best.pt"),
]

for name, path in paths:
    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    print("Checkpoint keys:")
    for key, value in checkpoint.items():
        if isinstance(value, dict):
            print(f"  {key}: dictionary, {len(value)} entries")
        else:
            print(f"  {key}: {value}")

    state = checkpoint.get("model_state_dict", checkpoint)
    print("\nModel parameter shapes:")
    for key, value in state.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {tuple(value.shape)}")
