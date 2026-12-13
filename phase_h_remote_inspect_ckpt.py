import torch

p = "/content/drive/MyDrive/RoboWorld/checkpoints/head_b_qwen7b_frf/head_b.pt"
c = torch.load(p, map_location="cpu", weights_only=False)
print("keys", sorted(c.keys()))
for k in (
    "model_name",
    "hidden_size",
    "num_queries",
    "head_hidden_dim",
    "head_blocks",
    "head_dropout",
    "image_size",
    "lora_adapter",
):
    print(k, c.get(k))
print("lora_config", c.get("lora_config"))
print("lora tensors", len(c.get("lora_state_dict") or {}))
print("head tensors", len(c.get("head_state_dict") or {}))
