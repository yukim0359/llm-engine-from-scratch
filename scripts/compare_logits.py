import numpy as np
import torch
from transformers import AutoModelForCausalLM

torch.set_float32_matmul_precision("highest")

model = AutoModelForCausalLM.from_pretrained(
    "models/tinyllama",
    dtype=torch.float32,
    attn_implementation="eager",
).cuda().eval()

ids = torch.tensor([[1, 100, 200, 300]], device="cuda")
pos = torch.arange(ids.shape[1], device="cuda").unsqueeze(0)

with torch.inference_mode():
    logits = model(
        input_ids=ids,
        position_ids=pos,
        use_cache=False,
    ).logits

ref = logits.float().cpu().numpy().astype(np.float64)
actual = np.fromfile("logits.bin", dtype=np.float32).reshape(ref.shape).astype(np.float64)

assert np.isfinite(actual).all()
assert np.isfinite(ref).all()

diff = actual - ref
print("Max error:", np.abs(diff).max())
print("MAE:", np.abs(diff).mean())
print("RMSE:", np.sqrt(np.mean(diff**2)))

cos = np.sum(actual * ref, axis=-1) / (
    np.linalg.norm(actual, axis=-1) * np.linalg.norm(ref, axis=-1)
)
print("Cosine similarity:", cos)
print("Actual argmax:", actual.argmax(axis=-1))
print("Reference argmax:", ref.argmax(axis=-1))
print("Actual top10:", np.argsort(-actual[0, -1])[:10])
print("Reference top10:", np.argsort(-ref[0, -1])[:10])
