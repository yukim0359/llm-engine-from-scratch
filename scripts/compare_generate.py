import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "models/tinyllama"
prompt = "The capital of Japan is"

tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(
    path,
    dtype=torch.float32,
    attn_implementation="eager",
).cuda().eval()

inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=64,
        do_sample=False,
        use_cache=False,
        pad_token_id=tokenizer.eos_token_id,
    )

print(output.tolist())
print(tokenizer.decode(output[0], skip_special_tokens=True))
