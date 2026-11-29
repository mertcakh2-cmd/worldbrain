"""Train the GPT on the knowledge in memory:  python train.py --steps 5000"""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from brain.memory import Memory
from brain.model import GPT, Config

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=5000)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--resume", action="store_true")
a = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
text = "\n".join(d["text"] for d in Memory().docs)
data = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64)

config, state = Config(), None
ckpt = Path("checkpoints/model.pt")
if a.resume and ckpt.exists():
    state = torch.load(ckpt, map_location=device, weights_only=True)
    config = Config(**state["config"])

split = int(len(data) * 0.9)
train_data, val_data = data[:split], data[split:]
if len(val_data) <= config.block_size + 1:
    raise SystemExit("Not enough data. Run: python learn.py --file topics.txt")


def batch(source):
    starts = np.random.randint(0, len(source) - config.block_size - 1, a.batch)
    x = np.stack([source[s:s + config.block_size] for s in starts])
    y = np.stack([source[s + 1:s + config.block_size + 1] for s in starts])
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


model = GPT(config).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1)
if state:
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])

print(f"device={device} params={sum(p.numel() for p in model.parameters()):,}")
ckpt.parent.mkdir(exist_ok=True)
for step in range(1, a.steps + 1):
    model.train()
    _, loss = model(*batch(train_data))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    if step % 100 == 0 or step == a.steps:
        model.eval()
        with torch.no_grad():
            val = np.mean([model(*batch(val_data))[1].item() for _ in range(10)])
        print(f"step {step} train {loss.item():.3f} val {val:.3f}")
        torch.save({"config": asdict(config), "model": model.state_dict(),
                    "optimizer": optimizer.state_dict()}, ckpt)
