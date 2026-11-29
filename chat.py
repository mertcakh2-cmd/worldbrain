"""Talk to the AI:  python chat.py"""
import argparse
from pathlib import Path

from brain import wiki
from brain.memory import Memory


def load_gpt(path="checkpoints/model.pt"):
    if not Path(path).exists():
        return None
    import torch
    from brain.model import GPT, Config
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(Config(**state["config"]))
    model.load_state_dict(state["model"])

    def write(prompt):
        ids = torch.tensor([list(prompt.encode("utf-8"))])
        out = model.generate(ids)[0, ids.size(1):].tolist()
        return bytes(out).decode("utf-8", errors="ignore")

    return write


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lang", default="en")
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    memory, gpt = Memory(), load_gpt()
    print("WorldBrain ready. Commands: /dream <text>, /quit")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q == "/quit":
            break
        if not q:
            continue
        if q.startswith("/dream "):
            print("GPT:", gpt(q[7:]) if gpt else "No model yet. Run train.py first.")
            continue
        if not a.offline:
            try:
                wiki.learn(memory, q, a.lang, limit=2)
            except OSError as e:
                print(f"(offline, using saved memory: {e})")
        hits = memory.search(q, k=2)
        if not hits:
            print("Brain: I don't know that yet.")
            continue
        for _, doc in hits:
            print(f"\nBrain [{doc['title']}]: {doc['text']}\n  Source: {doc['url']}")


if __name__ == "__main__":
    main()
