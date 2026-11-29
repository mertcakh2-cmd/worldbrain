"""Knowledge memory: BM25 search written in NumPy."""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

STOP = set("a an and are as at be by did do does for from how in is it of on or "
           "that the this to was were what when where which who why with me tell about".split())


def tokenize(text):
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOP]


def chunk(text, size=120):
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


class Memory:
    def __init__(self, path="data/memory.jsonl"):
        self.path = Path(path)
        self.docs = []
        if self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                self.docs = [json.loads(line) for line in f if line.strip()]
        self.seen = {d["text"] for d in self.docs}
        self._dirty = True

    def add(self, title, text, url=""):
        new = []
        for part in chunk(text):
            if part not in self.seen:
                self.seen.add(part)
                new.append({"title": title, "text": part, "url": url})
        if new:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                for d in new:
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
            self.docs.extend(new)
            self._dirty = True
        return len(new)

    def _build(self):
        self.counts = [Counter(tokenize(d["title"] + " " + d["text"])) for d in self.docs]
        self.lengths = np.array([sum(c.values()) for c in self.counts], dtype=np.float32)
        self.index = {}
        for i, counts in enumerate(self.counts):
            for word, n in counts.items():
                self.index.setdefault(word, []).append((i, n))
        self._dirty = False

    def search(self, query, k=3, k1=1.5, b=0.75):
        if not self.docs:
            return []
        if self._dirty:
            self._build()
        n = len(self.docs)
        scores = np.zeros(n, dtype=np.float32)
        norm = k1 * (1 - b + b * self.lengths / max(float(self.lengths.mean()), 1.0))
        for word in set(tokenize(query)):
            postings = self.index.get(word)
            if not postings:
                continue
            ids, tf = map(np.array, zip(*postings))
            idf = np.log(1 + (n - len(ids) + 0.5) / (len(ids) + 0.5))
            scores[ids] += idf * tf * (k1 + 1) / (tf + norm[ids])
        best = np.argsort(-scores, kind="stable")[:k]
        return [(float(scores[i]), self.docs[i]) for i in best if scores[i] > 0]
