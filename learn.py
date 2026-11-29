"""Download Wikipedia knowledge:  python learn.py "Black hole" "Istanbul" """
import argparse

from brain import wiki
from brain.memory import Memory

p = argparse.ArgumentParser()
p.add_argument("topics", nargs="*", help="topics to learn")
p.add_argument("--file", help="text file with one topic per line")
p.add_argument("--lang", default="en", help="en, tr, de ...")
p.add_argument("--limit", type=int, default=3, help="articles per topic")
a = p.parse_args()

topics = list(a.topics)
if a.file:
    with open(a.file, encoding="utf-8") as f:
        topics += [line.strip() for line in f if line.strip()]
if not topics:
    p.error("give at least one topic or --file")

memory = Memory()
for topic in topics:
    try:
        print(f"{topic}: +{wiki.learn(memory, topic, a.lang, a.limit)} chunks")
    except OSError as e:
        print(f"{topic}: failed ({e})")
print(f"Memory now has {len(memory.docs)} chunks")
