# WorldBrain 🧠

A Python AI built with **NumPy** and **PyTorch**.

| Part | File | What it does |
|---|---|---|
| Knowledge | `brain/wiki.py` | Reads Wikipedia live through its official API |
| Memory | `brain/memory.py` | Saves knowledge and searches it (BM25 in NumPy) |
| Neural net | `brain/model.py` | Small GPT transformer in PyTorch |

## Setup
```bash
pip install -r requirements.txt
```

## Use
```bash
python learn.py --file topics.txt        # learn starter topics
python learn.py "Yapay zeka" --lang tr   # any Wikipedia language
python chat.py                           # ask questions
python train.py --steps 5000             # train the GPT (GPU recommended)
python train.py --steps 5000 --resume    # continue training
python -m unittest discover -s tests     # test the memory
```

## How it works
Normal questions are answered by **showing the best matching Wikipedia passages with sources**.
The GPT is separate: `/dream <text>` makes it continue your text.

## Limits
- It does not contain all of Wikipedia or Google. It collects Wikipedia articles as you use it. Google is not connected.
- It quotes passages. It does not reason or write its own answers like large chatbots.
- The GPT starts with no knowledge. Trained on little data, it writes mostly imperfect text.
- For all of Wikipedia, use the official dumps (https://dumps.wikimedia.org). This code needs a disk-based index and data loader for data that large.

## Data license
Wikipedia text is licensed CC BY-SA. Keep the source links and credit if you share the data.
