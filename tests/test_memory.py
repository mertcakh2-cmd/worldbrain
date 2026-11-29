import tempfile
import unittest
from pathlib import Path

from brain.memory import Memory


class MemoryTest(unittest.TestCase):
    def test_search_save_and_duplicates(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.jsonl"
            m = Memory(path)
            self.assertEqual(m.search("anything"), [])
            m.add("Moon", "The Moon orbits the Earth.")
            m.add("Python", "Python is a programming language.")
            self.assertEqual(m.add("Moon", "The Moon orbits the Earth."), 0)
            self.assertEqual(m.search("programming language")[0][1]["title"], "Python")
            self.assertEqual(Memory(path).search("what orbits earth")[0][1]["title"], "Moon")
            self.assertEqual(m.search("zebra"), [])


if __name__ == "__main__":
    unittest.main()
