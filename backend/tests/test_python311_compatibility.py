import re
import unittest
from pathlib import Path


RECOMMENDER_PATH = Path(__file__).resolve().parents[1] / "recommender.py"


class Python311CompatibilityTests(unittest.TestCase):
    def test_recommender_avoids_multiline_fstring_expressions(self):
        source = RECOMMENDER_PATH.read_text(encoding="utf-8")
        self.assertNotRegex(source, r'f"[^"\n]*\{\s*\n')


if __name__ == "__main__":
    unittest.main()