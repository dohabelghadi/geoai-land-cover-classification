import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from verify_results import verify, metrics

class RepositoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = verify()
    def test_archived_metrics(self):
        self.assertEqual(self.audit["experiments"],17)
        self.assertEqual(self.audit["prediction_rows"],86535)
        self.assertEqual(self.audit["tiles"],27000)
    def test_map_is_agreement_not_accuracy(self):
        self.assertEqual(self.audit["casablanca"]["matched"],9)
        self.assertEqual(self.audit["casablanca"]["valid_tiles"],247)
        self.assertEqual(self.audit["casablanca"]["model"],"ResNet50")
    def test_reader_equivalence(self):
        self.assertTrue(self.audit["reader_predictions_byte_identical"])
    def test_metrics_macro(self):
        m,p=metrics(["a","a","b"],["a","b","b"],["a","b"])
        self.assertAlmostEqual(m["accuracy"],2/3)
        self.assertAlmostEqual(m["f1"],2/3)
        self.assertEqual(p["a"]["support"],2)
    def test_notebook_code_compile(self):
        for file in (ROOT/"notebooks").glob("*.ipynb"):
            with self.subTest(notebook=file.name):
                notebook=json.loads(file.read_text())
                self.assertEqual(len(notebook["cells"]),39)
                for i,c in enumerate(notebook["cells"]):
                    if c["cell_type"]=="code":
                        compile("".join(c["source"]),f"{file.name}:{i}","exec")
    def test_clean_notebook(self):
        n=json.loads((ROOT/"notebooks/GeoAI_Reproduce.ipynb").read_text())
        self.assertIn("MODE = 'QUICK'","".join(n["cells"][1]["source"]))
        for c in n["cells"]:
            if c["cell_type"]=="code":
                self.assertEqual(c["outputs"],[])
                self.assertIsNone(c["execution_count"])

if __name__=="__main__":
    unittest.main()
