import unittest
from unittest.mock import patch

from src import build_documents


class ReportNumbersTest(unittest.TestCase):
    def test_test_metrics_flow_into_all_sections(self):
        read_json = build_documents.tables.read_json

        def changed(name):
            data = read_json(name)
            if name == "test_metrics.json":
                data["pr_auc"] = 0.1234
                data["roc_auc"] = 0.5678
            return data

        with patch.object(build_documents.tables, "read_json", side_effect=changed):
            documents = build_documents.markdown_documents()

        for text in documents.values():
            self.assertIn("0.1234", text)
            self.assertIn("0.5678", text)


if __name__ == "__main__":
    unittest.main()
