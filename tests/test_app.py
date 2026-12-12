from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class MedicineAppTests(unittest.TestCase):
    @patch(
        "graph.ThreadedMedicineRunner.invoke",
        return_value={
            "user_query": "Paracetamol",
            "resolved": {"rxcui": "161", "canonical_name": "acetaminophen"},
            "findings": [],
            "final_report": "# Medicine review: Paracetamol",
        },
    )
    def test_search_form_submits_and_shows_report_download(self, mock_invoke):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run()

        self.assertFalse(app.exception)
        self.assertEqual(len(app.multiselect), 0)
        self.assertEqual(app.text_input[0].label, "Medicine or active ingredient")
        self.assertFalse(app.form_submit_button[0].proto.disabled)

        app.text_input[0].set_value("Paracetamol")
        app.form_submit_button[0].click().run()

        mock_invoke.assert_called_once_with(
            {"user_query": "Paracetamol", "retry_count": 0}
        )
        self.assertEqual(len(app.download_button), 1)
        self.assertTrue(
            any("AI/automated informational summary" in caption.value for caption in app.caption)
        )


if __name__ == "__main__":
    unittest.main()
