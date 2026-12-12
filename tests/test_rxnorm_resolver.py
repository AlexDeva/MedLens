import unittest
from unittest.mock import Mock, patch

import httpx

from graph import (
    DOWNLOAD_DISCLAIMER,
    ThreadedMedicineRunner,
    build_download_report,
    synthesize_report,
)
from tools import (
    query_clinical_trials,
    query_dailymed_labels,
    query_us_openfda,
    resolve_rxnorm_drug,
)


class ResolveRxNormDrugTests(unittest.TestCase):
    @patch("tools.cache_set")
    @patch("tools.cache_get", return_value=None)
    @patch("tools.httpx.Client")
    def test_resolves_canonical_name_and_synonyms(
        self, mock_client, mock_cache_get, mock_cache_set
    ):
        client = mock_client.return_value.__enter__.return_value
        client.get.side_effect = [
            Mock(json=Mock(return_value={"idGroup": {"rxnormId": ["161"]}})),
            Mock(json=Mock(return_value={"properties": {"name": "acetaminophen"}})),
            Mock(
                json=Mock(
                    return_value={
                        "relatedGroup": {
                            "conceptGroup": [
                                {
                                    "tty": "IN",
                                    "conceptProperties": [{"name": "acetaminophen"}],
                                },
                                {
                                    "tty": "BN",
                                    "conceptProperties": [{"name": "Tylenol"}],
                                },
                            ]
                        }
                    }
                )
            ),
        ]

        result = resolve_rxnorm_drug.invoke({"drug_name": "Paracetamol"})

        mock_cache_get.assert_called_once()
        mock_cache_set.assert_called_once()
        self.assertEqual(client.get.call_args_list[2].kwargs["params"]["tty"], "IN PIN BN")
        self.assertEqual(result["rxcui"], "161")
        self.assertEqual(result["canonical_name"], "acetaminophen")
        self.assertEqual(result["synonyms"], ["acetaminophen", "Tylenol"])

    @patch("tools.cache_get", return_value=None)
    @patch("tools.httpx.Client")
    def test_reports_lookup_errors(self, mock_client, mock_cache_get):
        client = mock_client.return_value.__enter__.return_value
        client.get.side_effect = httpx.ConnectError("connection refused")

        result = resolve_rxnorm_drug.invoke({"drug_name": "Unavailable medicine"})

        mock_cache_get.assert_called_once()
        self.assertEqual(result["rxcui"], None)
        self.assertIn("connection refused", result["error"])


class QueryUsOpenFdaTests(unittest.TestCase):
    @patch("tools.httpx.Client")
    def test_uses_encoded_or_operator_to_find_records(self, mock_client):
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "results": [
                {
                    "openfda": {
                        "brand_name": ["Tylenol"],
                        "generic_name": ["acetaminophen"],
                        "route": ["ORAL"],
                    },
                    "indications_and_usage": ["Pain relief"],
                    "warnings": ["Read the label"],
                    "adverse_reactions": ["Nausea"],
                    "contraindications": ["Do not use with a known allergy."],
                }
            ]
        }
        client = mock_client.return_value.__enter__.return_value
        client.get.return_value = response

        result = query_us_openfda.invoke({"term": "acetaminophen"})

        search = client.get.call_args.kwargs["params"]["search"]
        self.assertIn(" OR ", search)
        self.assertNotIn("+OR+", search)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["records"][0]["brand_name"], ["Tylenol"])
        self.assertEqual(result["records"][0]["adverse_reactions"], "Nausea")
        self.assertIn("api.fda.gov/drug/label.json?search=", result["records"][0]["source_url"])

    @patch("tools.httpx.Client")
    def test_discards_label_records_for_a_different_medicine(self, mock_client):
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "results": [
                {
                    "openfda": {
                        "brand_name": ["Aspirin"],
                        "generic_name": ["acetylsalicylic acid"],
                    }
                }
            ]
        }
        mock_client.return_value.__enter__.return_value.get.return_value = response

        result = query_us_openfda.invoke({"term": "acetaminophen"})

        self.assertEqual(result["status"], "not_found")
        self.assertEqual(result["records"], [])

    @patch("tools.httpx.Client")
    def test_discards_combination_product_when_searching_for_single_ingredient(self, mock_client):
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "results": [
                {
                    "openfda": {
                        "brand_name": ["Entresto"],
                        "generic_name": ["sacubitril and valsartan"],
                    },
                    "warnings": ["Combination product warning."],
                }
            ]
        }
        mock_client.return_value.__enter__.return_value.get.return_value = response

        result = query_us_openfda.invoke({"term": "valsartan"})

        self.assertEqual(result["status"], "not_found")
        self.assertEqual(result["records"], [])

    @patch("tools.httpx.Client")
    def test_discards_slash_separated_combination_for_single_ingredient(self, mock_client):
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "results": [
                {
                    "openfda": {
                        "brand_name": ["NOVO-VALSARTAN/HCTZ"],
                        "generic_name": ["valsartan/hydrochlorothiazide"],
                    }
                },
                {
                    "openfda": {
                        "brand_name": ["PMS-VALSARTAN-HCTZ"],
                        "generic_name": ["valsartan hydrochlorothiazide"],
                    }
                },
            ]
        }
        mock_client.return_value.__enter__.return_value.get.return_value = response

        result = query_us_openfda.invoke({"term": "valsartan"})

        self.assertEqual(result["status"], "not_found")
        self.assertEqual(result["records"], [])


class SupplementalSourceTests(unittest.TestCase):
    @patch("tools.httpx.Client")
    def test_dailymed_extracts_label_sections_for_unmatched_brand(self, mock_client):
        client = mock_client.return_value.__enter__.return_value
        listing = Mock()
        listing.json.return_value = {
            "data": [
                {
                    "setid": "115d0b4f-6f0f-79a9-e063-6394a90ab18a",
                    "title": "AMLONG TABLET",
                    "published_date": "Dec 10, 2026",
                }
            ]
        }
        label = Mock()
        label.content = b"""<document xmlns="urn:hl7-org:v3"><component><structuredBody>
            <component><manufacturedProduct><name>Amlong</name></manufacturedProduct></component>
            <component><section><title>Warnings</title><text>Ask a doctor before use.</text></section></component>
            <component><section><title>Adverse Reactions</title><text>Rash may occur.</text></section></component>
        </structuredBody></component></document>"""
        client.get.side_effect = [listing, label]

        result = query_dailymed_labels.invoke({"term": "Amlong"})

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["records"][0]["warnings"], "Warnings Ask a doctor before use.")
        self.assertEqual(result["records"][0]["adverse_reactions"], "Adverse Reactions Rash may occur.")
        self.assertTrue(result["records"][0]["label_url"].startswith("https://dailymed.nlm.nih.gov/"))

    @patch("tools.httpx.Client")
    def test_dailymed_rejects_a_close_but_nonmatching_product(self, mock_client):
        client = mock_client.return_value.__enter__.return_value
        listing = Mock()
        listing.json.return_value = {
            "data": [
                {
                    "setid": "115d0b4f-6f0f-79a9-e063-6394a90ab18a",
                    "title": "AMLODIPINE TABLET",
                    "published_date": "Dec 10, 2026",
                }
            ]
        }
        label = Mock()
        label.content = b"""<document xmlns="urn:hl7-org:v3"><component><structuredBody>
            <component><manufacturedProduct><name>Amlodipine</name></manufacturedProduct></component>
        </structuredBody></component></document>"""
        client.get.side_effect = [listing, label]

        result = query_dailymed_labels.invoke({"term": "Amlong"})

        self.assertEqual(result["status"], "not_found")
        self.assertEqual(result["records"], [])

    @patch("tools.httpx.Client")
    def test_dailymed_rejects_combination_label_for_single_ingredient_query(self, mock_client):
        client = mock_client.return_value.__enter__.return_value
        listing = Mock()
        listing.json.return_value = {
            "data": [
                {
                    "setid": "115d0b4f-6f0f-79a9-e063-6394a90ab18a",
                    "title": "SACUBITRIL AND VALSARTAN TABLET",
                    "published_date": "Dec 10, 2026",
                }
            ]
        }
        label = Mock()
        label.content = b"""<document xmlns="urn:hl7-org:v3"><component><structuredBody>
            <component><manufacturedProduct><name>Valsartan</name></manufacturedProduct></component>
        </structuredBody></component></document>"""
        client.get.side_effect = [listing, label]

        result = query_dailymed_labels.invoke({"term": "valsartan"})

        self.assertEqual(result["status"], "not_found")
        self.assertEqual(result["records"], [])

    @patch("tools.httpx.Client")
    def test_clinical_trials_returns_registry_facts_not_conclusions(self, mock_client):
        response = Mock()
        response.json.return_value = {
            "studies": [
                {
                    "protocolSection": {
                        "identificationModule": {
                            "nctId": "NCT01234567",
                            "briefTitle": "Paracetamol study",
                        },
                        "armsInterventionsModule": {
                            "interventions": [
                                {"name": "Paracetamol", "otherNames": ["Acetaminophen"]}
                            ]
                        },
                        "statusModule": {
                            "overallStatus": "RECRUITING",
                            "studyFirstPostDateStruct": {"date": "2026-01-02"},
                            "studyUpdatePostDateStruct": {"date": "2026-02-03"},
                        },
                        "designModule": {"studyType": "INTERVENTIONAL", "phases": ["PHASE2"]},
                    }
                },
                {
                    "protocolSection": {
                        "identificationModule": {
                            "nctId": "NCT01234568",
                            "briefTitle": "Pain treatment study",
                        },
                        "armsInterventionsModule": {
                            "interventions": [
                                {
                                    "name": "Standard care",
                                    "description": "May include Paracetamol when required.",
                                }
                            ]
                        },
                        "statusModule": {"overallStatus": "COMPLETED"},
                        "designModule": {"studyType": "INTERVENTIONAL", "phases": []},
                    }
                }
            ]
        }
        mock_client.return_value.__enter__.return_value.get.return_value = response

        result = query_clinical_trials.invoke({"term": "Paracetamol"})

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["records"][0]["nct_id"], "NCT01234567")
        self.assertEqual(result["records"][0]["status"], "RECRUITING")
        self.assertEqual(result["records"][0]["first_posted"], "2026-01-02")
        self.assertEqual(len(result["records"]), 1)


class SynthesizeReportTests(unittest.TestCase):
    def test_summary_merges_sources_and_suppresses_regional_breakdown(self):
        report = synthesize_report(
            "Paracetamol",
            {"canonical_name": "acetaminophen"},
            [
                {
                    "region": "US",
                    "source": "openFDA",
                    "status": "ok",
                    "endpoint": "https://api.fda.gov/drug/label.json",
                    "records": [
                        {
                            "generic_name": ["acetaminophen"],
                            "route": ["ORAL"],
                            "warnings": ["Read the label."],
                        }
                    ],
                },
                {
                    "region": "CA",
                    "source": "Health Canada DPD",
                    "status": "ok",
                    "endpoint": "https://health-products.canada.ca/api/drug/drugproduct/",
                    "records": [{"din": "12345678", "brand_name": "Example"}],
                },
            ],
        )

        self.assertIn("Warnings / precautions", report)
        self.assertIn("Read the label.", report)
        self.assertIn("Names found", report)
        self.assertNotIn("### US", report)
        self.assertNotIn("### CA", report)
        self.assertNotIn("no matches returned", report)

    def test_summary_cites_safety_details_and_recent_trial_records(self):
        report = synthesize_report(
            "Paracetamol",
            {"canonical_name": "acetaminophen"},
            [
                {
                    "region": "US",
                    "source": "openFDA",
                    "status": "ok",
                    "endpoint": "https://api.fda.gov/drug/label.json",
                    "fetched_at": "2026-01-02T03:04:05+00:00",
                    "records": [
                        {
                            "adverse_reactions": "Nausea.",
                            "warnings": "Read the full label.",
                            "contraindications": "Known allergy.",
                            "source_url": (
                                "https://api.fda.gov/drug/label.json?search=acetaminophen"
                            ),
                        }
                    ],
                },
                {
                    "region": "Global",
                    "source": "ClinicalTrials.gov",
                    "status": "ok",
                    "endpoint": "https://clinicaltrials.gov/api/v2/studies",
                    "records": [
                        {
                            "nct_id": "NCT01234567",
                            "title": "Paracetamol study",
                            "status": "RECRUITING",
                            "first_posted": "2026-01-02",
                            "study_url": "https://clinicaltrials.gov/study/NCT01234567",
                        }
                    ],
                },
                {
                    "region": "CA",
                    "source": "Untrusted host",
                    "status": "ok",
                    "endpoint": "https://malicious.example/drug",
                    "records": [],
                },
            ],
        )

        self.assertIn("Reported side effects:", report)
        self.assertIn("Nausea.", report)
        self.assertIn("(Sources: [openFDA]", report)
        self.assertIn("[openFDA](https://api.fda.gov/drug/label.json?search=acetaminophen)", report)
        self.assertIn("NCT01234567", report)
        self.assertIn("not proof of benefit or harm", report)
        self.assertNotIn("https://malicious.example", report)

    def test_unmatched_medicine_shows_no_details_or_external_references(self):
        report = synthesize_report(
            "Valzaar",
            {"canonical_name": None, "rxcui": None},
            [
                {
                    "region": "US",
                    "source": "openFDA",
                    "status": "not_found",
                    "endpoint": "https://api.fda.gov/drug/label.json",
                    "records": [],
                },
                {
                    "region": "Supplemental",
                    "source": "NIH DailyMed",
                    "status": "not_found",
                    "endpoint": "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json",
                    "records": [],
                },
            ],
        )

        self.assertIn("No clinical details or external search references are shown", report)
        self.assertIn("Please enter the correct medicine/drug name", report)
        self.assertNotIn("no matches returned", report)
        self.assertNotIn("Not reported in these records", report)
        self.assertNotIn("https://www.drugs.com", report)
        self.assertNotIn("https://www.doximity.com", report)
        self.assertNotIn("https://reference.medscape.com", report)

    def test_invalid_queries_prompt_for_medicine_without_reference_links(self):
        for query in ("pqrxyz", "what is the weather today"):
            with self.subTest(query=query):
                report = synthesize_report(
                    query,
                    {"canonical_name": None, "rxcui": None},
                    [],
                )

                self.assertIn("Please enter the correct medicine/drug name", report)
                self.assertNotIn("https://www.drugs.com", report)
                self.assertNotIn("https://www.doximity.com", report)
                self.assertNotIn("https://reference.medscape.com", report)

    def test_download_report_always_includes_medical_disclaimer(self):
        downloaded = build_download_report("# Medicine review")

        self.assertIn("# Medicine review", downloaded)
        self.assertIn("## Important medical disclaimer", downloaded)
        self.assertIn(DOWNLOAD_DISCLAIMER, downloaded)


class MedicineRunnerSupplementTests(unittest.TestCase):
    @patch("graph.run_clinical_trials_lookup")
    @patch("graph.run_dailymed_lookup")
    @patch("graph.run_region_queries", return_value=[])
    @patch("graph.run_rxnorm_lookup")
    def test_unverified_valzaar_returns_prompt_not_medicine_facts_or_references(
        self, resolve, run_regions, dailymed, trials
    ):
        resolve.return_value = {
            "query": "Valzaar",
            "rxcui": None,
            "canonical_name": None,
            "synonyms": [],
        }
        dailymed.return_value = {
            "region": "Supplemental",
            "source": "NIH DailyMed (FDA Structured Product Labels)",
            "status": "not_found",
            "endpoint": "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json",
            "records": [],
        }
        trials.return_value = {
            "region": "Global",
            "source": "ClinicalTrials.gov",
            "status": "not_found",
            "endpoint": "https://clinicaltrials.gov/api/v2/studies",
            "records": [],
        }

        result = ThreadedMedicineRunner().invoke({"user_query": "Valzaar"})

        self.assertEqual(result["findings"], [])
        self.assertIn("Please enter the correct medicine/drug name", result["final_report"])
        self.assertNotIn("drugs.com", result["final_report"])
        self.assertNotIn("doximity.com", result["final_report"])
        self.assertNotIn("medscape.com", result["final_report"])
        self.assertNotIn("Lookup status", result["final_report"])
        self.assertNotIn("Not reported in these records", result["final_report"])

    @patch("graph.run_clinical_trials_lookup")
    @patch("graph.run_dailymed_lookup")
    @patch("graph.run_region_queries")
    @patch("graph.run_rxnorm_lookup")
    def test_unmatched_brand_uses_dailymed_and_trials(
        self, resolve, run_regions, dailymed, trials
    ):
        resolve.return_value = {
            "query": "Amlong",
            "rxcui": None,
            "canonical_name": None,
            "synonyms": [],
        }
        run_regions.side_effect = lambda regions, term: [
            {
                "region": region,
                "source": "registry",
                "status": "not_found",
                "endpoint": "https://api.fda.gov/drug/label.json",
                "records": [],
            }
            for region in regions
        ]
        dailymed.return_value = {
            "region": "Supplemental",
            "source": "NIH DailyMed (FDA Structured Product Labels)",
            "status": "ok",
            "endpoint": "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json",
            "records": [
                {
                    "warnings": "Check the full label.",
                    "label_url": (
                        "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid="
                        "115d0b4f-6f0f-79a9-e063-6394a90ab18a"
                    ),
                }
            ],
        }
        trials.return_value = {
            "region": "Global",
            "source": "ClinicalTrials.gov",
            "status": "not_found",
            "endpoint": "https://clinicaltrials.gov/api/v2/studies",
            "records": [],
        }

        result = ThreadedMedicineRunner().invoke({"user_query": "Amlong"})

        dailymed.assert_called_once_with("Amlong")
        trials.assert_called_once_with("Amlong")
        self.assertIn("NIH DailyMed", result["final_report"])
        self.assertNotIn("no matching trial records", result["final_report"])

    @patch("graph.run_clinical_trials_lookup")
    @patch("graph.run_dailymed_lookup")
    @patch("graph.run_region_queries")
    @patch("graph.run_rxnorm_lookup")
    def test_paracetamol_label_match_also_checks_daily_med_and_trials(
        self, resolve, run_regions, dailymed, trials
    ):
        resolve.return_value = {
            "query": "Paracetamol",
            "rxcui": "161",
            "canonical_name": "acetaminophen",
            "synonyms": [],
        }
        run_regions.return_value = [
            {
                "region": "US",
                "source": "openFDA",
                "status": "ok",
                "endpoint": "https://api.fda.gov/drug/label.json",
                "records": [{"adverse_reactions": "Nausea."}],
            }
        ]
        dailymed.return_value = {
            "region": "Supplemental",
            "source": "NIH DailyMed (FDA Structured Product Labels)",
            "status": "not_found",
            "endpoint": "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json",
            "records": [],
        }
        trials.return_value = {
            "region": "Global",
            "source": "ClinicalTrials.gov",
            "status": "not_found",
            "endpoint": "https://clinicaltrials.gov/api/v2/studies",
            "records": [],
        }

        result = ThreadedMedicineRunner().invoke({"user_query": "Paracetamol"})

        dailymed.assert_called_once_with("acetaminophen")
        trials.assert_called_once_with("acetaminophen")
        self.assertIn("Reported side effects:", result["final_report"])


if __name__ == "__main__":
    unittest.main()
