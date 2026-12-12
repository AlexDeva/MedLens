from datetime import datetime, timezone
import re
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import urlencode
import httpx
from langchain_core.tools import tool
from registry_store import cache_get, cache_set, get_conn, init_db, make_key

init_db()
HEADERS = {"User-Agent": "GlobalMedicineAnalyzer/1.0"}
DAILYMED_BASE = "https://dailymed.nlm.nih.gov/dailymed/services/v2"
CLINICAL_TRIALS_ENDPOINT = "https://clinicaltrials.gov/api/v2/studies"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _contains_exact_term(term: str, candidates: list[str]) -> bool:
    normalized_term = " ".join(re.sub(r"[^a-z0-9]+", " ", term.lower()).split())
    if not normalized_term:
        return False
    combination_markers = {
        "and",
        "with",
        "plus",
        "hctz",
        "hydrochlorothiazide",
    }
    query_is_combination = bool(re.search(r"[/+]", term)) or bool(
        combination_markers.intersection(normalized_term.split())
    )
    term_words = set(normalized_term.split())
    for candidate in candidates:
        normalized_candidate = " ".join(
            re.sub(r"[^a-z0-9]+", " ", candidate.lower()).split()
        )
        candidate_words = set(normalized_candidate.split())
        if (
            (
                candidate_words.intersection(combination_markers)
                or re.search(r"[/+]", candidate)
            )
            and not query_is_combination
        ):
            continue
        if f" {normalized_term} " in f" {normalized_candidate} ":
            return True
    return False


@tool
def resolve_rxnorm_drug(drug_name: str) -> dict[str, Any]:
    """Resolve a drug name to RxNorm RxCUI, canonical generic name, and synonyms."""
    key = make_key("rxnorm", drug_name)
    if cached := cache_get(key):
        return cached

    base = "https://rxnav.nlm.nih.gov/REST"
    try:
        with httpx.Client(timeout=15.0, headers=HEADERS) as client:
            r = client.get(f"{base}/rxcui.json", params={"name": drug_name}).json()
            ids = r.get("idGroup", {}).get("rxnormId") or []
            if not ids:
                approx = client.get(
                    f"{base}/approximateTerm.json",
                    params={"term": drug_name, "maxEntries": 3},
                ).json()
                ids = [
                    c["rxcui"]
                    for c in approx.get("approximateGroup", {}).get("candidate", [])
                    if c.get("rxcui")
                    and _contains_exact_term(drug_name, [str(c.get("name") or "")])
                ]

            if not ids:
                res = {"query": drug_name, "rxcui": None, "canonical_name": None, "synonyms": []}
                cache_set(key, res, ttl_hours=168)
                return res

            rxcui = ids[0]
            props = client.get(f"{base}/rxcui/{rxcui}/properties.json").json().get("properties", {})
            rel = client.get(
                f"{base}/rxcui/{rxcui}/related.json", params={"tty": "IN PIN BN"}
            ).json()
            synonyms: list[str] = []
            for grp in rel.get("relatedGroup", {}).get("conceptGroup", []):
                for cp in grp.get("conceptProperties", []) or []:
                    if cp.get("name") and cp["name"] not in synonyms:
                        synonyms.append(cp["name"])

            res = {
                "query": drug_name,
                "rxcui": rxcui,
                "canonical_name": props.get("name") or drug_name,
                "synonyms": synonyms[:15],
            }
            cache_set(key, res, ttl_hours=168)
            return res
    except Exception as exc:
        return {
            "query": drug_name,
            "rxcui": None,
            "canonical_name": None,
            "synonyms": [],
            "error": f"{type(exc).__name__}: {exc}",
        }


@tool
def query_us_openfda(term: str) -> dict[str, Any]:
    """Query US openFDA drug labeling API."""
    endpoint = "https://api.fda.gov/drug/label.json"
    safe = term.replace('"', "")
    params = {
        "search": f'(openfda.generic_name:"{safe}" OR openfda.brand_name:"{safe}")',
        "limit": 3,
    }
    source_url = f"{endpoint}?{urlencode(params)}"
    try:
        with httpx.Client(timeout=15.0, headers=HEADERS) as client:
            resp = client.get(endpoint, params=params)
            if resp.status_code == 404:
                return {"region": "US", "source": "openFDA", "status": "not_found", "endpoint": endpoint, "fetched_at": _now_iso(), "records": [], "error": None}
            resp.raise_for_status()
            rows = resp.json().get("results", [])

        records = [
            {
                "brand_name": r.get("openfda", {}).get("brand_name", []),
                "generic_name": r.get("openfda", {}).get("generic_name", []),
                "route": r.get("openfda", {}).get("route", []),
                "indications": (r.get("indications_and_usage") or [""])[0][:450],
                "dosage_and_administration": (r.get("dosage_and_administration") or [""])[0][:450],
                "warnings": (r.get("warnings") or [""])[0][:450],
                "adverse_reactions": (r.get("adverse_reactions") or [""])[0][:450],
                "contraindications": (r.get("contraindications") or [""])[0][:450],
                "drug_interactions": (r.get("drug_interactions") or [""])[0][:450],
                "effective_time": r.get("effective_time"),
                "source_url": source_url,
            }
            for r in rows
            if _contains_exact_term(
                term,
                [
                    *r.get("openfda", {}).get("generic_name", []),
                    *r.get("openfda", {}).get("brand_name", []),
                ],
            )
        ]
        return {"region": "US", "source": "openFDA", "status": "ok" if records else "not_found", "endpoint": endpoint, "fetched_at": _now_iso(), "records": records, "error": None}
    except Exception as exc:
        return {"region": "US", "source": "openFDA", "status": "error", "endpoint": endpoint, "fetched_at": _now_iso(), "records": [], "error": str(exc)}


@tool
def query_dailymed_labels(term: str) -> dict[str, Any]:
    """Search official NIH DailyMed labels as a fallback for unmatched registry terms."""
    endpoint = f"{DAILYMED_BASE}/spls.json"
    try:
        with httpx.Client(timeout=20.0, headers=HEADERS) as client:
            response = client.get(
                endpoint,
                params={"drug_name": term, "pagesize": 3},
            )
            response.raise_for_status()
            items = response.json().get("data", [])

            records: list[dict[str, Any]] = []
            for item in items[:3]:
                set_id = str(item.get("setid", ""))
                if not re.fullmatch(r"[0-9a-fA-F-]{36}", set_id):
                    continue
                label_response = client.get(f"{DAILYMED_BASE}/spls/{set_id}.xml")
                label_response.raise_for_status()
                root = ET.fromstring(label_response.content)
                normalized_query = " ".join(
                    re.sub(r"[^a-z0-9]+", " ", term.lower()).split()
                )
                normalized_title = " ".join(
                    re.sub(r"[^a-z0-9]+", " ", str(item.get("title") or "").lower()).split()
                )
                if (
                    {"and", "with", "plus"}.intersection(normalized_title.split())
                    and not {"and", "with", "plus"}.intersection(normalized_query.split())
                ):
                    continue
                product_names = [str(item.get("title") or "")]
                for product in root.iter("{urn:hl7-org:v3}manufacturedProduct"):
                    product_name = product.find("{urn:hl7-org:v3}name")
                    if product_name is not None:
                        product_names.append(" ".join(product_name.itertext()))
                for generic in root.iter("{urn:hl7-org:v3}genericMedicine"):
                    generic_name = generic.find("{urn:hl7-org:v3}name")
                    if generic_name is not None:
                        product_names.append(" ".join(generic_name.itertext()))
                if not _contains_exact_term(term, product_names):
                    continue

                sections: dict[str, str] = {}
                for section in root.iter("{urn:hl7-org:v3}section"):
                    title_element = section.find("{urn:hl7-org:v3}title")
                    title = " ".join(" ".join(title_element.itertext()).split()) if title_element is not None else ""
                    title_lower = title.lower()
                    field_name = next(
                        (
                            name
                            for marker, name in (
                                ("adverse reaction", "adverse_reactions"),
                                ("side effect", "adverse_reactions"),
                                ("warning", "warnings"),
                                ("contraindication", "contraindications"),
                                ("indication", "indications"),
                                ("dosage", "dosage_and_administration"),
                            )
                            if marker in title_lower
                        ),
                        None,
                    )
                    if field_name and field_name not in sections:
                        section_text = " ".join(" ".join(section.itertext()).split())
                        if section_text:
                            sections[field_name] = section_text[:700]
                records.append(
                    {
                        "label_title": item.get("title"),
                        "published_date": item.get("published_date"),
                        "label_url": (
                            f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={set_id}"
                        ),
                        **sections,
                    }
                )

        return {
            "region": "Supplemental",
            "source": "NIH DailyMed (FDA Structured Product Labels)",
            "status": "ok" if records else "not_found",
            "endpoint": endpoint,
            "fetched_at": _now_iso(),
            "records": records,
            "error": None,
        }
    except Exception as exc:
        return {
            "region": "Supplemental",
            "source": "NIH DailyMed (FDA Structured Product Labels)",
            "status": "error",
            "endpoint": endpoint,
            "fetched_at": _now_iso(),
            "records": [],
            "error": str(exc),
        }


@tool
def query_clinical_trials(term: str) -> dict[str, Any]:
    """Find recent ClinicalTrials.gov records; these entries are not efficacy conclusions."""
    try:
        with httpx.Client(timeout=20.0, headers=HEADERS) as client:
            response = client.get(
                CLINICAL_TRIALS_ENDPOINT,
                params={
                    "query.intr": term,
                    "pageSize": 3,
                    "sort": "StudyFirstPostDate:desc",
                },
            )
            response.raise_for_status()
            studies = response.json().get("studies", [])

        records: list[dict[str, Any]] = []
        for study in studies[:3]:
            protocol = study.get("protocolSection", {})
            identification = protocol.get("identificationModule", {})
            status = protocol.get("statusModule", {})
            design = protocol.get("designModule", {})
            intervention_module = protocol.get("armsInterventionsModule", {})
            interventions = intervention_module.get("interventions", [])
            matched_interventions: list[dict[str, str]] = []
            for intervention in interventions:
                intervention_names = [
                    str(intervention.get("name") or ""),
                    *(str(name) for name in intervention.get("otherNames", [])),
                ]
                if _contains_exact_term(term, intervention_names):
                    matched_interventions.append(
                        {
                            "name": str(intervention.get("name") or "Unnamed intervention"),
                            "match_context": "intervention name",
                        }
                    )
            if not matched_interventions:
                continue
            nct_id = identification.get("nctId")
            if not nct_id or not re.fullmatch(r"NCT\d+", nct_id):
                continue
            records.append(
                {
                    "nct_id": nct_id,
                    "title": identification.get("briefTitle"),
                    "status": status.get("overallStatus"),
                    "study_type": design.get("studyType"),
                    "phases": design.get("phases", []),
                    "interventions": [
                        f"{intervention['name']} ({intervention['match_context']})"
                        for intervention in matched_interventions
                    ],
                    "first_posted": (status.get("studyFirstPostDateStruct") or {}).get("date"),
                    "last_updated": (status.get("studyUpdatePostDateStruct") or {}).get("date"),
                    "study_url": f"https://clinicaltrials.gov/study/{nct_id}",
                }
            )
        return {
            "region": "Global",
            "source": "ClinicalTrials.gov",
            "status": "ok" if records else "not_found",
            "endpoint": CLINICAL_TRIALS_ENDPOINT,
            "fetched_at": _now_iso(),
            "records": records,
            "error": None,
        }
    except Exception as exc:
        return {
            "region": "Global",
            "source": "ClinicalTrials.gov",
            "status": "error",
            "endpoint": CLINICAL_TRIALS_ENDPOINT,
            "fetched_at": _now_iso(),
            "records": [],
            "error": str(exc),
        }


@tool
def query_uk_openprescribing(term: str) -> dict[str, Any]:
    """Query UK NHS OpenPrescribing BNF API."""
    endpoint = "https://openprescribing.net/api/1.0/bnf_code/"
    key = make_key("uk_bnf", term)
    if cached := cache_get(key):
        return cached

    try:
        with httpx.Client(timeout=15.0, headers=HEADERS) as client:
            resp = client.get(endpoint, params={"q": term, "format": "json"})
            resp.raise_for_status()
            items = resp.json() if isinstance(resp.json(), list) else []

        records = [
            {"bnf_id": i.get("id"), "name": i.get("name"), "type": i.get("type")}
            for i in items[:10]
            if _contains_exact_term(term, [str(i.get("name") or "")])
        ]
        res = {
            "region": "UK",
            "source": "NHS OpenPrescribing (BNF)",
            "status": "ok" if records else "not_found",
            "endpoint": endpoint,
            "fetched_at": _now_iso(),
            "records": records,
            "error": None,
        }
        cache_set(key, res, ttl_hours=72)
        return res
    except Exception as exc:
        return {"region": "UK", "source": "NHS OpenPrescribing (BNF)", "status": "error", "endpoint": endpoint, "fetched_at": _now_iso(), "records": [], "error": str(exc)}


@tool
def query_canada_dpd(term: str) -> dict[str, Any]:
    """Query Health Canada Drug Product Database with SQLite caching."""
    endpoint = "https://health-products.canada.ca/api/drug/drugproduct/"
    try:
        catalog = cache_get("ca_dpd_full_catalog")
        if catalog is None:
            with httpx.Client(timeout=30.0, headers=HEADERS) as client:
                resp = client.get(endpoint, params={"lang": "en", "type": "json"})
                resp.raise_for_status()
                catalog = resp.json() if isinstance(resp.json(), list) else []
            cache_set("ca_dpd_full_catalog", catalog, ttl_hours=168)

        matches = [
            {
                "din": p.get("drug_identification_number"),
                "brand_name": p.get("brand_name"),
                "class_name": p.get("class_name"),
            }
            for p in catalog
            if _contains_exact_term(
                term,
                [str(p.get("brand_name") or ""), str(p.get("class_name") or "")],
            )
        ][:10]

        return {
            "region": "CA",
            "source": "Health Canada DPD",
            "status": "ok" if matches else "not_found",
            "endpoint": endpoint,
            "fetched_at": _now_iso(),
            "records": matches,
            "error": None,
        }
    except Exception as exc:
        return {"region": "CA", "source": "Health Canada DPD", "status": "error", "endpoint": endpoint, "fetched_at": _now_iso(), "records": [], "error": str(exc)}


@tool
def query_india_cdsco_local(term: str) -> dict[str, Any]:
    """Query local SQLite FTS5 store for India medicine entries."""
    safe_fts = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in term).strip()
    if not safe_fts:
        return {"region": "IN", "source": "CDSCO / Jan Aushadhi (Local FTS)", "status": "not_found", "endpoint": "sqlite://india_cdsco_fts", "fetched_at": _now_iso(), "records": [], "error": None}

    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT molecule_name, brand_or_code, dosage_form, approval_status, source_url
            FROM india_cdsco_fts
            WHERE india_cdsco_fts MATCH ?
            LIMIT 10
            """,
            (f'"{safe_fts}"*',),
        ).fetchall()

    records = [dict(r) for r in rows]
    return {
        "region": "IN",
        "source": "CDSCO / Jan Aushadhi (Local FTS)",
        "status": "ok" if records else "not_found",
        "endpoint": "sqlite://india_cdsco_fts",
        "fetched_at": _now_iso(),
        "records": records,
        "error": None,
    }