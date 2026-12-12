from concurrent.futures import ThreadPoolExecutor, as_completed
import re
from typing import Any, Callable, TypedDict
from urllib.parse import quote_plus, urlparse
from tools import (
    query_canada_dpd,
    query_clinical_trials,
    query_dailymed_labels,
    query_india_cdsco_local,
    query_uk_openprescribing,
    query_us_openfda,
    resolve_rxnorm_drug,
)


class MedicineState(TypedDict, total=False):
    user_query: str
    target_regions: list[str]
    resolved: dict[str, Any]
    findings: list[dict[str, Any]]
    retry_count: int
    final_report: str


REGION_TOOLS: dict[str, Callable[[str], dict[str, Any]]] = {
    "US": lambda term: query_us_openfda.invoke({"term": term}),
    "UK": lambda term: query_uk_openprescribing.invoke({"term": term}),
    "IN": lambda term: query_india_cdsco_local.invoke({"term": term}),
    "CA": lambda term: query_canada_dpd.invoke({"term": term}),
}
TRUSTED_SOURCE_HOSTS = {
    "api.fda.gov",
    "clinicaltrials.gov",
    "dailymed.nlm.nih.gov",
    "drugs.com",
    "www.drugs.com",
    "health-products.canada.ca",
    "openprescribing.net",
    "doximity.com",
    "www.doximity.com",
    "reference.medscape.com",
    "rxnav.nlm.nih.gov",
}
DOWNLOAD_DISCLAIMER = (
    "This AI/automated informational summary may be incomplete, outdated, or unsuitable for "
    "an individual. It is not a diagnosis, medical advice, or a treatment recommendation. "
    "Do not start, stop, or change a medicine based on this report. Confirm the full current "
    "label and consult a licensed physician or pharmacist; seek urgent care for an emergency."
)
def _plain_source_text(value: Any) -> str:
    """Keep source and user text from being interpreted as Markdown."""
    text = " ".join(str(value).split())
    return re.sub(r"([\\`*_{}\[\]<>#!|])", r"\\\1", text)


def _source_reference(label: str, url: Any) -> str:
    raw_url = str(url or "").strip()
    parsed = urlparse(raw_url)
    if parsed.scheme == "https" and parsed.hostname in TRUSTED_SOURCE_HOSTS:
        return f"[{_plain_source_text(label)}]({raw_url})"
    if raw_url.startswith("sqlite://"):
        return f"Local database `{_plain_source_text(raw_url)}`"
    return _plain_source_text(label)


def medicine_reference_links(medicine: str) -> list[tuple[str, str]]:
    query = quote_plus(medicine.strip())
    return [
        ("Drugs.com search", f"https://www.drugs.com/search.php?searchterm={query}"),
        ("Doximity search", f"https://www.doximity.com/search?q={query}"),
        ("Medscape drug reference", f"https://reference.medscape.com/drugs?query={query}"),
    ]


def build_download_report(report: str) -> str:
    return f"{report.rstrip()}\n\n---\n\n## Important medical disclaimer\n{DOWNLOAD_DISCLAIMER}\n"


def merge_findings(
    existing: dict[str, dict[str, Any]], incoming: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Keep the best finding per region (preferring 'ok' over 'not_found'/'error')."""
    merged = dict(existing)
    for item in incoming:
        region = item.get("region")
        if not region:
            continue
        prev = merged.get(region)
        if prev is None or (prev.get("status") != "ok" and item.get("status") == "ok"):
            merged[region] = item
    return merged


def run_region_queries(regions: list[str], term: str) -> list[dict[str, Any]]:
    """Query selected regional tools concurrently using a thread pool."""
    valid_regions = [r for r in regions if r in REGION_TOOLS]
    if not valid_regions:
        return []

    results: list[dict[str, Any]] = []
    max_workers = min(4, len(valid_regions))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(REGION_TOOLS[region], term): region
            for region in valid_regions
        }
        for future in as_completed(future_map):
            region = future_map[future]
            try:
                results.append(future.result())
            except Exception as exc:
                results.append(
                    {
                        "region": region,
                        "source": "Worker Execution",
                        "status": "error",
                        "endpoint": "",
                        "fetched_at": "",
                        "records": [],
                        "error": str(exc),
                    }
                )
    return results


def run_dailymed_lookup(term: str) -> dict[str, Any]:
    return query_dailymed_labels.invoke({"term": term})


def run_clinical_trials_lookup(term: str) -> dict[str, Any]:
    return query_clinical_trials.invoke({"term": term})


def run_rxnorm_lookup(term: str) -> dict[str, Any]:
    return resolve_rxnorm_drug.invoke({"drug_name": term})


def pick_alternate_term(resolved: dict[str, Any], fallback_query: str) -> str | None:
    """Pick a concise synonym from RxNorm that differs from the primary name."""
    primary = (resolved.get("canonical_name") or "").strip().lower()
    synonyms = resolved.get("synonyms") or []
    for syn in synonyms:
        cleaned = str(syn).strip()
        if cleaned and cleaned.lower() != primary and len(cleaned.split()) <= 2:
            return cleaned
    if fallback_query.strip().lower() != primary:
        return fallback_query.strip()
    return None


def synthesize_report(
    user_query: str,
    resolved: dict[str, Any],
    findings: list[dict[str, Any]],
) -> str:
    usable_findings = [
        finding
        for finding in findings
        if finding.get("status") == "ok" and finding.get("records")
    ]
    medicine_findings = [
        finding
        for finding in usable_findings
        if finding.get("source") != "ClinicalTrials.gov"
    ]
    trial_records = [
        record
        for finding in usable_findings
        if finding.get("source") == "ClinicalTrials.gov"
        for record in finding.get("records") or []
    ]
    rxcui = str(resolved.get("rxcui") or "")
    canonical_name = str(resolved.get("canonical_name") or "").strip()
    display_name = canonical_name or user_query
    has_verified_identity = bool(re.fullmatch(r"\d+", rxcui)) or bool(medicine_findings)

    lines = [
        f"# Medicine information: {_plain_source_text(display_name)}",
        "",
        f"Search term: **{_plain_source_text(user_query)}**",
    ]
    if not has_verified_identity:
        return "\n".join(
            [
                "# Medicine lookup",
                "",
                f"Search input: **{_plain_source_text(user_query)}**",
                "",
                "I could not verify this as a medicine or drug in the connected trusted "
                "sources. No clinical details or external search references are shown. "
                "Please enter the correct medicine/drug name or active ingredient. If this "
                "is a brand name, check the package or ask a pharmacist to confirm it.",
            ]
        )

    records = [
        record
        for finding in medicine_findings
        for record in finding.get("records") or []
    ]

    def field_values(keys: tuple[str, ...]) -> list[str]:
        values: list[str] = []
        for record in records:
            for key in keys:
                raw_value = record.get(key)
                candidates = raw_value if isinstance(raw_value, list) else [raw_value]
                for candidate in candidates:
                    value = str(candidate).strip() if candidate is not None else ""
                    if value and value not in values:
                        values.append(value)
        return values

    def concise(values: list[str], max_chars: int = 550) -> str:
        value = "; ".join(_plain_source_text(item) for item in values)
        if len(value) <= max_chars:
            return value
        shortened = value[: max_chars - 3].rsplit(" ", 1)[0].rstrip()
        return shortened + "..."

    def as_sentence(values: list[str]) -> str:
        value = concise(values).rstrip()
        return value if value.endswith((".", "!", "?")) else value + "."

    def field_references(keys: tuple[str, ...]) -> list[str]:
        sources: list[str] = []
        for finding in medicine_findings:
            source = finding.get("source") or "Medicine source"
            for record in finding.get("records") or []:
                if not any(record.get(key) for key in keys):
                    continue
                url = record.get("label_url") or record.get("source_url") or finding.get("endpoint")
                reference = _source_reference(source, url)
                if reference not in sources:
                    sources.append(reference)
        return sources

    lines.extend(["", "## Brief summary"])
    if canonical_name:
        lines.append(f"- **Active ingredient / identity:** {_plain_source_text(canonical_name)}.")
    names = field_values(("brand_name", "generic_name", "molecule_name", "brand_or_code"))
    if names:
        lines.append(f"- **Names found:** {concise(names[:5], 250)}.")

    summary_fields = (
        ("What it is used for", ("indications",)),
        ("Recorded route", ("route",)),
        ("Label dosage information", ("dosage_and_administration",)),
        ("Warnings / precautions", ("warnings", "contraindications")),
        ("Reported side effects", ("adverse_reactions",)),
        ("Interactions", ("drug_interactions",)),
    )
    for label, keys in summary_fields:
        values = field_values(keys)
        if values:
            sources = field_references(keys)
            citation = f" (Sources: {', '.join(sources)})" if sources else ""
            lines.append(f"- **{label}:** {as_sentence(values)}{citation}")

    if not any(field_values(keys) for _, keys in summary_fields):
        lines.append(
            "- Connected references confirmed the medicine name, but did not return concise "
            "use or safety details for this search."
        )

    references: list[str] = []
    for finding in medicine_findings:
        source = finding.get("source") or "Medicine source"
        for record in finding.get("records") or []:
            url = record.get("label_url") or record.get("source_url")
            if url:
                reference = _source_reference(source, url)
                if reference not in references:
                    references.append(reference)
        if not any(
            _source_reference(
                source,
                record.get("label_url") or record.get("source_url"),
            )
            in references
            for record in finding.get("records") or []
            if record.get("label_url") or record.get("source_url")
        ):
            reference = _source_reference(source, finding.get("endpoint"))
            if reference not in references:
                references.append(reference)
    if re.fullmatch(r"\d+", rxcui):
        reference = _source_reference(
            "NIH RxNorm",
            f"https://rxnav.nlm.nih.gov/REST/rxcui/{rxcui}/properties.json",
        )
        if reference not in references:
            references.append(reference)

    if trial_records:
        lines.extend(
            [
                "",
                "## Recent research",
                "Trial registrations are not proof of benefit or harm.",
            ]
        )
        for record in trial_records:
            title = _plain_source_text(record.get("title") or "Untitled study")
            details = [
                ", ".join(record.get("interventions") or []) or None,
                record.get("status"),
                f"posted {record['first_posted']}" if record.get("first_posted") else None,
                f"updated {record['last_updated']}" if record.get("last_updated") else None,
            ]
            rendered_details = ", ".join(
                _plain_source_text(detail) for detail in details if detail
            )
            trial_reference = _source_reference(
                record.get("nct_id") or "ClinicalTrials.gov record",
                record.get("study_url"),
            )
            lines.append(f"- **{title}** - {rendered_details}. {trial_reference}.")

    lines.extend(["", "## References"])
    if references:
        lines.extend(f"- {reference}" for reference in references)
    else:
        lines.extend(
            f"- {_source_reference(label, url)}"
            for label, url in medicine_reference_links(user_query)
        )
    lines.extend(
        [
            "",
            "This is general reference information, not a diagnosis or personal treatment plan. "
            "Confirm medicine identity and any dose with a licensed clinician or pharmacist.",
        ]
    )
    return "\n".join(lines)


class ThreadedMedicineRunner:
    """Drop-in replacement exposing .invoke(state) for app.py."""

    def invoke(self, inputs: MedicineState) -> MedicineState:
        user_query = inputs["user_query"].strip()
        regions = inputs.get("target_regions") or ["US", "UK", "IN", "CA"]

        # 1. Resolve canonical drug name & synonyms
        resolved = run_rxnorm_lookup(user_query)
        primary_term = resolved.get("canonical_name") or user_query

        # 2. First parallel fan-out across requested regions
        by_region = merge_findings({}, run_region_queries(regions, primary_term))
        retry_count = 0

        # 3. Single retry pass using an alternate synonym for missing/errored regions
        missing_regions = [
            reg
            for reg, item in by_region.items()
            if item.get("status") in ("not_found", "error")
        ]
        alt_term = pick_alternate_term(resolved, user_query)
        if missing_regions and alt_term and alt_term.lower() != primary_term.lower():
            retry_count = 1
            retry_results = run_region_queries(missing_regions, alt_term)
            by_region = merge_findings(by_region, retry_results)

        findings_list = [by_region[r] for r in regions if r in by_region]

        # 4. Search the official label source even when registry data is available.
        supplemental_calls: dict[str, Callable[[], dict[str, Any]]] = {
            "dailymed": lambda: run_dailymed_lookup(primary_term),
        }
        supplemental_calls["trials"] = lambda: run_clinical_trials_lookup(primary_term)
        with ThreadPoolExecutor(max_workers=len(supplemental_calls)) as executor:
            supplemental_results = list(executor.map(lambda call: call(), supplemental_calls.values()))
        findings_list.extend(supplemental_results)
        findings_list = [
            finding
            for finding in findings_list
            if finding.get("status") == "ok" and finding.get("records")
        ]

        # 5. Synthesize cross-source report
        report = synthesize_report(user_query, resolved, findings_list)

        return {
            "user_query": user_query,
            "target_regions": regions,
            "resolved": resolved,
            "findings": findings_list,
            "retry_count": retry_count,
            "final_report": report,
        }


def build_medicine_graph() -> ThreadedMedicineRunner:
    """Keep the same factory name expected by app.py."""
    return ThreadedMedicineRunner()