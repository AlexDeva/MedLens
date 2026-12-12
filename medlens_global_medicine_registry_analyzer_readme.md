# MedLens — Global Medicine Registry Analyzer

A multi-region medicine regulatory and catalog comparison app built with **Streamlit**, **Python `concurrent.futures.ThreadPoolExecutor`**, and **`langchain-core`**, backed by open pharmaceutical registries and a local SQLite cache/FTS5 store.

> **Disclaimer:** MedLens is for informational and research comparison across public drug registries and catalogs only. It is not medical advice, clinical guidance, or a substitute for a licensed healthcare professional or pharmacist.

## Recent Enhancements

- Added FDA label safety fields and an exact-name-validated NIH DailyMed fallback when registry results do not include medicine-label details.
- Added recent ClinicalTrials.gov registry records, with matching intervention context and a clear note that registrations are not clinical conclusions.
- Reworked the summary for readability, with critical details linked to their source records and trusted-host/medicine-match guardrails.
- Removed the target-region control; the app now queries its configured regions automatically.
- Added a visible medical disclaimer and a Markdown report download that includes the AI/automated-summary disclaimer.
- Consolidated successful medicine records into one note; empty or failed lookups and regional breakdowns are omitted from the user-facing report.
- Unverified medicine names, gibberish, and non-medicine queries receive a correction prompt without clinical details or external search references; references are shown only for verified medicine records.
- Slash-separated and HCTZ combination products are excluded from single-ingredient matches.
- Restricted study results to trials that explicitly name the searched medicine as an intervention.

---

## Why This Architecture Is Structured This Way

Under strict **Windows Application Control** policies, compiled native `.pyd` extensions inside user `.venv` directories can be blocked at load time. MedLens is designed to run cleanly without hitting those blocks:

1. **Pure-Python Orchestrator (`graph.py`):** Uses `ThreadPoolExecutor` and `langchain_core` messages instead of `langgraph_sdk` (which imports `meteorjson` and can trigger `.pyd` DLL blocks).
2. **Native Streamlit UI (`app.py`):** Uses a simple search form and a readable Markdown report, avoiding `pandas` and its Cython `.pyd` extensions (`pandas._libs.*`).
3. **Regional Brand Fallback (`graph.py`):** When US-centric RxNorm cannot resolve a brand (such as *Crocin* or *Amlong*), regional workers safely query the raw term; the app asks users to confirm the active ingredient before relying on a match.
4. **Source-Grounded Summary (`graph.py`):** Builds the report deterministically from returned registry and trusted-label fields. It does not generate clinical claims or call an LLM; exact-name checks and source-host allowlists reduce mismatches, and missing fields are explicitly marked as not reported.

---

## Project Structure

```text
MedLens/
├── .env                  # Local runtime configuration (do not commit secrets)
├── .env.example          # Template for Ollama and cloud provider settings
├── app.py                # Streamlit UI, source report, disclaimer, and Markdown download
├── graph.py              # Threaded orchestrator, source-only report, citations, and fallback
├── llm_factory.py        # Ollama + OpenAI-compatible cloud LLM factory & fallback wrapper
├── registry_store.py     # SQLite cache (api_cache) and India FTS5 table (india_cdsco_fts)
├── tools.py              # RxNorm, regional registries, NIH DailyMed, ClinicalTrials.gov
└── medlens_global_medicine_registry_analyzer_readme.md
```

---

## Data Sources & Tools (`tools.py` & `registry_store.py`)

| Component / Region | Source / Store | Role in Pipeline | Caching / Persistence |
| :--- | :--- | :--- | :--- |
| **Identity Resolver** | NIH RxNorm REST API (`rxnav.nlm.nih.gov`) | Resolves `rxcui`, canonical name, and synonyms (`IN`, `PIN`, `BN`) | SQLite `api_cache` (168h TTL) |
| **US (`US`)** | US openFDA Drug Label API (`api.fda.gov/drug/label.json`) | Fetches names, routes, indications, warnings, adverse reactions, contraindications, and interactions | Live query per request |
| **UK (`UK`)** | NHS OpenPrescribing BNF API (`openprescribing.net`) | Searches BNF codes, names, and types | SQLite `api_cache` (72h TTL) |
| **India (`IN`)** | Local SQLite FTS5 (`india_cdsco_fts`) | Searches local CDSCO / Jan Aushadhi entries via FTS5 prefix match | Local SQLite DB (`medicine_registry_cache.db`) |
| **Canada (`CA`)** | Health Canada Drug Product Database (`health-products.canada.ca`) | Matches DIN, brand name, and class name | SQLite `api_cache` full catalog (168h TTL) |
| **Fallback** | NIH DailyMed Structured Product Labels (`dailymed.nlm.nih.gov`) | When registry results lack safety-label details, searches official labels for warnings, adverse reactions, contraindications, indications, and dosage sections | Live query only when needed |
| **Recent research** | ClinicalTrials.gov API v2 (`clinicaltrials.gov`) | Lists recent trial registry entries with status and posting/update dates; does not infer efficacy or safety results | Live query per request |

MedLens retrieves clinical details from documented APIs and trusted medicine-label sources. Drugs.com blocks automated retrieval, and Doximity requires sign-in; Medscape does not expose a reviewed public API for this workflow. The app therefore links users to query-specific pages on these sites instead of scraping them or implying that their contents were fetched. It does not use arbitrary search-engine results as medical evidence.

---

## LLM Configuration: Optional Backend Settings

The current analysis path creates its summary deterministically from registry and trusted-label responses and does not call an LLM. Ollama and cloud API keys are not required for a lookup. `llm_factory.py` retains optional backend settings for future LLM-enabled features.

### 1. Local Ollama (Optional for the Current Source-Only Summary)

Configure `OLLAMA_URL` and `OLLAMA_MODEL` in the project `.env` file. `llm_factory.py` loads these settings from `.env`; use `.env.example` as the template. Both settings are required when Ollama is selected.

The current registry lookup and deterministic summary do not call Ollama. These settings are retained for future LLM-enabled features.

### 2. Online Providers (Via `ChatOpenAI` + Environment Variables)

```env
# Groq
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile

# OpenRouter
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_MODEL=qwen/qwen3-8b:free

# Together AI
LLM_PROVIDER=together
TOGETHER_API_KEY=your_together_api_key_here
TOGETHER_MODEL=Qwen/Qwen2.5-7B-Instruct-Turbo
```

The provider factory supports Groq, OpenRouter, and Together AI with Ollama fallback when used by an LLM-enabled feature. The current registry comparison does not invoke that factory.

---

## Running & Streaming Through Streamlit

Because `.exe` launchers in `.venv\Scripts` or `pip.exe` may be blocked by Application Control, run commands through `python.exe`:

### Step 1: Ollama Availability

```powershell
ollama list
```

Ollama is optional for the current source-only summary. When using an LLM-enabled feature, pull the model configured as `OLLAMA_MODEL` in `.env`.

### Step 2: Launch Streamlit

```powershell
cd D:\workspace\AI\MedLens
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501` in your browser. Search for a medicine or active ingredient to see its source-grounded report.

### Step 3: Report and download

The app accepts a medicine or active ingredient and queries all configured sources; there is no target-region input. It displays one consolidated, source-based report with available uses, label dosage information, warnings, side effects, interactions, and recent relevant trial records. Regional breakdowns and empty/failed source results are omitted. Missing details are not filled with guesses. Citations link to the returned product labels or source searches. If no connected trusted source verifies the name, the app displays no medical details or external search references and asks the user to enter a valid medicine/drug name or active ingredient.

The app accepts medicine/drug queries only: if connected medical sources cannot verify the supplied name, it asks users to check the active ingredient or confirm the brand with a pharmacist rather than generating an answer about the query.

The report remains deterministic and source-only. It does not diagnose, recommend treatment, or generate/interpret trial conclusions. The download disclaimer explains that the report may be incomplete or out of date and directs users to a licensed physician or pharmacist.

Registry requests run concurrently. NIH DailyMed is queried alongside regional sources to add official label details. ClinicalTrials.gov results are limited to studies whose intervention name or alias explicitly matches the medicine; mentions in a study description alone are excluded.

---

## Agent / Stage Prompts & Behavioral Contracts

Each stage in MedLens has a focused responsibility and prompt/instruction contract:

### 1. Canonical Resolver Agent (`resolve_rxnorm_drug` in `tools.py`)
- **Role:** Normalize user input (`drug_name`) into an RxNorm `rxcui`, `canonical_name`, and `synonyms` list.
- **Behavior:** Checks exact RxNorm match first, then accepts an approximate candidate only when its name matches the query. If unmatched (common for regional brands like *Crocin* or *Amlong*), returns `rxcui: None` and `canonical_name: None` so downstream workers fall back cleanly to the raw query without blocking execution.

### 2. Regional Worker Agents (`us_worker`, `uk_worker`, `in_worker`, `ca_worker` in `graph.py`)
- **Role:** Query regional endpoints concurrently via `ThreadPoolExecutor` using the resolved `canonical_name` (or fallback term) and normalize outputs into `{region, source, status, endpoint, fetched_at, records, error}`.
- **Retry Contract (`pick_alternate_term`):** On a first pass where any selected region returns `not_found` or `error`, picks a concise RxNorm synonym (`len(words) <= 2`, distinct from primary term) and retries only the missing/errored regions once.

### 3. Trusted supplemental sources (`query_dailymed_labels` and `query_clinical_trials` in `tools.py`)
- Queries NIH DailyMed alongside regional registries; label records must match the medicine name, and combination products are excluded for single-ingredient searches.
- Queries ClinicalTrials.gov for recent matching interventions and does not treat an incidental medicine mention in a study description as a match.
- Does not scrape Drugs.com, Doximity, or Medscape; external references are only shown when a connected source verifies the medicine.

### 4. Consolidated medicine note (`synthesize_report` in `graph.py`)
- Combines successful records from all configured regions into one brief summary without country-by-country headings.
- Omits not-found and errored records rather than displaying empty regional statuses or repetitive missing-field messages.
- Adds source links beside critical use, dosage, warning, side-effect, and interaction details.
- Refuses to show clinical details or external search links when no source verifies the medicine identity, and asks the user to enter a correct medicine/drug name or active ingredient.
- Includes relevant trial registry records only when the medicine matches an intervention, with an explicit note that registrations are not proof of benefit or harm.
- Includes references and an on-page medical disclaimer; every downloaded report includes the AI/automated-summary disclaimer.

---

## Usage Examples

### Example 1: Active Ingredient Lookup (`Paracetamol`)
- **Input:** `Paracetamol`
- **Expected Behavior:** RxNorm resolves the canonical identity; all configured regions are queried in parallel; the report includes available FDA safety-label fields, source references, and recent matching clinical-trial registry records.

### Example 2: Regional Brand Lookup (`Crocin` or `Amlong`)
- **Input:** `Amlong`
- **Expected Behavior:** RxNorm may return `rxcui: null`; regional registries are queried using `"Amlong"`. If none match, the app queries NIH DailyMed and lists relevant label sections when found. It displays a caution about identity matching and links to the source records.

### Example 3: Unresolved brand (`Valzaar`)
- **Input:** `Valzaar`
- **Expected Behavior:** If RxNorm, regional registries, and the official DailyMed label catalog cannot verify the brand, MedLens does not infer its active ingredient or show unrelated medicine details or external search references. It asks the user to enter the active ingredient or confirm the brand with a pharmacist.

### Example 4: Seeding Local India FTS5 Data for `IN` Testing
Populate `india_cdsco_fts` in `medicine_registry_cache.db` using Python's built-in `sqlite3` module before querying `IN`:

```python
from registry_store import get_conn, init_db

init_db()
rows = [
    ("Paracetamol", "Crocin 500", "Tablet", "Approved (CDSCO)", "https://cdsco.gov.in"),
    ("Amlodipine", "Amlong 5", "Tablet", "Approved (CDSCO)", "https://cdsco.gov.in"),
]
with get_conn() as conn:
    conn.executemany(
        """
        INSERT INTO india_cdsco_fts (
            molecule_name, brand_or_code, dosage_form, approval_status, source_url
        ) VALUES (?, ?, ?, ?, ?)
        """,
        rows,
    )
```

---

## Pre-Deployment Checklist

1. **Configure `.env` only when needed:** The current source-only lookup does not require an LLM provider or API key. For future LLM-enabled features, choose a provider, configure its key if required, and pin the production model.
2. **Verify `.gitignore`:** Ensure `.env` and local runtime databases (`*.db`, `*.sqlite*`) are excluded from version control.
3. **Seed & Verify Data Stores:** Confirm `india_cdsco_fts` is populated and test cache behavior across repeated queries.
4. **Confirm Disclaimer Visibility:** Keep the medical disclaimer visible in the app footer and included in every downloaded report.
5. **Validate Trusted Sources:** Keep supplemental provider hosts and identifier validation explicit; do not scrape unreviewed sources or infer clinical advice from trial registrations.