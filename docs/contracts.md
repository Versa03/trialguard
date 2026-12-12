# Slice contracts

Every type lives in `trialguard/models.py`. Only the integrator edits that file, `pyproject.toml` and `uv.lock`. Need a dependency or a model field? Post it on the board and keep working against a local shim.

All network code takes an injected `httpx.Client` so tests run on recorded fixtures under `tests/fixtures/<slice>/` with no network access. Pure functions take parsed data, not clients.

## registry (FR-1, FR-2) → `trialguard/registry.py`

```python
class UnresolvedIdentifier(Exception): ...  # the API maps it to HTTP 422

def resolve(identifier: str, client: httpx.Client) -> ResolvedIds
    # NCT ID, DOI, PMID or PMCID. Europe PMC REST for DOI/PMID/PMCID <-> PMID/PMCID/pubdate;
    # CT.gov referencesModule (PMIDs) and Europe PMC text/secondary-id search to link a paper to an NCT ID.
def parse_study(study_json: dict, publication_date: date | None) -> RegistryRecord   # pure
def drift_flags(record: RegistryRecord, publication_date: date | None) -> tuple[DriftFlag, ...]  # pure
    # REGISTERED_AFTER_COMPLETION: first_posted > primary_completion
    # REGISTRY_UPDATED_AFTER_PUBLICATION: last_update_posted > publication_date
def fetch_registry(nct_id: str, client: httpx.Client, publication_date: date | None) -> RegistryRecord
```

## paper (FR-3) → `trialguard/paper.py`

```python
def parse_jats(xml: str) -> Paper                       # JATS body, source="oa_xml"
def parse_pdf(data: bytes) -> Paper                      # pypdfium2 text + pdfplumber tables as Markdown rows, source="pdf"
def abstract_only(abstract: str) -> Paper                # source="abstract_only"
def fetch_oa_paper(pmcid: str, client: httpx.Client) -> Paper | None
def fetch_abstract(ids: ResolvedIds, client: httpx.Client) -> str | None
```
Drop the reference list. Tables become `PaperSection(name="table", ...)` and also go in `Paper.tables`.

## extract (FR-4) → `trialguard/extract.py`, `trialguard/textnorm.py`, `trialguard/llm.py`

```python
def normalize_for_alignment(text: str) -> str            # NFKC, rejoin "-\n" hyphen wraps, collapse whitespace
def align_quote(paper_norm: str, quote: str) -> tuple[float, int | None, int | None]   # rapidfuzz, >=92
def build_prompt(paper: Paper) -> str                    # never contains registry data
def extract(paper: Paper, llm: LLMClient) -> tuple[tuple[AlignedOutcome, ...], Usage]

class LLMClient(Protocol):
    def complete_json(self, prompt: str, schema: dict) -> tuple[dict, Usage]: ...
```
Temperature 0, thinking off, at most 1 retry on schema failure. Tests use a fake `LLMClient`.

## canon (FR-5) → `trialguard/canon.py`, `trialguard/data/synonyms.json`

```python
def canonicalize_registered(o: RegisteredOutcome) -> tuple[CanonicalOutcome, ...]  # one per timepoint
def trial_acronym_definitions(outcomes: Iterable[RegisteredOutcome]) -> dict[str, str]  # trial-wide "Long Form (ACR)"
def canonicalize_reported(o: AlignedOutcome, index: int,
                          definitions: dict[str, str] | None = None) -> CanonicalOutcome  # source_id = f"R{index}"
def timepoint_days(text: str) -> list[int]
def metric_class(text: str) -> MetricClass
def conflict(a: CanonicalOutcome, b: CanonicalOutcome) -> str | None               # rule name that vetoes the pair
def is_component_of(composite: CanonicalOutcome, part: CanonicalOutcome) -> bool
```

## verdict (FR-6, integrator) → `trialguard/verdict.py`

```python
class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...   # L2-normalised rows
def decide(registered: Sequence[CanonicalOutcome], reported: Sequence[CanonicalOutcome],
           embedder: Embedder) -> tuple[Decision, ...]
```
