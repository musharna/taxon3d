"""Rubric authoring: build per-taxon botanical-trait rubrics with mandatory provenance.

Each rubric is a list of traits; every trait carries source_tier ("db"|"llm") + a non-empty
citation (Global Constraints). A structured-DB backbone (fetch_db_traits) and an LLM enrichment
pass (draft_llm_traits) are INJECTED functions so the unit test drives them with stubs; the real
implementations live behind --live (Anthropic client / external DB endpoints). validate_trait +
upsert_rubric are pure and network-free. Uses the same sys.path bootstrap as scripts/judge_vlm.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

# Aliased stdlib for the live HTTP/subprocess helpers below. Bound at module level so a test can
# monkeypatch them (e.g. build_trait_rubrics._urlrequest); the alias, not the position, is what
# makes that work. All stdlib, so they do not depend on the sys.path bootstrap below.
import json as _json
import subprocess as _subprocess
import urllib.error as _urlerror
import urllib.parse as _urlparse
import urllib.request as _urlrequest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RECON_TAXA = {  # taxon -> task_id placeholder; resolve real ids in main() via Task lookup
    "Solanum lycopersicum": None,
    "Zea mays": None,
    "Pinus sylvestris": None,
    "Rosa": None,
    "Glycine max": None,
    "Arabidopsis thaliana": None,
}


def validate_trait(t: dict, *, taxon: str | None = None) -> None:
    """Raise ValueError if a trait is not a dict, is missing a required field, has a key that
    is not a non-empty string, a non-scoreable trait_class, an expected value or citation that
    is not a string, an empty citation, a source_tier outside {db, llm, ref}, or is not
    visually judgeable. `taxon` is the rubric's taxon: judgeable_reason lets a trait name its
    own taxon (e.g. "arabidopsis" in the Arabidopsis thaliana rubric) only when it is given."""
    from app.traits import SCORED_CLASSES, judgeable_reason

    if not isinstance(t, dict):
        raise ValueError(f"trait is {type(t).__name__}, not an object")
    required = ("key", "trait_class", "type", "expected", "visual", "source_tier", "citation")
    for f in required:
        if f not in t:
            raise ValueError(f"trait missing field {f!r}: {t}")
    # parse_traits drops every verdict whose trait_key is not a string, so such a key would be
    # stored in the rubric and never scored.
    if not isinstance(t["key"], str) or not t["key"].strip():
        raise ValueError(f"trait key {t['key']!r} is not a non-empty string")
    if not isinstance(t["trait_class"], str) or t["trait_class"] not in SCORED_CLASSES:
        raise ValueError(f"trait_class {t['trait_class']!r} not scoreable")
    if t["source_tier"] not in ("db", "llm", "ref"):
        raise ValueError(f"bad source_tier {t['source_tier']!r}")
    citation = t["citation"]
    if citation is not None and not isinstance(citation, str):
        raise ValueError(f"trait citation is {type(citation).__name__}, not a string")
    if not (citation or "").strip():
        raise ValueError("trait has empty citation")
    if t["expected"] is not None and not isinstance(t["expected"], str):
        raise ValueError(f"trait expected value is {type(t['expected']).__name__}, not a string")
    reason = judgeable_reason({**t, "taxon": taxon} if taxon is not None else t)
    if reason is not None:
        raise ValueError(f"trait not visually judgeable ({reason}): {t['key']}")


def upsert_rubric(db, taxon, task_id, traits):
    """Validate every trait, then insert-or-update the TraitRubric row for taxon. Raises
    ValueError, writing nothing, if a trait is invalid or two traits share a key: verdicts are
    stored and read back by (output, trait_key), so one key cannot stand for two traits."""
    from app.models import TraitRubric

    for t in traits:
        validate_trait(t, taxon=taxon)
    keys = [t["key"] for t in traits]
    repeated = sorted({k for k in keys if keys.count(k) > 1})
    if repeated:
        raise ValueError(f"rubric for {taxon!r} repeats trait key(s) {repeated}")
    row = db.query(TraitRubric).filter_by(taxon=taxon).first() or TraitRubric(taxon=taxon)
    row.task_id = task_id
    row.traits_json = json.dumps(traits)
    db.add(row)
    db.commit()
    return row


# --- Live HTTP / subprocess helpers (module-level so monkeypatch can replace them) -------------


_UA = "bio3d-arena-rubrics/0.1 (research; contact: operator)"


def _http_json(url: str, timeout: int = 40) -> dict:
    req = _urlrequest.Request(url, headers={"User-Agent": _UA, "Accept": "application/json"})
    with _urlrequest.urlopen(req, timeout=timeout) as r:  # noqa: S310 — fixed https hosts  # nosec B310 - callers build https Wikidata / Europe PMC URLs
        return _json.loads(r.read().decode())


def _sparql_string(value: str) -> str:
    """`value` as a SPARQL double-quoted string literal (STRING_LITERAL2): the characters that
    grammar forbids unescaped (`"`, `\\`, LF, CR) are escaped, every other one is kept."""
    escaped = (
        value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
    )
    return f'"{escaped}"'


def _live_wikidata_sparql(taxon: str) -> dict | None:
    """Resolve the taxon's Q-item via P225 and fetch the mapped morphology properties.

    P225 (taxon name) is a String-datatype property, so the name is matched as a plain
    literal: a language-tagged `"..."@en` is a different RDF term and matches no item. When
    several items carry the name, the first row's item is used, said on stderr, and only its
    properties are read, since the returned qid is what each trait cites."""
    from app.trait_sources import WIKIDATA_PROPERTY_MAP

    pids = " ".join(f"wdt:{p}" for p in WIKIDATA_PROPERTY_MAP)
    q = (
        "SELECT ?taxon ?p ?vLabel WHERE { ?taxon wdt:P225 %s . "
        "VALUES ?p { %s } ?taxon ?p ?v . "
        'SERVICE wikibase:label { bd:serviceParam wikibase:language "en". ?v rdfs:label ?vLabel. } '
        "} LIMIT 50" % (_sparql_string(taxon), pids)
    )
    url = "https://query.wikidata.org/sparql?format=json&query=" + _urlparse.quote(q)
    try:
        data = _http_json(url)
    except _urlerror.HTTPError as e:
        # WDQS is frequently rate-limited / in outage. The db tier is a thin, optional backbone,
        # so a transient unavailability (429 / 5xx) degrades to an empty db tier (loud) rather
        # than aborting the whole authoring run — the literature tier still carries the taxon.
        # A 4xx other than 429 (e.g. a malformed query) is a real bug → fail loud (re-raise).
        if e.code == 429 or e.code >= 500:
            print(
                f"Wikidata unavailable (HTTP {e.code}) for {taxon!r}; db tier empty for this "
                "taxon, proceeding on the literature tier.",
                file=sys.stderr,
            )
            return None
        raise
    except _urlerror.URLError as e:
        print(
            f"Wikidata unreachable for {taxon!r} ({e.reason}); db tier empty for this taxon, "
            "proceeding on the literature tier.",
            file=sys.stderr,
        )
        return None
    rows = data["results"]["bindings"]
    if not rows:
        return None
    item = rows[0]["taxon"]["value"]
    qid = item.rsplit("/", 1)[-1]
    items = {b["taxon"]["value"] for b in rows}
    if len(items) > 1:
        print(
            f"{len(items)} Wikidata items are named {taxon!r}; reading {qid} only.",
            file=sys.stderr,
        )
    props: dict[str, str] = {}
    for b in rows:
        if b["taxon"]["value"] != item:
            continue  # another item's claim must not be cited as this one's
        pid = b["p"]["value"].rsplit("/", 1)[-1]  # e.g. .../prop/direct/P2827 → P2827
        val = b.get("vLabel", {}).get("value")
        if pid and val:
            props.setdefault(pid, val)
    return {"qid": qid, "props": props}


def _live_lit_search(taxon: str, page_size: int = 8) -> list[dict]:
    """Europe PMC core search; returns result dicts incl abstractText/doi/pmid/title."""
    base = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    query = _urlparse.quote(f'"{taxon}" AND (morphology OR description OR floral)')
    url = f"{base}?query={query}&format=json&resultType=core&pageSize={page_size}"
    data = _http_json(url)
    return data.get("resultList", {}).get("result", [])


def _live_lit_resolve(pub: dict) -> str | None:
    """Retrieved source text = the abstract (always honest retrieved text; no extra call)."""
    txt = pub.get("abstractText")
    return txt if txt and txt.strip() else None


def _ghostcite_verify(citation: str) -> dict:
    """Run ghostcite on one DOI; return {'verified': bool, 'retracted': bool}.

    ghostcite --json (probed 2026-06-29) emits {"summary": {..., "with_doi": N}, "findings": [...]}
    where `findings` lists PROBLEMS (empty = clean). A finding with tier "R" / "RETRACTED" message
    is a retraction; any other finding (e.g. tier "U" "DOI does not resolve") is unverifiable. A
    retracted DOI makes ghostcite exit non-zero, so the verdict is driven off `findings`, NOT the
    exit code. Verified requires a clean result AND a DOI ghostcite actually recognized
    (`summary.with_doi >= 1`), so a bare title/PMID citation is not spuriously trusted.
    A TOOL failure is not a citation verdict. `ghostcite` missing from PATH raises (every
    citation would otherwise silently read as unverified and the whole rubric would be dropped
    as "uncited"); unparseable / wrong-shape output (bad flag, crash, non-zero exit with no JSON)
    still fails closed but carries an explicit `error` so a caller can tell "the tool broke" from
    "the DOI is bad". A ghostcite run that times out is such a tool failure for this one
    citation, not for the run."""
    try:
        proc = _subprocess.run(
            ["ghostcite", "--format", "doi", "--json", "-"],
            input=citation,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except FileNotFoundError as e:
        raise RuntimeError(
            "ghostcite is not installed (pipx install ghostcite) — refusing to score every "
            "citation as unverified"
        ) from e
    except _subprocess.TimeoutExpired as e:
        err = f"ghostcite timed out after {e.timeout}s"
        print(f"ghostcite error on {citation!r}: {err}", file=sys.stderr)
        return {"verified": False, "retracted": False, "error": err}
    try:
        data = _json.loads(proc.stdout or "")
    except Exception as e:  # noqa: BLE001 — unparseable output = tool error: fail loud + closed
        err = f"ghostcite exit {proc.returncode}, unparseable output: {e}"
        print(f"ghostcite error on {citation!r}: {err}", file=sys.stderr)
        return {"verified": False, "retracted": False, "error": err}
    # The shape the verdict is read from: a list of finding objects and, when it is empty, a
    # summary whose with_doi is a count. Anything else is output we cannot read, not "clean"
    # (a null findings list read as no problems, and bool("0") as a recognised DOI).
    findings = data.get("findings") if isinstance(data, dict) else None
    summary = data.get("summary", {}) if isinstance(data, dict) else None
    with_doi = summary.get("with_doi", 0) if isinstance(summary, dict) else None
    if (
        not isinstance(findings, list)
        or not all(isinstance(f, dict) for f in findings)
        or (not findings and (not isinstance(with_doi, int) or isinstance(with_doi, bool)))
    ):
        err = f"ghostcite exit {proc.returncode}, unexpected output: {str(data)[:200]}"
        print(f"ghostcite error on {citation!r}: {err}", file=sys.stderr)
        return {"verified": False, "retracted": False, "error": err}
    if findings:
        retracted = any(
            f.get("tier") == "R"
            or (isinstance(f.get("message"), str) and "RETRACTED" in f["message"].upper())
            for f in findings
        )
        return {"verified": False, "retracted": retracted}
    # No findings: verified only if ghostcite recognized a DOI to check (not a bare title).
    return {"verified": with_doi >= 1, "retracted": False}


def _resolve_url(url: str, timeout: int = 20) -> bool:
    # citation URLs are data: never let file:// or a custom scheme reach urlopen
    if _urlparse.urlsplit(url).scheme not in ("http", "https"):
        return False
    try:
        req = _urlrequest.Request(url, method="HEAD", headers={"User-Agent": _UA})
        with _urlrequest.urlopen(req, timeout=timeout) as r:  # noqa: S310  # nosec B310 - scheme restricted to http(s) above; HEAD probe
            return 200 <= r.status < 400
    except Exception as e:  # noqa: BLE001 — any failure is "did not resolve", but said aloud:
        # a DNS outage would otherwise drop every Wikidata citation without a word.
        print(f"citation URL {url!r} did not resolve: {type(e).__name__}: {e}", file=sys.stderr)
        return False


# --- Pluggable trait sources (real impls wired behind --live) ---------------------------------


def fetch_db_traits(taxon: str) -> list[dict]:
    """db tier: Wikidata. Network-bound — only reachable via --live."""
    from app.trait_sources import wikidata_traits

    return wikidata_traits(taxon, sparql_fn=_live_wikidata_sparql)


def draft_llm_traits(taxon: str) -> list[dict]:
    """llm tier: Europe PMC retrieval + Anthropic extraction. Network + API spend; --live only."""
    from app.llm import anthropic_client
    from app.trait_sources import literature_grounded_traits

    client = anthropic_client()
    return literature_grounded_traits(
        taxon, search_fn=_live_lit_search, resolve_fn=_live_lit_resolve, llm_client=client
    )


def _live_verify_fn(traits: list[dict]) -> list[dict]:
    from app.trait_sources import verify_citations

    return verify_citations(traits, ghostcite_fn=_ghostcite_verify, resolve_fn=_resolve_url)


class _CountingClient:
    """Stands in for the Anthropic client in a dry run: counts the extraction requests the
    literature tier sends and answers each with no tool call, so nothing is spent."""

    def __init__(self) -> None:
        self.calls = 0
        self.messages = self

    def create(self, **_request):
        self.calls += 1
        return SimpleNamespace(content=[])


def dry_run_report(taxa: list[str]) -> int:
    """Search-only: per taxon report db-trait / pub / OA-resolvable / est-LLM-call counts.
    No LLM, no ghostcite, no DB writes, no spend. The estimate is the number of requests the
    live literature tier makes on the same search results, counted by running it against a
    client that answers nothing, so the two cannot disagree on which results are read."""
    from app.trait_sources import literature_grounded_traits, wikidata_traits

    for taxon in taxa:
        db_traits = wikidata_traits(taxon, sparql_fn=_live_wikidata_sparql)
        pubs = _live_lit_search(taxon)
        resolvable = [p for p in pubs if _live_lit_resolve(p)]
        counter = _CountingClient()
        literature_grounded_traits(
            taxon, search_fn=lambda _t: pubs, resolve_fn=_live_lit_resolve, llm_client=counter
        )
        print(
            f"[dry-run] {taxon}: db traits={len(db_traits)} candidate pubs={len(pubs)} "
            f"OA-resolvable={len(resolvable)} est. LLM calls={counter.calls}"
        )
    return 0


def _merge_dedup(traits: list[dict]) -> list[dict]:
    """Drop duplicate (trait_class, expected) across tiers, preferring db; enforce unique key."""
    ordered = sorted(traits, key=lambda t: 0 if t.get("source_tier") == "db" else 1)
    seen_sig: set[tuple[str, str]] = set()
    used_keys: set[str] = set()
    kept: list[dict] = []
    for t in ordered:
        sig = (t["trait_class"], (t.get("expected") or "").strip().lower())
        if sig in seen_sig:
            continue
        seen_sig.add(sig)
        key = t["key"]
        i = 2
        while key in used_keys:
            key = f"{t['key']}_{i}"
            i += 1
        t["key"] = key
        used_keys.add(key)
        kept.append(t)
    return kept


def build_rubric_traits(
    taxon: str,
    *,
    fetch_db=fetch_db_traits,
    draft_llm=draft_llm_traits,
    verify_fn=None,
) -> list[dict]:
    """Assemble + validate one taxon's traits from the injected db backbone + llm enrichment.

    Each source stamps source_tier. A source trait that fails validate_trait (both sources are
    external data: a model's quote, a Wikidata value) is dropped and named on stderr, so one
    bad trait cannot cost the taxon the rest of its rubric. The rest are merged/deduped (db
    preferred), every citation verified (verify_fn; identity when None), and re-validated: a
    verify_fn may only drop traits, so one that returns an invalid trait raises."""
    traits: list[dict] = []
    for tier, source in (("db", fetch_db), ("llm", draft_llm)):
        for t in source(taxon):
            if isinstance(t, dict):
                t = dict(t)  # copy: a real fetcher may return shared/cached dicts
                t.setdefault("source_tier", tier)
            try:
                validate_trait(t, taxon=taxon)
            except ValueError as e:
                print(f"dropped a {tier}-tier trait for {taxon!r}: {e}", file=sys.stderr)
                continue
            traits.append(t)
    traits = _merge_dedup(traits)
    if verify_fn is not None:
        traits = verify_fn(traits)
    for t in traits:
        validate_trait(t, taxon=taxon)
    return traits


def _resolve_task_ids(db, taxa: dict) -> dict:
    """Best-effort: map each taxon to a Task id whose title/prompt mentions it (None if absent)."""
    from app.models import Task

    resolved = dict(taxa)
    for taxon in resolved:
        if resolved[taxon] is not None:
            continue
        row = (
            db.query(Task)
            .filter((Task.title.ilike(f"%{taxon}%")) | (Task.prompt.ilike(f"%{taxon}%")))
            .first()
        )
        resolved[taxon] = row.id if row else None
    return resolved


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--taxa",
        default=",".join(RECON_TAXA),
        help="comma-separated taxa (default: the 6 recon species)",
    )
    ap.add_argument(
        "--live",
        action="store_true",
        help="use the real structured-DB + Anthropic enrichment sources (network)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="search-only cost report: Wikidata + Europe PMC counts; no LLM calls, no DB writes, no spend",
    )
    args = ap.parse_args()

    if not args.live and not args.dry_run:
        print(
            "refusing to run real sourcing without --live "
            "(performs live Wikidata/Europe PMC/ghostcite/Anthropic calls with API spend); "
            "use --dry-run for a no-spend search-only preview.",
            file=sys.stderr,
        )
        return 2

    if args.dry_run:
        return dry_run_report([t.strip() for t in args.taxa.split(",") if t.strip()])

    from app.database import SessionLocal

    taxa = {t.strip(): None for t in args.taxa.split(",") if t.strip()}
    with SessionLocal() as db:
        taxa = _resolve_task_ids(db, taxa)
        written = 0
        for taxon, task_id in taxa.items():
            traits = build_rubric_traits(taxon, verify_fn=_live_verify_fn)
            if not traits:
                raise RuntimeError(
                    f"no usable traits for {taxon!r} after sourcing+verification; "
                    "refusing to write an empty rubric (would skip judging)."
                )
            upsert_rubric(db, taxon, task_id, traits)
            written += 1
            print(f"wrote rubric for {taxon} (task={task_id}): {len(traits)} traits")
    print({"rubrics": written})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
