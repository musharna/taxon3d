"""Client for AgriGen's recon-scoring microservice (POST /score).

Microservice boundary (decision D1): bio3d-arena never imports agrigen's heavy 3D deps
(trimesh/open3d/scipy) — it ships GLB bytes over HTTP and gets back the metric bundle.
Base URL is config.RECON_SCORER_URL.
"""

from __future__ import annotations

import httpx


class ScorerError(Exception):
    """Raised when the recon-scoring service is unreachable, returns non-2xx, or answers 2xx
    with a body that is not JSON (a proxy's HTML error page, an empty body)."""


def _call(label: str, base_url: str, path: str, **kwargs) -> dict:
    """POST `base_url + path` and return the decoded JSON answer, or raise ScorerError.

    A `user:password@` in `base_url` is sent as Basic auth (the header httpx would build from
    the URL itself), not as part of the request URL: that URL is printed whole, in this error
    text and in httpx's own `for url '...'`, and score_and_store stores the text in
    Metric.detail, a column the public bundle ships. Decoding the answer is part of the call,
    so a 2xx that is not JSON is a ScorerError like any other failure of the service.
    """
    url = httpx.URL(base_url)
    auth = None
    if url.username or url.password:
        auth = httpx.BasicAuth(url.username, url.password)
        base_url = str(url.copy_with(userinfo=b""))
    try:
        resp = httpx.post(f"{base_url}{path}", auth=auth, **kwargs)
        resp.raise_for_status()
        return resp.json()
    except (httpx.HTTPError, ValueError) as e:  # ValueError: JSONDecodeError, UnicodeDecodeError
        raise ScorerError(f"{label} at {base_url}: {e}") from e


def score_output(
    glb_bytes: bytes,
    species_slug: str,
    *,
    base_url: str,
    n_points: int = 30000,
    tau: float = 0.05,
    scale_cm: float | None = None,
    timeout: float = 120.0,
) -> dict:
    """Score a GLB against a task's held-out GT via the live service (§11/§12 contract).

    Wire format is RAW GLB bytes in the body + query params (no multipart → no
    python-multipart dep). `species_slug` is the GT-bundle task key (e.g. "arabidopsis",
    "zea_mays") — intentionally decoupled from bio3d-arena's Task PKs so the held-out GT
    is reusable across DB resets. `n_points`/`tau`/`scale_cm` are scored confounds, echoed
    back in the response's `metrics.params`. Returns `{task_id, bundle_version, metrics}`.
    """
    params: dict[str, str | int | float] = {
        "task_id": species_slug,
        "n_points": n_points,
        "tau": tau,
    }
    if scale_cm is not None:
        params["scale_cm"] = scale_cm
    return _call(
        "recon scorer",
        base_url,
        "/score",
        params=params,
        content=glb_bytes,  # raw GLB in the body, NOT multipart
        timeout=timeout,
    )


def score_structure(
    record: dict,
    *,
    base_url: str,
    timeout: float = 30.0,
) -> dict:
    """Score a structure-known organ record on the Mode-B *organ-fidelity* axis (§ contract
    2026-06-26). POSTs the record as JSON to `/score_structure` (same service as `/score`,
    no GT bundle required) and returns the explainable board row
    `{species, botanical_fidelity, n_attributes, attributes}` (or `{..., note}` for an
    un-referenced species). `record` is the request body verbatim — a structure sidecar or a
    seed-PD record: `{"species": ..., "leaf_axis_count": ..., ...}`.

    Mirrors `score_output`'s offline handling: any failure (unreachable, non-2xx, a 2xx that is
    not JSON) raises ScorerError so the caller can store status='error' best-effort and never
    crash a batch.
    """
    return _call("structure scorer", base_url, "/score_structure", json=record, timeout=timeout)
