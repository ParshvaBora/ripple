"""One small JSON document per visitor: holdings, watchlist, saved price lines.

  SUPABASE_URL + SUPABASE_KEY set  -> a Supabase table (permanent; docs/SETUP.md)
  otherwise                        -> data/private/users/<key>.json on this disk
                                      (a free host's disk is wiped when it restarts)
The key is a one-way hash of the e-mail, so no address is stored.
"""

import hashlib
import json
import os
from pathlib import Path

import requests

TABLE = "user_docs"  # columns: key text primary key, doc jsonb


def key_of(email: str) -> str:
    return hashlib.sha256(email.strip().lower().encode()).hexdigest()[:24]


def permanent() -> bool:
    return bool(os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_KEY"))


def _call(method: str, params: dict | None = None, **kw):
    k = os.environ["SUPABASE_KEY"]
    h = {"apikey": k, "Authorization": f"Bearer {k}", "Prefer": "resolution=merge-duplicates"}
    r = requests.request(
        method,
        f"{os.environ['SUPABASE_URL'].rstrip('/')}/rest/v1/{TABLE}",
        params=params,
        headers=h,
        timeout=10,
        **kw,
    )
    r.raise_for_status()
    return r


def load(key: str, root: Path) -> dict:
    """The saved document, or {} when there is none."""
    if permanent():
        rows = _call("GET", {"key": f"eq.{key}", "select": "doc"}).json()
        return rows[0]["doc"] if rows else {}
    f = Path(root) / f"{key}.json"
    return json.loads(f.read_text()) if f.exists() else {}


def save(key: str, doc: dict, root: Path) -> None:
    if permanent():
        _call("POST", json={"key": key, "doc": doc})
        return
    f = Path(root) / f"{key}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(doc))


def delete(key: str, root: Path) -> None:
    if permanent():
        _call("DELETE", {"key": f"eq.{key}"})
        return
    (Path(root) / f"{key}.json").unlink(missing_ok=True)
