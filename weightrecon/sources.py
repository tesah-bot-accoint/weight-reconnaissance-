"""Where checkpoint bytes come from: a local folder, or a Hugging Face repo.

Both expose the same three calls, and the remote one uses HTTP range requests,
so a model can be studied without downloading all of it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

from . import ReconError


def safe_name(name: str) -> str:
    """Reject file names (which can come from an untrusted index) that leave the repo."""
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name or "\0" in name:
        raise ReconError(f"unsafe file name in checkpoint: {name!r}")
    return str(path)


class LocalSource:
    remote = False

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser()
        if not self.root.is_dir():
            raise ReconError(f"not a folder: {root}")
        self.label = str(self.root)

    def list_files(self) -> list[str]:
        # Hidden folders hold download caches, not model files.
        found = (p.relative_to(self.root) for p in self.root.rglob("*") if p.is_file())
        return sorted(p.as_posix() for p in found if not any(x.startswith(".") for x in p.parts))

    def _path(self, name: str) -> Path:
        path = self.root / safe_name(name)
        if not path.is_file():
            raise ReconError(f"file not found: {name}")
        return path

    def size(self, name: str) -> int:
        return self._path(name).stat().st_size

    def read(self, name: str, start: int, length: int) -> bytes:
        with open(self._path(name), "rb") as f:
            f.seek(start)
            data = f.read(length)
        if len(data) != length:
            raise ReconError(f"{name} is truncated: wanted {length} bytes at {start}, got {len(data)}")
        return data


class _DropAuthOnNewHost(urllib.request.HTTPRedirectHandler):
    """Hub downloads redirect to a CDN. Never forward the access token there."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        old_url, new_url = urllib.parse.urlsplit(req.full_url), urllib.parse.urlsplit(newurl)
        if new and (old_url.scheme, old_url.netloc) != (new_url.scheme, new_url.netloc):
            new.remove_header("Authorization")
        return new


class HubSource:
    remote = True

    def __init__(self, repo: str, revision: str = "main", endpoint: str | None = None,
                 token: str | None = None, cache_dir: str | Path | None = None):
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
            raise ReconError(f"expected a repo id like org/name, got {repo!r}")
        self.repo = repo
        self.endpoint = (endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
        self.token = token or os.environ.get("HF_TOKEN")
        self._open = urllib.request.build_opener(_DropAuthOnNewHost).open
        self._sizes: dict[str, int] = {}
        rev = urllib.parse.quote(revision, safe="")
        info = json.loads(self._get(f"{self.endpoint}/api/models/{repo}/revision/{rev}")[0])
        # Pin the commit: the repo may change while it is being studied.
        self.sha = info["sha"]
        self._files = sorted(s["rfilename"] for s in info.get("siblings", []))
        self.label = f"{repo}@{self.sha[:12]}"
        base = Path(cache_dir or os.environ.get("WEIGHTRECON_CACHE") or Path.home() / ".cache/weightrecon")
        self.cache = base / hashlib.sha256(f"{self.endpoint}/{repo}@{self.sha}".encode()).hexdigest()[:24]

    def _get(self, url: str, byte_range: tuple[int, int] | None = None):
        headers = {"User-Agent": "weightrecon"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if byte_range:
            headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
        try:
            with self._open(urllib.request.Request(url, headers=headers), timeout=120) as r:
                if byte_range and r.status != 206:
                    raise ReconError("server ignored the range request; download the model and use a local path")
                return r.read(), r.headers
        except urllib.error.HTTPError as e:
            hint = {401: " (private, gated or missing: set HF_TOKEN)", 403: " (accept the licence, or set HF_TOKEN)",
                    404: " (not found, or not released yet)"}.get(e.code, "")
            raise ReconError(f"HTTP {e.code} from the model hub{hint}") from None
        except (urllib.error.URLError, OSError) as e:
            raise ReconError(f"could not reach {self.endpoint}: {getattr(e, 'reason', e)}") from None

    def _url(self, name: str) -> str:
        return f"{self.endpoint}/{self.repo}/resolve/{self.sha}/{urllib.parse.quote(safe_name(name))}"

    def list_files(self) -> list[str]:
        return self._files

    def size(self, name: str) -> int:
        if name not in self._sizes:
            _, headers = self._get(self._url(name), (0, 0))
            self._sizes[name] = int(headers["Content-Range"].rsplit("/", 1)[1])
        return self._sizes[name]

    def read(self, name: str, start: int, length: int) -> bytes:
        if length == 0:
            return b""
        path = self.cache / hashlib.sha256(f"{name}:{start}:{length}".encode()).hexdigest()
        if path.is_file() and path.stat().st_size == length:
            return path.read_bytes()
        data, _ = self._get(self._url(name), (start, start + length - 1))
        if len(data) != length:
            raise ReconError(f"short read from {name}: wanted {length} bytes, got {len(data)}")
        self.cache.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.cache)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
        return data


def open_source(spec: str, revision: str = "main"):
    """A path that exists is local; otherwise `org/name` means the hub."""
    if Path(spec).expanduser().is_dir():
        return LocalSource(spec)
    if spec.startswith("hf:") or re.fullmatch(r"[\w-][\w.-]*/[\w.-]+", spec):
        return HubSource(spec.removeprefix("hf:"), revision)
    raise ReconError(f"{spec!r} is neither a folder nor a hub repo id (org/name)")
