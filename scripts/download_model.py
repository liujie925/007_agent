#!/usr/bin/env python3
"""Download a model snapshot from ModelScope into a local directory.

Standard-library only (no `modelscope` package needed), with:
  * skip-if-complete check (no network access when the model is already present)
  * resumable/parallel downloads (HTTP Range + `.part` files)
  * size and sha256 verification
  * disk-space preflight

Examples:
  python3 scripts/download_model.py --repo-id Qwen/Qwen3.5-27B \\
      --local-dir /data/models/Qwen3.5-27B
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_REPO_ID = "Qwen/Qwen3.5-27B"
DEFAULT_LOCAL_DIR = "/data/models/Qwen3.5-27B"
DEFAULT_ENDPOINT = "https://www.modelscope.cn"
DEFAULT_REVISION = "master"
MANIFEST_NAME = ".download_manifest.json"
USER_AGENT = "007_agent-model-downloader/1.0"
CHUNK = 8 * 1024 * 1024


def log(msg: str) -> None:
    print(f"[download_model] {msg}", flush=True)


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def http_json(url: str, retries: int = 5, timeout: float = 60.0) -> dict:
    last_err: object = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - network errors vary by platform
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(min(2**attempt, 10))
    raise RuntimeError(f"failed to fetch {url}: {last_err}")


def list_repo_files(
    endpoint: str, repo_id: str, revision: str, root: str = "", _seen: set | None = None
) -> list[dict]:
    """Return a flat list of file entries {path, size, sha256, is_lfs}."""
    if _seen is None:
        _seen = set()
    query = urllib.parse.urlencode({"Revision": revision, "Root": root})
    url = f"{endpoint.rstrip('/')}/api/v1/models/{repo_id}/repo/files?{query}"
    data = http_json(url)
    if int(data.get("Code", 0)) != 200:
        raise RuntimeError(f"ModelScope API error: {data.get('Message') or data}")
    files: list[dict] = []
    for item in (data.get("Data") or {}).get("Files") or []:
        name = str(item.get("Name") or item.get("Path") or "")
        if not name:
            continue
        ftype = str(item.get("Type") or "blob").lower()
        if ftype in ("tree", "dir", "directory") or item.get("Type") == 1:
            sub_root = f"{root.rstrip('/')}/{name}".lstrip("/")
            if sub_root not in _seen:
                _seen.add(sub_root)
                files.extend(list_repo_files(endpoint, repo_id, revision, sub_root, _seen))
            continue
        sha = str(item.get("Sha256") or "").strip().lower()
        if len(sha) != 64:
            sha = ""
        files.append(
            {
                "path": f"{root.rstrip('/')}/{name}".lstrip("/"),
                "size": int(item.get("Size") or 0),
                "sha256": sha,
                "is_lfs": bool(item.get("IsLFS")),
            }
        )
    return files


def is_model_complete(local_dir: Path) -> bool:
    """Heuristic completeness check that works offline (no network)."""
    local_dir = Path(local_dir)
    config = local_dir / "config.json"
    if not config.is_file() or config.stat().st_size == 0:
        return False
    try:
        json.loads(config.read_text(encoding="utf-8"))
    except Exception:
        return False

    manifest = local_dir / MANIFEST_NAME
    if manifest.is_file():
        try:
            meta = json.loads(manifest.read_text(encoding="utf-8"))
            files = meta.get("files") or {}
            if files:
                ok = True
                for rel, info in files.items():
                    p = local_dir / rel
                    size = int((info or {}).get("size") or 0)
                    if not p.is_file() or (size and p.stat().st_size != size):
                        ok = False
                        break
                if ok:
                    return True
        except Exception:
            pass

    tokenizer_ok = (local_dir / "tokenizer.json").is_file() or (
        (local_dir / "vocab.json").is_file() and (local_dir / "merges.txt").is_file()
    )
    if not tokenizer_ok or not (local_dir / "tokenizer_config.json").is_file():
        return False

    index = local_dir / "model.safetensors.index.json"
    if index.is_file():
        try:
            data = json.loads(index.read_text(encoding="utf-8"))
            shards = sorted(set((data.get("weight_map") or {}).values()))
        except Exception:
            return False
        if not shards:
            return False
        return all(
            (local_dir / s).is_file() and (local_dir / s).stat().st_size > 0
            for s in shards
        )

    shards = list(local_dir.glob("*.safetensors"))
    return bool(shards) and all(s.stat().st_size > 0 for s in shards)


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _verify_and_finalize(
    part: Path, target: Path, expected_size: int, expected_sha: str
) -> None:
    size = part.stat().st_size
    if expected_size and size != expected_size:
        raise IOError(f"size mismatch: got {size}, expected {expected_size}")
    if expected_sha:
        actual = _sha256_of(part)
        if actual != expected_sha:
            try:
                part.unlink()
            except OSError:
                pass
            raise IOError(f"sha256 mismatch: got {actual[:16]}..., expected {expected_sha[:16]}...")
    os.replace(part, target)


def download_one(
    endpoint: str,
    repo_id: str,
    revision: str,
    entry: dict,
    local_dir: Path,
    *,
    retries: int = 6,
    verify_sha: bool = True,
) -> bool:
    """Download one file if missing/incomplete. Returns True if bytes were fetched."""
    rel = entry["path"]
    expected_size = int(entry.get("size") or 0)
    expected_sha = str(entry.get("sha256") or "") if verify_sha else ""
    target = local_dir / rel
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.is_file() and (not expected_size or target.stat().st_size == expected_size):
        return False

    part = target.with_name(target.name + ".part")
    if target.is_file():
        # A final-named but wrong-sized file: resume from it when it is smaller.
        if expected_size and target.stat().st_size < expected_size:
            os.replace(target, part)
        else:
            target.unlink()

    url = (
        f"{endpoint.rstrip('/')}/models/{repo_id}/resolve/"
        f"{urllib.parse.quote(revision)}/{urllib.parse.quote(rel)}"
    )
    last_err: object = None
    for attempt in range(retries):
        try:
            offset = part.stat().st_size if part.is_file() else 0
            if expected_size and offset > expected_size:
                part.unlink()
                offset = 0
            elif expected_size and offset == expected_size and part.is_file():
                _verify_and_finalize(part, target, expected_size, expected_sha)
                return True

            headers = {"User-Agent": USER_AGENT}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            req = urllib.request.Request(url, headers=headers)
            try:
                resp = urllib.request.urlopen(req, timeout=120)
            except urllib.error.HTTPError as exc:
                if exc.code == 416 and part.is_file():
                    _verify_and_finalize(part, target, expected_size, expected_sha)
                    return True
                raise
            with resp:
                status = getattr(resp, "status", 200)
                content_range = resp.headers.get("Content-Range", "") or ""
                # Some servers (ModelScope CDN) answer a Range request with HTTP 200
                # plus Content-Range instead of 206; treat that as a partial response.
                partial = status == 206 or content_range.startswith(f"bytes {offset}-")
                if offset and partial:
                    mode = "ab"
                else:
                    # Server ignored Range or fresh request: restart the file.
                    mode = "wb"
                    offset = 0
                with open(part, mode) as f:
                    while True:
                        chunk = resp.read(CHUNK)
                        if not chunk:
                            break
                        f.write(chunk)
            _verify_and_finalize(part, target, expected_size, expected_sha)
            return True
        except Exception as exc:  # noqa: BLE001 - retry any transient fetch/verify error
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"failed to download {rel}: {last_err}")


def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024.0 or unit == "TiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    return f"{n:.1f} TiB"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo-id", default=os.environ.get("AGENT_MODEL_REPO_ID", DEFAULT_REPO_ID))
    ap.add_argument("--local-dir", default=os.environ.get("AGENT_MODEL_DIR", DEFAULT_LOCAL_DIR))
    ap.add_argument("--revision", default=os.environ.get("AGENT_MODEL_REVISION", DEFAULT_REVISION))
    ap.add_argument("--endpoint", default=os.environ.get("AGENT_MODEL_ENDPOINT", DEFAULT_ENDPOINT))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="list files and disk plan, download nothing")
    ap.add_argument("--no-verify-sha", action="store_true", help="skip sha256 verification (size only)")
    args = ap.parse_args(argv)

    local_dir = Path(args.local_dir).expanduser()
    if is_model_complete(local_dir):
        log(f"model already present at {local_dir} (all files complete), skipping download")
        return 0

    log(f"resolving {args.repo_id}@{args.revision} from {args.endpoint} -> {local_dir}")
    try:
        files = list_repo_files(args.endpoint, args.repo_id, args.revision)
    except Exception as exc:  # noqa: BLE001
        log(f"ERROR: cannot list remote files: {exc}")
        return 1
    if not files:
        log("ERROR: remote file list is empty")
        return 1

    total = sum(int(f.get("size") or 0) for f in files)
    missing = 0
    for f in files:
        p = local_dir / f["path"]
        size = int(f.get("size") or 0)
        have = p.stat().st_size if p.is_file() else 0
        if not (p.is_file() and (not size or have == size)):
            part = p.with_name(p.name + ".part")
            part_size = part.stat().st_size if part.is_file() else 0
            if part_size <= size:
                missing += max(0, size - max(have if p.is_file() else 0, part_size))
            else:
                missing += size
    log(f"{len(files)} files, total {_fmt_bytes(total)}; need to fetch about {_fmt_bytes(missing)}")

    local_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(local_dir).free
    if missing and free < missing + 1024**3:
        log(
            f"ERROR: not enough disk space at {local_dir}: need ~{_fmt_bytes(missing)} + 1 GiB margin, "
            f"available {_fmt_bytes(free)}. Free space or pass --local-dir."
        )
        return 2

    if args.dry_run:
        for f in files:
            log(f"  {f['path']}  {_fmt_bytes(int(f.get('size') or 0))}")
        log("dry-run complete; nothing downloaded")
        return 0

    verify_sha = not args.no_verify_sha
    workers = max(1, min(int(args.workers), len(files)))
    done_bytes = 0
    downloaded_any = False
    errors: list[str] = []
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(
                download_one,
                args.endpoint,
                args.repo_id,
                args.revision,
                f,
                local_dir,
                verify_sha=verify_sha,
            ): f
            for f in files
        }
        completed = 0
        for fut in concurrent.futures.as_completed(future_map):
            f = future_map[fut]
            completed += 1
            try:
                fetched = fut.result()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{f['path']}: {exc}")
                log(f"[{completed}/{len(files)}] FAILED {f['path']}: {exc}")
                continue
            if fetched:
                downloaded_any = True
                done_bytes += int(f.get("size") or 0)
            log(
                f"[{completed}/{len(files)}] {'downloaded' if fetched else 'cached'} "
                f"{f['path']} ({_fmt_bytes(int(f.get('size') or 0))})"
            )
    if errors:
        log(f"ERROR: {len(errors)} file(s) failed:")
        for e in errors:
            log(f"  - {e}")
        log("re-run the same command to resume (completed files are skipped)")
        return 1

    manifest = {
        "repo_id": args.repo_id,
        "revision": args.revision,
        "endpoint": args.endpoint,
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "total_bytes": total,
        "files": {
            f["path"]: {"size": int(f.get("size") or 0), "sha256": f.get("sha256", "")}
            for f in files
        },
    }
    _atomic_write_json(local_dir / MANIFEST_NAME, manifest)
    if not is_model_complete(local_dir):
        log(f"ERROR: download finished but completeness check failed for {local_dir}")
        return 1
    log(
        f"model ready at {local_dir} ({_fmt_bytes(total)}"
        + (f", fetched {_fmt_bytes(done_bytes)} in {time.time() - t0:.1f}s" if downloaded_any else "")
        + ")"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
