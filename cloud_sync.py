"""Automatic GitHub Private-Repo Sync for persistent My Trades & Pool Budgets across Streamlit Cloud restarts."""

from __future__ import annotations

from datetime import datetime, timezone
import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import requests

from config import DATA_DIR, ETF_PORTFOLIO_FILE, PORTFOLIO_CONFIG_FILE, SETTINGS_FILE, TRADES_FILE

_SHA_CACHE: dict[str, str] = {}
_BASE_HASH_CACHE: dict[str, str] = {}
_SYNCED_REL_FILES: list[tuple[str, Path]] = [
    ("data/my_trades.json", TRADES_FILE),
    ("data/portfolio_config.json", PORTFOLIO_CONFIG_FILE),
    ("data/etf_portfolio.json", ETF_PORTFOLIO_FILE),
    ("data/stock_portfolio_large_next50.json", DATA_DIR / "stock_portfolio_large_next50.json"),
    ("data/stock_portfolio_midcap_150.json", DATA_DIR / "stock_portfolio_midcap_150.json"),
]


def get_github_sync_config() -> dict[str, str]:
    """Resolve GitHub sync credentials from alert_settings.json, env vars, or Streamlit st.secrets."""
    cfg = {"repo": "", "branch": "main", "token": ""}
    if SETTINGS_FILE.exists():
        try:
            saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                cfg["repo"] = str(saved.get("github_sync_repo") or "").strip()
                cfg["branch"] = str(saved.get("github_sync_branch") or "main").strip() or "main"
                cfg["token"] = str(saved.get("github_sync_token") or "").strip()
        except Exception:
            pass

    env_map = {"repo": "GITHUB_SYNC_REPO", "branch": "GITHUB_SYNC_BRANCH", "token": "GITHUB_SYNC_TOKEN"}
    for k, ek in env_map.items():
        if not cfg[k] and os.getenv(ek):
            cfg[k] = os.getenv(ek, "").strip()

    try:
        import streamlit as st

        for k, ek in env_map.items():
            if not cfg[k] and ek in st.secrets:
                cfg[k] = str(st.secrets[ek]).strip()
    except Exception:
        pass

    cfg["branch"] = cfg["branch"] or "main"
    return cfg


def is_github_sync_enabled() -> bool:
    cfg = get_github_sync_config()
    return bool(cfg["repo"] and cfg["token"] and "/" in cfg["repo"])


def _gh_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _fetch_remote_file(cfg: dict[str, str], rel_path: str) -> tuple[str | None, str | None, str]:
    """Return (decoded_text, sha, status_note) from GitHub Contents API."""
    url = f"https://api.github.com/repos/{cfg['repo']}/contents/{rel_path}"
    try:
        resp = requests.get(
            url,
            headers=_gh_headers(cfg["token"]),
            params={"ref": cfg["branch"]},
            timeout=4,
        )
        if resp.status_code == 404:
            return None, None, "not_found"
        if resp.status_code != 200:
            return None, None, f"GitHub GET {resp.status_code}: {resp.text[:140]}"
        payload = resp.json()
        sha = str(payload.get("sha") or "")
        raw_b64 = str(payload.get("content") or "")
        text = base64.b64decode(raw_b64).decode("utf-8") if raw_b64 else ""
        if sha:
            _SHA_CACHE[rel_path] = sha
            _BASE_HASH_CACHE[rel_path] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return text, sha, "ok"
    except Exception as exc:
        err_s = str(exc)
        if "NameResolutionError" in err_s or "Failed to resolve" in err_s or "ConnectionError" in err_s:
            return None, None, "Offline / DNS unreachable (api.github.com) — using local data."
        return None, None, f"GitHub GET failed: {err_s[:120]}"


def pull_json_from_github(rel_path: str, local_path: Path) -> tuple[bool, str]:
    """Download a tracked JSON file from GitHub and merge with any unsent local changes."""
    cfg = get_github_sync_config()
    if not (cfg["repo"] and cfg["token"]):
        return False, "GitHub sync not configured."
    text, _, status = _fetch_remote_file(cfg, rel_path)
    if status == "not_found":
        return True, f"{rel_path} not in repo yet (will create on first save)."
    if text is None:
        return False, status
    try:
        parsed = json.loads(text)
    except Exception as exc:
        return False, f"Invalid JSON in {rel_path}: {exc}"

    merged_note = ""
    if local_path.exists():
        try:
            local_parsed = json.loads(local_path.read_text(encoding="utf-8"))
            is_trades = rel_path.endswith("my_trades.json")
            if (is_trades and isinstance(local_parsed, list) and isinstance(parsed, list)) or (
                not is_trades and isinstance(local_parsed, dict) and isinstance(parsed, dict)
            ):
                merged = _merge_json_on_conflict(rel_path, local_parsed, text)
                if merged != parsed:
                    parsed = merged
                    merged_note = " (merged unsent local edits)"
        except Exception:
            pass

    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
    return True, f"Synced {rel_path} from {cfg['repo']}@{cfg['branch']}{merged_note}."


def _parse_ts_utc(raw: Any) -> datetime | None:
    """Parse an ISO datetime or YYYY-MM-DD date string into a timezone-aware UTC datetime."""
    txt = str(raw or "").strip()
    if not txt:
        return None
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(txt)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _is_empty_payload(rel_path: str, data: Any) -> bool:
    if rel_path.endswith("my_trades.json"):
        return isinstance(data, list) and len(data) == 0
    if rel_path.endswith("portfolio_config.json"):
        return isinstance(data, dict) and len(data) == 0
    return False


def _merge_json_on_conflict(rel_path: str, local_data: Any, remote_text: str | None) -> Any:
    """Merge local and remote payloads on GitHub 409/422 conflicts so two devices don't clobber each other."""
    if not remote_text:
        return local_data
    try:
        remote_data = json.loads(remote_text)
    except Exception:
        return local_data

    if rel_path.endswith("my_trades.json") and isinstance(local_data, list) and isinstance(remote_data, list):
        by_id: dict[str, dict[str, Any]] = {}
        for item in remote_data:
            if isinstance(item, dict):
                tid = str(item.get("id") or "")
                if tid:
                    by_id[tid] = dict(item)
        for item in local_data:
            if not isinstance(item, dict):
                continue
            tid = str(item.get("id") or "")
            if not tid:
                continue
            if tid not in by_id:
                by_id[tid] = dict(item)
            else:
                rem = by_id[tid]
                loc_dt = _parse_ts_utc(item.get("updated_at") or item.get("deleted_at") or item.get("exit_date") or item.get("buy_date"))
                rem_dt = _parse_ts_utc(rem.get("updated_at") or rem.get("deleted_at") or rem.get("exit_date") or rem.get("buy_date"))
                loc_deleted = bool(item.get("deleted"))
                rem_deleted = bool(rem.get("deleted"))
                if rem_deleted and rem_dt is None and not loc_deleted:
                    # Never resurrect a soft-deleted trade solely because it lacks a timestamp
                    continue
                if loc_dt is not None and rem_dt is not None:
                    if loc_dt > rem_dt or (loc_dt == rem_dt and loc_deleted and not rem_deleted):
                        by_id[tid] = dict(item)
                elif loc_dt is not None and rem_dt is None:
                    by_id[tid] = dict(item)
                # Remote wins when both lack timestamps or only remote has a timestamp
        merged = list(by_id.values())
        merged.sort(key=lambda t: (str(t.get("buy_date") or ""), str(t.get("symbol") or ""), str(t.get("id") or "")))
        return merged

    if rel_path.endswith("portfolio_config.json") and isinstance(local_data, dict) and isinstance(remote_data, dict):
        merged_cfg = dict(remote_data)
        loc_top_dt = _parse_ts_utc(local_data.get("updated_at"))
        rem_top_dt = _parse_ts_utc(remote_data.get("updated_at"))
        local_top_newer = (
            (loc_top_dt is not None and rem_top_dt is not None and loc_top_dt > rem_top_dt)
            or (loc_top_dt is not None and rem_top_dt is None)
        )
        # Remote wins on tie/missing timestamps (prevents stale default 10L from clobbering GitHub pool)
        if local_top_newer:
            for k, v in local_data.items():
                if k != "profiles":
                    merged_cfg[k] = v
        else:
            for k, v in local_data.items():
                if k != "profiles" and k not in remote_data:
                    merged_cfg[k] = v

        rem_profiles = remote_data.get("profiles") if isinstance(remote_data.get("profiles"), dict) else {}
        loc_profiles = local_data.get("profiles") if isinstance(local_data.get("profiles"), dict) else {}
        merged_profiles = {k: dict(v) if isinstance(v, dict) else v for k, v in rem_profiles.items()}
        for pk, lv in loc_profiles.items():
            if pk not in merged_profiles:
                merged_profiles[pk] = dict(lv) if isinstance(lv, dict) else lv
                continue
            rv = merged_profiles[pk]
            if isinstance(lv, dict) and isinstance(rv, dict):
                l_dt = _parse_ts_utc(lv.get("updated_at"))
                r_dt = _parse_ts_utc(rv.get("updated_at"))
                if (l_dt is not None and r_dt is not None and l_dt > r_dt) or (l_dt is not None and r_dt is None):
                    merged_profiles[pk] = dict(lv)
        if merged_profiles:
            merged_cfg["profiles"] = merged_profiles
        return merged_cfg

    return local_data


def push_json_to_github(rel_path: str, data: Any, commit_msg: str | None = None) -> tuple[bool, str]:
    """Commit JSON data directly to the configured private GitHub repository, merging on 409/422 conflicts."""
    cfg = get_github_sync_config()
    if not (cfg["repo"] and cfg["token"]):
        return False, "GitHub sync not configured."

    payload_data = data
    url = f"https://api.github.com/repos/{cfg['repo']}/contents/{rel_path}"
    sha = _SHA_CACHE.get(rel_path)
    is_empty_local = _is_empty_payload(rel_path, payload_data)

    for attempt in range(2):
        if sha is None or attempt == 1 or is_empty_local:
            prev_base_hash = _BASE_HASH_CACHE.get(rel_path)
            remote_text, latest_sha, _ = _fetch_remote_file(cfg, rel_path)
            sha = latest_sha
            if remote_text is not None:
                if is_empty_local:
                    try:
                        rem_parsed = json.loads(remote_text)
                    except Exception:
                        rem_parsed = None
                    if rem_parsed is not None and not _is_empty_payload(rel_path, rem_parsed):
                        return False, f"Aborted {rel_path} push: refusing to overwrite populated remote file with empty local payload."
                remote_hash = hashlib.sha256(remote_text.encode("utf-8")).hexdigest()
                if attempt == 1 or (prev_base_hash is None or remote_hash != prev_base_hash):
                    payload_data = _merge_json_on_conflict(rel_path, payload_data, remote_text)
                    for r_rel, local_p in _SYNCED_REL_FILES:
                        if r_rel == rel_path:
                            try:
                                local_p.parent.mkdir(parents=True, exist_ok=True)
                                local_p.write_text(json.dumps(payload_data, indent=2), encoding="utf-8")
                            except Exception:
                                pass

        content_text = json.dumps(payload_data, indent=2)
        b64_content = base64.b64encode(content_text.encode("utf-8")).decode("ascii")
        body: dict[str, Any] = {
            "message": commit_msg or f"Sync {rel_path} via Triple EMA Scanner",
            "content": b64_content,
            "branch": cfg["branch"],
        }
        if sha:
            body["sha"] = sha

        try:
            resp = requests.put(url, headers=_gh_headers(cfg["token"]), json=body, timeout=15)
            if resp.status_code in (200, 201):
                new_sha = str(resp.json().get("content", {}).get("sha") or "")
                if new_sha:
                    _SHA_CACHE[rel_path] = new_sha
                _BASE_HASH_CACHE[rel_path] = hashlib.sha256(content_text.encode("utf-8")).hexdigest()
                return True, f"Saved {rel_path} to GitHub ({cfg['repo']})."
            if resp.status_code in (409, 422) and attempt == 0:
                continue
            return False, f"GitHub PUT {resp.status_code}: {resp.text[:160]}"
        except Exception as exc:
            return False, f"GitHub PUT failed: {exc}"
    return False, "GitHub sync retry exhausted."


def sync_all_from_github() -> tuple[bool, str]:
    """Pull both my_trades.json and portfolio_config.json from GitHub."""
    if not is_github_sync_enabled():
        return False, "GitHub sync not configured."
    msgs: list[str] = []
    all_ok = True
    for rel_path, local_path in _SYNCED_REL_FILES:
        ok, msg = pull_json_from_github(rel_path, local_path)
        all_ok = all_ok and ok
        msgs.append(msg)
        if not ok and "Offline / DNS unreachable" in msg:
            break
    return all_ok, " | ".join(msgs)


def push_all_to_github() -> tuple[bool, str]:
    """Push current local my_trades.json and portfolio_config.json up to GitHub (aborting if any file is corrupt)."""
    if not is_github_sync_enabled():
        return False, "GitHub sync not configured."
    msgs: list[str] = []
    all_ok = True
    for rel_path, local_path in _SYNCED_REL_FILES:
        is_trades = local_path.resolve() == TRADES_FILE.resolve()
        if not local_path.exists():
            msgs.append(f"Skipped {rel_path}: local file does not exist (refusing to overwrite remote).")
            continue
        try:
            raw_text = local_path.read_text(encoding="utf-8")
            if not raw_text.strip():
                raise ValueError("file is empty/truncated")
            data = json.loads(raw_text)
            if is_trades and not isinstance(data, list):
                raise ValueError(f"expected JSON list, got {type(data).__name__}")
            if (not is_trades) and not isinstance(data, dict):
                raise ValueError(f"expected JSON dict, got {type(data).__name__}")
        except Exception as exc:
            all_ok = False
            msgs.append(f"Aborted {rel_path} push: local file is corrupted ({exc}).")
            continue
        ok, msg = push_json_to_github(rel_path, data, commit_msg=f"Sync {rel_path} from app")
        all_ok = all_ok and ok
        msgs.append(msg)
    return all_ok, " | ".join(msgs)
