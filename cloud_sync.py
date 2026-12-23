"""Automatic GitHub Private-Repo Sync for persistent My Trades & Pool Budgets across Streamlit Cloud restarts."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import requests

from config import PORTFOLIO_CONFIG_FILE, SETTINGS_FILE, TRADES_FILE

_SHA_CACHE: dict[str, str] = {}
_SYNCED_REL_FILES: list[tuple[str, Path]] = [
    ("data/my_trades.json", TRADES_FILE),
    ("data/portfolio_config.json", PORTFOLIO_CONFIG_FILE),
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
            timeout=12,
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
        return text, sha, "ok"
    except Exception as exc:
        return None, None, f"GitHub GET failed: {exc}"


def pull_json_from_github(rel_path: str, local_path: Path) -> tuple[bool, str]:
    """Download a tracked JSON file from GitHub to local_path if present."""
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
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
    return True, f"Synced {rel_path} from {cfg['repo']}@{cfg['branch']}."


def push_json_to_github(rel_path: str, data: Any, commit_msg: str | None = None) -> tuple[bool, str]:
    """Commit JSON data directly to the configured private GitHub repository."""
    cfg = get_github_sync_config()
    if not (cfg["repo"] and cfg["token"]):
        return False, "GitHub sync not configured."

    content_text = json.dumps(data, indent=2)
    b64_content = base64.b64encode(content_text.encode("utf-8")).decode("ascii")
    url = f"https://api.github.com/repos/{cfg['repo']}/contents/{rel_path}"
    sha = _SHA_CACHE.get(rel_path)

    for attempt in range(2):
        if sha is None or attempt == 1:
            _, latest_sha, _ = _fetch_remote_file(cfg, rel_path)
            sha = latest_sha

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
    return all_ok, " | ".join(msgs)


def push_all_to_github() -> tuple[bool, str]:
    """Push current local my_trades.json and portfolio_config.json up to GitHub."""
    if not is_github_sync_enabled():
        return False, "GitHub sync not configured."
    msgs: list[str] = []
    all_ok = True
    for rel_path, local_path in _SYNCED_REL_FILES:
        if local_path.exists():
            try:
                data = json.loads(local_path.read_text(encoding="utf-8"))
            except Exception:
                data = [] if local_path == TRADES_FILE else {}
        else:
            data = [] if local_path == TRADES_FILE else {}
        ok, msg = push_json_to_github(rel_path, data, commit_msg=f"Sync {rel_path} from app")
        all_ok = all_ok and ok
        msgs.append(msg)
    return all_ok, " | ".join(msgs)
