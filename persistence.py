"""
Persistence layer using GitHub Gist for the Doc-RAG Streamlit app.

Stores:
  - PDF documents (base64-encoded) with metadata
  - Chat history (JSON serialized)
  - Cached embeddings (numpy arrays as base64)

All data is stored in a single private GitHub Gist with multiple files:
  - _manifest.json  → list of documents + metadata
  - doc_<hash>.b64  → base64-encoded PDF bytes for each document
  - _chat_history.json → serialized chat history
  - _embeddings_<hash>.b64 → cached embeddings per document
"""

import base64
import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import requests
import streamlit as st

logger = logging.getLogger(__name__)

GITHUB_API = "https://api.github.com"
# Gist file size limit is 1 MB per file for display, but API allows up to
# ~100 MB. We split large PDFs into 900 KB chunks to stay safe.
CHUNK_SIZE_BYTES = 900_000


def _doc_hash(filename: str, pdf_bytes: bytes) -> str:
    """Deterministic short hash for a document."""
    h = hashlib.sha256(pdf_bytes).hexdigest()[:12]
    return f"{filename.replace(' ', '_').replace('.', '_')}_{h}"


class GistDocumentStore:
    """Persist documents and chat history in a private GitHub Gist."""

    def __init__(self, github_token: str, gist_id: str | None = None):
        self.token = github_token
        self.gist_id = gist_id
        self.headers = {
            "Authorization": f"token {self.token}",
            "Accept": "application/vnd.github.v3+json",
        }
        self._manifest_cache: dict | None = None

    # ── Gist CRUD ─────────────────────────────────────────────────────

    def _create_gist(self) -> str:
        """Create a new private Gist and return its ID."""
        payload = {
            "description": "Doc-RAG Persistent Storage (auto-managed)",
            "public": False,
            "files": {
                "_manifest.json": {
                    "content": json.dumps(
                        {"documents": [], "created_at": datetime.now(timezone.utc).isoformat()},
                        indent=2,
                    )
                },
                "_chat_history.json": {"content": json.dumps([], indent=2)},
            },
        }
        resp = requests.post(f"{GITHUB_API}/gists", json=payload, headers=self.headers, timeout=30)
        resp.raise_for_status()
        gist_id = resp.json()["id"]
        logger.info("Created new Gist: %s", gist_id)
        self.gist_id = gist_id
        return gist_id

    def _ensure_gist(self) -> str:
        """Return existing Gist ID or create a new one."""
        if self.gist_id:
            # Verify it exists
            resp = requests.get(
                f"{GITHUB_API}/gists/{self.gist_id}", headers=self.headers, timeout=15
            )
            if resp.status_code == 200:
                return self.gist_id
            logger.warning("Gist %s not found (status %d), creating new one", self.gist_id, resp.status_code)
        return self._create_gist()

    def _get_gist(self) -> dict:
        """Fetch the full Gist object."""
        gist_id = self._ensure_gist()
        resp = requests.get(f"{GITHUB_API}/gists/{gist_id}", headers=self.headers, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def _update_gist(self, files: dict, retries: int = 3) -> dict:
        """Update Gist files. files = {filename: {"content": "..."}} or {filename: None} to delete."""
        gist_id = self._ensure_gist()
        payload = {"files": files}
        for attempt in range(retries):
            try:
                resp = requests.patch(
                    f"{GITHUB_API}/gists/{gist_id}",
                    json=payload,
                    headers=self.headers,
                    timeout=60,
                )
                resp.raise_for_status()
                self._manifest_cache = None  # invalidate cache
                return resp.json()
            except requests.exceptions.RequestException as e:
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"Failed to update Gist after {retries} attempts: {e}") from e

    def _read_gist_file(self, filename: str) -> str | None:
        """Read a single file's content from the Gist."""
        gist = self._get_gist()
        files = gist.get("files", {})
        if filename in files:
            file_info = files[filename]
            # If file is truncated, fetch raw URL
            if file_info.get("truncated"):
                raw_url = file_info.get("raw_url")
                if raw_url:
                    resp = requests.get(raw_url, headers=self.headers, timeout=60)
                    resp.raise_for_status()
                    return resp.text
            return file_info.get("content", "")
        return None

    # ── Manifest ──────────────────────────────────────────────────────

    def _get_manifest(self) -> dict:
        """Read the manifest (document registry)."""
        if self._manifest_cache is not None:
            return self._manifest_cache
        content = self._read_gist_file("_manifest.json")
        if content:
            self._manifest_cache = json.loads(content)
            return self._manifest_cache
        default = {"documents": [], "created_at": datetime.now(timezone.utc).isoformat()}
        self._manifest_cache = default
        return default

    def _save_manifest(self, manifest: dict):
        """Write the manifest back to the Gist."""
        self._update_gist({"_manifest.json": {"content": json.dumps(manifest, indent=2)}})
        self._manifest_cache = manifest

    # ── Document Storage ──────────────────────────────────────────────

    def save_document(self, filename: str, pdf_bytes: bytes) -> str:
        """Save a PDF document. Returns the document ID (hash)."""
        doc_id = _doc_hash(filename, pdf_bytes)
        manifest = self._get_manifest()

        # Check if already saved
        for doc in manifest["documents"]:
            if doc["doc_id"] == doc_id:
                logger.info("Document %s already stored", doc_id)
                return doc_id

        # Encode PDF bytes as base64
        b64_data = base64.b64encode(pdf_bytes).decode("ascii")

        # Split into chunks if needed
        chunks = []
        for i in range(0, len(b64_data), CHUNK_SIZE_BYTES):
            chunks.append(b64_data[i : i + CHUNK_SIZE_BYTES])

        # Upload chunks
        files_update = {}
        chunk_filenames = []
        for i, chunk in enumerate(chunks):
            chunk_filename = f"doc_{doc_id}_part{i}.b64"
            files_update[chunk_filename] = {"content": chunk}
            chunk_filenames.append(chunk_filename)

        self._update_gist(files_update)

        # Update manifest
        doc_entry = {
            "doc_id": doc_id,
            "filename": filename,
            "size_bytes": len(pdf_bytes),
            "chunk_files": chunk_filenames,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
        }
        manifest["documents"].append(doc_entry)
        self._save_manifest(manifest)

        logger.info("Saved document %s (%d bytes, %d chunks)", filename, len(pdf_bytes), len(chunks))
        return doc_id

    def list_documents(self) -> list[dict]:
        """List all stored documents with metadata."""
        manifest = self._get_manifest()
        return manifest.get("documents", [])

    def load_document(self, doc_id: str) -> bytes | None:
        """Load PDF bytes for a specific document."""
        manifest = self._get_manifest()
        doc_entry = None
        for doc in manifest["documents"]:
            if doc["doc_id"] == doc_id:
                doc_entry = doc
                break

        if not doc_entry:
            return None

        # Reassemble from chunks
        b64_parts = []
        for chunk_filename in doc_entry["chunk_files"]:
            content = self._read_gist_file(chunk_filename)
            if content is None:
                logger.error("Missing chunk file: %s", chunk_filename)
                return None
            b64_parts.append(content)

        b64_data = "".join(b64_parts)
        return base64.b64decode(b64_data)

    def load_all_documents(self) -> list[tuple[str, bytes]]:
        """Load all stored documents as (filename, pdf_bytes) pairs."""
        docs = self.list_documents()
        result = []
        for doc in docs:
            pdf_bytes = self.load_document(doc["doc_id"])
            if pdf_bytes:
                result.append((doc["filename"], pdf_bytes))
            else:
                logger.warning("Could not load document %s", doc["doc_id"])
        return result

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document and its chunk files."""
        manifest = self._get_manifest()
        doc_entry = None
        remaining = []
        for doc in manifest["documents"]:
            if doc["doc_id"] == doc_id:
                doc_entry = doc
            else:
                remaining.append(doc)

        if not doc_entry:
            return False

        # Delete chunk files from Gist (set to None)
        files_update = {}
        for chunk_filename in doc_entry["chunk_files"]:
            files_update[chunk_filename] = None

        # Also delete embedding files if they exist
        for emb_file in doc_entry.get("embedding_files", []):
            files_update[emb_file] = None

        self._update_gist(files_update)

        # Update manifest
        manifest["documents"] = remaining
        self._save_manifest(manifest)

        logger.info("Deleted document %s", doc_id)
        return True

    # ── Embeddings Cache ──────────────────────────────────────────────

    def save_embeddings(self, doc_id: str, embeddings: np.ndarray):
        """Cache embeddings for a document."""
        b64_data = base64.b64encode(embeddings.tobytes()).decode("ascii")
        meta = {"shape": list(embeddings.shape), "dtype": str(embeddings.dtype)}
        content = json.dumps({"meta": meta, "data": b64_data})

        # Split if needed
        chunks = []
        for i in range(0, len(content), CHUNK_SIZE_BYTES):
            chunks.append(content[i : i + CHUNK_SIZE_BYTES])

        files_update = {}
        for i, chunk in enumerate(chunks):
            files_update[f"emb_{doc_id}_part{i}.b64"] = {"content": chunk}
        self._update_gist(files_update)

        # Save embedding metadata in manifest
        manifest = self._get_manifest()
        for doc in manifest["documents"]:
            if doc["doc_id"] == doc_id:
                doc["embedding_files"] = list(files_update.keys())
                doc["embedding_shape"] = list(embeddings.shape)
                break
        self._save_manifest(manifest)

    def load_embeddings(self, doc_id: str) -> np.ndarray | None:
        """Load cached embeddings for a document."""
        manifest = self._get_manifest()
        doc_entry = None
        for doc in manifest["documents"]:
            if doc["doc_id"] == doc_id:
                doc_entry = doc
                break

        if not doc_entry or "embedding_files" not in doc_entry:
            return None

        parts = []
        for emb_file in doc_entry["embedding_files"]:
            content = self._read_gist_file(emb_file)
            if content is None:
                return None
            parts.append(content)

        full_content = "".join(parts)
        try:
            obj = json.loads(full_content)
            meta = obj["meta"]
            raw_bytes = base64.b64decode(obj["data"])
            arr = np.frombuffer(raw_bytes, dtype=np.dtype(meta["dtype"]))
            return arr.reshape(meta["shape"])
        except Exception as e:
            logger.error("Failed to load embeddings for %s: %s", doc_id, e)
            return None

    # ── Chat History ──────────────────────────────────────────────────

    def save_chat_history(self, chat_history: list):
        """Save chat history to the Gist."""
        # Serialize: strip non-serializable parts from source_info
        serializable = []
        for role, message, source_info in chat_history:
            # Only keep the answer text, not the full retrieval report (too large)
            compact_info = {}
            if isinstance(source_info, dict):
                report = source_info.get("retrieval_report", {})
                compact_info = {
                    "answer_mode": report.get("answer_mode", ""),
                    "relevance_passed": report.get("relevance_check", {}).get("passed", None),
                }
            serializable.append({
                "role": role,
                "message": message,
                "source_summary": compact_info,
            })

        content = json.dumps(serializable, indent=2, default=str)
        self._update_gist({"_chat_history.json": {"content": content}})

    def load_chat_history(self) -> list:
        """Load chat history from the Gist."""
        content = self._read_gist_file("_chat_history.json")
        if not content:
            return []
        try:
            data = json.loads(content)
            # Convert back to tuple format: (role, message, source_info)
            history = []
            for item in data:
                history.append((
                    item["role"],
                    item["message"],
                    item.get("source_summary", {}),
                ))
            return history
        except (json.JSONDecodeError, KeyError) as e:
            logger.error("Failed to load chat history: %s", e)
            return []

    def clear_chat_history(self):
        """Clear saved chat history."""
        self._update_gist({"_chat_history.json": {"content": json.dumps([], indent=2)}})


def get_document_store() -> GistDocumentStore | None:
    """Get or create the document store from Streamlit secrets."""
    try:
        github_token = st.secrets.get("GITHUB_TOKEN")
    except (KeyError, FileNotFoundError):
        github_token = None

    if not github_token:
        import os
        github_token = os.environ.get("GITHUB_TOKEN")

    if not github_token:
        return None

    try:
        gist_id = st.secrets.get("GIST_ID", "")
    except (KeyError, FileNotFoundError):
        gist_id = ""

    if not gist_id:
        import os
        gist_id = os.environ.get("GIST_ID", "")

    store = GistDocumentStore(github_token, gist_id if gist_id else None)

    # Auto-create gist if needed and cache the ID
    if not gist_id:
        new_id = store._ensure_gist()
        st.info(
            f"📌 **New Gist created!** Add this to your Streamlit secrets:\n\n"
            f'`GIST_ID = "{new_id}"`\n\n'
            f"This ensures your documents persist across deployments."
        )

    return store
