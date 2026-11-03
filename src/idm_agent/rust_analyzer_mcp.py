"""Python-based MCP server that wraps rust-analyzer via the LSP stdio protocol.

Usage (as a subprocess / MCP server):
    python -m idm_agent.rust_analyzer_mcp <workspace_path>

Available MCP tools:
    - get_diagnostics / get_cached_diagnostics
    - get_document_symbols
    - get_definition / get_type_definition
    - get_hover
    - get_references
    - get_implementations
    - workspace_symbol
    - get_code_actions / apply_code_action
    - get_signature_help
    - get_inlay_hints
    - get_call_hierarchy
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP

logger = logging.getLogger(__name__)


def _uri_from_path(path: str) -> str:
    return Path(path).resolve().as_uri()


async def _write_lsp(writer: asyncio.StreamWriter, payload: dict[str, Any]) -> None:
    """Encode payload as an LSP message and write it to writer."""
    body = json.dumps(payload).encode("utf-8")
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    writer.write(header + body)
    await writer.drain()


async def _read_lsp_message(reader: asyncio.StreamReader) -> dict[str, Any] | None:
    """Read one LSP message from *reader*.

    Returns the parsed JSON dict, or None on EOF / parse error.
    """
    headers: dict[str, str] = {}
    while True:
        try:
            raw_line = await reader.readuntil(b"\r\n")
        except (asyncio.IncompleteReadError, ConnectionResetError):
            return None

        line = raw_line.decode("ascii").strip()
        if not line:
            break

        if ":" in line:
            key, _, value = line.partition(":")
            headers[key.strip().lower()] = value.strip()

    content_length_str = headers.get("content-length")
    if content_length_str is None:
        return None

    try:
        content_length = int(content_length_str)
    except ValueError:
        return None

    try:
        body = await reader.readexactly(content_length)
    except asyncio.IncompleteReadError:
        return None

    try:
        return json.loads(body.decode("utf-8"))
    except json.JSONDecodeError:
        return None


class RustAnalyzerSession:
    """Manages a single rust-analyzer subprocess and its LSP state.

    Use as an async context manager::

        async with RustAnalyzerSession() as session:
            await session.start(workspace_path)
            result = await session.get_diagnostics("/path/to/file.rs")

    Or call start / stop explicitly for session-scoped fixtures.
    """

    def __init__(self) -> None:
        # File URI to list of LSP Diagnostic objects
        self.diagnostics_cache: dict[str, list[Any]] = {}
        # URIs for which didOpen has already been sent
        self.opened_uris: set[str] = set()
        # URI to version counter for didChange notifications
        self._did_change_versions: dict[str, int] = {}

        self._request_id_counter: int = 0
        self._pending_requests: dict[int, asyncio.Future[Any]] = {}

        self._lsp_writer: asyncio.StreamWriter | None = None
        self._lsp_process: asyncio.subprocess.Process | None = None
        self._router_task: asyncio.Task[None] | None = None

    async def start(self, workspace_path: str) -> None:
        """Spawn rust-analyzer, start the message router, run LSP handshake."""

        process = await asyncio.create_subprocess_exec(
            "rust-analyzer",
            cwd=workspace_path,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._lsp_process = process

        assert process.stdin is not None
        assert process.stdout is not None

        self._lsp_writer = process.stdin

        self._router_task = asyncio.create_task(
            self._message_router(process.stdout),
            name="lsp-message-router",
        )

        async def _drain_stderr() -> None:
            assert process.stderr is not None
            async for line in process.stderr:
                msg = line.decode(errors="replace").rstrip()
                logger.debug(f"[rust-analyzer stderr] {msg}")

        asyncio.create_task(_drain_stderr(), name="lsp-stderr-drain")

        await self._initialize_lsp(workspace_path)
        logger.info("LSP handshake complete: rust-analyzer is ready")

    async def stop(self) -> None:
        """Terminate the rust-analyzer subprocess and cancel background tasks."""

        if self._router_task is not None:
            self._router_task.cancel()
            self._router_task = None

        process = self._lsp_process
        if process is not None and process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=5.0)
            except TimeoutError:
                process.kill()

        self._lsp_process = None
        self._lsp_writer = None
        logger.info("rust-analyzer subprocess terminated")

    async def __aenter__(self) -> RustAnalyzerSession:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.stop()

    def _next_id(self) -> int:
        self._request_id_counter += 1
        return self._request_id_counter

    async def _send_request(
        self, method: str, params: dict[str, Any]
    ) -> dict[str, Any]:
        """Send an LSP request and await the response."""

        if self._lsp_writer is None:
            msg = "LSP writer not initialized"
            raise RuntimeError(msg)

        req_id = self._next_id()
        loop = asyncio.get_event_loop()
        future: asyncio.Future[Any] = loop.create_future()
        self._pending_requests[req_id] = future

        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params,
        }
        await _write_lsp(self._lsp_writer, payload)
        return await asyncio.wait_for(future, timeout=30.0)

    async def _send_notification(self, method: str, params: dict[str, Any]) -> None:
        """Send an LSP notification (no response expected)."""

        if self._lsp_writer is None:
            msg = "LSP writer not initialized"
            raise RuntimeError(msg)

        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        }
        await _write_lsp(self._lsp_writer, payload)

    async def _message_router(self, reader: asyncio.StreamReader) -> None:
        """Continuously read LSP messages and route them appropriately."""

        while True:
            msg = await _read_lsp_message(reader)
            if msg is None:
                logger.warning(
                    "rust-analyzer stdout closed or returned invalid message"
                )
                break

            msg_id = msg.get("id")
            method = msg.get("method", "")

            if msg_id is not None:
                future = self._pending_requests.pop(msg_id, None)
                if future and not future.done():
                    future.set_result(msg)
                else:
                    logger.debug(f"Received response for unknown id={msg_id}: {method}")

                continue

            # msg_id is None
            if method == "textDocument/publishDiagnostics":
                params = msg.get("params", {})
                uri: str = params.get("uri", "")
                diagnostics: list[Any] = params.get("diagnostics", [])

                if uri:
                    self.diagnostics_cache[uri] = diagnostics
                    logger.debug(
                        "Updated diagnostics cache: "
                        f"uri={uri}, count={len(diagnostics)}"
                    )

            elif method in [
                "window/workDoneProgress/create",
                "window/workDoneProgress",
            ]:
                pass

            elif method == "$/progress":
                params = msg.get("params", {})
                token = params.get("token", "")
                value = params.get("value", {})
                kind = value.get("kind", "")
                if kind == "end":
                    logger.info(
                        "rust-analyzer indexing complete "
                        f"($/progress end, token={token})"
                    )
            else:
                logger.debug(f"Ignoring notification method={method}")

    async def _initialize_lsp(self, workspace_path: str) -> None:
        """Send the LSP initialize/initialized handshake."""

        workspace_uri = Path(workspace_path).resolve().as_uri()

        response = await self._send_request(
            "initialize",
            {
                "processId": None,
                "clientInfo": {"name": "rust-analyzer-mcp", "version": "0.1.0"},
                "rootUri": workspace_uri,
                "workspaceFolders": [{"uri": workspace_uri, "name": "workspace"}],
                "capabilities": {
                    "textDocument": {
                        "synchronization": {
                            "dynamicRegistration": False,
                            "willSave": False,
                            "didSave": False,
                            "willSaveWaitUntil": False,
                        },
                        "publishDiagnostics": {
                            "relatedInformation": True,
                            "versionSupport": False,
                            "codeDescriptionSupport": True,
                            "dataSupport": True,
                        },
                        "documentSymbol": {"hierarchicalDocumentSymbolSupport": True},
                        "definition": {"dynamicRegistration": False},
                        "typeDefinition": {"dynamicRegistration": False},
                        "implementation": {"dynamicRegistration": False},
                        "hover": {"contentFormat": ["plaintext", "markdown"]},
                        "references": {"dynamicRegistration": False},
                        "codeAction": {
                            "dynamicRegistration": False,
                            "codeActionLiteralSupport": {
                                "codeActionKind": {
                                    "valueSet": [
                                        "",
                                        "quickfix",
                                        "refactor",
                                        "refactor.extract",
                                        "refactor.inline",
                                        "refactor.rewrite",
                                        "source",
                                        "source.organizeImports",
                                    ]
                                }
                            },
                            "resolveSupport": {"properties": ["edit"]},
                            "dataSupport": True,
                        },
                    },
                    "workspace": {
                        "applyEdit": True,
                        "workspaceFolders": True,
                        "didChangeWatchedFiles": {"dynamicRegistration": False},
                        "symbol": {"dynamicRegistration": False},
                    },
                    "general": {
                        "positionEncodings": ["utf-8", "utf-16"],
                    },
                },
                "initializationOptions": {},
            },
        )

        logger.info("rust-analyzer initialized")
        capabilities = list(response.get("result", {}).get("capabilities", {}).keys())
        logger.debug(f"Server capabilities: {capabilities}")

        await self._send_notification("initialized", {})

    async def _ensure_open(self, uri: str, file_path: str) -> None:
        """Send textDocument/didOpen for uri if not already sent."""

        if uri in self.opened_uris:
            return

        try:
            text = Path(file_path).read_text(encoding="utf-8")
        except OSError as e:
            logger.error(f"Cannot read file {file_path}: {e}")
            return

        await self._send_notification(
            "textDocument/didOpen",
            {
                "textDocument": {
                    "uri": uri,
                    "languageId": "rust",
                    "version": 1,
                    "text": text,
                }
            },
        )
        self.opened_uris.add(uri)
        logger.debug(f"Sent didOpen for {uri}")

    async def _notify_did_change(self, uri: str, new_text: str) -> None:
        """Notify rust-analyzer that uri has been updated with new_text."""

        version = self._did_change_versions.get(uri, 1) + 1
        self._did_change_versions[uri] = version

        await self._send_notification(
            "textDocument/didChange",
            {
                "textDocument": {"uri": uri, "version": version},
                "contentChanges": [{"text": new_text}],
            },
        )
        logger.debug(f"Sent didChange v{version} for {uri}")

    @staticmethod
    def _to_one_based(obj: Any) -> Any:
        """Recursively add 1 to every line and character value.

        Converts the 0-based LSP positions in responses to
        1-based positions exposed to callers.
        """
        if isinstance(obj, dict):
            ret = {}

            for k, v in obj.items():
                if k in ["line", "character"] and isinstance(v, int):
                    ret[k] = v + 1
                else:
                    ret[k] = RustAnalyzerSession._to_one_based(v)

            return ret

        if isinstance(obj, list):
            return [RustAnalyzerSession._to_one_based(item) for item in obj]

        return obj

    @staticmethod
    def _apply_text_edits(text: str, edits: list[dict[str, Any]]) -> str:
        """Apply LSP TextEdit objects to text in reverse order."""

        lines = text.splitlines(keepends=True)
        if not lines or not lines[-1].endswith("\n"):
            lines.append("")

        def _offset(line: int, character: int) -> int:
            return sum(len(ln) for ln in lines[:line]) + character

        sorted_edits = sorted(
            edits,
            key=lambda e: (
                e["range"]["start"]["line"],
                e["range"]["start"]["character"],
            ),
            reverse=True,
        )

        content = "".join(lines)
        for edit in sorted_edits:
            start = _offset(
                edit["range"]["start"]["line"],
                edit["range"]["start"]["character"],
            )
            end = _offset(
                edit["range"]["end"]["line"],
                edit["range"]["end"]["character"],
            )
            content = content[:start] + edit["newText"] + content[end:]

        return content

    async def _apply_workspace_edit(self, workspace_edit: dict[str, Any]) -> list[str]:
        """Apply a WorkspaceEdit to disk and notify rust-analyzer."""

        edits_by_uri: dict[str, list[dict[str, Any]]] = {}

        if "documentChanges" in workspace_edit:
            for change in workspace_edit["documentChanges"]:
                if "edits" in change and "textDocument" in change:
                    uri: str = change["textDocument"]["uri"]
                    edits_by_uri.setdefault(uri, []).extend(change["edits"])

        elif "changes" in workspace_edit:
            for uri, edits in workspace_edit["changes"].items():
                edits_by_uri.setdefault(uri, []).extend(edits)

        modified_paths: list[str] = []

        for uri, edits in edits_by_uri.items():
            if not uri.startswith("file://"):
                logger.warning(f"Skipping non-file URI: {uri}")
                continue

            file_path = Path(uri[len("file://") :]).resolve()

            try:
                original = file_path.read_text(encoding="utf-8")
            except OSError as e:
                logger.error(f"Cannot read {file_path} for edit: {e}")
                continue

            updated = self._apply_text_edits(original, edits)
            if updated == original:
                logger.debug(f"No change after applying edits to {file_path}")
                continue

            file_path.write_text(updated, encoding="utf-8")
            modified_paths.append(str(file_path))
            logger.info(f"Applied workspace edit to {file_path}")

            norm_uri = file_path.as_uri()
            try:
                await self._notify_did_change(norm_uri, updated)
            except Exception as e:
                logger.warning(f"Could not send didChange for {file_path}: {e}")

            self.diagnostics_cache.pop(norm_uri, None)

        return modified_paths

    # Public LSP tool methods

    async def get_diagnostics(self, file_path: str) -> dict[str, Any]:
        """Open file_path and return any available diagnostics."""

        uri = _uri_from_path(file_path)
        await self._ensure_open(uri, file_path)
        diagnostics = self.diagnostics_cache.get(uri, [])

        return {
            "uri": uri,
            "diagnostics": self._to_one_based(diagnostics),
        }

    async def get_cached_diagnostics(self, file_path: str) -> dict[str, Any]:
        """Return cached diagnostics for file_path without re-opening."""

        uri = _uri_from_path(file_path)
        await self._ensure_open(uri, file_path)
        diagnostics = self.diagnostics_cache.get(uri, [])

        return {
            "uri": uri,
            "diagnostics": self._to_one_based(diagnostics),
        }

    async def get_document_symbols(self, file_path: str) -> dict[str, Any]:
        """Return document symbols for file_path."""

        uri = _uri_from_path(file_path)
        await self._ensure_open(uri, file_path)
        response = await self._send_request(
            "textDocument/documentSymbol",
            {"textDocument": {"uri": uri}},
        )

        return {
            "uri": uri,
            "result": self._to_one_based(response.get("result")),
        }

    async def get_definition(
        self,
        file_path: str,
        line: int,
        character: int,
    ) -> dict[str, Any]:
        """Return definition location(s) for the symbol at (line, character).
        Provided line and character should be 1-indexed.
        """

        uri = _uri_from_path(file_path)
        await self._ensure_open(uri, file_path)
        response = await self._send_request(
            "textDocument/definition",
            {
                "textDocument": {"uri": uri},
                "position": {"line": line - 1, "character": character - 1},
            },
        )

        return {
            "uri": uri,
            "result": self._to_one_based(response.get("result")),
        }

    async def get_hover(
        self,
        file_path: str,
        line: int,
        character: int,
    ) -> dict[str, Any]:
        """Return hover information for the symbol at (line, character).
        Provided line and character should be 1-indexed.
        """

        uri = _uri_from_path(file_path)
        await self._ensure_open(uri, file_path)
        response = await self._send_request(
            "textDocument/hover",
            {
                "textDocument": {"uri": uri},
                "position": {"line": line - 1, "character": character - 1},
            },
        )

        return {
            "uri": uri,
            "result": self._to_one_based(response.get("result")),
        }

    async def get_references(
        self,
        file_path: str,
        line: int,
        character: int,
        include_declaration: bool = True,
    ) -> dict[str, Any]:
        """Return all references to the symbol at (line, character).
        Provided line and character should be 1-indexed.
        """

        uri = _uri_from_path(file_path)
        await self._ensure_open(uri, file_path)
        response = await self._send_request(
            "textDocument/references",
            {
                "textDocument": {"uri": uri},
                "position": {"line": line - 1, "character": character - 1},
                "context": {"includeDeclaration": include_declaration},
            },
        )

        return {
            "uri": uri,
            "result": self._to_one_based(response.get("result")),
        }

    async def get_type_definition(
        self,
        file_path: str,
        line: int,
        character: int,
    ) -> dict[str, Any]:
        """Return type-definition location(s) for the symbol at (line, character).
        Provided line and character should be 1-indexed.
        """

        uri = _uri_from_path(file_path)
        await self._ensure_open(uri, file_path)
        response = await self._send_request(
            "textDocument/typeDefinition",
            {
                "textDocument": {"uri": uri},
                "position": {"line": line - 1, "character": character - 1},
            },
        )

        return {
            "uri": uri,
            "result": self._to_one_based(response.get("result")),
        }

    async def get_implementations(
        self,
        file_path: str,
        line: int,
        character: int,
    ) -> dict[str, Any]:
        """Return implementation location(s) for the item at (line, character).
        Provided line and character should be 1-indexed.
        """
        uri = _uri_from_path(file_path)
        await self._ensure_open(uri, file_path)
        response = await self._send_request(
            "textDocument/implementation",
            {
                "textDocument": {"uri": uri},
                "position": {"line": line - 1, "character": character - 1},
            },
        )

        return {
            "uri": uri,
            "result": self._to_one_based(response.get("result")),
        }

    async def workspace_symbol(self, query: str = "") -> dict[str, Any]:
        """Return workspace symbols matching query (fuzzy, case-insensitive)."""

        response = await self._send_request("workspace/symbol", {"query": query})

        return {
            "result": self._to_one_based(response.get("result")),
        }

    async def get_code_actions(
        self,
        file_path: str,
        line: int,
        character: int,
    ) -> dict[str, Any]:
        """Return code actions available at (line, character) in file_path.
        Provided line and character should be 1-indexed.
        """

        uri = _uri_from_path(file_path)
        await self._ensure_open(uri, file_path)

        lsp_line = line - 1
        lsp_char = character - 1
        cursor_range = {
            "start": {"line": lsp_line, "character": lsp_char},
            "end": {"line": lsp_line, "character": lsp_char},
        }
        cached_diags = self.diagnostics_cache.get(uri, [])

        context_diags = []
        for d in cached_diags:
            start_line = d.get("range", {}).get("start", {}).get("line", -1)
            end_line = d.get("range", {}).get("end", {}).get("line", -1)

            if start_line <= lsp_line and end_line >= lsp_line:
                context_diags.append(d)

        response = await self._send_request(
            "textDocument/codeAction",
            {
                "textDocument": {"uri": uri},
                "range": cursor_range,
                "context": {
                    "diagnostics": context_diags,
                    "only": [],
                    "triggerKind": 1,
                },
            },
        )

        raw_actions: list[Any] = response.get("result") or []
        summarised = []
        for idx, action in enumerate(raw_actions):
            if isinstance(action, dict):
                summarised.append(
                    {
                        "index": idx,
                        "title": action.get("title", ""),
                        "kind": action.get("kind", ""),
                        "has_edit": "edit" in action or "data" in action,
                        "is_command": "command" in action and "edit" not in action,
                    }
                )

        return {"uri": uri, "actions": summarised}

    async def apply_code_action(
        self,
        file_path: str,
        line: int,
        character: int,
        action_index: int,
    ) -> dict[str, Any]:
        """Apply the code action at action_index from a prior get_code_actions call.
        Provided line and character should be 1-indexed.
        """

        uri = _uri_from_path(file_path)
        await self._ensure_open(uri, file_path)

        lsp_line = line - 1
        lsp_char = character - 1
        cursor_range = {
            "start": {"line": lsp_line, "character": lsp_char},
            "end": {"line": lsp_line, "character": lsp_char},
        }
        cached_diags = self.diagnostics_cache.get(uri, [])

        context_diags = []
        for d in cached_diags:
            start_line = d.get("range", {}).get("start", {}).get("line", -1)
            end_line = d.get("range", {}).get("end", {}).get("line", -1)

            if start_line <= lsp_line and end_line >= lsp_line:
                context_diags.append(d)

        actions_response = await self._send_request(
            "textDocument/codeAction",
            {
                "textDocument": {"uri": uri},
                "range": cursor_range,
                "context": {
                    "diagnostics": context_diags,
                    "only": [],
                    "triggerKind": 1,
                },
            },
        )

        raw_actions: list[Any] = actions_response.get("result") or []
        if action_index < 0 or action_index >= len(raw_actions):
            return {
                "error": (
                    f"action_index {action_index} out of range "
                    f"[0, {len(raw_actions) - 1})"
                )
            }

        action = raw_actions[action_index]
        if not isinstance(action, dict):
            return {
                "error": f"Action at index {action_index} is not a CodeAction object"
            }

        title: str = action.get("title", "")

        workspace_edit: dict[str, Any] | None = action.get("edit")
        if workspace_edit is None and "data" in action:
            resolved_response = await self._send_request("codeAction/resolve", action)
            resolved = resolved_response.get("result", {})
            workspace_edit = resolved.get("edit")

        if workspace_edit is None:
            return {
                "error": (
                    f"Action '{title}' carries no WorkspaceEdit "
                    "(it may be a Command-only action not supported here)"
                ),
                "title": title,
            }

        modified = await self._apply_workspace_edit(workspace_edit)
        return {"applied": True, "title": title, "files_changed": modified}

    async def get_signature_help(
        self,
        file_path: str,
        line: int,
        character: int,
    ) -> dict[str, Any]:
        """Return signature help for the function call at (line, character).
        Provided line and character should be 1-indexed.
        """

        uri = _uri_from_path(file_path)
        await self._ensure_open(uri, file_path)
        response = await self._send_request(
            "textDocument/signatureHelp",
            {
                "textDocument": {"uri": uri},
                "position": {"line": line - 1, "character": character - 1},
            },
        )

        result = response.get("result")
        if result is None:
            return {
                "signatures": [],
                "activeSignature": None,
                "activeParameter": None,
            }

        raw_sigs: list[Any] = result.get("signatures") or []
        signatures = []

        for sig in raw_sigs:
            if not isinstance(sig, dict):
                continue

            label = sig.get("label", "")
            raw_params: list[Any] = sig.get("parameters") or []
            params = []

            for p in raw_params:
                if not isinstance(p, dict):
                    continue

                p_label = p.get("label", "")
                if isinstance(p_label, list):
                    # [startOffset, endOffset] into the signature label
                    p_label = str(p_label)

                params.append({"label": p_label})

            signatures.append({"label": label, "parameters": params})

        return {
            "signatures": signatures,
            "activeSignature": result.get("activeSignature"),
            "activeParameter": result.get("activeParameter"),
        }

    @staticmethod
    def _normalise_inlay_label(label: Any) -> str:
        """Normalise an InlayHint label to a plain string.

        The LSP spec allows label to be either a plain string or a list of
        InlayHintLabelPart objects (each with a `value` field).
        """
        if isinstance(label, str):
            return label

        if isinstance(label, list):
            parts = []
            for part in label:
                if isinstance(part, dict):
                    parts.append(part.get("value", ""))
                else:
                    parts.append(str(part))

            return "".join(parts)

        return str(label)

    async def get_inlay_hints(
        self,
        file_path: str,
        start_line: int,
        end_line: int,
    ) -> dict[str, Any]:
        """Return inlay hints for the given line range in file_path.
        start_line and end_line are 1-indexed and inclusive.
        """

        uri = _uri_from_path(file_path)
        await self._ensure_open(uri, file_path)
        response = await self._send_request(
            "textDocument/inlayHint",
            {
                "textDocument": {"uri": uri},
                "range": {
                    "start": {"line": start_line - 1, "character": 0},
                    "end": {"line": end_line - 1, "character": 9999},
                },
            },
        )

        _MAX_HINTS = 50
        raw_hints: list[Any] = response.get("result") or []
        truncated = len(raw_hints) > _MAX_HINTS
        hints = []

        for hint in raw_hints[:_MAX_HINTS]:
            if not isinstance(hint, dict):
                continue

            hints.append(
                {
                    "position": self._to_one_based(hint.get("position", {})),
                    "label": self._normalise_inlay_label(hint.get("label", "")),
                    "kind": hint.get("kind"),
                }
            )

        result: dict[str, Any] = {"hints": hints}
        if truncated:
            result["truncated"] = True

        return result

    @staticmethod
    def _strip_call_hierarchy_item(item: dict[str, Any]) -> dict[str, Any]:
        """Remove large/unnecessary fields from a CallHierarchyItem."""
        return {k: v for k, v in item.items() if k not in ("detail", "data")}

    async def get_call_hierarchy(
        self,
        file_path: str,
        line: int,
        character: int,
        direction: Literal["incoming", "outgoing"] = "incoming",
        depth: int = 1,
    ) -> dict[str, Any]:
        """Return the call hierarchy rooted at (line, character).
        Provided line and character should be 1-indexed.
        direction: 'incoming' (callers) or 'outgoing' (callees).
        depth: levels to expand (1–3).
        """

        uri = _uri_from_path(file_path)
        await self._ensure_open(uri, file_path)

        prep_response = await self._send_request(
            "textDocument/prepareCallHierarchy",
            {
                "textDocument": {"uri": uri},
                "position": {"line": line - 1, "character": character - 1},
            },
        )

        items: list[Any] = prep_response.get("result") or []
        if not items:
            return {"item": None, "calls": []}

        root_item: dict[str, Any] = items[0]
        root_item = self._strip_call_hierarchy_item(root_item)

        _MAX_DEPTH = 3
        effective_depth = max(1, min(depth, _MAX_DEPTH))

        async def _expand(item: dict[str, Any], remaining: int) -> list[dict[str, Any]]:
            lsp_method = (
                "callHierarchy/incomingCalls"
                if direction == "incoming"
                else "callHierarchy/outgoingCalls"
            )
            resp = await self._send_request(lsp_method, {"item": item})
            raw_calls: list[Any] = resp.get("result") or []

            calls = []
            for call in raw_calls:
                if not isinstance(call, dict):
                    continue

                if direction == "incoming":
                    peer_key = "from"
                    ranges_key = "fromRanges"
                    peer = call.get("from", {})

                else:
                    peer_key = "to"
                    ranges_key = "toRanges"
                    peer = call.get("to", {})

                peer = self._strip_call_hierarchy_item(peer)
                raw_ranges: list[Any] = call.get(ranges_key) or []
                entry: dict[str, Any] = {
                    peer_key: self._to_one_based(peer),
                    ranges_key: self._to_one_based(raw_ranges),
                }

                if remaining > 1:
                    entry["calls"] = await _expand(peer, remaining - 1)

                calls.append(entry)

            return calls

        calls = await _expand(root_item, effective_depth)
        return {
            "item": self._to_one_based(root_item),
            "calls": calls,
        }


RUST_ANALYZER_MCP_PROMPT = """\
## rust-analyzer LSP tools

### When to use LSP tools instead of `editor_view`

LSP tools are faster and cheaper than `editor_view` for any lookup that
does not require surrounding context lines -- use them first.

Finding definitions and types:
- Symbol defined in another file -> `get_definition` or `get_type_definition`
- Full type signature / rustdoc of a function or type -> `get_hover`
- Structural map of an unfamiliar file -> `get_document_symbols`
- Don't know which file a symbol lives in -> `workspace_symbol`

Understanding call structure:
- All call sites of a function (must fix each one) -> `get_references`
- Who calls a function (impact before refactoring) ->
  `get_call_hierarchy` with `direction="incoming"`
- What a function calls (understanding dependencies) ->
  `get_call_hierarchy` with `direction="outgoing"`

Understanding types at a specific location:
- Parameter signature at a call site -> `get_signature_help`
- Inferred types of `let` bindings / chained expressions -> `get_inlay_hints`
- All `impl` blocks for a trait or struct -> `get_implementations`

Applying rust-analyzer's own fixes:
- Check `get_code_actions` first; if a relevant action exists, apply it
  with `apply_code_action` before writing edits manually.

### Conventions (apply to all LSP tools)

All `line` and `character` values use **1-based indexing**,
the same as editor line numbers and compiler error messages.

File locations are returned as URIs: `"file:///absolute/path/to/file.rs"`.
Strip the leading `file://` to obtain the filesystem path for editor tools.

### Chaining calls

Results from one LSP tool feed directly into the next:

```
locs = get_definition(file, line, character)
loc  = locs["result"][0]
path = loc["uri"][len("file://"):]        # strip file://
get_hover(path, loc["range"]["start"]["line"],
                loc["range"]["start"]["character"])
# or read surrounding lines:
editor_view(path, view_range=[loc["range"]["start"]["line"], ...])
```"""


def _make_server() -> tuple[FastMCP, RustAnalyzerSession]:
    session = RustAnalyzerSession()
    mcp = FastMCP("rust-analyzer-mcp")

    async def get_cached_diagnostics(file_path: str) -> dict[str, Any]:
        return await session.get_cached_diagnostics(file_path)

    mcp.add_tool(
        get_cached_diagnostics,
        description=(
            "Return the cached diagnostics (errors and warnings) for a Rust source "
            "file. Diagnostics are populated asynchronously by rust-analyzer after "
            "the file is opened. Call this after a short delay to allow rust-analyzer "
            "to finish indexing. "
            "Returns: {uri, diagnostics: [{range: {start: {line, character}, "
            "end: {line, character}}, severity, code, message}]} "
            "(line and character are 1-indexed)."
        ),
    )

    async def get_diagnostics(file_path: str) -> dict[str, Any]:
        return await session.get_diagnostics(file_path)

    mcp.add_tool(
        get_diagnostics,
        description=(
            "Trigger rust-analyzer to open a file and start emitting diagnostics. "
            "Use this before get_cached_diagnostics to ensure the file is registered. "
            "Returns: {uri, diagnostics: [{range: {start: {line, character}, "
            "end: {line, character}}, severity, code, message}]} "
            "(line and character are 1-indexed)."
        ),
    )

    async def get_document_symbols(file_path: str) -> dict[str, Any]:
        return await session.get_document_symbols(file_path)

    mcp.add_tool(
        get_document_symbols,
        description=(
            "Retrieve the document symbols (functions, structs, enums, traits, etc.) "
            "for a Rust source file. Use this for a structural overview before "
            "deciding which lines to read with editor_view. "
            "Returns: {uri, result: [{name, kind, "
            "range: {start: {line, character}, end: {line, character}}, "
            "children: [...]}]} (1-indexed; use range.start.line as line input to "
            "other LSP tools or editor_view)."
        ),
    )

    async def get_definition(
        file_path: str,
        line: int,
        character: int,
    ) -> dict[str, Any]:
        return await session.get_definition(file_path, line, character)

    mcp.add_tool(
        get_definition,
        description=(
            "Go-to-definition for a symbol at a specific position in a Rust source "
            "file. Prefer this over editor_view when a lint references a symbol in "
            "another file. line and character are 1-indexed. "
            "Returns: {uri, result: [{uri: 'file:///...', "
            "range: {start: {line, character}, end: {line, character}}}]} "
            "- strip 'file://' from uri to get the filesystem path; "
            "range.start.line/character feed directly into the next LSP call."
        ),
    )

    async def get_hover(file_path: str, line: int, character: int) -> dict[str, Any]:
        return await session.get_hover(file_path, line, character)

    mcp.add_tool(
        get_hover,
        description=(
            "Retrieve hover information (type signature and documentation) for a "
            "symbol at a specific position. Use this to inspect a function or type "
            "without loading the full file. line and character are 1-indexed. "
            "Returns: {uri, result: {contents: {kind: 'markdown', value: '...'}}} "
            "- value contains the Rust type signature and rustdoc comment."
        ),
    )

    async def get_references(
        file_path: str,
        line: int,
        character: int,
        include_declaration: bool = True,
    ) -> dict[str, Any]:
        return await session.get_references(
            file_path, line, character, include_declaration
        )

    mcp.add_tool(
        get_references,
        description=(
            "Find all references to a symbol at a specific position in a Rust source "
            "file. Use this when a fix must be applied at every call site. "
            "line and character are 1-indexed. "
            "Returns: {uri, result: [{uri: 'file:///...', "
            "range: {start: {line, character}, end: {line, character}}}]} "
            "- strip 'file://' from uri to get the filesystem path."
        ),
    )

    async def get_type_definition(
        file_path: str,
        line: int,
        character: int,
    ) -> dict[str, Any]:
        return await session.get_type_definition(file_path, line, character)

    mcp.add_tool(
        get_type_definition,
        description=(
            "Go-to-type-definition for a symbol at a specific position in a Rust "
            "source file. Returns the location where the *type* of the symbol is "
            "defined. line and character are 1-indexed. "
            "Returns: {uri, result: [{uri: 'file:///...', "
            "range: {start: {line, character}, end: {line, character}}}]} "
            "- strip 'file://' from uri to get the filesystem path."
        ),
    )

    async def get_implementations(
        file_path: str,
        line: int,
        character: int,
    ) -> dict[str, Any]:
        return await session.get_implementations(file_path, line, character)

    mcp.add_tool(
        get_implementations,
        description=(
            "Find all implementations of a trait or struct at a specific position in a "
            "Rust source file. line and character are 1-indexed. "
            "Returns: {uri, result: [{uri: 'file:///...', "
            "range: {start: {line, character}, end: {line, character}}}]} "
            "- strip 'file://' from uri to get the filesystem path."
        ),
    )

    async def workspace_symbol(query: str = "") -> dict[str, Any]:
        return await session.workspace_symbol(query)

    mcp.add_tool(
        workspace_symbol,
        description=(
            "Search for symbols by name across the entire Rust workspace. "
            "Pass an empty string to list all symbols, or a partial name to filter. "
            "Returns: {result: [{name, kind, "
            "location: {uri: 'file:///...', "
            "range: {start: {line, character}, end: {line, character}}}}]} "
            "(1-indexed; strip 'file://' from uri to get the filesystem path)."
        ),
    )

    async def get_code_actions(
        file_path: str,
        line: int,
        character: int,
    ) -> dict[str, Any]:
        return await session.get_code_actions(file_path, line, character)

    mcp.add_tool(
        get_code_actions,
        description=(
            "List the code actions (quick-fixes and refactoring assists) that "
            "rust-analyzer offers at a specific position in a Rust source file. "
            "line and character are 1-indexed. "
            "Returns: {uri, actions: [{index, title, kind, has_edit, is_command}]} "
            "- pass index as action_index to apply_code_action; "
            "only has_edit: true actions write changes to disk."
        ),
    )

    async def apply_code_action(
        file_path: str,
        line: int,
        character: int,
        action_index: int,
    ) -> dict[str, Any]:
        return await session.apply_code_action(file_path, line, character, action_index)

    mcp.add_tool(
        apply_code_action,
        description=(
            "Apply a code action returned by get_code_actions. Pass the same "
            "file_path, line, and character used in the get_code_actions call "
            "(1-indexed), plus the action_index from the returned list. "
            "Returns: {applied: true, title, files_changed: ['/abs/path/...']} "
            "- files_changed lists every path modified on disk."
        ),
    )

    async def get_signature_help(
        file_path: str,
        line: int,
        character: int,
    ) -> dict[str, Any]:
        return await session.get_signature_help(file_path, line, character)

    mcp.add_tool(
        get_signature_help,
        description=(
            "Return the parameter signature of a function at a call site, including "
            "which parameter is currently active. Complements get_hover by pinpointing "
            "the specific parameter under the cursor. line and character are "
            "1-indexed; position should be inside a function call's argument list. "
            "Returns: {signatures: [{label, parameters: [{label}]}], "
            "activeSignature, activeParameter} "
            "- signatures is empty when the cursor is not inside an argument list."
        ),
    )

    async def get_inlay_hints(
        file_path: str,
        start_line: int,
        end_line: int,
    ) -> dict[str, Any]:
        return await session.get_inlay_hints(file_path, start_line, end_line)

    mcp.add_tool(
        get_inlay_hints,
        description=(
            "Return rust-analyzer inlay hints (inferred types, parameter names, "
            "chained method types) for a range of lines in a Rust source file. "
            "start_line and end_line are 1-indexed and inclusive. "
            "Returns: {hints: [{position: {line, character}, label, kind}], "
            "truncated?} "
            "- at most 50 hints are returned; truncated: true is added if the limit "
            "is hit."
        ),
    )

    async def get_call_hierarchy(
        file_path: str,
        line: int,
        character: int,
        direction: Literal["incoming", "outgoing"] = "incoming",
        depth: int = 1,
    ) -> dict[str, Any]:
        return await session.get_call_hierarchy(
            file_path,
            line,
            character,
            direction,
            depth,
        )

    mcp.add_tool(
        get_call_hierarchy,
        description=(
            "Expose the call graph rooted at a symbol. "
            "direction='incoming' returns callers; direction='outgoing' returns "
            "callees. depth controls how many levels to expand (1–3, default 1). "
            "line and character are 1-indexed. "
            "Returns: {item: {name, kind, uri, range}, "
            "calls: [{from/to: {name, uri, range}, fromRanges/toRanges: [...], "
            "calls?: [...]}]} "
            "- all positions are 1-indexed; strip 'file://' from uri for "
            "filesystem path."
        ),
    )

    return mcp, session


async def serve(workspace_path: str) -> None:
    """Start rust-analyzer, run the LSP initialisation, then serve MCP over stdio."""
    mcp, session = _make_server()
    async with session:
        await session.start(workspace_path)
        try:
            await mcp.run_stdio_async()
        finally:
            # __aexit__ calls stop()
            pass


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        usage="%(prog)s [options]",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "workspace",
        type=Path,
        help="the workspace directory path",
    )
    return parser


def main():
    args = get_parser().parse_args()
    asyncio.run(serve(args.workspace))


if __name__ == "__main__":
    main()
