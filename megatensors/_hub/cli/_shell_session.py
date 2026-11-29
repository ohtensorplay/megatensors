"""CLI side of the MEGA Shell Session protocol.

This module talks to the Hub over the user's existing authenticated HTTPS
connection.  There is no local listener, no SSH proxy command and no external
SSH binary: a session is created with one POST, stdout/stderr arrive as base64
``data`` events on an SSE stream, and stdin is forwarded as raw POST bodies.

Nothing in this module logs the MEGA token or the session ticket.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import sys
import threading
from dataclasses import dataclass, field
from typing import Any, BinaryIO, TextIO
from urllib.parse import urlsplit

import httpx

from megatensors._hub.errors import CLIError

try:  # POSIX only; on Windows the session simply runs without a local raw TTY.
    import termios
    import tty
except ImportError:  # pragma: no cover - exercised only on Windows
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]


# All buffer sizes are explicit so a malicious or broken Hub response can
# never grow memory without bound.
MAX_INPUT_CHUNK = 64 * 1024
MAX_EVENT_LINE = 1 << 20
MAX_SESSION_RESPONSE = 1 << 20
MAX_COMMAND_ITEMS = 128
MAX_COMMAND_ITEM_BYTES = 4096
MAX_ERROR_MESSAGE = 2000
THREAD_JOIN_TIMEOUT = 5.0

_TIMEOUT = httpx.Timeout(connect=10.0, read=None, write=10.0, pool=10.0)


@dataclass
class _SessionState:
    """Mutable state shared by the stream thread, input thread and CLI thread."""

    done: threading.Event = field(default_factory=threading.Event)
    exit_code: int | None = None
    error: str | None = None
    response: Any = None


def _validate_endpoint(endpoint: str) -> str:
    """Require an HTTPS Hub origin; relative request paths keep us there."""
    parsed = urlsplit(endpoint)
    if parsed.scheme != "https" or not parsed.netloc or parsed.path.strip("/"):
        raise CLIError("Shell sessions require an HTTPS MEGA Hub endpoint.")
    return endpoint.rstrip("/")


def _validate_path(path: Any, label: str) -> str:
    """Reject absolute/off-origin paths returned by the Hub."""
    if not isinstance(path, str) or not path.startswith("/") or path.startswith("//"):
        raise CLIError(f"The Hub returned an invalid {label} path.")
    parsed = urlsplit(path)
    if parsed.scheme or parsed.netloc or "://" in path or ".." in path:
        raise CLIError(f"The Hub returned an invalid {label} path.")
    return path


def _bounded_json(response: httpx.Response) -> dict[str, Any]:
    """Read and decode a small JSON body without trusting Content-Length."""
    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_bytes():
        total += len(chunk)
        if total > MAX_SESSION_RESPONSE:
            raise CLIError("The Hub returned an oversized shell session response.")
        chunks.append(chunk)
    try:
        data = json.loads(b"".join(chunks))
    except (ValueError, UnicodeDecodeError):
        raise CLIError("The Hub returned an invalid shell session response.") from None
    if not isinstance(data, dict):
        raise CLIError("The Hub returned an invalid shell session response.")
    return data


def _normalize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Copy and bound the session request body before sending it."""
    result: dict[str, Any] = {}
    for key, value in payload.items():
        if key in ("cols", "rows") and value is not None:
            if not isinstance(value, int) or isinstance(value, bool) or not (1 <= value <= 1000):
                raise CLIError("Terminal size must be an integer between 1 and 1000.")
            result[key] = value
        elif key == "command" and value is not None:
            if not isinstance(value, (list, tuple)):
                raise CLIError("The remote command must be a list of arguments.")
            items = list(value)
            if len(items) > MAX_COMMAND_ITEMS:
                raise CLIError(f"The remote command may not exceed {MAX_COMMAND_ITEMS} arguments.")
            encoded: list[str] = []
            for item in items:
                if not isinstance(item, str):
                    raise CLIError("The remote command must contain only strings.")
                if len(item.encode("utf-8")) > MAX_COMMAND_ITEM_BYTES:
                    raise CLIError("A remote command argument is too long.")
                encoded.append(item)
            if encoded:
                result[key] = encoded
        elif key in ("repo_id", "job_id"):
            if not isinstance(value, str) or not value or len(value) > 512:
                raise CLIError(f"Invalid {key} for the shell session.")
            result[key] = value
    return result


def _auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def create_session(
    client: httpx.Client,
    session_path: str,
    *,
    token: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """POST the session request and return the validated Hub response."""
    body = _normalize_payload(payload)
    try:
        response = client.post(session_path, headers=_auth_headers(token), json=body)
    except httpx.HTTPError as exc:
        raise CLIError("Could not reach the MEGA Hub to open a shell session.") from exc
    if response.status_code >= 400:
        raise CLIError(f"The Hub rejected the shell session request (HTTP {response.status_code}).")
    data = _bounded_json(response)
    if not isinstance(data.get("ticket"), str) or not data["ticket"]:
        raise CLIError("The Hub did not return a shell session ticket.")
    return data


def _write_output(stream: TextIO | Any, data: bytes) -> None:
    """Write remote bytes to a text stream without corrupting them."""
    buffer: BinaryIO | None = getattr(stream, "buffer", None)
    if buffer is not None:
        buffer.write(data)
        buffer.flush()
    else:  # pragma: no cover - only used by non-standard CLI streams
        stream.write(data.decode("utf-8", "replace"))
        stream.flush()


def _write_error(stream: TextIO | Any, message: str) -> None:
    text = message[:MAX_ERROR_MESSAGE] + "\n"
    buffer: BinaryIO | None = getattr(stream, "buffer", None)
    if buffer is not None:
        buffer.write(text.encode("utf-8", "replace"))
        buffer.flush()
    else:
        stream.write(text)
        stream.flush()


def _dispatch_event(
    state: _SessionState,
    event: str | None,
    data_lines: list[str],
    stdout: TextIO | Any,
) -> None:
    """Handle one SSE event."""
    data = "\n".join(data_lines)
    if event == "data":
        try:
            payload = base64.b64decode(data, validate=True)
        except (ValueError, base64.binascii.Error):
            state.error = "The Hub sent an invalid output chunk."
            state.done.set()
            return
        try:
            _write_output(stdout, payload)
        except OSError:
            state.done.set()
        return
    if event == "exit":
        try:
            decoded = json.loads(data)
            code = int(decoded["code"])
        except (ValueError, TypeError, KeyError, AttributeError):
            state.error = "The Hub sent an invalid exit event."
            state.done.set()
            return
        state.exit_code = code % 256
        state.done.set()
        return
    if event == "error":
        try:
            decoded = json.loads(data)
            message = decoded.get("message", "Shell session failed.")
        except (ValueError, TypeError, AttributeError):
            message = "Shell session failed."
        state.error = str(message)
        state.done.set()


def _stream_worker(
    client: httpx.Client,
    stream_path: str,
    ticket: str,
    headers: dict[str, str],
    stdout: TextIO | Any,
    state: _SessionState,
) -> None:
    """Consume the SSE stream in a background thread."""
    event: str | None = None
    data_lines: list[str] = []
    try:
        with client.stream("GET", stream_path, params={"ticket": ticket}, headers=headers) as response:
            state.response = response
            if response.status_code != 200:
                state.error = f"The Hub could not open the output stream (HTTP {response.status_code})."
                state.done.set()
                return
            for raw_line in response.iter_lines():
                line = raw_line.rstrip("\r")
                if not line:
                    _dispatch_event(state, event, data_lines, stdout)
                    event, data_lines = None, []
                    if state.done.is_set():
                        return
                    continue
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    value = line[5:].strip()
                    if len(value) > MAX_EVENT_LINE:
                        state.error = "The Hub sent an oversized output event."
                        state.done.set()
                        return
                    data_lines.append(value)
            # Be lenient about a stream that ends without a final blank line.
            if event is not None and not state.done.is_set():
                _dispatch_event(state, event, data_lines, stdout)
    except Exception as exc:  # network errors must not strand the CLI thread
        if not state.done.is_set():
            state.error = f"Shell output stream failed: {type(exc).__name__}."
            state.done.set()
    finally:
        state.done.set()


def _input_worker(
    client: httpx.Client,
    input_path: str,
    ticket: str,
    headers: dict[str, str],
    stdin: TextIO | Any,
    state: _SessionState,
    close_path: str | None = None,
) -> None:
    """Forward local stdin to the Hub in bounded raw POST bodies."""
    source = getattr(stdin, "buffer", stdin)
    post_headers = {**headers, "Content-Type": "application/octet-stream"}
    fd: int | None = None
    try:
        fd = stdin.fileno()
    except (AttributeError, OSError, ValueError):
        fd = None
    try:
        while not state.done.is_set():
            if fd is not None:
                chunk = os.read(fd, MAX_INPUT_CHUNK)
            else:
                chunk = source.read(MAX_INPUT_CHUNK)
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8")
            if not chunk:
                # Stdin reached EOF. Tell the runner to close docker exec's
                # stdin so it can return and emit its exit event.
                if close_path:
                    try:
                        client.post(close_path, params={"ticket": ticket}, headers=headers)
                    except httpx.HTTPError:
                        pass
                return
            try:
                response = client.post(
                    input_path,
                    params={"ticket": ticket},
                    headers=post_headers,
                    content=chunk,
                )
            except httpx.HTTPError:
                return  # the stream thread reports a failed session
            if response.status_code != 204 and not state.done.is_set():
                state.error = f"The Hub rejected shell input (HTTP {response.status_code})."
                state.done.set()
                return
    except (OSError, ValueError):
        state.done.set()
        return


def _enter_raw_mode(stdin: TextIO | Any, stdout: TextIO | Any) -> tuple[int, Any] | None:
    """Enable a local raw TTY only when both streams are terminals."""
    if termios is None or tty is None:
        return None
    if not (stdin.isatty() and stdout.isatty()):
        return None
    try:
        fd = stdin.fileno()
        previous = termios.tcgetattr(fd)
        tty.setraw(fd)
    except Exception:
        return None
    return fd, previous


def _restore_raw_mode(raw: tuple[int, Any] | None) -> None:
    """Always restore the saved terminal attributes."""
    if raw is None or termios is None:
        return
    fd, previous = raw
    try:
        termios.tcsetattr(fd, termios.TCSADRAIN, previous)
    except Exception:
        pass


def _print_dry_run(
    *,
    endpoint: str,
    session_path: str,
    stream_path: str,
    input_path: str,
    body: dict[str, Any],
    stdout: TextIO | Any,
    close_path: str | None = None,
) -> None:
    """Show the exact HTTP calls a real session would make."""
    lines = [
        f"POST {endpoint}{session_path}  {json.dumps(body, separators=(',', ':'), sort_keys=True)}",
        f"GET  {endpoint}{stream_path}?ticket=<ticket>",
        f"POST {endpoint}{input_path}?ticket=<ticket>",
        f"POST {endpoint}{close_path or input_path.replace('/input', '/close')}?ticket=<ticket>",
    ]
    stdout.write("\n".join(lines) + "\n")
    stdout.flush()


def run_shell_session(
    *,
    endpoint: str,
    token: str | None,
    session_path: str,
    stream_path: str,
    input_path: str,
    payload: dict[str, Any],
    close_path: str | None = None,
    dry_run: bool = False,
    client: httpx.Client | None = None,
    stdin: TextIO | Any | None = None,
    stdout: TextIO | Any | None = None,
    stderr: TextIO | Any | None = None,
) -> int:
    """Open a shell session and return the remote exit code.

    The CLI command turns the returned value into ``SystemExit(code)``.
    """
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    endpoint = _validate_endpoint(endpoint)
    session_path = _validate_path(session_path, "session")
    stream_path = _validate_path(stream_path, "stream")
    input_path = _validate_path(input_path, "input")
    body = _normalize_payload(payload)

    if dry_run:
        _print_dry_run(
            endpoint=endpoint,
            session_path=session_path,
            stream_path=stream_path,
            input_path=input_path,
            body=body,
            stdout=stdout,
            close_path=close_path or input_path.replace("/input", "/close"),
        )
        return 0

    if not token:
        raise CLIError("A MEGA token is required for a shell session. Run `mega auth login` or set MEGA_TOKEN.")

    owns_client = client is None
    if owns_client:
        client = httpx.Client(base_url=endpoint, timeout=_TIMEOUT, follow_redirects=False)
    assert client is not None

    state = _SessionState()
    raw: tuple[int, Any] | None = None
    threads: list[threading.Thread] = []
    try:
        data = create_session(client, session_path, token=token, payload=body)
        ticket = data["ticket"]
        # Prefer Hub-provided paths, but only if they stay on the Hub origin.
        actual_stream = _validate_path(data.get("stream_path") or stream_path, "stream")
        actual_input = _validate_path(data.get("input_path") or input_path, "input")
        actual_close = _validate_path(
            data.get("close_path") or close_path or actual_input.replace("/input", "/close"),
            "close",
        )
        headers = _auth_headers(token)

        raw = _enter_raw_mode(stdin, stdout)
        threads = [
            threading.Thread(
                target=_stream_worker,
                args=(client, actual_stream, ticket, headers, stdout, state),
                daemon=True,
            ),
            threading.Thread(
                target=_input_worker,
                args=(client, actual_input, ticket, headers, stdin, state, actual_close),
                daemon=True,
            ),
        ]
        for thread in threads:
            thread.start()
        try:
            while not state.done.wait(0.2):
                pass
        except KeyboardInterrupt:
            # Raw mode forwards Ctrl-C as a byte to the remote shell; a real
            # KeyboardInterrupt (non-TTY) means the user asked us to stop.
            state.exit_code = 130
            state.error = None
            state.done.set()
        finally:
            state.done.set()
            response = state.response
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass
            for thread in threads:
                thread.join(timeout=THREAD_JOIN_TIMEOUT)
    finally:
        _restore_raw_mode(raw)
        if owns_client:
            client.close()

    if state.error:
        _write_error(stderr, state.error)
        return 1
    return state.exit_code if state.exit_code is not None else 0


def terminal_size(stdin: TextIO | Any | None = None, stdout: TextIO | Any | None = None) -> tuple[int | None, int | None]:
    """Return the terminal size only for a real interactive TTY."""
    source = sys.stdin if stdin is None else stdin
    target = sys.stdout if stdout is None else stdout
    if not (source.isatty() and target.isatty()):
        return None, None
    size = shutil.get_terminal_size(fallback=(80, 24))
    return size.columns, size.lines
