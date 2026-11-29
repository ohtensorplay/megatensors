"""Tests for the CLI-side MEGA Shell Session protocol (no SSH proxy needed)."""

import base64
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
from click.testing import CliRunner

from megatensors._hub.cli import _shell_session as shell_session
from megatensors._hub.cli import jobs, models


ENDPOINT = "https://hub.example.test"
TOKEN = "unit-test-token"
TICKET = "unit-test-ticket"

SESSION_BODY = {"repo_id": "owner/space", "command": ["python", "-V"]}


class FakeStream:
    """Minimal CLI stream with a binary sink and a controlled TTY flag."""

    def __init__(self, *, tty: bool = False, fd: int | None = None, data: bytes = b"") -> None:
        self._tty = tty
        self._fd = fd
        self.buffer = io.BytesIO(data)
        self.text = ""

    def isatty(self) -> bool:
        return self._tty

    def fileno(self) -> int:
        if self._fd is None:
            raise OSError("no file descriptor")
        return self._fd

    def write(self, value: str) -> int:
        self.text += value
        return len(value)

    def flush(self) -> None:
        pass


def _sse(*events: tuple[str, str]) -> bytes:
    chunks = []
    for name, data in events:
        chunks.append(f"event: {name}\ndata: {data}\n\n".encode())
    return b"".join(chunks)


def _session_response(path: str = "/api/spaces/ssh/stream", input_path: str = "/api/spaces/ssh/input") -> dict:
    return {"ticket": TICKET, "stream_path": path, "input_path": input_path}


def _make_client(handler):
    return httpx.Client(
        base_url=ENDPOINT,
        transport=httpx.MockTransport(handler),
        follow_redirects=False,
    )


def _run(handler, **kwargs):
    stdout = kwargs.pop("stdout", FakeStream())
    stderr = kwargs.pop("stderr", FakeStream())
    stdin = kwargs.pop("stdin", FakeStream())
    client = _make_client(handler)
    try:
        result = shell_session.run_shell_session(
            endpoint=ENDPOINT,
            token=TOKEN,
            session_path="/api/spaces/ssh-session",
            stream_path="/api/spaces/ssh/stream",
            input_path="/api/spaces/ssh/input",
            payload=SESSION_BODY,
            client=client,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            **kwargs,
        )
    finally:
        client.close()
    return result, stdout, stderr


def test_session_post_includes_token_and_exact_payload():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.method == "POST":
            return httpx.Response(200, json=_session_response())
        return httpx.Response(200, content=_sse(("exit", '{"code": 0}')))

    code, _, _ = _run(handler)
    assert code == 0
    session_request = next(request for request in seen if request.url.path.endswith("ssh-session"))
    assert session_request.method == "POST"
    assert session_request.headers["Authorization"] == f"Bearer {TOKEN}"
    assert json.loads(session_request.content) == SESSION_BODY
    stream_request = next(request for request in seen if request.url.path.endswith("ssh/stream"))
    assert stream_request.method == "GET"
    assert stream_request.url.params["ticket"] == TICKET
    assert stream_request.headers["Authorization"] == f"Bearer {TOKEN}"


def test_stream_data_events_are_base64_decoded_to_stdout():
    output = base64.b64encode(b"hello\n").decode()
    more = base64.b64encode(b"world\n").decode()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json=_session_response())
        return httpx.Response(
            200,
            content=_sse(("data", output), ("data", more), ("exit", '{"code": 0}')),
        )

    code, stdout, _ = _run(handler)
    assert code == 0
    assert stdout.buffer.getvalue() == b"hello\nworld\n"


def test_stream_error_event_is_reported_without_leaking_the_ticket():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json=_session_response())
        return httpx.Response(200, content=_sse(("error", '{"message": "session expired"}')))

    code, _, stderr = _run(handler)
    assert code == 1
    message = stderr.buffer.getvalue().decode()
    assert "session expired" in message
    assert TICKET not in message
    assert TOKEN not in message


def test_input_chunks_are_posted_raw_and_bounded():
    posted = []

    class FakeClient:
        def post(self, path, **kwargs):
            posted.append((path, kwargs))
            return httpx.Response(204)

    payload = b"x" * (shell_session.MAX_INPUT_CHUNK + 17)
    state = shell_session._SessionState()
    stdin = FakeStream(data=payload)
    shell_session._input_worker(
        FakeClient(),
        "/api/spaces/ssh/input",
        TICKET,
        {"Authorization": f"Bearer {TOKEN}"},
        stdin,
        state,
    )
    assert len(posted) == 2
    assert all(path == "/api/spaces/ssh/input" for path, _ in posted)
    assert all(len(kwargs["content"]) <= 64 * 1024 for _, kwargs in posted)
    assert all(kwargs["params"] == {"ticket": TICKET} for _, kwargs in posted)
    assert b"".join(kwargs["content"] for _, kwargs in posted) == payload


def test_terminal_attributes_are_restored_even_after_a_failure():
    events = []

    class FakeTermios:
        TCSADRAIN = 2

        def tcgetattr(self, fd):
            events.append(("get", fd))
            return "saved-attributes"

        def tcsetattr(self, fd, when, attrs):
            events.append(("set", fd, when, attrs))

    class FakeTTY:
        def setraw(self, fd):
            events.append(("raw", fd))

    read_fd, write_fd = os.pipe()
    os.close(write_fd)  # stdin reaches EOF immediately
    try:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                return httpx.Response(200, json=_session_response())
            return httpx.Response(200, content=_sse(("exit", '{"code": 0}')))

        original_termios, original_tty = shell_session.termios, shell_session.tty
        shell_session.termios, shell_session.tty = FakeTermios(), FakeTTY()
        try:
            client = _make_client(handler)
            try:
                code = shell_session.run_shell_session(
                    endpoint=ENDPOINT,
                    token=TOKEN,
                    session_path="/api/spaces/ssh-session",
                    stream_path="/api/spaces/ssh/stream",
                    input_path="/api/spaces/ssh/input",
                    payload={"repo_id": "owner/space"},
                    client=client,
                    stdin=FakeStream(tty=True, fd=read_fd),
                    stdout=FakeStream(tty=True),
                    stderr=FakeStream(),
                )
            finally:
                client.close()
        finally:
            shell_session.termios, shell_session.tty = original_termios, original_tty
    finally:
        os.close(read_fd)

    assert code == 0
    assert ("raw", read_fd) in events
    assert ("set", read_fd, FakeTermios.TCSADRAIN, "saved-attributes") in events
    assert events.index(("raw", read_fd)) < events.index(
        ("set", read_fd, FakeTermios.TCSADRAIN, "saved-attributes")
    )


def test_non_tty_streams_never_touch_termios(monkeypatch):
    class ForbiddenTermios:
        TCSADRAIN = 2

        def tcgetattr(self, fd):
            raise AssertionError("raw mode must be skipped without a TTY")

        def tcsetattr(self, fd, when, attrs):
            raise AssertionError("raw mode must be skipped without a TTY")

    monkeypatch.setattr(shell_session, "termios", ForbiddenTermios())

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json=_session_response())
        return httpx.Response(200, content=_sse(("exit", '{"code": 0}')))

    code, _, _ = _run(handler)
    assert code == 0


def test_remote_exit_code_is_returned():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json=_session_response())
        return httpx.Response(200, content=_sse(("exit", '{"code": 23}')))

    code, _, _ = _run(handler)
    assert code == 23


def test_cli_commands_propagate_the_remote_exit_code(monkeypatch):
    monkeypatch.setattr(models, "MegaHubClient", lambda *, token: SimpleNamespace(endpoint=ENDPOINT, token=TOKEN))
    monkeypatch.setattr(jobs, "MegaHubClient", lambda *, token: SimpleNamespace(endpoint=ENDPOINT, token=TOKEN))
    monkeypatch.setattr(models, "_space_api", lambda token: SimpleNamespace(
        space_info=lambda repo_id: SimpleNamespace(runtime=SimpleNamespace(dev_mode=True)),
    ))
    monkeypatch.setattr(models, "run_shell_session", lambda **kwargs: 9)
    monkeypatch.setattr(jobs, "run_shell_session", lambda **kwargs: 11)

    space_result = CliRunner().invoke(models.spaces_cli, ["ssh", "owner/space"])
    job_result = CliRunner().invoke(jobs.jobs_cli, ["ssh", "job-1234"])
    assert space_result.exit_code == 9, space_result.output
    assert job_result.exit_code == 11, job_result.output


def test_cli_commands_pass_the_protocol_paths_and_payload():
    seen = []

    def fake_run(**kwargs):
        seen.append(kwargs)
        return 0

    original_models, original_jobs = models.run_shell_session, jobs.run_shell_session
    models.run_shell_session = jobs.run_shell_session = fake_run
    try:
        monkeypatch_target = SimpleNamespace(
            endpoint=ENDPOINT,
            token=TOKEN,
        )
        original_model_client, original_job_client = models.MegaHubClient, jobs.MegaHubClient
        models.MegaHubClient = jobs.MegaHubClient = lambda *, token: monkeypatch_target
        original_space_api = models._space_api
        models._space_api = lambda token: SimpleNamespace(
            space_info=lambda repo_id: SimpleNamespace(runtime=SimpleNamespace(dev_mode=True)),
        )
        try:
            assert CliRunner().invoke(
                models.spaces_cli,
                ["ssh", "owner/space", "python", "-V"],
            ).exit_code == 0
            assert CliRunner().invoke(
                jobs.jobs_cli,
                ["ssh", "job-1234", "python", "-V"],
            ).exit_code == 0
        finally:
            models.MegaHubClient, jobs.MegaHubClient = original_model_client, original_job_client
            models._space_api = original_space_api
    finally:
        models.run_shell_session, jobs.run_shell_session = original_models, original_jobs

    assert seen[0]["session_path"] == "/api/spaces/ssh-session"
    assert seen[0]["stream_path"] == "/api/spaces/ssh/stream"
    assert seen[0]["input_path"] == "/api/spaces/ssh/input"
    assert seen[0]["payload"] == {"repo_id": "owner/space", "command": ["python", "-V"]}
    assert seen[1]["session_path"] == "/api/jobs/ssh-session"
    assert seen[1]["stream_path"] == "/api/jobs/ssh/stream"
    assert seen[1]["input_path"] == "/api/jobs/ssh/input"
    assert seen[1]["payload"] == {"job_id": "job-1234", "command": ["python", "-V"]}


def test_spaces_ssh_dry_run_prints_the_three_http_calls(monkeypatch):
    monkeypatch.setattr(models, "MegaHubClient", lambda *, token: SimpleNamespace(endpoint=ENDPOINT, token=TOKEN))
    result = CliRunner().invoke(
        models.spaces_cli,
        ["ssh", "owner/space", "--dry-run", "python", "-V"],
    )
    assert result.exit_code == 0, result.output
    assert f"POST {ENDPOINT}/api/spaces/ssh-session" in result.output
    assert f"GET  {ENDPOINT}/api/spaces/ssh/stream?ticket=<ticket>" in result.output
    assert f"POST {ENDPOINT}/api/spaces/ssh/input?ticket=<ticket>" in result.output
    assert '"repo_id":"owner/space"' in result.output
    assert '"command":["python","-V"]' in result.output
    assert "ssh " not in result.output


def test_jobs_ssh_dry_run_prints_the_three_http_calls(monkeypatch):
    monkeypatch.setattr(jobs, "MegaHubClient", lambda *, token: SimpleNamespace(endpoint=ENDPOINT, token=TOKEN))
    result = CliRunner().invoke(
        jobs.jobs_cli,
        ["ssh", "job-1234", "--dry-run"],
    )
    assert result.exit_code == 0, result.output
    assert f"POST {ENDPOINT}/api/jobs/ssh-session" in result.output
    assert f"GET  {ENDPOINT}/api/jobs/ssh/stream?ticket=<ticket>" in result.output
    assert f"POST {ENDPOINT}/api/jobs/ssh/input?ticket=<ticket>" in result.output
    assert '"job_id":"job-1234"' in result.output


def test_dry_run_needs_no_token_and_makes_no_request():
    seen = []
    stdout = FakeStream()
    code = shell_session.run_shell_session(
        endpoint=ENDPOINT,
        token=None,
        session_path="/api/spaces/ssh-session",
        stream_path="/api/spaces/ssh/stream",
        input_path="/api/spaces/ssh/input",
        payload={"repo_id": "owner/space"},
        dry_run=True,
        client=_make_client(lambda request: seen.append(request) or httpx.Response(200)),
        stdout=stdout,
    )
    assert code == 0
    assert seen == []
    assert "/api/spaces/ssh/input?ticket=<ticket>" in stdout.text


def test_token_is_required_for_a_live_session():
    try:
        shell_session.run_shell_session(
            endpoint=ENDPOINT,
            token=None,
            session_path="/api/spaces/ssh-session",
            stream_path="/api/spaces/ssh/stream",
            input_path="/api/spaces/ssh/input",
            payload={"repo_id": "owner/space"},
            client=_make_client(lambda request: httpx.Response(200)),
        )
    except shell_session.CLIError as error:
        assert "token" in str(error)
    else:
        raise AssertionError("a live session must require a MEGA token")


def test_no_cloudflared_or_proxy_command_remains_in_cli_files():
    cli_dir = Path(shell_session.__file__).parent
    for path in sorted(cli_dir.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        assert "cloudflared" not in source, path
        assert "ProxyCommand" not in source, path
