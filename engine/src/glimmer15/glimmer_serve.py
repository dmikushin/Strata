#!/usr/bin/env python3
"""Text chat for the packed INT4 target and DFlash-2 assistant."""
import argparse
import collections
import json
import re
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from glimmer_protocol import Channels, Policy, fail, history

MODEL = "muse-glimmer"
# Names the router (models.json) may send; the canonical name here is the model's own identity.
MODEL_NAMES = (MODEL, "glimmer", "omen/glimmer", "strata", "omen/strata")
EFFORTS = ("low", "medium", "high", "xhigh")


# ---- OpenAI-compatible error contract ----------------------------------------------------------
# Every refusal is {"error": {"type", "code", "message"}} with the matching HTTP status, and
# is logged with timestamp, model, status, type/code and the full message. Validation failures
# arrive as ValueError with a human sentence (glimmer_protocol.fail); the class below turns
# that sentence into type/code so the status line and the body agree.

_ERROR_RULES = (
    ("unknown model",                          404, "not_found_error",       "model_not_found"),
    ("exceeds capacity",                       400, "invalid_request_error", "context_length_exceeded"),
    ("max_tokens must be an integer",          400, "invalid_request_error", "max_tokens_out_of_range"),
    ("unsupported reasoning_effort",           400, "invalid_request_error", "unsupported_reasoning_effort"),
    ("expected one completion without response_format",
                                               400, "invalid_request_error", "unsupported_parameter"),
    ("invalid stream options",                 400, "invalid_request_error", "unsupported_parameter"),
    ("include_usage must be boolean",          400, "invalid_request_error", "unsupported_parameter"),
    ("stream requires an event sink",          400, "invalid_request_error", "unsupported_parameter"),
    ("serialization",                          400, "invalid_request_error", "invalid_request"),
    ("expected a JSON object",                 400, "invalid_request_error", "invalid_request"),
    ("expected 1 to 1048576 bytes",            400, "invalid_request_error", "invalid_request"),
    ("seed must be a 64-bit integer",          400, "invalid_request_error", "invalid_parameter"),
    ("parallel_tool_calls must be boolean",    400, "invalid_request_error", "unsupported_parameter"),
    ("expected chat_template_kwargs object",   400, "invalid_request_error", "unsupported_parameter"),
    ("enable_thinking must be boolean",        400, "invalid_request_error", "unsupported_parameter"),
    ("expected up to four nonempty stop strings",
                                               400, "invalid_request_error", "invalid_parameter"),
    ("unknown tool_choice function",           400, "invalid_request_error", "invalid_tool_choice"),
    ("unsupported tool_choice",                400, "invalid_request_error", "invalid_tool_choice"),
    ("tool_choice requires tools",             400, "invalid_request_error", "invalid_tool_choice"),
    ("expected a tools array",                 400, "invalid_request_error", "invalid_tool"),
    ("expected a function with a valid",       400, "invalid_request_error", "invalid_tool"),
    ("duplicate function or invalid parameters",
                                               400, "invalid_request_error", "invalid_tool"),
    ("unknown tool_call_id",                   400, "invalid_request_error", "invalid_tool_call"),
    ("tool name does not match tool_call_id",  400, "invalid_request_error", "invalid_tool_call"),
    ("tool result needs a name",               400, "invalid_request_error", "invalid_tool_call"),
    ("expected unique tool call id",           400, "invalid_request_error", "invalid_tool_call"),
    ("expected tool_calls array",              400, "invalid_request_error", "invalid_tool_call"),
    ("function arguments must be a JSON object",
                                               400, "invalid_request_error", "invalid_tool_call"),
    ("invalid message role",                   400, "invalid_request_error", "invalid_messages"),
    ("expected nonempty messages",             400, "invalid_request_error", "invalid_messages"),
    ("expected text messages",                 400, "invalid_request_error", "invalid_messages"),
    ("expected text reasoning",                400, "invalid_request_error", "invalid_messages"),
    ("invalid ids, output budget",             400, "invalid_request_error", "invalid_request"),
    ("model did not produce the required tool call",
                                               502, "api_error",             "tool_call_not_produced"),
    ("malformed or unexpected function call",  502, "api_error",             "tool_call_malformed"),
    ("malformed tool parameter",               502, "api_error",             "tool_call_malformed"),
    ("duplicate tool parameter",               502, "api_error",             "tool_call_malformed"),
    ("invalid JSON tool parameter",            502, "api_error",             "tool_call_malformed"),
    ("parallel calls are disabled",            502, "api_error",             "tool_call_malformed"),
    ("unexpected ATEM in text channel",        502, "api_error",             "invalid_output"),
    ("unexpected control token",               502, "api_error",             "invalid_output"),
    ("invalid recipient header",               502, "api_error",             "invalid_output"),
)


def error_envelope(kind, code, message):
    """The OpenAI error body: {"error": {"type", "code", "message"}}."""
    return {"error": {"type": kind, "code": code, "message": message}}


def classify_error(exc):
    """(status, type, code, message) for a refusal raised as ValueError / text."""
    message = str(exc)
    low = message.lower()
    for needle, status, kind, code in _ERROR_RULES:
        if needle in low:
            return status, kind, code, message
    return 400, "invalid_request_error", "invalid_request", message


def log_error(status, kind, code, message, model=""):
    """One grep-able line for every refusal: time, model, status, type/code, full message."""
    print(f"{datetime.now(timezone.utc).isoformat()} error {status} {kind}/{code} "
          f"model={model or '-'}: {message}", file=sys.stderr, flush=True)


class SerialGate:
    """One completion at a time, first come first served.

    threading.Lock is not fair: a waiter can be overtaken by a fresh arrival, and a 46k-token
    dario turn starved for two minutes behind a stream of 1-3k requests. Every waiter takes a
    ticket here and is admitted strictly in arrival order.
    """

    def __init__(self):
        self._cond = threading.Condition()
        self._waiters = collections.deque()
        self._busy = False

    def __enter__(self):
        with self._cond:
            if not self._busy and not self._waiters:
                self._busy = True
                return self
            ticket = object()
            self._waiters.append(ticket)
            while self._busy or self._waiters[0] is not ticket:
                self._cond.wait()
            self._waiters.popleft()
            self._busy = True
            return self

    def __exit__(self, *exc):
        with self._cond:
            self._busy = False
            self._cond.notify_all()
        return False


def normalize_effort(effort, policy):
    """Map OpenAI-standard reasoning_effort names onto what the template accepts.

    The template knows low/medium/high/xhigh. "none" is thinking off, switched through
    enable_thinking (the template has no zero-effort level); minimal -> low, max -> xhigh.
    """
    if not isinstance(effort, str):
        fail("unsupported reasoning_effort: expected a string")
    token = effort.strip().lower()
    if token == "none":
        policy.thinking = False
        policy.prefix = ""
        return "low"
    if token == "minimal":
        return "low"
    if token == "max":
        return "xhigh"
    if token not in EFFORTS:
        fail(f"unsupported reasoning_effort {effort!r}; expected low/medium/high/xhigh or none/minimal/max")
    return token


class ChatFormat:
    def __init__(self, root):
        target = root / "packed-int4"
        self.tok = Tokenizer.from_file(str(target / "tokenizer.json"))
        self.bos = json.loads((target / "tokenizer_config.json").read_text())["bos_token"]
        source = (target / "chat_template.jinja").read_text()
        # Generation spans mark training labels only. Retain their whitespace rules.
        source = re.sub(r"{%- (?:end)?generation %}", "{%- set span = true %}", source)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = fail
        self.template = env.from_string(source)

    def encode(self, messages, effort, date=None, policy=None):
        if effort not in EFFORTS:
            fail("unsupported reasoning_effort")
        policy = policy or Policy({})
        messages = history(messages)
        # The native template has no tool_choice or thinking switch.
        # Restrict available schemas and prime the corresponding recipient.
        if policy.required:
            messages.append(dict(role="developer", content=(
                "You must call the appropriate provided function(s) now. "
                "Use a separate message for each call. Do not answer directly.")))
        if policy.tools and not policy.parallel:
            messages.append(dict(role="developer", content="Use at most one function call in this turn."))
        text = self.template.render(
            messages=messages, tools=policy.tools,
            reasoning_effort=effort, add_generation_prompt=True, bos_token=self.bos,
            current_date=date or datetime.now(timezone.utc).date().isoformat())
        return self.tok.encode(text + policy.prefix, add_special_tokens=False).ids

    def decode(self, ids, policy=None):
        channels = Channels(policy or Policy({}), lambda delta: None)
        channels.feed(self.tok.decode(ids, skip_special_tokens=False))
        return channels.finish()[0]


class Runner:
    def __init__(self, args):
        self.args = args
        self.format = ChatFormat(args.model_dir)
        cmd = [str(args.runner.resolve()), str(args.model_dir), "--serve-stdio",
               "--gpus", str(args.gpus), "--capacity", str(args.capacity)]
        for flag in ("cvec", "cvec_scale", "cvec_layers"):
            value = getattr(args, flag)
            if value is not None:
                cmd.extend(["--" + flag.replace("_", "-"), str(value)])
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, bufsize=1)
        try:
            if not self.read().get("ready"):
                raise RuntimeError("runner failed to initialize")
        except BaseException:
            self.close()
            raise

    def read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("runner exited")
        return json.loads(line)

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()

    def complete(self, request, send=None):
        if not isinstance(request, dict):
            fail("expected a JSON object")
        if request.get("model", MODEL) not in MODEL_NAMES:
            fail("unknown model")
        if request.get("n", 1) != 1 or request.get("response_format"):
            fail("expected one completion without response_format")
        stream = request.get("stream", False)
        opts = request.get("stream_options")
        if opts is None:
            opts = {}
        if type(stream) is not bool or not isinstance(opts, dict):
            fail("invalid stream options")
        if type(opts.get("include_usage", False)) is not bool:
            fail("include_usage must be boolean")
        if stream and send is None:
            fail("stream requires an event sink")
        limit = request.get("max_completion_tokens", request.get("max_tokens", self.args.max_tokens))
        if type(limit) is not int or not 1 <= limit <= 16384:
            fail("max_tokens must be an integer in [1,16384]")
        policy = Policy(request)
        effort = normalize_effort(request.get("reasoning_effort", self.args.reasoning_effort), policy)
        ids = self.format.encode(request.get("messages"), effort, policy=policy)
        if len(ids) + limit + 16 > self.args.capacity:
            fail(f"prompt {len(ids)} tokens + max_tokens {limit} + 16 reserved exceeds capacity "
                 f"{self.args.capacity}; reduce max_tokens or context")
        params = {k: request[k] for k in ("temperature", "top_k", "top_p", "min_p", "seed")
                  if request.get(k) is not None}
        if "seed" in params and (type(params["seed"]) is not int or
                                 not -(2**63) <= params["seed"] < 2**64):
            fail("seed must be a 64-bit integer")
        feedback = bool(policy.stops)
        params.update(ids=ids, max_tokens=limit, stream=stream or feedback,
                      feedback=feedback, reuse=request.get("prefix_cache", True))
        meta = dict(id="chatcmpl-" + uuid.uuid4().hex, created=int(time.time()),
                    model=request.get("model", MODEL))

        def chunk(delta, finish=None):
            if stream:
                send(dict(**meta, object="chat.completion.chunk",
                          choices=[dict(index=0, delta=delta, finish_reason=finish)]))

        channels = Channels(policy, chunk)
        decoder = DecodeStream(skip_special_tokens=False)
        self.proc.stdin.write(json.dumps(params, allow_nan=False) + "\n")
        row = self.read()
        if "error" in row:
            fail(row["error"])
        # Always drain the current response on disconnect or malformed output.
        # A subsequent client must never consume the previous turn's IDs.
        try:
            chunk({"role": "assistant"})
            while "delta" in row:
                text = "".join(decoder.step(self.format.tok, i) or "" for i in row["delta"])
                channels.feed(text)
                if feedback:
                    self.proc.stdin.write("stop\n" if channels.stopped else "next\n")
                row = self.read()
        finally:
            while "delta" in row and self.proc.poll() is None:
                if feedback:
                    self.proc.stdin.write("stop\n")
                row = self.read()
        output = row.pop("ids")
        if not params["stream"]:
            channels.feed(self.format.tok.decode(output, skip_special_tokens=False))
        message, finish = channels.finish()
        usage = dict(prompt_tokens=len(ids), completion_tokens=len(output),
                     total_tokens=len(ids) + len(output),
                     prompt_tokens_details=dict(cached_tokens=row["cached_tokens"]))
        row["prefill_ms"] = row["pp_s"] * 1000
        # One line per served request goes to the backend log: prompt/cached shows whether the
        # previous prompt's prefix was reused or the whole prompt was read again.
        print(f"served prompt={usage['prompt_tokens']} cached={row['cached_tokens']} "
              f"out={usage['completion_tokens']} pp_s={row['pp_s']:.2f} "
              f"tok_s={row['tok_s']:.1f} tau={row['tau']:.2f}", file=sys.stderr, flush=True)
        if stream:
            chunk({}, finish)
            if opts.get("include_usage"):
                send(dict(**meta, object="chat.completion.chunk", choices=[], usage=usage, timings=row))
            return
        return dict(**meta, object="chat.completion",
                    choices=[dict(index=0, message=message, finish_reason=finish)],
                    usage=usage, timings=row)


class Handler(BaseHTTPRequestHandler):
    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            # A client can leave while queued behind another completion.
            self.close_connection = True

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def reply(self, status, body):
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def error(self, status, kind, code, message, model=""):
        log_error(status, kind, code, message, model)
        self.reply(status, error_envelope(kind, code, message))

    def do_GET(self):
        if self.path == "/health":
            ok = self.server.runner.proc.poll() is None
            self.reply(200 if ok else 503, {"status": "ok" if ok else "offline"})
        elif self.path == "/v1/models":
            self.reply(200, dict(object="list", data=[
                dict(id=MODEL, object="model", created=0, owned_by="local")]))
        else:
            self.error(404, "not_found_error", "unknown_endpoint", f"unknown endpoint {self.path}")

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.error(404, "not_found_error", "unknown_endpoint",
                              f"unknown endpoint {self.path}")
        started = False
        model = ""

        def event(value):
            nonlocal started
            if not started:
                started = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
            data = json.dumps(value) if value is not None else "[DONE]"
            self.wfile.write(("data: " + data + "\n\n").encode())
            self.wfile.flush()

        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 1048576:
                fail("expected 1 to 1048576 bytes")
            request = json.loads(self.rfile.read(size))
            if isinstance(request, dict):
                model = str(request.get("model") or "")
            # The runner takes one request at a time; the lock keeps the queue here, in the
            # server, while /health and /v1/models still answer from other threads.
            with self.server.chat_lock:
                result = self.server.runner.complete(request, event)
            if started:
                return event(None)
        except (ValueError, RecursionError) as exc:
            status, kind, code, message = classify_error(exc)
            log_error(status, kind, code, message, model)
            if started:
                event(error_envelope(kind, code, message))
                return event(None)
            return self.reply(status, error_envelope(kind, code, message))
        except (RuntimeError, OSError) as exc:
            message = str(exc)
            log_error(503, "api_error", "backend_failed", message, model)
            if started:
                return
            return self.reply(503, error_envelope("api_error", "backend_failed", message))
        except Exception as exc:  # an unexpected failure must still reach the client as an envelope
            message = f"{type(exc).__name__}: {exc}"
            log_error(500, "api_error", "internal_error", message, model)
            if started:
                return
            return self.reply(500, error_envelope("api_error", "internal_error", message))
        self.reply(200, result)


def chat(runner, prompt):
    history = []
    while True:
        try:
            text = prompt if prompt is not None else input("> ")
        except EOFError:
            return
        history.append({"role": "user", "content": text})
        try:
            response = runner.complete({"messages": history})
        except ValueError as exc:
            history.pop()
            if prompt is not None:
                raise
            print(exc, file=sys.stderr)
            continue
        choice = response["choices"][0]
        answer = choice["message"]["content"]
        print(answer, flush=True)
        stats = response["timings"]
        print(f"{response['usage']['completion_tokens']} tokens, {stats['tok_s']:.2f} tok/s decode, "
              f"{stats['wall_s']:.3f} s total, {choice['finish_reason']}", file=sys.stderr)
        if prompt is not None:
            return
        history.append(dict(role="assistant", content=answer))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("chat", "serve"))
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--runner", type=Path, default=Path("build/glimmer_runner"))
    parser.add_argument("--gpus", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--capacity", "--max-context", type=int, default=12288)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--reasoning-effort", choices=EFFORTS, default="low")
    parser.add_argument("--cvec", type=Path)
    parser.add_argument("--cvec-scale", type=float)
    parser.add_argument("--cvec-layers")
    parser.add_argument("--prompt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18000)
    args = parser.parse_args()
    runner = Runner(args)
    try:
        if args.command == "chat":
            chat(runner, args.prompt)
        else:
            with ThreadingHTTPServer((args.host, args.port), Handler) as server:
                server.runner = runner
                server.chat_lock = SerialGate()
                print(f"Serving on {server.server_address}", file=sys.stderr, flush=True)
                server.serve_forever()
    finally:
        runner.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
