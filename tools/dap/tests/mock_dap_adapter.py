#!/usr/bin/env python3
"""Mock DAP adapter over stdio for aither-dap tests.

Speaks Content-Length framing exactly: headers and bodies are read from the
buffered stdin stream, so no byte of a frame body is ever lost to look-ahead —
the failure mode of the shell script this fixture replaces, where the shell's
`read` consumes pipe bytes that `dd` then never sees.

Answers initialize, launch, configurationDone, threads, stackTrace and
disconnect with the canned responses the stdio transport test expects, echoing
each request's seq in request_seq. disconnect exits the process.
"""

import json
import sys

seq = 0


def read_frame():
    length = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        line = line.strip()
        if not line:
            break
        if line.lower().startswith(b"content-length:"):
            length = int(line.split(b":", 1)[1])
    if length is None:
        return None
    body = sys.stdin.buffer.read(length)
    if len(body) < length:
        return None
    return json.loads(body)


def send(message):
    global seq
    seq += 1
    message.setdefault("seq", seq)
    body = json.dumps(message, separators=(",", ":")).encode()
    sys.stdout.buffer.write(b"Content-Length: %d\r\n\r\n" % len(body) + body)
    sys.stdout.buffer.flush()


def respond(request, body=None):
    message = {
        "type": "response",
        "request_seq": request["seq"],
        "success": True,
        "command": request["command"],
    }
    if body is not None:
        message["body"] = body
    send(message)


def event(name, body=None):
    message = {"type": "event", "event": name}
    if body is not None:
        message["body"] = body
    send(message)


while True:
    request = read_frame()
    if request is None:
        break
    command = request.get("command")
    if command == "initialize":
        respond(request, {"supportsConfigurationDoneRequest": True})
    elif command == "launch":
        event("initialized")
        respond(request)
    elif command == "configurationDone":
        respond(request)
        event("stopped", {"reason": "entry", "threadId": 1})
    elif command == "threads":
        respond(request, {"threads": [{"id": 1, "name": "main"}]})
    elif command == "stackTrace":
        respond(
            request,
            {"stackFrames": [{"id": 1, "name": "main", "line": 1, "column": 1}]},
        )
    elif command == "disconnect":
        respond(request)
        sys.exit(0)
