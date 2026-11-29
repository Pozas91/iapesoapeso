"""What travels between an MCP client and a server, message by message.

Starts server.py and speaks the protocol by hand (JSON-RPC, one JSON object per line on standard
input and output) so that each message can be printed as it is: the greeting, the question «which
tools do you have?» with its answer, and one call to the tool. Saves them to messages.json.

Also prints the sum of the Short: connecting A assistants with S services one by one takes A × S
integrations; with a common standard, A + S connectors.
"""

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def talk() -> list[dict]:
    server = subprocess.Popen(
        [sys.executable, str(HERE / "server.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    log = []

    def send(message: dict, expect_reply: bool = True) -> dict | None:
        server.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
        server.stdin.flush()
        log.append({"from": "cliente", "message": message})
        if not expect_reply:
            return None
        reply = json.loads(server.stdout.readline())
        log.append({"from": "servidor", "message": reply})
        return reply

    send(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "demo", "version": "1.0"},
            },
        }
    )
    send({"jsonrpc": "2.0", "method": "notifications/initialized"}, expect_reply=False)
    send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    send(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "tiempo", "arguments": {"ciudad": "Madrid"}},
        }
    )
    server.stdin.close()
    server.wait(timeout=20)
    return log


def main() -> None:
    log = talk()
    for entry in log:
        print(f"── {entry['from']}")
        print(json.dumps(entry["message"], ensure_ascii=False, indent=2))
    (HERE / "messages.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")

    assistants, services = 3, 4
    print(f"\n{assistants} asistentes × {services} servicios = {assistants * services} integraciones a medida")
    print(f"{assistants} asistentes + {services} servicios = {assistants + services} conectores con un estándar común")


if __name__ == "__main__":
    main()
