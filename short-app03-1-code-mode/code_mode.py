"""The same question answered twice: calling tools one by one, and Code Mode.

Question: of Madrid, Sevilla and Bilbao, which will be warmest tomorrow and at what time? The tool
`prevision(ciudad)` returns 48 hourly temperatures, so its answers are long.

- Direct tools: the model calls `prevision` for each city; every answer (48 hours × 3 cities) goes
  back into its context before it can reply.
- Code Mode: the model gets one tool, `ejecutar_python(codigo)`, and the description of a Python
  function `prevision(ciudad)`. It writes a short program that calls it three times and prints only
  the result; only that printout goes back into its context.

Both modes use the same forecast, downloaded once to forecast.json (Open-Meteo), so the comparison
is fair. The model's program runs here in a separate isolated Python process (-I), in a temporary
folder, with no network (the data is already on disk) and a 30 s limit; its code is saved in the
trace. Prints and saves to code_mode.json the calls and tokens of each mode.

Needs ANTHROPIC_API_KEY in the environment.
"""

import json
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import anthropic

HERE = Path(__file__).parent
MODEL = "claude-opus-5-5"
CITIES = {"Madrid": (40.4165, -3.70256), "Sevilla": (37.38283, -5.97317), "Bilbao": (43.26271, -2.92528)}
QUESTION = "De Madrid, Sevilla y Bilbao, ¿cuál tendrá la temperatura más alta mañana y a qué hora?"
SYSTEM = "Respondes en español, en una o dos frases. No conoces el tiempo de ningún sitio salvo por las herramientas."


def download_forecast() -> dict:
    """48 hourly temperatures per city, from today 00:00 local time."""
    path = HERE / "forecast.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    data = {}
    for city, (lat, lon) in CITIES.items():
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": "temperature_2m",
            "forecast_days": 2,
            "timezone": "Europe/Madrid",
        }
        url = f"https://api.open-meteo.com/v1/forecast?{urllib.parse.urlencode(params)}"
        with urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": "code-mode-demo"}), timeout=20
        ) as r:
            hourly = json.load(r)["hourly"]
        data[city] = [
            {"hora": t, "temperatura": v} for t, v in zip(hourly["time"], hourly["temperature_2m"], strict=True)
        ]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data


def prevision(forecast: dict, ciudad: str) -> list[dict]:
    return forecast[ciudad]


def ask(client: anthropic.Anthropic, tools: list, run_tool) -> dict:
    """The tool-use loop; returns the calls, tokens, tool requests and the final answer."""
    messages: list = [{"role": "user", "content": QUESTION}]
    calls, requests = [], []
    for _ in range(8):
        response = client.beta.messages.create(
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            model=MODEL,
            max_tokens=4000,
            system=SYSTEM,
            output_config={"effort": "low"},
            tools=tools,
            messages=messages,
        )
        if response.stop_reason == "refusal":
            raise SystemExit(f"Refused: {response.stop_details}")
        calls.append({"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens})
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason != "tool_use":
            answer = "".join(b.text for b in response.content if b.type == "text").strip()
            return {"calls": calls, "tool_requests": requests, "answer": answer}
        results = []
        for block in response.content:
            if block.type == "tool_use":
                output = run_tool(block.name, block.input)
                requests.append({"name": block.name, "input": block.input, "result_chars": len(output)})
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
        messages.append({"role": "user", "content": results})
    raise SystemExit("No answer after 8 calls")


def direct(client: anthropic.Anthropic, forecast: dict) -> dict:
    tools = [
        {
            "name": "prevision",
            "description": "Previsión hora a hora de hoy y mañana (48 horas) de una ciudad: lista de {hora, temperatura}.",
            "input_schema": {
                "type": "object",
                "properties": {"ciudad": {"type": "string"}},
                "required": ["ciudad"],
                "additionalProperties": False,
            },
            "strict": True,
        }
    ]
    return ask(client, tools, lambda name, args: json.dumps(prevision(forecast, args["ciudad"]), ensure_ascii=False))


def run_python(code: str, forecast: dict) -> str:
    """Runs the model's program in an isolated process with `prevision` defined and no network."""
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "forecast.json").write_text(json.dumps(forecast, ensure_ascii=False), encoding="utf-8")
        prelude = (
            "import json\n"
            "_DATA = json.load(open('forecast.json', encoding='utf-8'))\n"
            "def prevision(ciudad):\n"
            "    return _DATA[ciudad]\n"
        )
        (Path(folder) / "program.py").write_text(prelude + code, encoding="utf-8")
        done = subprocess.run(
            [sys.executable, "-I", "program.py"],
            cwd=folder,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        return (done.stdout + done.stderr).strip()[:4000]


def code_mode(client: anthropic.Anthropic, forecast: dict) -> dict:
    tools = [
        {
            "name": "ejecutar_python",
            "description": (
                "Ejecuta un programa de Python y devuelve lo que imprima con print(). Dentro está definida la "
                "función prevision(ciudad) -> list[dict], la previsión hora a hora de hoy y mañana (48 horas) "
                "de una ciudad, cada elemento {'hora': 'AAAA-MM-DDTHH:MM', 'temperatura': float}. "
                "Imprime solo lo necesario para responder."
            ),
            "input_schema": {
                "type": "object",
                "properties": {"codigo": {"type": "string"}},
                "required": ["codigo"],
                "additionalProperties": False,
            },
            "strict": True,
        }
    ]
    programs = []

    def run(name: str, args: dict) -> str:
        programs.append(args["codigo"])
        return run_python(args["codigo"], forecast)

    result = ask(client, tools, run)
    result["programs"] = programs
    return result


def totals(result: dict) -> tuple[int, int]:
    return sum(c["input_tokens"] for c in result["calls"]), sum(c["output_tokens"] for c in result["calls"])


def main() -> None:
    forecast = download_forecast()
    tomorrow = forecast["Madrid"][24]["hora"][:10]
    truth = {c: max(forecast[c][24:], key=lambda h: h["temperatura"]) for c in CITIES}
    print(
        f"Mañana es {tomorrow}. Máximo de cada ciudad (calculado aquí): "
        + ", ".join(f"{c} {h['temperatura']} °C a las {h['hora'][11:]}" for c, h in truth.items())
    )
    one_answer = json.dumps(prevision(forecast, "Madrid"), ensure_ascii=False)
    print(f"Una respuesta de prevision(): {len(one_answer)} caracteres (48 horas)\n")

    client = anthropic.Anthropic()
    runs = {"directo": direct(client, forecast), "code_mode": code_mode(client, forecast)}
    for name, result in runs.items():
        tokens_in, tokens_out = totals(result)
        print(
            f"── {name}: {len(result['calls'])} llamadas al modelo, {len(result['tool_requests'])} herramientas, "
            f"{tokens_in} tokens de entrada, {tokens_out} de salida"
        )
        for program in result.get("programs", []):
            print("Programa escrito por el modelo:\n" + program)
        print(f"Respuesta: {result['answer']}\n")
    d_in, _ = totals(runs["directo"])
    c_in, _ = totals(runs["code_mode"])
    print(
        f"Tokens de entrada: {d_in} frente a {c_in}: Code Mode usa el {100 * c_in / d_in:.0f} % ({d_in / c_in:.1f} veces menos)"
    )

    record = {
        "run_at": datetime.now(ZoneInfo("Europe/Madrid")).isoformat(timespec="seconds"),
        "model": MODEL,
        "question": QUESTION,
        "tomorrow": tomorrow,
        "truth": truth,
        "runs": runs,
    }
    (HERE / "code_mode.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
