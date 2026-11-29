"""A tiny MCP server with one tool: the current weather in a city (Open-Meteo, free, no key).

Run on its own it waits for an MCP client on standard input and output; messages.py starts it and
talks to it so that every message that travels can be printed.
"""

import json
import urllib.parse
import urllib.request

from mcp.server import MCPServer

server = MCPServer("tiempo")

SKY = {
    0: "despejado",
    1: "casi despejado",
    2: "parcialmente nublado",
    3: "nublado",
    45: "niebla",
    61: "lluvia débil",
    63: "lluvia",
    65: "lluvia intensa",
    80: "chubascos débiles",
    81: "chubascos",
    95: "tormenta",
}


def get_json(url: str, params: dict) -> dict:
    request = urllib.request.Request(f"{url}?{urllib.parse.urlencode(params)}", headers={"User-Agent": "mcp-demo"})
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response)


@server.tool()
def tiempo(ciudad: str) -> str:
    """Devuelve la temperatura y el estado del cielo ahora mismo en una ciudad."""
    place = get_json("https://geocoding-api.open-meteo.com/v1/search", {"name": ciudad, "count": 1, "language": "es"})
    place = place["results"][0]
    now = get_json(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,weather_code",
            "timezone": "auto",
        },
    )["current"]
    return f"{place['name']}: {now['temperature_2m']} °C, {SKY.get(now['weather_code'], 'código ' + str(now['weather_code']))}"


if __name__ == "__main__":
    server.run("stdio")
