"""Herramientas del Asistente (Charlar). Todas gratis, sin claves y con servicios que aceptan que un programa las use:
noticias (el RSS de Google Noticias), Wikipedia (su API), el tiempo (Open-Meteo), el dólar (DolarApi) y leer una
página que pase la persona (trafilatura). No hay un buscador web general: los gratis bloquean a los programas."""

import json
import os
import time
import re
import urllib.parse
import urllib.request
from email.utils import parsedate_to_datetime
from html import unescape

AGENTE = "Loqtor/1.0 (asistente de voz personal)"

# Nombre: (cómo se muestra al elegirla, descripción para el modelo que decide si usarla).
CATALOGO = {
    "web": ("Buscar en internet", "busca en internet (Google, Bing, DuckDuckGo...) y lee las primeras páginas: para cualquier dato concreto o actual que no cubran las otras herramientas, o cuando no sabés con seguridad. Consulta: lo que buscarías en Google."),
    "noticias": ("Noticias de hoy", "titulares recientes de Google Noticias (Argentina) sobre un tema: actualidad, deportes, política, precios, espectáculos. Consulta: el tema."),
    "wikipedia": ("Wikipedia", "el artículo de Wikipedia en español: personas, lugares, historia, ciencia, definiciones, obras. Consulta: el tema."),
    "clima": ("Clima", "el tiempo ahora y los próximos 4 días. Consulta: la ciudad (si no dice, Buenos Aires)."),
    "dolar": ("Dólar", "cotizaciones del dólar en Argentina (oficial, blue, MEP...). Consulta: \"\"."),
    "leer": ("Leer un link", "el texto de una página web. Consulta: el link que pasó la persona."),
}


def disponibles() -> dict:
    """Las que se pueden usar en esta Mac (la de internet necesita SearXNG)."""
    return {n: v for n, v in CATALOGO.items() if n != "web" or hay_buscador()}


def descripcion(permitidas: list[str]) -> str:
    return "Herramientas:\n" + "\n".join(f"- {n}: {CATALOGO[n][1]}" for n in permitidas if n in CATALOGO)


def _get(url: str, timeout: int = 12) -> bytes:
    r = urllib.request.Request(url, headers={"User-Agent": AGENTE, "Accept-Language": "es-AR,es;q=0.9"})
    return urllib.request.urlopen(r, timeout=timeout).read()


# SearXNG (metabuscador) en Docker en la misma Mac: ~/Services/searxng. En otra Mac, si no está, la herramienta no aparece.
SEARXNG = os.environ.get("LOQTOR_SEARXNG", "http://127.0.0.1:18090")
_hay_searxng = {"t": 0.0, "ok": False}


def hay_buscador() -> bool:
    if time.time() - _hay_searxng["t"] > 60:
        try:
            _get(SEARXNG + "/healthz", timeout=2)
            _hay_searxng["ok"] = True
        except Exception:  # noqa: BLE001
            _hay_searxng["ok"] = False
        _hay_searxng["t"] = time.time()
    return _hay_searxng["ok"]


def _texto_pagina(url: str, largo: int) -> str:
    import trafilatura

    try:
        crudo = _get(url, timeout=8).decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        return ""
    return (trafilatura.extract(crudo, include_comments=False, include_tables=True, favor_precision=True) or "").strip()[:largo]


def web(consulta: str) -> tuple[str, list[str]]:
    from concurrent.futures import ThreadPoolExecutor

    d = json.loads(_get(SEARXNG + "/search?" + urllib.parse.urlencode({"q": consulta, "format": "json", "language": "es-AR"}), timeout=15))
    res = [r for r in d.get("results", []) if r.get("url", "").startswith("http")][:6]
    if not res:
        return "No encontré resultados.", []
    with ThreadPoolExecutor(3) as ex:
        textos = list(ex.map(lambda r: _texto_pagina(r["url"], 2000), res[:3]))
    partes = []
    for i, r in enumerate(res):
        p = f"[{i + 1}] {r.get('title', '')} ({urllib.parse.urlparse(r['url']).netloc})" + (f", {r['publishedDate'][:10]}" if r.get("publishedDate") else "")
        p += f"\n{r.get('content', '')}"
        if i < 3 and textos[i]:
            p += f"\nTexto de la página:\n{textos[i]}"
        partes.append(p)
    return "\n\n".join(partes), [r["url"] for r in res[:3]]


def noticias(tema: str) -> tuple[str, list[str]]:
    x = _get("https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": tema, "hl": "es-419", "gl": "AR", "ceid": "AR:es-419"})).decode("utf-8", "replace")
    items = re.findall(r"<item>.*?<title>(.*?)</title>.*?<link>(.*?)</link>.*?<pubDate>(.*?)</pubDate>", x, re.S)
    if not items:
        return "No encontré noticias sobre eso.", []
    out = []
    for ti, link, fecha in items[:8]:
        try:
            f = parsedate_to_datetime(fecha).strftime("%d/%m/%Y")
        except (TypeError, ValueError):
            f = ""
        out.append(f"- {unescape(ti)} ({f})")
    return "Titulares más recientes y relevantes:\n" + "\n".join(out), [f"https://news.google.com/search?q={urllib.parse.quote(tema)}&hl=es-419&gl=AR"]


def wikipedia(tema: str) -> tuple[str, list[str]]:
    base = "https://es.wikipedia.org/w/api.php?"
    s = json.loads(_get(base + urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": tema,
                                                        "format": "json", "srlimit": 3})))
    hits = s.get("query", {}).get("search", [])
    if not hits:
        return "Wikipedia no tiene nada sobre eso.", []
    titulo = hits[0]["title"]
    p = json.loads(_get(base + urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1,
                                                        "titles": titulo, "format": "json", "redirects": 1})))
    texto = next(iter(p["query"]["pages"].values())).get("extract", "")
    url = "https://es.wikipedia.org/wiki/" + urllib.parse.quote(titulo.replace(" ", "_"))
    return (f"Artículo «{titulo}» (puede no tener lo más reciente: si la pregunta es por algo de 2025 en adelante, "
            f"decí que no lo encontraste):\n{texto[:5000]}"), [url]


CLIMA = {0: "despejado", 1: "mayormente despejado", 2: "parcialmente nublado", 3: "nublado", 45: "niebla", 48: "niebla",
         51: "llovizna débil", 53: "llovizna", 55: "llovizna fuerte", 61: "lluvia débil", 63: "lluvia", 65: "lluvia fuerte",
         71: "nieve débil", 73: "nieve", 75: "nieve fuerte", 80: "chaparrones", 81: "chaparrones", 82: "chaparrones fuertes",
         95: "tormenta", 96: "tormenta con granizo", 99: "tormenta con granizo"}


def clima(lugar: str) -> tuple[str, list[str]]:
    g = json.loads(_get("https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode(
        {"name": lugar.split(",")[0].strip(), "count": 5, "language": "es"})))
    lugares = g.get("results") or []
    if not lugares:
        return f"No encontré el lugar «{lugar}».", []
    l = next((x for x in lugares if x.get("country_code") == "AR"), lugares[0])  # si se repite el nombre, el de acá
    f = json.loads(_get("https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode({
        "latitude": l["latitude"], "longitude": l["longitude"], "timezone": "auto", "forecast_days": 4,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max"})))
    c, d = f["current"], f["daily"]
    out = [f"{l['name']}, {l.get('admin1', '')}, {l.get('country', '')}. Ahora: {c['temperature_2m']:.0f} °C "
           f"(sensación {c['apparent_temperature']:.0f} °C), {CLIMA.get(c['weather_code'], 'sin dato')}, "
           f"humedad {c['relative_humidity_2m']} %, viento {c['wind_speed_10m']:.0f} km/h."]
    import datetime as dt

    nombres = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
    for i, dia in enumerate(d["time"]):
        f = dt.date.fromisoformat(dia)
        cuando = ["Hoy", "Mañana", "Pasado mañana"][i] + " " if i < 3 else ""
        out.append(f"{cuando}{nombres[f.weekday()]} {f.day}/{f.month}: {CLIMA.get(d['weather_code'][i], '')}, mínima {d['temperature_2m_min'][i]:.0f} °C, "
                   f"máxima {d['temperature_2m_max'][i]:.0f} °C, probabilidad de lluvia {d['precipitation_probability_max'][i]} %.")
    return "\n".join(out), ["https://open-meteo.com"]


def dolar(_: str = "") -> tuple[str, list[str]]:
    d = json.loads(_get("https://dolarapi.com/v1/dolares"))
    out = [f"- {x['nombre']}: compra {x['compra']}, venta {x['venta']} pesos (actualizado {x.get('fechaActualizacion', '')[:16].replace('T', ' ')})"
           for x in d]
    return "Cotizaciones del dólar en Argentina:\n" + "\n".join(out), ["https://dolarapi.com"]


def leer(url: str) -> tuple[str, list[str]]:
    import trafilatura

    if not re.match(r"https?://", url):
        return "Eso no es un link.", []
    crudo = _get(url, timeout=15).decode("utf-8", "replace")
    t = trafilatura.extract(crudo, include_comments=False, include_tables=True, favor_precision=True) or ""
    return (t.strip()[:6000] or "No pude sacar texto de esa página."), [url]


HERRAMIENTAS = {"web": web, "noticias": noticias, "wikipedia": wikipedia, "clima": clima, "dolar": dolar, "leer": leer}


def usar(nombre: str, arg: str) -> tuple[str, list[str]]:
    try:
        return HERRAMIENTAS[nombre](arg.strip())
    except Exception as e:  # noqa: BLE001
        return f"La herramienta no respondió ({type(e).__name__}). Decile a la persona que no pudiste consultarlo.", []


AVISO = {"web": "Buscando en internet «{}»…", "noticias": "Buscando noticias sobre «{}»…", "wikipedia": "Buscando «{}» en Wikipedia…",
         "clima": "Mirando el tiempo en {}…", "dolar": "Mirando el dólar…", "leer": "Leyendo la página…"}
