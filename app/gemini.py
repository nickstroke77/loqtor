"""Google Gemini por la API REST (generativelanguage.googleapis.com), sin SDK: solo para las respuestas de Charlar.

La clave va en el encabezado (nunca en la dirección), así no aparece en errores ni registros.
"""
import json
import re
import urllib.error
import urllib.request

API = "https://generativelanguage.googleapis.com/v1beta"
ESPERA = 15  # segundos sin respuesta: se pasa a la Mac


class Falla(Exception):
    """Gemini no respondió (sin internet, límite del plan gratis, clave inválida, demora)."""


def _pedir(url: str, clave: str, cuerpo: dict | None = None, timeout: float = ESPERA):
    datos = json.dumps(cuerpo).encode() if cuerpo is not None else None
    r = urllib.request.Request(url, data=datos, headers={"x-goog-api-key": clave, "Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(r, timeout=timeout)
    except urllib.error.HTTPError as e:
        try:
            detalle = json.loads(e.read()).get("error", {}).get("message", "")
        except Exception:  # noqa: BLE001
            detalle = ""
        motivo = {400: "pedido inválido", 401: "clave inválida", 403: "clave inválida o sin permiso",
                  404: "ese modelo no existe", 429: "llegó al límite del plan gratis"}.get(e.code, f"error {e.code}")
        if e.code == 400 and "API key" in detalle:
            motivo = "clave inválida"
        raise Falla(motivo, e.code, detalle[:200]) from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise Falla("sin conexión con Google" if not isinstance(e, TimeoutError) else "tardó demasiado") from None


def _version(nombre: str) -> tuple:
    m = re.search(r"gemini-(\d+(?:\.\d+)?)", nombre)
    return (float(m.group(1)) if m else 0.0,)


def modelos(clave: str) -> tuple[list[dict], str]:
    """Los modelos que pueden generar texto, y el sugerido: el Flash estable más nuevo (el plan gratis los incluye)."""
    lista, pagina = [], ""
    for _ in range(5):
        with _pedir(f"{API}/models?pageSize=200" + (f"&pageToken={pagina}" if pagina else ""), clave) as r:
            d = json.loads(r.read())
        lista += d.get("models", [])
        pagina = d.get("nextPageToken", "")
        if not pagina:
            break
    texto = [m for m in lista if "generateContent" in m.get("supportedGenerationMethods", [])
             and "gemini" in m.get("name", "") and not re.search(r"image|tts|audio|live|embedding|vision|robotics|computer", m["name"])]
    salida = [{"id": m["name"].split("/", 1)[-1], "nombre": m.get("displayName") or m["name"]} for m in texto]
    flash = [m["id"] for m in salida if "flash" in m["id"]]
    estables = [n for n in flash if not re.search(r"lite|preview|exp|latest|\d{3,}", n)]
    sugerido = (max(estables, key=_version) if estables else
                next((n for n in flash if n == "gemini-flash-latest"), None) or (max(flash, key=_version) if flash else (salida[0]["id"] if salida else "")))
    salida.sort(key=lambda m: (m["id"] != sugerido, "flash" not in m["id"], [-x for x in _version(m["id"])], m["id"]))
    return salida, sugerido


def _cuerpo(mensajes: list[dict], max_tokens: int, json_modo: bool, pensar: bool) -> dict:
    sistema = "\n\n".join(m["content"] for m in mensajes if m["role"] == "system")
    contenidos = [{"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]}
                  for m in mensajes if m["role"] != "system"]
    conf = {"temperature": 0.6, "topP": 0.9, "maxOutputTokens": max(256, max_tokens * 3)}
    if json_modo:
        conf["responseMimeType"] = "application/json"
    if pensar is False:
        conf["thinkingConfig"] = {"thinkingBudget": 0}
    c = {"contents": contenidos, "generationConfig": conf}
    if sistema:
        c["systemInstruction"] = {"parts": [{"text": sistema}]}
    return c


def stream(clave: str, modelo: str, mensajes: list[dict], max_tokens: int, json_modo: bool = False):
    """Va devolviendo el texto a medida que llega. Si falla antes de empezar, levanta Falla."""
    url = f"{API}/models/{modelo}:streamGenerateContent?alt=sse"
    try:  # sin «pensar»: responde antes (algunos modelos no lo permiten; entonces se pide normal)
        r = _pedir(url, clave, _cuerpo(mensajes, max_tokens, json_modo, False))
    except Falla as e:
        if len(e.args) > 1 and e.args[1] == 400 and "API key" not in (e.args[2] if len(e.args) > 2 else ""):
            r = _pedir(url, clave, _cuerpo(mensajes, max_tokens, json_modo, None))
        else:
            raise
    with r:
        for linea in r:
            linea = linea.decode("utf-8", "replace").strip()
            if not linea.startswith("data:"):
                continue
            try:
                d = json.loads(linea[5:])
            except ValueError:
                continue
            for c in d.get("candidates", []):
                for p in c.get("content", {}).get("parts", []):
                    if p.get("text") and not p.get("thought"):
                        yield p["text"]
