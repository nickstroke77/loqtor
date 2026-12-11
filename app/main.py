"""Voz: texto a voz con Qwen3-TTS (mlx-audio), nativo en la Mac mini.

Un solo modelo cargado a la vez. Se descarga de memoria después de IDLE_MIN minutos sin uso.
"""
import asyncio
import json
import re
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response

BASE = Path(__file__).resolve().parent.parent
VOCES = BASE / "data" / "voces"
VOCES.mkdir(parents=True, exist_ok=True)
CONFIG = BASE / "data" / "config.json"

MODELOS = {
    "diseno": "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16",
    "preset": "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
    "preset-rapido": "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-bf16",
    "clon": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
}
PRESETS = ["ryan", "aiden", "vivian", "serena", "uncle_fu", "dylan", "eric", "ono_anna", "sohee"]
IDLE_MIN = 15
MAX_CHARS = 4000

DEFAULT = {
    "modo": "diseno",
    "voz": "Voz masculina adulta, cálida y natural, acento rioplatense argentino, tono conversacional y expresivo.",
    "tono": "",
}

app = FastAPI(title="Voz")
_lock = threading.Lock()
_model = {"key": None, "obj": None, "last": 0.0}


def cfg() -> dict:
    if CONFIG.exists():
        return {**DEFAULT, **json.loads(CONFIG.read_text())}
    return dict(DEFAULT)


def get_model(key: str):
    from mlx_audio.tts.utils import load_model
    import mlx.core as mx

    if _model["key"] != key:
        _model["obj"] = None
        _model["key"] = None
        mx.clear_cache()
        _model["obj"] = load_model(MODELOS[key])
        _model["key"] = key
    _model["last"] = time.time()
    return _model["obj"]


def _reaper():
    import mlx.core as mx

    while True:
        time.sleep(60)
        with _lock:
            if _model["obj"] is not None and time.time() - _model["last"] > IDLE_MIN * 60:
                _model["obj"] = None
                _model["key"] = None
                mx.clear_cache()


threading.Thread(target=_reaper, daemon=True).start()


def slug(s: str) -> str:
    s = re.sub(r"[^a-z0-9áéíóúñü_-]+", "-", s.strip().lower()).strip("-")
    return s[:40]


def a_wav24(src: Path, dst: Path):
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", "24000", str(dst)],
        check=True,
    )


def sintetizar(texto: str, modo: str, voz: str, tono: str, rapido: bool) -> tuple[np.ndarray, int]:
    texto = texto.strip()
    if not texto:
        raise HTTPException(400, "Falta el texto")
    if len(texto) > MAX_CHARS:
        raise HTTPException(400, f"Máximo {MAX_CHARS} caracteres")
    kw = dict(text=texto, lang_code="spanish")
    if modo == "diseno":
        key = "diseno"
        desc = voz or DEFAULT["voz"]
        kw["instruct"] = f"{desc} {tono}".strip()
    elif modo == "preset":
        key = "preset-rapido" if rapido else "preset"
        if voz.lower() not in PRESETS:
            raise HTTPException(400, f"Voz desconocida: {voz}")
        kw["voice"] = voz.lower()
        if tono:
            kw["instruct"] = tono
    elif modo == "clon":
        key = "clon"
        d = VOCES / slug(voz)
        if not (d / "ref.wav").exists():
            raise HTTPException(404, f"No existe la voz clonada: {voz}")
        kw["ref_audio"] = str(d / "ref.wav")
        kw["ref_text"] = (d / "ref.txt").read_text().strip()
    else:
        raise HTTPException(400, "modo: diseno | preset | clon")
    with _lock:
        m = get_model(key)
        partes = [np.array(r.audio) for r in m.generate(**kw)]
        _model["last"] = time.time()
        return np.concatenate(partes), m.sample_rate


def codificar(audio: np.ndarray, sr: int, fmt: str) -> tuple[bytes, str]:
    with tempfile.TemporaryDirectory() as t:
        w = Path(t) / "a.wav"
        sf.write(w, audio, sr)
        if fmt == "wav":
            return w.read_bytes(), "audio/wav"
        o = Path(t) / "a.m4a"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(w), "-c:a", "aac", "-b:a", "96k", str(o)],
            check=True,
        )
        return o.read_bytes(), "audio/mp4"


@app.get("/")
def index():
    return FileResponse(BASE / "app" / "index.html")


@app.get("/atajo")
def atajo():
    """Atajo de iOS firmado. Abrirlo desde Safari en el iPhone lo agrega a Atajos."""
    return FileResponse(BASE / "atajo" / "Leer en voz.shortcut", filename="Leer en voz.shortcut",
                        media_type="application/octet-stream")


@app.get("/api/opciones")
def opciones():
    clones = sorted(p.name for p in VOCES.iterdir() if (p / "ref.wav").exists())
    return {"presets": PRESETS, "clones": clones, "default": cfg(), "voz_base": DEFAULT["voz"], "cargado": _model["key"]}


@app.post("/api/tts")
async def tts(payload: dict):
    """JSON: {texto, modo?, voz?, tono?, rapido?, formato?: m4a|wav}. Sin modo usa el default."""
    d = cfg()
    modo = payload.get("modo") or d["modo"]
    voz = payload.get("voz") if payload.get("voz") is not None else (d["voz"] if modo == d["modo"] else "")
    tono = payload.get("tono") or d.get("tono", "")
    audio, sr = await asyncio.to_thread(
        sintetizar, payload.get("texto", ""), modo, voz or "", tono, bool(payload.get("rapido"))
    )
    data, mime = await asyncio.to_thread(codificar, audio, sr, payload.get("formato", "m4a"))
    ext = "wav" if mime == "audio/wav" else "m4a"
    return Response(data, media_type=mime, headers={"Content-Disposition": f'inline; filename="voz.{ext}"'})


@app.post("/api/default")
def set_default(payload: dict):
    d = {k: payload.get(k, v) for k, v in cfg().items()}
    CONFIG.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    return d


@app.post("/api/voces")
async def nueva_voz(nombre: str = Form(...), texto: str = Form(...), audio: UploadFile = File(...)):
    s = slug(nombre)
    if not s or not texto.strip():
        raise HTTPException(400, "Faltan nombre o transcripción")
    d = VOCES / s
    d.mkdir(parents=True, exist_ok=True)
    raw = d / f"subida-{uuid.uuid4().hex}"
    raw.write_bytes(await audio.read())
    try:
        await asyncio.to_thread(a_wav24, raw, d / "ref.wav")
    finally:
        raw.unlink(missing_ok=True)
    (d / "ref.txt").write_text(texto.strip())
    return {"ok": True, "voz": s}


@app.delete("/api/voces/{nombre}")
def borrar_voz(nombre: str):
    d = VOCES / slug(nombre)
    if not d.exists():
        raise HTTPException(404)
    for f in d.iterdir():
        f.unlink()
    d.rmdir()
    return {"ok": True}


@app.exception_handler(subprocess.CalledProcessError)
def ffmpeg_err(_, e):
    return JSONResponse({"detail": "No se pudo convertir el audio"}, status_code=400)
