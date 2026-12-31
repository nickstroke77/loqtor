"""Voz: texto a voz con Qwen3-TTS (mlx-audio), nativo en la Mac mini.

La voz queda cargada; Gemma E4B solo con el tono automático prendido; el resto se descarga solo (ver *_IDLE_MIN).
"""
import asyncio
import traceback
import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import uuid
import shutil
import io
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response

BASE = Path(__file__).resolve().parent.parent
# Datos y temporales: se pueden mover con LOQTOR_DATA y LOQTOR_TMP (las pruebas usan una copia aparte).
DATA = Path(os.environ.get("LOQTOR_DATA") or BASE / "data")
TMP = Path(os.environ.get("LOQTOR_TMP") or BASE / "tmp")
VOCES = DATA / "voces"
VOCES.mkdir(parents=True, exist_ok=True)
CONFIG = DATA / "config.json"
DICCIONARIO = DATA / "diccionario.json"
LIBROS = DATA / "libros"  # Biblioteca: textos guardados con la frase donde quedó la lectura
LIBROS.mkdir(parents=True, exist_ok=True)
ORIGINALES = DATA / "originales"  # PDF importados tal cual, para poder armarlos traducidos
ORIGINALES.mkdir(parents=True, exist_ok=True)
PDF_ES = DATA / "pdf_es"  # el mismo PDF con el texto en español, uno por libro
PDF_ES.mkdir(parents=True, exist_ok=True)
TRABAJOS = TMP / "trabajos"
TRABAJOS.mkdir(parents=True, exist_ok=True)


# Antes que nada: si data/ es de una versión vieja, se deja en condiciones (ver migrar.py).
import migrar  # noqa: E402

migrar.migrar(DATA, TMP)

# Versiones comprimidas (8 y 4 bits): generan más rápido de lo que se habla, así la lectura no se corta.
# La original (bf16) tardaba 1,3 veces lo que dura cada frase.
MODELOS = {
    "clon": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit",
    "clon-rapido": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-4bit",
    # «Máxima»: la original sin comprimir. Suena apenas mejor, pero genera más lento de lo que se habla
    # (1,3 veces), así que en textos largos puede haber pausas entre frases.
    "clon-max": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
}
# Qué queda cargado en la memoria (24 GB en la Mac mini):
# - La voz queda siempre cargada: así nada tarda en arrancar. Gemma E4B (tono automático) queda cargada solo si
#   el tono automático está prendido; si no, no se carga (y si algo lo cargó, sale a los 2 min).
# - La transcripción (Qwen3-ASR, al grabar una voz) se descarga a los 30 min sin uso.
# - Gemma 12B (traducir, el más pesado) se descarga 5 min después de que termina la última traducción.
#   No entra junto con E4B: mientras traduce, E4B se descarga y vuelve solo al terminar.
ASR_IDLE_MIN = 30
TRAD_IDLE_MIN = 5
E4B_IDLE_MIN = 2  # con el tono automático apagado: si algo lo cargó, sale enseguida
MAX_CHARS = 4000

DEFAULT = {
    "modo": "clon",
    "voz": "",
    "auto": True,
    "semilla": 0,
    "velocidad": 1.0,
    "rapido": False,
}

app = FastAPI(title="Loqtor")

# Solo responde a sus propios nombres, y solo acepta cambios pedidos desde su propia página.
# Así una página cualquiera abierta en el navegador no puede usar Loqtor por detrás
# (pedidos a 127.0.0.1 desde otro sitio, o un nombre falso que apunte a 127.0.0.1).
NOMBRES = {"127.0.0.1", "localhost", "loqtor.npx.ar", "tts.npx.ar"} | {
    n.strip() for n in os.environ.get("LOQTOR_NOMBRES", "").split(",") if n.strip()}


@app.middleware("http")
async def solo_propio(request, call_next):
    host = request.headers.get("host", "").rsplit(":", 1)[0].strip("[]").lower()
    if host not in NOMBRES:
        return JSONResponse({"detail": "Nombre no permitido"}, status_code=403)
    origen = request.headers.get("origin")
    if request.method not in ("GET", "HEAD", "OPTIONS") and origen:
        o = origen.split("://", 1)[-1].split("/", 1)[0].rsplit(":", 1)[0].strip("[]").lower()
        if o not in NOMBRES:
            return JSONResponse({"detail": "Pedido de otro sitio"}, status_code=403)
    return await call_next(request)
_lock = threading.Lock()
# Todo lo de MLX (cargar modelos y generar) corre en un único hilo: con MLX 0.32 un modelo solo se puede usar en el
# hilo donde se cargó («There is no Stream(gpu, 0) in current thread»). Las tareas de este hilo no toman _lock.
from concurrent.futures import ThreadPoolExecutor
_MLX = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")


def en_mlx(fn, *a, **kw):
    if threading.current_thread().name.startswith("mlx"):
        return fn(*a, **kw)
    return _MLX.submit(fn, *a, **kw).result()


_model = {"key": None, "obj": None, "last": 0.0}
# Modelo de lenguaje chico para el tono automático (elige el tono de cada frase).
LLM = "mlx-community/gemma-4-e4b-it-4bit"
_llm = {"obj": None, "last": 0.0}

# Tonos que se pueden grabar para una voz guardada (además del audio normal, que es el "neutral").
EMOCIONES = {
    "alegre": "alegría, entusiasmo, buena noticia, humor",
    "triste": "tristeza, pena, nostalgia, mala noticia",
    "enojado": "enojo, queja, indignación, reproche",
    "sorprendido": "sorpresa, asombro, incredulidad",
    "suave": "ternura, calma, intimidad, consuelo, algo dicho en voz baja",
    # No lo elige el modelo de lenguaje: va solo a las frases que terminan en «?» (ver `es_pregunta`).
    "pregunta": "pregunta común, con el tono de alguien que pregunta",
}

CLASIFICADOR = """Te paso frases numeradas de un texto en español rioplatense. Para cada frase, elegí con qué tono la diría un buen locutor, según lo que significa y el contexto del texto. Tonos posibles: {opciones}. Usá "neutral" cuando la frase es informativa o no tiene una emoción clara; no exageres. Respondé solo JSON: {{"tonos": ["...", ...]}}, uno por frase, en el mismo orden."""


# Para traducir, uno más grande: traduce bastante mejor (diálogos, tiempos verbales) pero es más lento.
# No entra junto con el del tono automático en la memoria: se carga uno u otro.
LLM_TRADUCIR = "mlx-community/gemma-4-12B-it-4bit"
_trad = {"obj": None, "last": 0.0}
_voz_espera = [0]  # cuántas lecturas esperan el lock: la traducción les cede el paso


def llm_traducir():
    """Llamar con _lock tomado."""
    from mlx_lm import load
    import mlx.core as mx

    if _trad["obj"] is None:
        if _llm["obj"] is not None:
            _llm["obj"] = None
            mx.clear_cache()
        _trad["obj"] = _cronometrar("trad", lambda: en_mlx(load, LLM_TRADUCIR))
    _trad["last"] = time.time()
    return _trad["obj"]


def llm():
    from mlx_lm import load
    import mlx.core as mx

    if _llm["obj"] is None:
        if _trad["obj"] is not None:
            _trad["obj"] = None
            mx.clear_cache()
        _llm["obj"] = _cronometrar("e4b", lambda: en_mlx(load, LLM))
    _llm["last"] = time.time()
    return _llm["obj"]


def clasificar(lista: list[str], disponibles: list[str]) -> list[str]:
    """Para las voces guardadas con tonos: qué tono (de los grabados) le toca a cada frase."""
    from mlx_lm import generate

    disponibles = [e for e in disponibles if e != "pregunta"]
    if not disponibles:
        return ["neutral"] * len(lista)
    # Si está cargado el que traduce (se está leyendo una traducción), clasifica ese: no se cambia de modelo a cada rato.
    m, tok = _trad["obj"] if _trad["obj"] is not None else llm()
    opciones = "; ".join(["neutral"] + [f"{e} ({EMOCIONES[e]})" for e in disponibles])
    u = "\n".join(f"{i + 1}. {f}" for i, f in enumerate(lista))
    p = tok.apply_chat_template(
        [{"role": "system", "content": CLASIFICADOR.format(opciones=opciones)}, {"role": "user", "content": u}],
        add_generation_prompt=True, tokenize=False, enable_thinking=False,
    )
    r = en_mlx(generate, m, tok, p, max_tokens=20 + 8 * len(lista))
    try:
        t = [str(x).strip().lower() for x in json.loads(r[r.index("{"): r.rindex("}") + 1]).get("tonos", [])]
    except (ValueError, AttributeError):
        t = []
    t = [x if x in disponibles else "neutral" for x in t]
    return (t + ["neutral"] * len(lista))[: len(lista)]


def tonos_de(d: Path) -> list[str]:
    return [e for e in EMOCIONES if (d / "tonos" / e / "ref.wav").exists()]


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
        _model["obj"] = _cronometrar("voz", lambda: en_mlx(load_model, MODELOS[key]))
        _model["key"] = key
        _limitar_cache()
    _model["last"] = time.time()
    return _model["obj"]


_asr = {"obj": None, "last": 0.0}


def transcribir(f: Path) -> str:
    """Pasa una grabación a texto con Qwen3-ASR. El modelo queda cargado hasta 30 min sin uso."""
    from mlx_audio.stt.utils import load_model as cargar_asr

    with _lock:
        if _asr["obj"] is None:
            _asr["obj"] = _cronometrar("asr", lambda: en_mlx(cargar_asr, ASR))
        _asr["last"] = time.time()
        return en_mlx(lambda: _asr["obj"].generate(str(f), language="Spanish", system_prompt=PISTA_ASR).text.strip())


_cargas: dict[str, float] = {}  # cuántos segundos tardó en cargar cada modelo la última vez


def _cronometrar(nombre: str, cargar):
    t0 = time.time()
    obj = cargar()
    _cargas[nombre] = round(time.time() - t0, 1)
    print(f"Modelo {nombre} cargado en {_cargas[nombre]} s", flush=True)
    return obj


def _vaciar():
    import gc

    import mlx.core as mx

    gc.collect()
    mx.clear_cache()


def _e4b_fijo() -> bool:
    return bool(cfg().get("auto", True))


def _traduciendo() -> bool:
    return any(not (v.get("listo") or v.get("error") or v.get("cancelar")) for v in _traducciones.values())


def _clave_voz() -> str:
    r = cfg().get("rapido", False)
    return "clon-max" if r == "max" else "clon-rapido" if r else "clon"


def _descargar(cual: str):
    """Llamar con _lock tomado."""
    if cual == "e4b":
        _llm["obj"] = None
    elif cual == "trad":
        _trad["obj"] = None
    elif cual == "asr":
        _asr["obj"] = None
    _vaciar()
    _limitar_cache()


def _mantener():
    ahora = time.time()
    with _lock:
        if _asr["obj"] is not None and ahora - _asr["last"] > ASR_IDLE_MIN * 60:
            _descargar("asr")
        if _trad["obj"] is not None and not _traduciendo() and ahora - _trad["last"] > TRAD_IDLE_MIN * 60:
            _descargar("trad")
        if _llm["obj"] is not None and not _e4b_fijo() and ahora - _llm["last"] > E4B_IDLE_MIN * 60:
            _descargar("e4b")
    # Lo que tiene que quedar fijo y no está (al arrancar, o al terminar una traducción): se vuelve a cargar.
    if _model["obj"] is None:
        with _lock:
            if _model["obj"] is None:
                get_model(_clave_voz())
    if _e4b_fijo() and _llm["obj"] is None and _trad["obj"] is None and not _traduciendo():
        with _lock:
            if _llm["obj"] is None and _trad["obj"] is None:
                llm()


def _reaper():
    time.sleep(2)
    while True:
        try:
            _mantener()
            if time.time() % 600 < 30:
                _limpiar_cache_frases()
                _sin_basura()
                if len(_TONO_FRASE) > 20000:
                    _TONO_FRASE.clear()
        except Exception as e:  # que un error al cargar no apague el control de la memoria
            print("Control de memoria:", e, flush=True)
        time.sleep(30)




def _limitar_cache():
    # MLX se guarda la memoria que suelta para reusarla. Con la voz y el traductor cargados a la vez, esa reserva
    # llegó a ocupar varios GB y la Mac empezó a usar el disco como memoria (todo se volvía muy lento).
    # Con 1 GB la traducción sola iba a un tercio de velocidad (29 letras/s contra 87 con 4 GB); con 4 GB y la voz
    # cargada a la vez, las dos se arrastraban (la voz a 0,2 s de audio por segundo). Entonces: 4 GB si hay un solo
    # modelo grande cargado, 1 GB si están los dos.
    import mlx.core as mx

    mx.set_cache_limit((1 if _model["obj"] is not None and _trad["obj"] is not None else 4) << 30)


_limitar_cache()


def slug(s: str) -> str:
    s = re.sub(r"[^a-z0-9áéíóúñü_-]+", "-", s.strip().lower()).strip("-")
    return s[:40]


# Toda grabación de una voz (la base y cada tono) se empareja al guardarla: mismo volumen
# y sin el retumbe grave de hablar pegado al micrófono. Así no salta al cambiar de tono.
# También saca el silencio del principio y del final y baja un poco el ruido de fondo.
SIN_SILENCIO = "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.15"
EMPAREJAR = f"{SIN_SILENCIO},areverse,{SIN_SILENCIO},areverse,afftdn=nf=-25,highpass=f=80,loudnorm=I=-23:TP=-3:LRA=11"
ASR = "mlx-community/Qwen3-ASR-1.7B-8bit"
# Pista para que transcriba con voseo («entendés», no «entiendes»). Con las muestras de voces lo corrigió en
# parte (no siempre «sabés» ni «escuchás»); igual lo escrito manda en texto_de_grabacion.
PISTA_ASR = "Español rioplatense de Argentina, con voseo: vos sabés, entendés, escuchás, respirá, pará, querés, tenés."


def _palabras(t: str) -> list[str]:
    import unicodedata
    t = unicodedata.normalize("NFD", t.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return re.findall(r"[a-zñ0-9]+", t)


def texto_de_grabacion(wav: Path, escrito: str) -> tuple[str, str]:
    """El modelo clona mejor si el texto coincide palabra por palabra con lo que se oye en la grabación.
    Transcribe el audio y, si lo escrito no coincide (se salteó o cambió palabras), usa lo transcripto.
    Devuelve (texto a usar, aviso para mostrar o "")."""
    import difflib
    oido = transcribir(wav)
    if not oido:
        return escrito.strip(), ""
    if not escrito.strip():
        return oido, ""
    # Se compara palabra por palabra. Lo escrito manda (tiene el voseo y la puntuación bien: la
    # transcripción a veces pone «sabes» por «sabés»); solo se sacan las palabras que no están en el
    # audio y se agregan las que se escuchan y no están escritas.
    esc, oid = escrito.split(), oido.split()
    k1 = ["".join(_palabras(t)) for t in esc]
    k2 = ["".join(_palabras(t)) for t in oid]
    sm = difflib.SequenceMatcher(None, k1, k2, autojunk=False)
    if sm.ratio() < 0.6:
        return oido, "La grabación no dice el texto escrito; se usó lo que se escucha en el audio."
    out, cambio = [], False
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("equal", "replace"):
            out += esc[i1:i2]
        elif tag == "insert":
            out += oid[j1:j2]
            cambio = True
        elif tag == "delete" and any(k1[i1:i2]):
            cambio = True
    t = " ".join(out).strip()
    t = t[:1].upper() + t[1:]
    return t, ("Ajusté el texto a lo que se escucha en la grabación." if cambio else "")


def duracion_wav(f: Path) -> float:
    import soundfile as sf
    i = sf.info(str(f))
    return i.frames / i.samplerate


def revisar_duracion(f: Path) -> str:
    s = duracion_wav(f)
    if s < 6:
        return f"La grabación dura {s:.0f} s: con menos de 6 s la voz se parece menos. Mejor de 10 a 20 s."
    if s > 30:
        return f"La grabación dura {s:.0f} s: con más de 30 s cada frase tarda más en generarse. Mejor de 10 a 20 s."
    return ""


def a_wav24(src: Path, dst: Path):
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-af", EMPAREJAR, "-ac", "1", "-ar", "24000", str(dst)],
        check=True,
    )


def primera_voz() -> str:
    v = sorted(p.name for p in VOCES.iterdir() if (p / "ref.wav").exists())
    return v[0] if v else ""


def preparar(texto: str, modo: str, voz: str, tono: str, rapido: bool) -> tuple[str, dict, str]:
    """Valida el pedido y arma los parámetros del modelo. Corre antes de tomar el lock.
    Loqtor lee solo con voces clonadas (`modo` y `tono` quedan por compatibilidad y no se usan)."""
    texto = texto.strip()
    if not texto:
        raise HTTPException(400, "Falta el texto")
    if len(texto) > MAX_CHARS:
        raise HTTPException(400, f"Máximo {MAX_CHARS} caracteres")
    voz = voz or primera_voz()
    if not voz:
        raise HTTPException(400, "Todavía no hay voces: creá una en «Voces» → «Nueva voz».")
    d = VOCES / slug(voz)
    if not (d / "ref.wav").exists():
        raise HTTPException(404, f"No existe la voz: {voz}")
    key = "clon-max" if rapido == "max" else "clon-rapido" if rapido else "clon"
    kw = dict(text=texto, lang_code="spanish", ref_audio=str(d / "ref.wav"), ref_text=(d / "ref.txt").read_text().strip())
    return key, kw, ""


# «Expresión»: cuánto azar usa el modelo al generar (el de fábrica es 0,9). Cuanto más, suena más viva,
# pero en una lectura larga a veces se le escapa otra tonada (aspirar la «r» o la «s»).
EXPRESION = {
    "muy-estable": dict(temperature=0.4, top_p=0.75, top_k=15),
    "estable": dict(temperature=0.5, top_p=0.8, top_k=20),
    "normal": dict(temperature=0.65, top_p=0.85, top_k=30),
    "expresiva": dict(temperature=0.8, top_p=0.95, top_k=40),
    "muy-expresiva": dict(temperature=0.95, top_p=1.0, top_k=50),
}

ultimo_tono: list[str] = []  # tonos elegidos en la última lectura con una voz guardada


def segmentos(texto: str, modo: str, voz: str, tono: str, rapido: bool, auto: bool = False, semilla: int = 0,
              diccionario: bool = True, lista: list | None = None, desde: int = 0, expresion: str = "normal",
              intentos: int = 3):
    """Genera el audio de a partes (una por frase con las voces fijas). Cada parte trae su pausa al final.
    Con `lista` (frases ya cortadas, como las muestra el lector) genera exactamente esas, una por parte."""
    import mlx.core as mx

    por_frase = lista is not None
    if por_frase:
        lista = [(pronunciar(t) if diccionario else t, float(p)) for t, p in lista]
        texto = " ".join(t for t, _ in lista)
    elif diccionario:
        texto = pronunciar(texto)
    key, kw, desc = preparar(texto, modo, voz, tono, rapido)
    kw.update(EXPRESION.get(expresion, EXPRESION["normal"]), repetition_penalty=1.05)
    # La voz tiene prioridad sobre la traducción: que lo que se escucha no se corte.
    _voz_espera[0] += 1
    try:
        _lock.acquire()
    finally:
        _voz_espera[0] -= 1
    try:
        yield from _generar_con_lock(lista, por_frase, texto, auto, voz, kw, key, semilla, desde, intentos)
    finally:
        _lock.release()


def _generar_con_lock(lista, por_frase, texto, auto, voz, kw, key, semilla, desde, intentos):
    import mlx.core as mx

    if True:
        if not por_frase:
            lista = frases(texto)
        tonos = [""] * len(lista)
        # Voz guardada con tonos grabados: cada frase usa la grabación del tono que le corresponde.
        refs = [None] * len(lista)
        if auto:
            d = VOCES / slug(voz)
            disp = tonos_de(d)
            if disp and len(lista) > 0:
                # El tono de una frase ya clasificada se recuerda: así lo que se preparó antes (arranque
                # inmediato) y lo que pide el lector después usan el mismo tono, y el audio sale del caché.
                faltan = [f for f, _ in lista if (voz, tuple(disp), f) not in _TONO_FRASE]
                if faltan:
                    for f, e in zip(faltan, clasificar(faltan, disp)):
                        _TONO_FRASE[(voz, tuple(disp), f)] = e
                etiquetas = [_TONO_FRASE[(voz, tuple(disp), f)] for f, _ in lista]
                # Las preguntas sin otra emoción usan la grabación «pregunta», si está.
                if "pregunta" in disp:
                    etiquetas = ["pregunta" if e == "neutral" and es_pregunta(f) else e for e, (f, _) in zip(etiquetas, lista)]
                refs = [None if e == "neutral" else d / "tonos" / e for e in etiquetas]
                tonos = etiquetas
        m = get_model(key)
        sr = m.sample_rate
        # Voz fija: frase por frase, con pausas medidas según la puntuación.
        base_ref = (kw.get("ref_audio"), kw.get("ref_text"))
        ultimo_tono[:] = tonos if any(r is not None for r in refs) else []
        for i, ((frase, pausa), t) in enumerate(zip(lista, tonos)):
            # Semilla fija: el mismo texto sale siempre igual. Otra semilla, otra lectura.
            kw["text"] = frase
            if refs[i] is not None:
                kw["ref_audio"] = str(refs[i] / "ref.wav")
                kw["ref_text"] = (refs[i] / "ref.txt").read_text().strip()
            else:
                kw["ref_audio"], kw["ref_text"] = base_ref
            semilla_i = semilla * 100000 + desde + i
            cache = _clave_frase(key, kw, semilla_i, intentos)
            guardado = _de_cache(cache)
            if guardado is not None:
                _model["last"] = time.time()
                yield np.concatenate([guardado, np.zeros(int(sr * pausa), dtype=np.float32)]), sr
                continue
            a = en_mlx(_generar_voz, m, kw, semilla_i)
            if es_pregunta(frase):
                # El modelo a veces dice una pregunta como si afirmara. Se prueban hasta 3 lecturas y queda
                # la que más sube el tono al final, como cuando alguien pregunta.
                mejor, nota = a, subida(a, sr)
                for extra in range(1, intentos):
                    if nota >= 0.08:
                        break
                    b = en_mlx(_generar_voz, m, kw, semilla * 100000 + desde + i + 7919 * extra)
                    nb = subida(b, sr)
                    if nb > nota:
                        mejor, nota = b, nb
                a = mejor
            _model["last"] = time.time()
            a = igualar(recortar(a, sr), sr).astype(np.float32)
            _a_cache(cache, a)
            yield np.concatenate([a, np.zeros(int(sr * pausa), dtype=np.float32)]), sr


# Caché de frases ya dichas (en tmp/frases): la misma frase, con la misma voz, grabación, calidad, expresión y
# semilla, sale igual; si ya se generó, no se vuelve a generar. Es lo que hace que «Seguir leyendo» o un salto
# a una frase ya escuchada suenen al instante. Se borra solo: más de 6 horas o más de 600 MB.
FRASES = TMP / "frases"
FRASES.mkdir(parents=True, exist_ok=True)
_TONO_FRASE: dict = {}


def _clave_frase(key: str, kw: dict, semilla: int, intentos: int) -> str:
    ref = Path(str(kw.get("ref_audio") or ""))
    marca = ref.stat().st_mtime if ref.exists() else 0
    datos = [key, kw.get("text"), str(ref), marca, kw.get("ref_text"), semilla, intentos,
             {k: v for k, v in kw.items() if k not in ("text", "ref_audio", "ref_text")}]
    return hashlib.sha1(json.dumps(datos, sort_keys=True, default=str).encode()).hexdigest()


def _de_cache(clave: str):
    f = FRASES / f"{clave}.npy"
    try:
        a = np.load(f)
        os.utime(f)
        return a
    except (OSError, ValueError):
        return None


def _a_cache(clave: str, a: np.ndarray):
    tmp = FRASES / f"{clave}.tmp.npy"
    np.save(tmp, a)
    tmp.replace(FRASES / f"{clave}.npy")


def _limpiar_cache_frases():
    archivos = sorted(FRASES.glob("*.npy"), key=lambda f: f.stat().st_mtime, reverse=True)
    total = 0
    for f in archivos:
        total += f.stat().st_size
        if total > 600 << 20 or time.time() - f.stat().st_mtime > 6 * 3600:
            f.unlink(missing_ok=True)


def _generar_voz(m, kw: dict, semilla: int):
    """Corre en el hilo de MLX."""
    import mlx.core as mx

    mx.random.seed(semilla)
    return np.concatenate([np.array(r.audio) for r in m.generate(**dict(kw), split_pattern="")])


def es_pregunta(frase: str) -> bool:
    return frase.rstrip(" \"»”)").endswith("?")


def subida(a: np.ndarray, sr: int) -> float:
    """Cuánto sube el tono (la frecuencia de la voz) al final de la frase respecto del resto.
    0,1 = un 10 % más agudo al final. Estimación simple por autocorrelación, en ventanas de 40 ms."""
    paso = max(1, sr // 16000)
    x16 = np.asarray(a, dtype=np.float64)[::paso]
    r = sr / paso
    n, h = int(0.04 * r), int(0.01 * r)
    lo, hi = int(r / 400), int(r / 70)
    f = []
    for k in range(0, len(x16) - n, h):
        x = x16[k:k + n]
        if np.sqrt(np.mean(x ** 2)) < 0.02:
            continue
        x = x - x.mean()
        c = np.correlate(x, x, "full")[n - 1:]
        j = lo + int(np.argmax(c[lo:hi]))
        if c[j] > 0.3 * c[0]:
            f.append(r / j)
    if len(f) < 10:
        return 0.0
    f = np.array(f)
    cuerpo, final = np.median(f[: int(len(f) * 0.7)]), np.median(f[int(len(f) * 0.85):])
    return float(final / cuerpo - 1)


def sintetizar(*args, **kw) -> tuple[np.ndarray, int]:
    partes = list(segmentos(*args, **kw))
    return np.concatenate([a for a, _ in partes]), partes[0][1]


import ingles  # noqa: E402
import normalizar  # noqa: E402


def diccionario() -> list[dict]:
    return json.loads(DICCIONARIO.read_text()) if DICCIONARIO.exists() else []


def pronunciar(texto: str) -> str:
    """Reemplaza palabras según el diccionario de pronunciación (palabra entera, sin mayúsculas)."""
    for e in diccionario():
        if e.get("de", "").strip():
            texto = re.sub(r"(?<!\w)" + re.escape(e["de"].strip()) + r"(?!\w)", e.get("a", ""), texto, flags=re.I)
    # Palabras en inglés como suenan (ingles.py) y números, fechas, siglas, links… dichos como se dicen
    # (normalizar.py). Después del diccionario: lo que la persona definió ahí manda.
    return enlazar_s(sheismo(normalizar.normalizar(ingles.ingles(texto))))


# Una «s» final antes de una palabra que empieza con vocal se pronuncia unida a esa vocal («la-ses-ca-le-ras»).
# Escrita separada, el modelo a veces la aspira y suena «lajescaleras». Se pasa la «s» a la palabra siguiente
# («la sescaleras»), que es como suena. Solo con minúsculas y sin «h» (que es muda: «las hojas» queda igual).
_ENLACE = re.compile(r"(?<=[a-záéíóúñü])s ([aeiouáéíóú])")


def enlazar_s(texto: str) -> str:
    return _ENLACE.sub(r" s\1", texto)


# «y» y «ll» antes de vocal suenan «sh», como en el Río de la Plata (yo, ayer, proyecto, calle, lluvia).
# El modelo a veces las dice «i» («proiecto»): escritas con «sh» las dice siempre bien.
# No toca la «y» sola (la conjunción) ni la del final («hoy», «muy»).
_SHEISMO = re.compile(r"(?:ll|y)(?=[aeiouáéíóúü])", re.I)


def sheismo(texto: str) -> str:
    def cambio(m):
        g = m.group(0)
        return "SH" if g.isupper() and (len(g) == 2 or m.end() < len(texto) and texto[m.end()].isupper()) else "Sh" if g[0].isupper() else "sh"
    return _SHEISMO.sub(cambio, texto)


_ABREV_SIGUE = tuple(" " + k for k in normalizar.NO_CORTAN if k not in ("etc.", "págs.", "pág.")) + (" p.",)
# Pausa (en segundos) después de cada signo que cierra una frase.
PAUSAS = {"\n": 0.7, ".": 0.45, "…": 0.55, "?": 0.45, "!": 0.45, ";": 0.3, ":": 0.3}
# Corta después de . ? ! … si sigue espacio, o en cada salto de línea.
_CORTE = re.compile(r"(?<=[.?!…])[\"»”)]*\s+|\n+")


def frases(texto: str) -> list[tuple[str, float]]:
    out = []
    pos = 0
    for mt in _CORTE.finditer(texto):
        trozo = texto[pos:mt.end()].strip()
        pos = mt.end()
        if not trozo:
            continue
        signo = "\n" if "\n" in mt.group() else trozo.rstrip("\"»”) ")[-1:]
        out.append((trozo, PAUSAS.get(signo, 0.35)))
    if texto[pos:].strip():
        out.append((texto[pos:].strip(), 0.0))
    # «El Dr. Pérez», «p. ej. esto», «Av. Corrientes»: la abreviatura no corta la frase.
    unido = []
    for t, p in out:
        if unido and unido[-1][1] < 0.6 and (" " + unido[-1][0]).endswith(_ABREV_SIGUE):
            unido[-1] = (unido[-1][0] + " " + t, p)
        else:
            unido.append((t, p))
    out = unido
    # Junta frases seguidas del mismo párrafo hasta unas UNIDAD letras: la voz pierde ~1,5 s por cada vez que
    # genera (en la Mac mini), así que muchas frases cortas sueltas salen más lentas de lo que se escuchan.
    # Una pregunta cierra el grupo, para poder repetirla si no sonó como pregunta.
    juntas = []
    for f, p in out:
        if juntas and juntas[-1][1] < 0.6 and not es_pregunta(juntas[-1][0]) and (
                len(juntas[-1][0]) < 12 or len(juntas[-1][0]) + len(f) <= UNIDAD):
            juntas[-1] = (juntas[-1][0] + " " + f, p)
        else:
            juntas.append((f, p))
    return juntas


UNIDAD = 160


def recortar(a: np.ndarray, sr: int, umbral: float = 0.01) -> np.ndarray:
    """Saca el silencio del principio y del final, dejando 40 ms."""
    idx = np.where(np.abs(a) > umbral)[0]
    if not len(idx):
        return a
    m = int(sr * 0.04)
    return a[max(0, idx[0] - m): idx[-1] + m]


def igualar(a: np.ndarray, sr: int, objetivo: float = 0.08) -> np.ndarray:
    """Lleva cada frase al mismo volumen de voz, así no salta al cambiar de tono o de grabación.

    Mide el volumen solo en los tramos con voz (ventanas de 50 ms), no en los silencios."""
    v = int(sr * 0.05)
    n = len(a) // v
    if n < 2:
        return a
    rms = np.sqrt(np.mean(a[: n * v].reshape(n, v) ** 2, axis=1))
    voz = rms[rms > max(0.01, rms.max() * 0.1)]
    if not len(voz):
        return a
    g = float(np.clip(objetivo / np.sqrt(np.mean(voz ** 2)), 0.4, 4.0))
    a = a * g
    pico = float(np.abs(a).max())
    return a * (0.97 / pico) if pico > 0.97 else a


def codificar(audio: np.ndarray, sr: int, fmt: str, velocidad: float = 1.0) -> tuple[bytes, str]:
    with tempfile.TemporaryDirectory() as t:
        w = Path(t) / "a.wav"
        sf.write(w, audio, sr)
        v = min(max(float(velocidad or 1.0), 0.5), 2.0)
        if abs(v - 1.0) > 0.01:
            # atempo cambia la velocidad sin cambiar el tono de la voz.
            w2 = Path(t) / "b.wav"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(w), "-filter:a", f"atempo={v}", str(w2)], check=True)
            w = w2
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
    return FileResponse(BASE / "app" / "index.html", headers={"Cache-Control": "no-cache"})  # siempre la versión nueva


@app.get("/manifest.webmanifest")
def manifest():
    return FileResponse(BASE / "app" / "manifest.webmanifest", media_type="application/manifest+json")


@app.get("/iconos/{nombre}")
def icono(nombre: str):
    f = BASE / "app" / "iconos" / nombre
    if not re.fullmatch(r"icono-\d+\.png", nombre) or not f.exists():
        raise HTTPException(404)
    return FileResponse(f, media_type="image/png")


def nombre_voz(d: Path) -> str:
    """Nombre como lo escribió la persona, con mayúscula inicial."""
    f = d / "nombre.txt"
    n = f.read_text().strip() if f.exists() else d.name.replace("-", " ")
    return n[:1].upper() + n[1:]


@app.get("/api/opciones")
def opciones():
    clones = sorted(
        ({"id": p.name, "nombre": nombre_voz(p), "tonos": tonos_de(p), "segundos": round(duracion_wav(p / "ref.wav"), 1), "avatar": int((p / "avatar.jpg").stat().st_mtime) if (p / "avatar.jpg").exists() else 0} for p in VOCES.iterdir() if (p / "ref.wav").exists()),
        key=lambda c: c["nombre"].lower(),
    )
    return {"emociones": list(EMOCIONES), "clones": clones, "default": cfg(), "cargado": _model["key"],
            "instalador": (BASE / ".git").exists(), "version": version(),
            "modelos": {"Voz": MODELOS["clon"].split("/")[-1], "Tono automático": LLM.split("/")[-1],
                        "Traducción": LLM_TRADUCIR.split("/")[-1], "Transcripción": ASR.split("/")[-1]}}


def _leer_version() -> str:
    """Fecha y código de la versión: del archivo VERSION (Mac instalada) o de git (acá)."""
    f = BASE / "VERSION"
    if f.exists():
        return f.read_text().strip()
    r = subprocess.run(["git", "-C", str(BASE), "log", "-1", "--format=%cd (%h)", "--date=format:%Y-%m-%d %H:%M"],
                       capture_output=True, text=True)
    return r.stdout.strip()


# Se lee una sola vez, al arrancar: es la versión del programa que está corriendo, no la del disco. Así el
# instalador puede comprobar que el servicio nuevo es el que responde (y no uno viejo que siguió vivo).
_VERSION = _leer_version()


def version() -> str:
    return _VERSION


@app.get("/api/instalador")
def instalador():
    """Arma en el momento el instalador para otra Mac, con el programa tal como está en el repo.
    Solo existe donde está el repo (en una Mac instalada con el instalador no hay .git)."""
    if not (BASE / ".git").exists():
        raise HTTPException(404, "Esta copia no puede armar el instalador")
    try:
        r = subprocess.run(["sh", "scripts/empaquetar.sh"], cwd=BASE, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        raise HTTPException(500, "No pude armar el instalador: " + e.stderr[-300:])
    zip_ = BASE / r.stdout.strip().splitlines()[-1]
    # Sin caché: cada descarga es la versión de ese momento.
    return FileResponse(zip_, media_type="application/zip", filename=zip_.name,
                        headers={"Cache-Control": "no-store"})


def parametros(payload: dict) -> tuple[tuple, dict, float]:
    """Completa el pedido con la voz predeterminada. Devuelve args de segmentos, kwargs y velocidad."""
    d = cfg()
    modo = payload.get("modo") or d["modo"]
    voz = payload.get("voz") or d.get("voz", "")
    tono = payload.get("tono") or d.get("tono", "")
    lista = payload.get("frases")
    if lista is not None:
        if not isinstance(lista, list) or not lista or len(lista) > 40:
            raise HTTPException(400, "frases: de 1 a 40")
        lista = [(str(f.get("t", "")).strip(), float(f.get("p", 0.35))) for f in lista]
    texto = payload.get("texto") or " ".join(t for t, _ in lista or [])
    r = payload.get("rapido", d.get("rapido", False))  # False normal, True rápido, "max" máxima
    args = (texto, modo, voz or "", tono, "max" if r == "max" else bool(r))
    kw = dict(
        lista=lista,
        desde=int(payload.get("desde") or 0),
        auto=bool(payload.get("auto", d.get("auto", True))),
        semilla=int(payload.get("semilla") if payload.get("semilla") is not None else d.get("semilla", 0)),
        diccionario=not payload.get("sin_diccionario"),
        expresion=str(payload.get("expresion") or d.get("expresion", "normal")),
        intentos=max(1, min(3, int(payload.get("intentos_pregunta") or 3))),
    )
    vel = float(payload.get("velocidad") or d.get("velocidad", 1.0))
    preparar(pronunciar(args[0]), *args[1:])  # valida antes de encolar
    return args, kw, vel


@app.post("/api/tts")
async def tts(payload: dict):
    """JSON: {texto, modo?, voz?, tono?, rapido?, auto?, semilla?, velocidad?, formato?: m4a|wav}.
    Sin modo usa la voz predeterminada. Devuelve el audio entero."""
    args, kw, vel = parametros(payload)
    audio, sr = await asyncio.to_thread(sintetizar, *args, **kw)
    data, mime = await asyncio.to_thread(codificar, audio, sr, payload.get("formato", "m4a"), vel)
    ext = "wav" if mime == "audio/wav" else "m4a"
    return Response(data, media_type=mime, headers={"Content-Disposition": f'inline; filename="voz.{ext}"'})


# Trabajos: la web pide un texto y va bajando las frases a medida que salen,
# así empieza a sonar antes de que termine todo.
_trabajos: dict[str, dict] = {}


def _correr(tid: str, args, kw, vel):
    t = _trabajos[tid]
    d = TRABAJOS / tid
    todo = []
    gen = segmentos(*args, **kw)
    try:
        for a, sr in gen:
            if t.get("cancelar"):
                return
            todo.append(a)
            data, _ = codificar(a, sr, "m4a", vel)
            (d / f"{len(todo) - 1}.m4a").write_bytes(data)
            t["partes"] = len(todo)
        data, _ = codificar(np.concatenate(todo), sr, "m4a", vel)
        (d / "final.m4a").write_bytes(data)
        t["tonos"] = list(ultimo_tono)
        t["listo"] = True
    except HTTPException as e:
        t["error"] = e.detail
    except Exception as e:  # noqa: BLE001
        t["error"] = str(e)
        traceback.print_exc()  # el detalle, al log
    finally:
        gen.close()  # suelta el lock del modelo aunque el trabajo se haya cancelado a mitad de camino


@app.post("/api/trabajos")
def nuevo_trabajo(payload: dict):
    args, kw, vel = parametros(payload)
    # Limpia los trabajos de más de una hora.
    for v in list(TRABAJOS.iterdir()):
        if v.name != "_unir" and time.time() - v.stat().st_mtime > 6 * 3600:
            for f in v.iterdir():
                f.unlink()
            v.rmdir()
            _trabajos.pop(v.name, None)
    tid = uuid.uuid4().hex
    (TRABAJOS / tid).mkdir()
    _trabajos[tid] = {"partes": 0, "listo": False, "error": None, "tonos": []}
    threading.Thread(target=_correr, args=(tid, args, kw, vel), daemon=True).start()
    return {"id": tid}


def _trabajo(tid: str) -> dict:
    if not re.fullmatch(r"[0-9a-f]{32}", tid) or tid not in _trabajos:
        raise HTTPException(404, "No existe ese trabajo")
    return _trabajos[tid]


@app.delete("/api/trabajos/{tid}")
def cancelar_trabajo(tid: str):
    """El lector saltó a otra parte del texto: deja de generar este pedazo."""
    _trabajo(tid)["cancelar"] = True
    return {"ok": True}


@app.post("/api/unir")
def unir(payload: dict):
    """Une las frases ya generadas (de uno o varios trabajos) en un solo audio, para guardarlo o bajarlo."""
    partes = payload.get("partes") or []
    archivos = []
    for tid, n in partes:
        _trabajo(str(tid))
        f = TRABAJOS / str(tid) / f"{int(n)}.m4a"
        if not f.exists():
            raise HTTPException(404, "Falta una parte")
        archivos.append(f)
    if not archivos:
        raise HTTPException(400, "Nada para unir")
    d = TRABAJOS / "_unir"
    d.mkdir(exist_ok=True)
    lst = d / f"{uuid.uuid4().hex}.txt"
    out = lst.with_suffix(".m4a")
    lst.write_text("".join(f"file '{a}'\n" for a in archivos))
    try:
        # Las frases están a velocidad normal: el audio entero queda a la velocidad que se estaba escuchando,
        # con atempo (cambia la velocidad sin cambiar el tono).
        vel = min(max(float(payload.get("velocidad") or 1.0), 0.5), 2.0)
        filtro = ["-filter:a", f"atempo={vel}"] if abs(vel - 1) > 0.01 else []
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), *filtro,
                        "-c:a", "aac", "-b:a", "96k", str(out)], check=True)
        return Response(out.read_bytes(), media_type="audio/mp4")
    finally:
        lst.unlink(missing_ok=True)
        out.unlink(missing_ok=True)


MAX_LECTURA = 20_000_000  # unos 10.000 páginas: que entre cualquier libro (o una saga entera)


def _libro(lid: str) -> Path:
    f = LIBROS / f"{lid}.json"
    if not re.fullmatch(r"[0-9a-f]{32}", lid) or not f.exists():
        raise HTTPException(404, "No está en la biblioteca")
    return f


_ES = set("el la los las de del que y en un una es por con para no se lo como más pero sus le ya o este sí porque esta entre "
          "cuando muy sin sobre también me hasta hay donde quien desde todo nos durante uno ni contra ese eso".split())


def parece_espanol(t: str) -> bool:
    """Lo mismo que pareceEspanol() en index.html: cuenta palabras comunes del español."""
    p = re.findall(r"[a-záéíóúñü]+", t[:4000].lower())
    return len(p) < 8 or sum(w in _ES for w in p) / len(p) > 0.12


def _resumen(d: dict) -> dict:
    r = {k: d.get(k) for k in ("id", "titulo", "origen", "pos", "total", "creado", "actualizado")}
    r["espanol"] = parece_espanol(d.get("texto", ""))
    r["ajustes"] = d.get("ajustes")
    r["original"] = bool(d.get("original"))
    r["pdf_es"] = (PDF_ES / f"{d['id']}.pdf").exists()
    return r


@app.get("/api/libros")
def listar_libros():
    libros = [json.loads(f.read_text()) for f in LIBROS.glob("*.json")]
    aud = _audiolibros()
    return [{**_resumen(d), "audiolibro": aud.get(d["id"])} for d in sorted(libros, key=lambda d: d.get("actualizado", ""), reverse=True)]


@app.post("/api/libros")
def guardar_libro(payload: dict):
    """Guarda (o actualiza, con id) un texto en la biblioteca."""
    texto = str(payload.get("texto", "")).strip()
    if not texto:
        raise HTTPException(400, "Falta el texto")
    if len(texto) > MAX_LECTURA:
        raise HTTPException(400, "Texto demasiado largo")
    ahora = time.strftime("%Y-%m-%d %H:%M")
    lid = payload.get("id")
    if not lid:
        # El mismo texto (por ejemplo, el mismo link traído dos veces) no se duplica:
        # se usa el que ya está, con la frase donde quedó.
        for f in LIBROS.glob("*.json"):
            viejo = json.loads(f.read_text())
            if viejo.get("texto") == texto or (payload.get("huella") and viejo.get("huella") == payload.get("huella")):
                lid = viejo["id"]
                if viejo.get("huella") == payload.get("huella"):
                    return _resumen(viejo)  # el mismo archivo: queda como estaba, con su texto y su posición
                break
    d = json.loads(_libro(lid).read_text()) if lid else {"id": uuid.uuid4().hex, "pos": 0, "creado": ahora}
    d.update(titulo=(str(payload.get("titulo") or "").strip() or texto[:60])[:200],
             origen=str(payload.get("origen", d.get("origen", ""))), texto=texto,
             total=len(frases(texto)), actualizado=ahora)
    d["pos"] = min(d.get("pos", 0), d["total"])
    huella = str(payload.get("huella") or "")
    if re.fullmatch(r"(archivo:[0-9a-f]{64}|link:\S+:[0-9a-f]{64})", huella):
        d["huella"] = huella
    original = str(payload.get("original") or "")
    if re.fullmatch(r"[0-9a-f]{40}", original) and (ORIGINALES / f"{original}.pdf").exists():
        d["original"] = original
    (LIBROS / f"{d['id']}.json").write_text(json.dumps(d, ensure_ascii=False))
    return _resumen(d)


@app.get("/api/libros/{lid}")
def ver_libro(lid: str):
    return json.loads(_libro(lid).read_text())


_preparando: set = set()


@app.post("/api/libros/{lid}/preparar")
def preparar_libro(lid: str, payload: dict | None = None):
    """Arranque inmediato: genera de antemano las primeras frases desde donde quedó la lectura (con la voz y los
    ajustes del texto), y quedan en el caché de frases. Al tocar «Seguir leyendo» la primera frase ya está.
    Las mismas frases y semilla que pide el lector (semilla 0, `desde` = número de frase). Si alguien pide la voz
    mientras tanto, esto se corta: lo que se escucha va primero."""
    payload = payload or {}
    d = json.loads(_libro(lid).read_text())
    texto = (d.get("texto") or "").strip()
    pos = int(d.get("pos") or 0)
    if not texto or not parece_espanol(texto):
        return {"ok": False, "motivo": "otro idioma o sin texto"}
    lista = frases(texto)
    if pos >= len(lista):
        pos = 0
    n = max(1, min(3, int(payload.get("n") or 3)))
    aj = d.get("ajustes") or {}
    voz = aj.get("voz") if aj.get("voz") and (VOCES / slug(aj["voz"])).exists() else cfg().get("voz", "")
    pedido = {"voz": voz, "semilla": 0, "desde": pos, "frases": [{"t": t, "p": p} for t, p in lista[pos:pos + n]]}
    if aj.get("expresion"):
        pedido["expresion"] = aj["expresion"]
    if "auto" in aj:
        pedido["auto"] = aj["auto"]
    args, kw, _ = parametros(pedido)
    marca = (lid, pos, voz, json.dumps(pedido.get("expresion")), pedido.get("auto"))
    if marca in _preparando:
        return {"ok": True, "ya": True}
    _preparando.add(marca)

    def correr():
        t0 = time.time()
        hechas = 0
        try:
            for _ in segmentos(*args, **kw):
                hechas += 1
                if _voz_espera[0] > 0:
                    break  # alguien quiere escuchar algo: se le deja la voz
            print(f"Preparado «{d.get('titulo', '')[:40]}» desde la frase {pos + 1}: {hechas} frases en {time.time() - t0:.1f} s", flush=True)
        except Exception as e:  # noqa: BLE001
            print("Preparar:", e, flush=True)
        finally:
            _preparando.discard(marca)

    threading.Thread(target=correr, daemon=True).start()
    return {"ok": True, "desde": pos, "frases": len(pedido["frases"])}


@app.put("/api/libros/{lid}/pos")
def posicion_libro(lid: str, payload: dict):
    with _libros_lock:
        f = _libro(lid)
        d = json.loads(f.read_text())
        d["pos"] = max(0, min(int(payload.get("pos", 0)), d.get("total", 0)))  # pos == total: terminado
        d["actualizado"] = time.strftime("%Y-%m-%d %H:%M")
        f.write_text(json.dumps(d, ensure_ascii=False))
    return _resumen(d)


AJUSTES_LECTURA = {"voz": str, "velocidad": float, "expresion": str, "auto": bool}


def _ajustes_validos(payload: dict) -> dict:
    a = {k: t(payload[k]) for k, t in AJUSTES_LECTURA.items() if payload.get(k) is not None}
    if "rapido" in payload:
        a["rapido"] = "max" if payload["rapido"] == "max" else bool(payload["rapido"])
    if "velocidad" in a:
        a["velocidad"] = max(0.5, min(2.0, a["velocidad"]))
    return a


@app.put("/api/libros/{lid}/ajustes")
def ajustes_libro(lid: str, payload: dict):
    """Con qué voz, velocidad, calidad y expresión se escuchó este texto la última vez (se usan al reabrirlo)."""
    f = _libro(lid)
    d = json.loads(f.read_text())
    d["ajustes"] = _ajustes_validos(payload)
    f.write_text(json.dumps(d, ensure_ascii=False))
    return _resumen(d)


@app.put("/api/config")
def guardar_config(payload: dict):
    """La lectura por defecto (Ajustes): voz, velocidad, calidad, expresión y tono automático."""
    c = cfg()
    c.update(_ajustes_validos(payload))
    CONFIG.write_text(json.dumps(c, ensure_ascii=False, indent=1))
    return c


@app.delete("/api/libros/{lid}")
def borrar_libro(lid: str):
    original = json.loads(_libro(lid).read_text()).get("original")
    _libro(lid).unlink()
    (PDF_ES / f"{lid}.pdf").unlink(missing_ok=True)
    # El PDF original se borra si ningún otro libro lo usa.
    if original and not any(json.loads(f.read_text()).get("original") == original for f in LIBROS.glob("*.json")):
        (ORIGINALES / f"{original}.pdf").unlink(missing_ok=True)
    # Si ese libro se estaba traduciendo, la traducción se corta: ya no hay a dónde volver.
    for t in _traducciones.values():
        if t.get("libro_id") == lid:
            t["cancelar"] = True
    return {"ok": True}


@app.post("/api/dividir")
def dividir(payload: dict):
    """Corta el texto en las frases que va a leer el lector (las mismas que se generan)."""
    texto = str(payload.get("texto", "")).strip()
    if len(texto) > MAX_LECTURA:
        raise HTTPException(400, f"Máximo {MAX_LECTURA:,} caracteres".replace(",", "."))
    return [{"t": t, "p": p} for t, p in frases(texto)]


def _limpiar_pdf(texto: str) -> str:
    """El texto de un PDF trae cortes de línea en medio de las frases: los une y deja los párrafos."""
    texto = re.sub(r"(\w)-\n(\w)", r"\1\2", texto)
    lineas = [l.strip() for l in texto.splitlines()]
    out, par = [], []
    for l in lineas:
        if not l:
            if par:
                out.append(" ".join(par)); par = []
            continue
        par.append(l)
        if re.search(r"[.?!…:»”\"]$", l):
            out.append(" ".join(par)); par = []
    if par:
        out.append(" ".join(par))
    return "\n".join(re.sub(r"\s+([,.;:?!])", r"\1", re.sub(r"\s{2,}", " ", p)) for p in out if p)


def leer_epub(datos: bytes) -> tuple[str, str, int]:
    """Saca (título, texto, capítulos) de un EPUB: los capítulos en el orden del libro, sin el índice."""
    import posixpath
    import xml.etree.ElementTree as ET
    from html.parser import HTMLParser

    BLOQUES = {"p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "br", "tr", "section", "dd", "dt"}

    class Texto(HTMLParser):
        def __init__(self):
            super().__init__()
            self.partes, self.saltar = [], 0

        def handle_starttag(self, tag, attrs):
            if tag in ("script", "style", "head"):
                self.saltar += 1
            elif tag in BLOQUES:
                self.partes.append("\n")
            if tag == "sup":  # llamadas a notas al pie
                self.saltar += 1

        def handle_endtag(self, tag):
            if tag in ("script", "style", "head", "sup"):
                self.saltar = max(0, self.saltar - 1)
            elif tag in BLOQUES:
                self.partes.append("\n")

        def handle_data(self, d):
            if not self.saltar:
                self.partes.append(d)

    z = zipfile.ZipFile(io.BytesIO(datos))
    ns = {"c": "urn:oasis:names:tc:opendocument:xmlns:container", "o": "http://www.idpf.org/2007/opf",
          "dc": "http://purl.org/dc/elements/1.1/"}
    opf = ET.fromstring(z.read("META-INF/container.xml")).find(".//c:rootfile", ns).get("full-path")
    raiz = ET.fromstring(z.read(opf))
    base = posixpath.dirname(opf)
    titulo = (raiz.findtext(".//dc:title", "", ns) or "").strip()
    items = {i.get("id"): i for i in raiz.iterfind(".//o:manifest/o:item", ns)}
    caps = []
    for ref in raiz.iterfind(".//o:spine/o:itemref", ns):
        it = items.get(ref.get("idref"))
        if it is None or "nav" in (it.get("properties") or "") or "html" not in (it.get("media-type") or ""):
            continue
        ruta = posixpath.normpath(posixpath.join(base, it.get("href").split("#")[0]))
        try:
            h = Texto()
            h.feed(z.read(ruta).decode("utf-8", "replace"))
        except KeyError:
            continue
        lineas = [re.sub(r"\s+", " ", l).strip() for l in "".join(h.partes).split("\n")]
        t = "\n".join(l for l in lineas if l)
        if t:
            caps.append(t)
    return titulo, "\n\n".join(caps), len(caps)


def _por_huella(huella: str) -> dict | None:
    for f in LIBROS.glob("*.json"):
        try:
            d = json.loads(f.read_text())
        except ValueError:
            continue
        if d.get("huella") == huella:
            return d
    return None


def _url_normal(u: str) -> str:
    """El mismo link escrito distinto: sin #ancla, sin parámetros de seguimiento (utm_…), sin / final, sin www."""
    from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

    p = urlsplit(u.strip())
    q = urlencode(sorted((k, v) for k, v in parse_qsl(p.query) if not k.lower().startswith(("utm_", "fbclid", "gclid"))))
    host = p.netloc.lower().removeprefix("www.")
    return urlunsplit((p.scheme.lower() or "https", host, p.path.rstrip("/") or "/", q, ""))


@app.post("/api/extraer")
async def extraer(archivo: UploadFile | None = File(None), url: str = Form("")):
    """Saca el texto de un archivo o un link. Con su huella (el archivo: sha256 de los bytes; un link: la dirección
    más el texto que trae) se reconoce lo que ya está en la Biblioteca: no se duplica y se sigue donde quedó.
    Un link cuyo texto cambió es otro ítem."""
    huella = None
    if archivo is not None:
        datos = await archivo.read()
        await archivo.seek(0)
        huella = "archivo:" + hashlib.sha256(datos).hexdigest()
        if ya := _por_huella(huella):
            return {"ya_estaba": _resumen(ya), "titulo": ya.get("titulo", ""), "huella": huella}
    r = await _extraer(archivo, url)
    if huella is None and url.strip():
        huella = "link:" + _url_normal(url) + ":" + hashlib.sha256(r["texto"].encode()).hexdigest()
        if ya := _por_huella(huella):
            return {"ya_estaba": _resumen(ya), "titulo": ya.get("titulo", ""), "huella": huella}
    r["huella"] = huella
    return r


async def _extraer(archivo: UploadFile | None, url: str):
    """Saca el texto para leer de un PDF, un EPUB o una página web."""
    if archivo is not None:
        from pypdf import PdfReader

        datos = await archivo.read()
        nombre = archivo.filename or "Archivo"
        ext = Path(nombre).suffix.lower()
        if ext in (".txt", ".md", ".markdown", ".text"):
            texto = datos.decode("utf-8", "replace") if not datos.startswith(b"\xff\xfe") else datos.decode("utf-16")
            if ext != ".txt":  # Markdown: sin los símbolos de formato
                texto = re.sub(r"^\s{0,3}(#{1,6}|[-*+]|>)\s+", "", texto, flags=re.M)
                texto = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", texto)
                texto = re.sub(r"(\*\*|__|\*|_|`)(.+?)\1", r"\2", texto)
            if len(texto.strip()) < 20:
                raise HTTPException(400, "Ese archivo no tiene texto para leer")
            return {"titulo": Path(nombre).stem, "texto": texto.strip(), "tipo": "doc"}
        if ext in (".mobi", ".azw", ".azw3", ".prc"):
            # Libros de Kindle sin DRM: `mobi` los pasa a EPUB (los nuevos) o a HTML (los viejos).
            import mobi
            with tempfile.TemporaryDirectory() as tmpd:
                ent = Path(tmpd) / ("libro" + ext)
                ent.write_bytes(datos)
                try:
                    carpeta, sal = await asyncio.to_thread(mobi.extract, str(ent))
                except Exception:  # noqa: BLE001
                    raise HTTPException(400, "No pude abrir ese libro de Kindle (si tiene DRM, no se puede)")
                try:
                    sal = Path(sal)
                    if sal.suffix.lower() == ".epub":
                        datos, ext = sal.read_bytes(), ".epub"
                    else:
                        datos, ext = sal.read_bytes(), sal.suffix.lower() or ".html"
                finally:
                    shutil.rmtree(carpeta, ignore_errors=True)
            if ext == ".epub":
                titulo, texto, caps = await asyncio.to_thread(leer_epub, datos)
                if len(texto) < 20:
                    raise HTTPException(400, "Ese libro no tiene texto para leer")
                return {"titulo": titulo or Path(nombre).stem, "texto": texto, "capitulos": caps, "tipo": "epub"}
        if ext == ".fb2":
            import xml.etree.ElementTree as ET
            try:
                raiz = ET.fromstring(datos)
            except ET.ParseError:
                raise HTTPException(400, "No pude abrir ese FB2")
            q = lambda t: [e for e in raiz.iter() if e.tag.split("}")[-1] == t]
            titulo = next(("".join(e.itertext()).strip() for e in q("book-title")), "")
            texto = "\n".join(" ".join("".join(p.itertext()).split()) for b in q("body") for p in b.iter()
                              if p.tag.split("}")[-1] in ("p", "v", "subtitle"))
            if len(texto.strip()) < 20:
                raise HTTPException(400, "Ese libro no tiene texto para leer")
            return {"titulo": titulo or Path(nombre).stem, "texto": texto.strip(), "tipo": "libro"}
        if ext in (".docx", ".doc", ".rtf", ".rtfd", ".odt", ".html", ".htm", ".xhtml", ".webarchive", ".wordml"):
            # textutil viene con macOS y convierte todos estos a texto.
            with tempfile.TemporaryDirectory() as tmpd:
                ent = Path(tmpd) / ("archivo" + ext)
                ent.write_bytes(datos)
                r = await asyncio.to_thread(subprocess.run, ["textutil", "-convert", "txt", "-encoding", "UTF-8",
                                            "-stdout", str(ent)], capture_output=True)
            texto = r.stdout.decode("utf-8", "replace").replace("\u2028", "\n").strip()
            if r.returncode or len(texto) < 20:
                raise HTTPException(400, "No pude sacar el texto de ese archivo")
            return {"titulo": Path(nombre).stem, "texto": texto, "tipo": "doc"}
        if datos[:2] == b"PK":  # EPUB (es un zip)
            try:
                titulo, texto, caps = await asyncio.to_thread(leer_epub, datos)
            except Exception:  # noqa: BLE001
                raise HTTPException(400, "No pude abrir ese EPUB")
            if len(texto) < 20:
                raise HTTPException(400, "Ese EPUB no tiene texto para leer")
            return {"titulo": titulo or Path(archivo.filename or "Libro").stem, "texto": texto, "capitulos": caps, "tipo": "epub"}

        try:
            # Con la posición de cada renglón: sin encabezados, pies, números de página ni notas (limpiar_pdf.py).
            import limpiar_pdf

            titulo, texto, paginas = await asyncio.to_thread(limpiar_pdf.texto_de_pdf, datos)
        except Exception:  # noqa: BLE001
            try:
                r = PdfReader(io.BytesIO(datos))
                texto = _limpiar_pdf("\n".join((pg.extract_text() or "") for pg in r.pages))
                titulo, paginas = (r.metadata.title if r.metadata and r.metadata.title else ""), len(r.pages)
            except Exception:  # noqa: BLE001
                raise HTTPException(400, "No pude abrir ese archivo. Sirven libros (PDF, EPUB, Kindle sin DRM, FB2) y documentos (Word, RTF, ODT, TXT).")
        if len(texto) < 20:
            raise HTTPException(400, "Ese PDF no tiene texto (puede ser escaneado, una foto de las páginas)")
        titulo = titulo or Path(archivo.filename or "PDF").stem
        original = hashlib.sha1(datos).hexdigest()
        (ORIGINALES / f"{original}.pdf").write_bytes(datos)
        return {"titulo": titulo, "texto": texto, "paginas": paginas, "tipo": "pdf", "original": original}
    url = url.strip()
    if not re.match(r"https?://", url):
        raise HTTPException(400, "Pegá un link que empiece con http:// o https://")
    import trafilatura

    html = await asyncio.to_thread(trafilatura.fetch_url, url)
    if not html:
        raise HTTPException(400, "No pude abrir esa página")
    texto = await asyncio.to_thread(trafilatura.extract, html, include_comments=False, include_tables=False,
                                    favor_precision=True)
    if not texto or len(texto) < 20:
        raise HTTPException(400, "No encontré texto para leer en esa página")
    texto = re.sub(r"\[(\d+|cita requerida|nota \d+)\]", "", texto)  # notas al pie de Wikipedia
    meta = trafilatura.extract_metadata(html)
    return {"titulo": (meta.title if meta and meta.title else url), "texto": texto.strip()}


@app.get("/api/trabajos/{tid}")
def estado_trabajo(tid: str):
    return _trabajo(tid)


@app.get("/api/trabajos/{tid}/{parte}")
def parte_trabajo(tid: str, parte: str):
    _trabajo(tid)
    if not re.fullmatch(r"\d+|final", parte):
        raise HTTPException(404)
    f = TRABAJOS / tid / f"{parte}.m4a"
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f, media_type="audio/mp4")


@app.get("/api/diccionario")
def ver_diccionario():
    return diccionario()


@app.post("/api/diccionario")
def guardar_diccionario(entradas: list[dict]):
    limpio = [{"de": str(e.get("de", "")).strip(), "a": str(e.get("a", "")).strip()}
              for e in entradas if str(e.get("de", "")).strip()]
    DICCIONARIO.write_text(json.dumps(limpio, ensure_ascii=False, indent=1))
    return limpio


@app.post("/api/voces")
async def nueva_voz(nombre: str = Form(...), texto: str = Form(""), audio: UploadFile = File(...)):
    s = slug(nombre)
    if not s:
        raise HTTPException(400, "Falta el nombre")
    d = VOCES / s
    d.mkdir(parents=True, exist_ok=True)
    raw = d / f"subida-{uuid.uuid4().hex}"
    raw.write_bytes(await audio.read())
    try:
        await asyncio.to_thread(a_wav24, raw, d / "ref.wav")
        # Se transcribe el audio original: el limpio pierde detalles y la transcripción sale sin puntuación.
        txt, aviso = await asyncio.to_thread(texto_de_grabacion, raw, texto)
    finally:
        raw.unlink(missing_ok=True)
    (d / "ref.txt").write_text(txt)
    n = nombre.strip()
    (d / "nombre.txt").write_text(n[:1].upper() + n[1:])
    avisos = [a for a in (revisar_duracion(d / "ref.wav"), aviso) if a]
    return {"ok": True, "voz": s, "nombre": nombre_voz(d), "texto": txt, "avisos": avisos}


# Traducción: un modelo de lenguaje (Gemma 12B) pasa el texto al español de a pedazos.
TRADUCIR = """Sos un traductor literario profesional. Traducí al español de Argentina el texto que te paso.
Reglas:
- Fiel al sentido y al tono del original: no agregues, no quites, no resumas.
- Las expresiones idiomáticas se traducen por su equivalente natural en castellano, no palabra por palabra.
- Diálogos y trato informal con voseo («vos tenés», «¿venís?»); nunca «tú» ni «vosotros». El trato formal, con «usted».
- Los diálogos, con raya de diálogo como en los libros en castellano. Cada intervención va en su propio renglón, y la narración que no es de un personaje va en otro renglón, sin raya.
- Instrucciones técnicas: claras, con voseo («asegurate»), y los términos técnicos que se usan en inglés quedan en inglés.
- Mantené los párrafos del original.
- Si una parte ya está en español, dejala igual.
- Respondé solo con la traducción, sin comentarios."""
_traducciones: dict[str, dict] = {}


def _pedazos(texto: str, largo: int = 800, primero: int = 800) -> list[str]:
    """Corta el texto en pedazos de hasta `largo` letras, sin partir párrafos (un párrafo enorme se parte por oraciones)."""
    unidades = []
    for par in texto.split("\n"):
        par = par.strip()
        if not par:
            continue
        if len(par) <= largo:
            unidades.append(par)
        else:
            unidades += [o.strip() for o in re.findall(r"[^.!?…]+[.!?…]*", par) if o.strip()]
    out, cur = [], []
    for u in unidades:
        # El primero, corto: así se puede empezar a escuchar enseguida.
        if cur and sum(len(x) + 1 for x in cur) + len(u) > (primero if not out else largo):
            out.append("\n".join(cur))
            cur = []
        cur.append(u)
    if cur:
        out.append("\n".join(cur))
    return out


def _traducir_pedazo(texto: str, sistema: str = TRADUCIR) -> str:
    """Traduce un pedazo con el modelo grande. Toma el lock en cada paso: la lectura puede seguir mientras tanto."""
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    with _lock:
        m, tok = llm_traducir()
        p = tok.apply_chat_template([{"role": "system", "content": sistema}, {"role": "user", "content": texto}],
                                    add_generation_prompt=True, tokenize=False, enable_thinking=False)
        it = stream_generate(m, tok, p, max_tokens=max(400, len(texto)), sampler=make_sampler(temp=0.2))
    out = ""
    try:
        while True:
            while _voz_espera[0]:
                time.sleep(0.02)
            with _lock:
                _trad["last"] = time.time()
                r = en_mlx(next, it, None)
            if r is None:
                break
            out += r.text
    finally:
        with _lock:
            en_mlx(it.close)
    return _sin_pensar(out)


def _sin_pensar(out: str) -> str:
    # Por si igual «piensa» antes de responder: se queda con lo que va después de ese bloque.
    if "<|channel>" in out or "<channel|>" in out:
        out = re.split(r"<channel\|>|<\|channel\|?>final", out)[-1]
    return out.strip()


# Traducir varios pedazos a la vez rinde mucho más en la Mac (de a 4: unas 2,6 veces más rápido que de a uno;
# de a 8, 3,6 veces, pero se queda sin memoria si hay otras cosas abiertas).
LOTE_TRADUCIR = 4


def _traducir_lote(pedazos: list[str], cancelado=lambda: False, sistemas: list[str] | None = None) -> list[str] | None:
    """Traduce varios pedazos a la vez. Va paso a paso y suelta el lock entre pasos, dándole prioridad a la voz:
    así se puede escuchar mientras traduce, sin que la lectura se trabe. None si se canceló en el medio."""
    import importlib

    from mlx_lm.sample_utils import make_sampler

    BatchGenerator = importlib.import_module("mlx_lm.generate").BatchGenerator
    with _lock:
        m, tok = llm_traducir()
        ps = [tok.apply_chat_template([{"role": "system", "content": s}, {"role": "user", "content": p}],
                                      add_generation_prompt=True, tokenize=True, enable_thinking=False)
              for p, s in zip(pedazos, sistemas or [TRADUCIR] * len(pedazos))]
        gen = en_mlx(BatchGenerator, m, stop_tokens=[[t] for t in tok.eos_token_ids], sampler=make_sampler(temp=0.2))
        uids = en_mlx(gen.insert, ps, [max(400, len(p)) for p in pedazos])
        _limitar_cache()
    res = {u: [] for u in uids}
    try:
        while True:
            while _voz_espera[0]:
                time.sleep(0.02)
            if cancelado():
                return None
            with _lock:
                _trad["last"] = time.time()
                rs = en_mlx(gen.next_generated)
            if not rs:
                break
            for r in rs:
                if r.finish_reason != "stop":
                    res[r.uid].append(r.token)
    finally:
        import mlx.core as mx

        with _lock:
            en_mlx(gen.close)
            mx.clear_cache()
    return [_sin_pensar(tok.decode(res[u])) for u in uids]


# Caché de traducción por pedazo (data/cache-traduccion): texto chico, se guarda sin vencimiento. Si un libro se
# vuelve a traducir (otra vez el mismo archivo, o el texto editado), lo que no cambió sale de acá al instante.
CACHE_TRAD = DATA / "cache-traduccion"
CACHE_TRAD.mkdir(parents=True, exist_ok=True)


def _clave_trad(pedazo: str, sistema: str) -> str:
    return hashlib.sha256(f"{LLM_TRADUCIR}\n{sistema}\n{pedazo}".encode()).hexdigest()


def _trad_guardada(clave: str) -> str | None:
    f = CACHE_TRAD / clave[:2] / f"{clave}.txt"
    if not f.exists():
        return None
    os.utime(f)  # usado: no vence
    return f.read_text()


def _guardar_trad(clave: str, texto: str):
    f = CACHE_TRAD / clave[:2] / f"{clave}.txt"
    f.parent.mkdir(exist_ok=True)
    f.with_suffix(".tmp").write_text(texto)
    f.with_suffix(".tmp").replace(f)


def _sin_basura():
    """Lo que se borra solo, para no juntar basura (cada 10 minutos):
    - pedazos traducidos que no se usaron en 60 días;
    - trabajos de lectura de más de 6 horas (las frases sueltas que pidió el lector);
    - la copia previa a una migración, a los 14 días;
    - instaladores armados hace más de un día;
    - el log, si pasa de 5 MB queda el último MB."""
    ahora = time.time()
    for f in CACHE_TRAD.glob("*/*.txt"):
        if ahora - f.stat().st_mtime > 60 * 86400:
            f.unlink(missing_ok=True)
    for d in CACHE_TRAD.iterdir():
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    for v in list(TRABAJOS.iterdir()) if TRABAJOS.exists() else []:
        if v.is_dir() and v.name != "_unir" and ahora - v.stat().st_mtime > 6 * 3600 and v.name not in _trabajos_vivos():
            shutil.rmtree(v, ignore_errors=True)
            _trabajos.pop(v.name, None)
    for d in (DATA / "archivo").glob("pre-migracion-*"):
        if ahora - d.stat().st_mtime > 14 * 86400:
            shutil.rmtree(d, ignore_errors=True)
    if (DATA / "archivo").exists() and not any((DATA / "archivo").iterdir()):
        (DATA / "archivo").rmdir()
    if (BASE / "dist").exists() and ahora - (BASE / "dist").stat().st_mtime > 86400:
        shutil.rmtree(BASE / "dist", ignore_errors=True)
    for log in (BASE / "logs").glob("*.log"):
        if log.stat().st_size > 5 << 20:
            with log.open("r+b") as fh:  # en el lugar: launchd sigue escribiendo en el mismo archivo
                fh.seek(-(1 << 20), 2)
                fin = fh.read()
                fh.seek(0)
                fh.write(fin)
                fh.truncate()


def _trabajos_vivos() -> set:
    return {k for k, v in _trabajos.items() if not v.get("listo") and not v.get("error")}


def _soltar_traductor():
    """Al terminar no se descarga enseguida: el control de memoria lo descarga 5 min después de la última
    traducción (por si se pide otra) y vuelve a cargar E4B."""
    _trad["last"] = time.time()


# Las traducciones largas (un libro tarda horas) se guardan en disco a medida que avanzan: si se reinicia el
# servicio, siguen desde donde quedaron. Al terminar, si es largo o vino de la Biblioteca, queda guardado ahí
# como «… (en español)», aunque nadie tenga la página abierta.
TRADUCCIONES = DATA / "traducciones"
TRADUCCIONES.mkdir(parents=True, exist_ok=True)


def _guardar_traduccion(tid: str):
    t = _traducciones[tid]
    (TRADUCCIONES / f"{tid}.json").write_text(json.dumps(
        {k: t.get(k) for k in ("pedazos", "partes", "titulo", "origen", "guardar", "motor", "libro_id", "clave", "pos", "tipo")}, ensure_ascii=False))


def _traducir(tid: str, pedazos: list[str]):
    t = _traducciones[tid]
    try:
        # Un libro: antes de traducir se arma su glosario (nombres y términos, siempre traducidos igual).
        if t.get("libro_id") and glosario_de(t["libro_id"]) is None and not t["partes"]:
            try:
                armar_glosario(t["libro_id"], "\n".join(pedazos))
            except Exception:  # noqa: BLE001  sin glosario igual se traduce
                traceback.print_exc()
        if t.get("motor") == "google":
            # Traducciones viejas, de cuando se podía elegir Google (pedazos de 4000 letras): las sigue la Mac,
            # con pedazos chicos para que lo primero salga enseguida.
            hechos = len(t["partes"])
            pedazos[hechos:] = [q for p in pedazos[hechos:] for q in _pedazos(p)]
            t.update(motor="mac", pedazos=pedazos, total=len(pedazos))
            _guardar_traduccion(tid)
        while len(t["partes"]) < len(pedazos):
            if t.get("cancelar"):
                (TRADUCCIONES / f"{tid}.json").unlink(missing_ok=True)
                _soltar_traductor()
                return
            grupo = pedazos[len(t["partes"]):len(t["partes"]) + LOTE_TRADUCIR]
            # El glosario se vuelve a leer en cada tanda: lo que la persona corrige vale para lo que falta.
            glos = glosario_de(t["libro_id"]) if t.get("libro_id") else []
            sistemas = [TRADUCIR + glosario.para_pedazo(glos or [], p) for p in grupo]
            # Un pedazo ya traducido (en este u otro libro, con el mismo modelo, reglas y glosario) no se repite.
            claves = [_clave_trad(p, si) for p, si in zip(grupo, sistemas)]
            resultado = [_trad_guardada(c) for c in claves]
            faltan = [k for k, r in enumerate(resultado) if r is None]
            if faltan:
                nuevos = _traducir_lote([grupo[k] for k in faltan], lambda: t.get("cancelar"), [sistemas[k] for k in faltan])
                if nuevos is None:
                    continue  # se canceló: arriba se corta
                for k, r in zip(faltan, nuevos):
                    resultado[k] = r
                    if r.strip():
                        _guardar_trad(claves[k], r)
            for p, r in zip(grupo, resultado):
                t["partes"].append(r.strip() or p)
                t["letras"] += len(p)
            t["hechas"] = len(t["partes"])
            _guardar_traduccion(tid)
        t["texto"] = "\n".join(t["partes"])
        if t.get("tipo") == "pdf":
            _armar_pdf_es(t)
        if t["guardar"]:
            t["libro"] = guardar_libro({"titulo": t["titulo"] + " (en español)", "origen": t["origen"], "texto": t["texto"]})
        (TRADUCCIONES / f"{tid}.json").unlink(missing_ok=True)
        t["listo"] = True
        _soltar_traductor()
    except Exception as e:  # noqa: BLE001
        t["error"] = str(e)
        traceback.print_exc()  # el detalle, al log
        if t.get("cancelar"):
            (TRADUCCIONES / f"{tid}.json").unlink(missing_ok=True)


def _empezar_traduccion(tid: str, pedazos: list[str], partes: list[str], titulo: str, origen: str, guardar: bool,
                        motor: str = "mac", libro_id: str | None = None, extra: dict | None = None):
    _traducciones[tid] = {"motor": motor, "libro_id": libro_id, "total": len(pedazos), "hechas": len(partes), "letras": sum(map(len, pedazos[:len(partes)])),
                          "letras_total": sum(map(len, pedazos)), "pedazos": pedazos, "partes": list(partes),
                          "titulo": titulo, "origen": origen, "guardar": guardar, "listo": False, "error": None}
    _traducciones[tid].update(extra or {})
    # Para calcular cuánto falta con la velocidad real de esta Mac (no con una fija).
    _traducciones[tid].update(t0=time.time(), letras0=_traducciones[tid]["letras"])
    _guardar_traduccion(tid)
    threading.Thread(target=_traducir, args=(tid, pedazos), daemon=True).start()


@app.post("/api/traducir")
def traducir(payload: dict):
    """Empieza a traducir al español. JSON: {texto, titulo?, origen?}. Devuelve un id: GET /api/traducir/{id}
    dice cuánto va y, al final, el texto."""
    texto = str(payload.get("texto", "")).strip()
    if not texto:
        raise HTTPException(400, "No hay texto para traducir")
    if len(texto) > MAX_LECTURA:
        raise HTTPException(400, f"Máximo {MAX_LECTURA:,} caracteres".replace(",", "."))
    for k in [k for k, v in _traducciones.items() if v.get("listo") or v.get("error") or v.get("cancelar")]:
        _traducciones.pop(k, None)
    titulo = str(payload.get("titulo") or "").strip()
    motor = "mac"
    pedazos = _pedazos(texto)
    # El mismo texto ya se está traduciendo (por ejemplo, se tocó Play dos veces): se usa esa misma traducción,
    clave = hashlib.sha1(texto.encode()).hexdigest()
    for k, v in _traducciones.items():
        if (v.get("clave") == clave or (payload.get("libro") and v.get("libro_id") == payload.get("libro"))) and not (v.get("listo") or v.get("error") or v.get("cancelar")):
            return {"id": k, "total": v["total"], "pos": v.get("pos") or 0}
    tid = uuid.uuid4().hex
    _empezar_traduccion(tid, pedazos, [], titulo or texto[:50].strip() + "…",
                        str(payload.get("origen") or "texto"), bool(titulo) or len(texto) > 15000, motor,
                        str(payload.get("libro") or "") or None)
    _traducciones[tid]["clave"] = clave
    return {"id": tid, "total": _traducciones[tid]["total"]}


def _retomar_traducciones():
    for f in TRADUCCIONES.glob("*.json"):
        try:
            d = json.loads(f.read_text())
            _empezar_traduccion(f.stem, d["pedazos"], d["partes"], d["titulo"], d["origen"], d["guardar"], d.get("motor", "mac"),
                                d.get("libro_id"), {"clave": d.get("clave"), "pos": d.get("pos") or 0, "tipo": d.get("tipo")})
        except (ValueError, KeyError):
            f.unlink(missing_ok=True)


threading.Thread(target=_retomar_traducciones, daemon=True).start()


import glosario  # noqa: E402

_libros_lock = threading.Lock()  # la posición y el glosario reescriben el mismo archivo del libro


def glosario_de(lid: str) -> list[dict] | None:
    """El glosario del libro (None si todavía no se armó). Se guarda en el mismo archivo del libro."""
    try:
        g = json.loads(_libro(lid).read_text()).get("glosario")
    except HTTPException:
        return []
    return g if isinstance(g, list) else None


def _guardar_glosario(lid: str, entradas: list[dict]):
    limpio, vistos = [], set()
    for e in entradas:
        de, a = str(e.get("de", "")).strip()[:80], str(e.get("a", "")).strip()[:80]
        if de and a and de not in vistos:
            vistos.add(de)
            limpio.append({"de": de, "a": a})
    with _libros_lock:
        f = _libro(lid)
        d = json.loads(f.read_text())
        d["glosario"] = limpio
        f.write_text(json.dumps(d, ensure_ascii=False))
    return limpio


def armar_glosario(lid: str, texto: str) -> list[dict]:
    """Busca los nombres y términos que se repiten y el modelo de traducción decide cómo va cada uno."""
    t0 = time.time()
    cands = glosario.candidatos(texto)
    entradas = glosario.interpretar(_traducir_pedazo("\n".join(cands), glosario.PROMPT), cands) if cands else []
    print(f"Glosario de {lid[:8]}: {len(entradas)} de {len(cands)} términos en {time.time() - t0:.1f} s", flush=True)
    return _guardar_glosario(lid, entradas)


@app.get("/api/libros/{lid}/glosario")
def ver_glosario(lid: str):
    _libro(lid)  # 404 si no existe
    g = glosario_de(lid)
    return {"armado": g is not None, "entradas": g or []}


@app.put("/api/libros/{lid}/glosario")
def cambiar_glosario(lid: str, entradas: list[dict]):
    """La persona corrige el glosario: vale para lo que falta traducir (y para la próxima traducción)."""
    return {"armado": True, "entradas": _guardar_glosario(lid, entradas)}


@app.post("/api/libros/{lid}/glosario/armar")
async def armar_glosario_ya(lid: str):
    """Lo arma de nuevo desde el texto del libro (tarda: usa el modelo de traducción)."""
    texto = json.loads(_libro(lid).read_text()).get("texto", "")
    return {"armado": True, "entradas": await asyncio.to_thread(armar_glosario, lid, texto)}


def _armar_pdf_es(t: dict):
    import pdf_traducido

    d = json.loads(_libro(t["libro_id"]).read_text())
    orig = ORIGINALES / f"{d['original']}.pdf"
    tmp = PDF_ES / f"{t['libro_id']}.tmp.pdf"
    pdf_traducido.armar(orig, pdf_traducido.bloques(orig), t["partes"], tmp)
    tmp.replace(PDF_ES / f"{t['libro_id']}.pdf")


@app.post("/api/libros/{lid}/pdf-es")
def pedir_pdf_es(lid: str):
    """Empieza a armar el mismo PDF con el texto en español: traduce bloque por bloque, así cada traducción
    vuelve a su lugar en la página. Se sigue en GET /api/traducciones como cualquier traducción."""
    d = json.loads(_libro(lid).read_text())
    if (PDF_ES / f"{lid}.pdf").exists():
        return {"listo": True}
    if not d.get("original") or not (ORIGINALES / f"{d['original']}.pdf").exists():
        raise HTTPException(400, "De este libro no está el PDF original. Volvé a importar el archivo.")
    clave = "pdf:" + lid
    for k, v in _traducciones.items():
        if v.get("clave") == clave and not (v.get("listo") or v.get("error") or v.get("cancelar")):
            return {"id": k}
    import pdf_traducido

    pedazos = [b["texto"] for b in pdf_traducido.bloques(ORIGINALES / f"{d['original']}.pdf")]
    if not pedazos:
        raise HTTPException(400, "Ese PDF no tiene texto para traducir")
    tid = uuid.uuid4().hex
    _empezar_traduccion(tid, pedazos, [], d["titulo"], "pdf", False, "mac", lid, {"clave": clave, "tipo": "pdf"})
    return {"id": tid}


@app.get("/api/libros/{lid}/pdf-es")
def bajar_pdf_es(lid: str):
    d = json.loads(_libro(lid).read_text())
    f = PDF_ES / f"{lid}.pdf"
    if not f.exists():
        raise HTTPException(404, "Todavía no está")
    nombre = re.sub(r'[\\/:*?"<>|]+', "", d["titulo"]).strip() or "libro"
    return FileResponse(f, media_type="application/pdf", filename=f"{nombre} (en español).pdf")


def _falta_traducir(t: dict) -> int | None:
    hecho, seg = t["letras"] - t.get("letras0", 0), time.time() - t.get("t0", time.time())
    if hecho < 3000 or seg < 60:
        return None  # todavía no hay con qué medir
    return round((t["letras_total"] - t["letras"]) / (hecho / seg))


@app.get("/api/traducciones")
def traducciones_en_curso():
    """Las que siguen traduciendo (para mostrarlas en la Biblioteca)."""
    return [{"id": k, "titulo": v["titulo"], "hechas": v["hechas"], "total": v["total"],
             "letras": v["letras"], "letras_total": v["letras_total"], "libro_id": v.get("libro_id"), "tipo": v.get("tipo"),
             "faltan_seg": _falta_traducir(v)}
            for k, v in _traducciones.items() if not (v.get("listo") or v.get("error") or v.get("cancelar"))]


@app.get("/api/traducir/{tid}")
def estado_traduccion(tid: str, desde: int | None = None):
    """Con ?desde=N devuelve también las partes ya traducidas desde la N (para ir leyendo mientras traduce)."""
    t = _traducciones.get(tid)
    if not t:
        raise HTTPException(404, "No existe esa traducción")
    r = {k: v for k, v in t.items() if k not in ("partes", "pedazos")}
    if desde is not None:
        r["partes"] = t["partes"][desde:]
    return r


@app.put("/api/traducir/{tid}/pos")
def pos_traduccion(tid: str, payload: dict):
    """En qué parte de la traducción va la lectura: para seguir desde ahí en cualquier dispositivo."""
    t = _traducciones.get(tid)
    if not t:
        raise HTTPException(404, "No existe esa traducción")
    t["pos"] = max(0, min(int(payload.get("pos") or 0), t["total"] - 1))
    _guardar_traduccion(tid)
    return {"ok": True}


@app.delete("/api/traducir/{tid}")
def cancelar_traduccion(tid: str):
    if tid in _traducciones:
        _traducciones[tid]["cancelar"] = True
    return {"ok": True}


@app.put("/api/voces/{nombre}/avatar")
async def cambiar_avatar(nombre: str, foto: UploadFile = File(...)):
    """Guarda la foto de la voz: recortada al centro en cuadrado de 256 px (JPEG)."""
    d = VOCES / slug(nombre)
    if not (d / "ref.wav").exists():
        raise HTTPException(404, "No existe esa voz")
    raw = d / f"subida-{uuid.uuid4().hex}"
    raw.write_bytes(await foto.read())
    try:
        r = await asyncio.to_thread(subprocess.run, ["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-frames:v", "1",
                                    "-vf", "crop='min(iw,ih)':'min(iw,ih)',scale=256:256", "-q:v", "3", str(d / "avatar.jpg")],
                                    capture_output=True, timeout=30)
        if r.returncode:
            raise HTTPException(400, "No pude leer esa imagen")
    finally:
        raw.unlink(missing_ok=True)
    return {"avatar": int((d / "avatar.jpg").stat().st_mtime)}


@app.delete("/api/voces/{nombre}/avatar")
def borrar_avatar(nombre: str):
    (VOCES / slug(nombre) / "avatar.jpg").unlink(missing_ok=True)
    return {"ok": True}


@app.get("/api/voces/{nombre}/avatar")
def ver_avatar(nombre: str):
    f = VOCES / slug(nombre) / "avatar.jpg"
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f, media_type="image/jpeg", headers={"Cache-Control": "max-age=31536000"})


@app.put("/api/voces/{nombre}/nombre")
def renombrar_voz(nombre: str, nuevo: str = Form(...)):
    """Cambia el nombre que se muestra (la carpeta queda igual)."""
    d = VOCES / slug(nombre)
    n = nuevo.strip()
    if not (d / "ref.wav").exists():
        raise HTTPException(404, "No existe esa voz")
    if not n:
        raise HTTPException(400, "Falta el nombre")
    (d / "nombre.txt").write_text(n[:1].upper() + n[1:])
    return {"ok": True, "nombre": nombre_voz(d)}


@app.post("/api/voces/{nombre}/principal")
async def regrabar_voz(nombre: str, texto: str = Form(""), audio: UploadFile = File(...)):
    """Cambia la grabación principal de una voz. La anterior queda como ref.anterior.wav/txt."""
    d = VOCES / slug(nombre)
    if not (d / "ref.wav").exists():
        raise HTTPException(404, "No existe esa voz")
    raw = d / f"subida-{uuid.uuid4().hex}"
    raw.write_bytes(await audio.read())
    nueva = d / "ref.nueva.wav"
    try:
        await asyncio.to_thread(a_wav24, raw, nueva)
        txt, aviso = await asyncio.to_thread(texto_de_grabacion, raw, texto)
    finally:
        raw.unlink(missing_ok=True)
    shutil.copy(d / "ref.wav", d / "ref.anterior.wav")
    shutil.copy(d / "ref.txt", d / "ref.anterior.txt")
    nueva.replace(d / "ref.wav")
    (d / "ref.txt").write_text(txt)
    avisos = [a for a in (revisar_duracion(d / "ref.wav"), aviso) if a]
    return {"ok": True, "texto": txt, "avisos": avisos}


@app.post("/api/voces/{nombre}/tonos")
async def nuevo_tono(nombre: str, emocion: str = Form(...), texto: str = Form(""), audio: UploadFile = File(...)):
    d = VOCES / slug(nombre)
    if not (d / "ref.wav").exists():
        raise HTTPException(404, "No existe esa voz")
    if emocion not in EMOCIONES:
        raise HTTPException(400, "Tono desconocido")
    t = d / "tonos" / emocion
    t.mkdir(parents=True, exist_ok=True)
    raw = t / f"subida-{uuid.uuid4().hex}"
    raw.write_bytes(await audio.read())
    try:
        await asyncio.to_thread(a_wav24, raw, t / "ref.wav")
        # Se transcribe el audio original: el limpio pierde detalles y la transcripción sale sin puntuación.
        txt, aviso = await asyncio.to_thread(texto_de_grabacion, raw, texto)
    finally:
        raw.unlink(missing_ok=True)
    (t / "ref.txt").write_text(txt)
    avisos = [a for a in (revisar_duracion(t / "ref.wav"), aviso) if a]
    return {"ok": True, "tonos": tonos_de(d), "avisos": avisos}


@app.get("/api/voces/{nombre}/tonos/{emocion}")
def oir_tono(nombre: str, emocion: str):
    f = VOCES / slug(nombre) / ("ref.wav" if emocion == "neutral" else f"tonos/{emocion}/ref.wav")
    if (emocion != "neutral" and emocion not in EMOCIONES) or not f.exists():
        raise HTTPException(404)
    return FileResponse(f, media_type="audio/wav")


@app.delete("/api/voces/{nombre}/tonos/{emocion}")
def borrar_tono(nombre: str, emocion: str):
    d = VOCES / slug(nombre)
    if emocion not in EMOCIONES:
        raise HTTPException(404)
    shutil.rmtree(d / "tonos" / emocion, ignore_errors=True)
    return {"ok": True, "tonos": tonos_de(d)}


@app.get("/api/ultimos-tonos")
def ultimos_tonos():
    return {"tonos": ultimo_tono}


@app.get("/api/voces/{nombre}/exportar")
def exportar_voz(nombre: str):
    """Baja la voz guardada como un archivo .voz (un zip con el audio de referencia, su texto y su nombre)."""
    d = VOCES / slug(nombre)
    if not (d / "ref.wav").exists():
        raise HTTPException(404)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(d / "ref.wav", "ref.wav")
        z.writestr("ref.txt", (d / "ref.txt").read_text())
        z.writestr("nombre.txt", nombre_voz(d))
        if (d / "avatar.jpg").exists():
            z.write(d / "avatar.jpg", "avatar.jpg")
        for e in tonos_de(d):
            z.write(d / "tonos" / e / "ref.wav", f"tonos/{e}/ref.wav")
            z.writestr(f"tonos/{e}/ref.txt", (d / "tonos" / e / "ref.txt").read_text())
        z.writestr("LEEME.txt", "Voz guardada de Loqtor (https://loqtor.npx.ar). Se importa desde «Guardadas» → Importar.\n")
    from urllib.parse import quote
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(nombre_voz(d))}.voz"})


@app.post("/api/voces/importar")
async def importar_voz(archivo: UploadFile = File(...)):
    try:
        z = zipfile.ZipFile(io.BytesIO(await archivo.read()))
        nombres = set(z.namelist())
        if not {"ref.wav", "ref.txt"} <= nombres:
            raise ValueError
        nombre = z.read("nombre.txt").decode().strip() if "nombre.txt" in nombres else Path(archivo.filename or "voz").stem
        ref_wav, ref_txt = z.read("ref.wav"), z.read("ref.txt").decode()
        foto = z.read("avatar.jpg") if "avatar.jpg" in nombres else b""
        extra = {e: (z.read(f"tonos/{e}/ref.wav"), z.read(f"tonos/{e}/ref.txt").decode())
                 for e in EMOCIONES if {f"tonos/{e}/ref.wav", f"tonos/{e}/ref.txt"} <= nombres}
    except (zipfile.BadZipFile, ValueError, KeyError, UnicodeDecodeError):
        raise HTTPException(400, "Ese archivo no es una voz exportada (.voz)")
    s = slug(nombre)
    if (VOCES / s).exists():
        n = 2
        while (VOCES / f"{s}-{n}").exists():
            n += 1
        s, nombre = f"{s}-{n}", f"{nombre} ({n})"
    d = VOCES / s
    d.mkdir(parents=True)
    raw = d / "subida.wav"
    raw.write_bytes(ref_wav)
    try:
        await asyncio.to_thread(a_wav24, raw, d / "ref.wav")
    finally:
        raw.unlink(missing_ok=True)
    (d / "ref.txt").write_text(ref_txt.strip())
    (d / "nombre.txt").write_text(nombre[:1].upper() + nombre[1:])
    if foto[:3] == b"\xff\xd8\xff" and len(foto) < 2_000_000:  # solo un JPEG chico, como el que se guarda acá
        (d / "avatar.jpg").write_bytes(foto)
    for e, (wav, txt) in extra.items():
        t = d / "tonos" / e
        t.mkdir(parents=True)
        (t / "subida.wav").write_bytes(wav)
        try:
            await asyncio.to_thread(a_wav24, t / "subida.wav", t / "ref.wav")
        finally:
            (t / "subida.wav").unlink(missing_ok=True)
        (t / "ref.txt").write_text(txt.strip())
    return {"ok": True, "voz": s, "nombre": nombre_voz(d), "tonos": tonos_de(d)}


@app.delete("/api/voces/{nombre}")
def borrar_voz(nombre: str):
    d = VOCES / slug(nombre)
    if not d.exists():
        raise HTTPException(404)
    shutil.rmtree(d)
    # Si era la voz inicial, vuelve a la de fábrica.
    c = cfg()
    if c["modo"] == "clon" and slug(c["voz"]) == d.name:
        CONFIG.write_text(json.dumps({**DEFAULT, "auto": c.get("auto", True)}, ensure_ascii=False, indent=1))
    return {"ok": True}



# ---------- Exportar a MP3 ----------
# Genera un texto entero (por ejemplo un libro) en un MP3, en segundo plano, de a tandas de frases.
# Cada tanda queda en su propio MP3 (los MP3 se pueden pegar uno detrás del otro), así un corte
# (reinicio de la Mac) no pierde lo hecho: al volver a arrancar sigue desde la última tanda.
EXPORTES = DATA / "exportes"
EXPORTES.mkdir(parents=True, exist_ok=True)
TANDA = 8  # frases por tanda: entre tandas el lector puede usar el modelo
_hay_exporte = threading.Event()


def _exp(eid: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", eid) or not (EXPORTES / eid / "meta.json").exists():
        raise HTTPException(404, "No existe esa descarga")
    return EXPORTES / eid


def _meta(d: Path) -> dict:
    return json.loads((d / "meta.json").read_text())


def _guardar_meta(d: Path, m: dict):
    (d / "meta.tmp").write_text(json.dumps(m, ensure_ascii=False))
    (d / "meta.tmp").replace(d / "meta.json")


def _exportar(d: Path):
    m = _meta(d)
    pedido = json.loads((d / "pedido.json").read_text())
    lista = frases((d / "texto.txt").read_text())
    m["total"] = len(lista)
    m["inicio_tanda"] = time.time()
    m["hechas_al_inicio"] = m.get("hechas", 0)
    _guardar_meta(d, m)
    vel = min(max(float(pedido.get("velocidad") or 1.0), 0.5), 2.0)
    i = m.get("hechas", 0)
    while i < len(lista):
        if not (d / "meta.json").exists() or _meta(d).get("estado") == "cancelado":
            return
        bloque = lista[i:i + TANDA]
        args, kw, _ = parametros({**pedido, "texto": None, "frases": [{"t": t, "p": q} for t, q in bloque], "desde": i})
        gen = segmentos(*args, **kw)
        try:
            pares = list(gen)
        finally:
            gen.close()
        # Una MP3 por frase: el lector las usa sueltas (un audiolibro suena sin esperas y se puede saltar a
        # cualquier frase); al terminar se unen en una sola para bajarla.
        (d / "f").mkdir(exist_ok=True)
        filtro = ["-filter:a", f"atempo={vel}"] if abs(vel - 1) > 0.01 else []
        with tempfile.TemporaryDirectory() as t:
            for k, (audio, sr) in enumerate(pares):
                w = Path(t) / f"{k}.wav"
                sf.write(w, audio, sr)
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(w), *filtro, "-ar", "24000", "-ac", "1",
                                "-c:a", "libmp3lame", "-b:a", "64k", str(d / "f" / f"{i + k:07d}.mp3")], check=True)
        i += len(bloque)
        if not (d / "meta.json").exists():
            return
        m = _meta(d)
        if m.get("estado") == "cancelado":
            return
        m["hechas"] = i
        _guardar_meta(d, m)
        time.sleep(0.3)  # deja pasar al lector si está esperando el modelo
    # Une las tandas en un solo MP3 sin volver a codificar.
    lst = d / "lista.txt"
    lst.write_text("".join(f"file 'f/{f.name}'\n" for f in sorted((d / "f").glob("*.mp3"))))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", str(d / "completo.mp3")], check=True)
    lst.unlink()
    m = _meta(d)
    m.update(estado="listo", terminado=time.strftime("%Y-%m-%d %H:%M"))
    _guardar_meta(d, m)


def _exportador():
    """Hace las descargas de a una, en el orden en que se pidieron."""
    while True:
        pendientes = sorted((d for d in EXPORTES.iterdir() if (d / "meta.json").exists()
                             and _meta(d).get("estado") == "generando"), key=lambda d: _meta(d)["creado"])
        if not pendientes:
            _hay_exporte.wait(60)
            _hay_exporte.clear()
            continue
        d = pendientes[0]
        try:
            _exportar(d)
        except Exception as e:  # noqa: BLE001
            if (d / "meta.json").exists():
                m = _meta(d)
                m.update(estado="error", error=str(getattr(e, "detail", e)))
                _guardar_meta(d, m)


threading.Thread(target=_exportador, daemon=True).start()


def _resumen_exp(d: Path) -> dict:
    m = _meta(d)
    m["id"] = d.name
    try:  # a qué velocidad quedó grabado: el lector lo compensa al escuchar a otra velocidad
        m["velocidad"] = float(json.loads((d / "pedido.json").read_text()).get("velocidad") or 1.0)
    except (OSError, ValueError):
        m["velocidad"] = 1.0
    hechas, total = m.get("hechas", 0), m.get("total", 0)
    m["porcentaje"] = round(100 * hechas / total) if total else 0
    m["faltan_seg"] = None
    if m["estado"] == "generando" and hechas > m.get("hechas_al_inicio", 0):
        ritmo = (time.time() - m["inicio_tanda"]) / (hechas - m["hechas_al_inicio"])
        m["faltan_seg"] = round(ritmo * (total - hechas))
    if m["estado"] == "listo":
        m["mb"] = round((d / "completo.mp3").stat().st_size / 1e6, 1)
    return m


@app.post("/api/exportes")
def nuevo_exporte(payload: dict):
    """JSON: {texto, titulo?, y la voz como en /api/trabajos}. Genera el MP3 entero en segundo plano."""
    texto = str(payload.get("texto", "")).strip()
    if not texto:
        raise HTTPException(400, "Falta el texto")
    if len(texto) > MAX_LECTURA:
        raise HTTPException(400, f"Máximo {MAX_LECTURA:,} caracteres".replace(",", "."))
    pedido = {k: v for k, v in payload.items() if k not in ("texto", "titulo", "frases", "desde", "libro")}
    parametros({**pedido, "texto": texto[:200]})  # valida la voz antes de encolar
    eid = uuid.uuid4().hex
    d = EXPORTES / eid
    d.mkdir()
    (d / "texto.txt").write_text(texto)
    (d / "pedido.json").write_text(json.dumps(pedido, ensure_ascii=False))
    titulo = str(payload.get("titulo") or "").strip() or " ".join(texto.split()[:8])
    _guardar_meta(d, {"titulo": titulo[:120], "estado": "generando", "hechas": 0, "total": len(frases(texto)),
                      "creado": time.strftime("%Y-%m-%d %H:%M:%S"), "voz": str(payload.get("voz") or payload.get("modo") or ""),
                      # De un libro de la Biblioteca: al leerlo, el lector usa este audio (si el texto no cambió).
                      "libro_id": str(payload.get("libro") or "") or None, "clave": hashlib.sha1(texto.encode()).hexdigest()})
    _hay_exporte.set()
    return _resumen_exp(d)


@app.post("/api/exportes/audio")
async def guardar_como_mp3(titulo: str = Form(""), voz: str = Form(""), audio: UploadFile = File(...)):
    """Un audio que la web ya tiene entero (texto corto) queda en la misma lista, como MP3."""
    eid = uuid.uuid4().hex
    d = EXPORTES / eid
    d.mkdir()
    (d / "origen").write_bytes(await audio.read())
    try:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(d / "origen"), "-ac", "1", "-ar", "24000",
                        "-c:a", "libmp3lame", "-b:a", "64k", str(d / "completo.mp3")], check=True)
    except subprocess.CalledProcessError:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, "No pude convertir el audio")
    (d / "origen").unlink()
    ahora = time.strftime("%Y-%m-%d %H:%M:%S")
    _guardar_meta(d, {"titulo": (titulo.strip() or "Audio")[:120], "estado": "listo", "hechas": 1, "total": 1,
                      "creado": ahora, "terminado": ahora[:16], "voz": voz})
    return _resumen_exp(d)


@app.get("/api/exportes")
def listar_exportes():
    l = [_resumen_exp(d) for d in EXPORTES.iterdir() if (d / "meta.json").exists()]
    return sorted(l, key=lambda m: m["creado"], reverse=True)


@app.get("/api/exportes/{eid}/mp3")
def bajar_exporte(eid: str):
    d = _exp(eid)
    f = d / "completo.mp3"
    if not f.exists():
        raise HTTPException(409, "Todavía no está listo")
    nombre = re.sub(r'[\\/:*?"<>|]+', "", _meta(d)["titulo"]).strip() or "lectura"
    return FileResponse(f, media_type="audio/mpeg", filename=f"{nombre}.mp3")


@app.get("/api/exportes/{eid}/f/{i}")
def frase_exporte(eid: str, i: int):
    f = _exp(eid) / "f" / f"{i:07d}.mp3"
    if not f.exists():
        raise HTTPException(404, "Esa frase todavía no está")
    return FileResponse(f, media_type="audio/mpeg", headers={"Cache-Control": "private, max-age=86400"})


def _audiolibros() -> dict:
    """libro_id → el audiolibro de ese libro (el más nuevo que corresponda al texto actual)."""
    res = {}
    for d in EXPORTES.iterdir():
        if not (d / "meta.json").exists():
            continue
        m = _meta(d)
        lid = m.get("libro_id")
        if not lid or m.get("estado") not in ("generando", "listo") or not (LIBROS / f"{lid}.json").exists():
            continue
        if lid not in res or m["creado"] > res[lid]["creado"]:
            res[lid] = {**m, "id": d.name}
    out = {}
    for lid, m in res.items():
        texto = json.loads((LIBROS / f"{lid}.json").read_text())["texto"]
        if m.get("clave") == hashlib.sha1(texto.encode()).hexdigest():
            out[lid] = {"id": m["id"], "estado": m["estado"], "hechas": m.get("hechas", 0), "total": m.get("total", 0)}
    return out


@app.get("/api/libros/{lid}/audiolibro")
def audiolibro_de(lid: str):
    _libro(lid)
    return _audiolibros().get(lid)


@app.delete("/api/exportes/{eid}")
def borrar_exporte(eid: str):
    d = _exp(eid)
    m = _meta(d)
    m["estado"] = "cancelado"
    _guardar_meta(d, m)
    time.sleep(0.1)
    shutil.rmtree(d, ignore_errors=True)
    return {"ok": True}


@app.exception_handler(subprocess.CalledProcessError)
def ffmpeg_err(_, e):
    return JSONResponse({"detail": "No se pudo convertir el audio"}, status_code=400)


# ---------- Copia de seguridad ----------
# Un .zip con lo que no se puede volver a armar: voces (grabación, tonos, foto), pronunciación, ajustes y los
# textos de la Biblioteca con dónde quedó cada uno. No lleva los MP3 (se vuelven a preparar) ni los PDF originales.
# Las copias viejas pueden traer charlas (de cuando existía Charlar): al restaurar se ignoran.
COPIAS = TMP / "copias"
SEGURO = re.compile(r"[A-Za-z0-9._-]+")


def _seguro(nombre: str) -> bool:
    partes = nombre.split("/")
    return all(SEGURO.fullmatch(p) and p not in (".", "..") for p in partes)


@app.get("/api/copia")
def bajar_copia():
    buf = io.BytesIO()
    voces, libros = [], 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for d in sorted(VOCES.iterdir()):
            if not (d / "ref.wav").exists():
                continue
            voces.append({"id": d.name, "nombre": nombre_voz(d)})
            for f in d.rglob("*"):
                if f.is_file() and not f.name.startswith("."):
                    z.write(f, f"voces/{d.name}/{f.relative_to(d).as_posix()}")
        for f in sorted(LIBROS.glob("*.json")):
            z.write(f, f"libros/{f.name}")
            libros += 1
        for f in (DICCIONARIO, CONFIG):
            if f.exists():
                z.write(f, f.name)
        z.writestr("copia.json", json.dumps({"loqtor": version(), "fecha": time.strftime("%Y-%m-%d %H:%M"),
                                             "voces": voces, "libros": libros}, ensure_ascii=False, indent=1))
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f"attachment; filename=Loqtor-copia-{time.strftime('%Y-%m-%d')}.zip"})


def _abrir_copia(token: str) -> zipfile.ZipFile:
    f = COPIAS / f"{token}.zip"
    if not re.fullmatch(r"[0-9a-f]{32}", token) or not f.exists():
        raise HTTPException(404, "Volvé a elegir el archivo de la copia")
    return zipfile.ZipFile(f)


@app.post("/api/copia/revisar")
async def revisar_copia(archivo: UploadFile = File(...)):
    """Sube la copia y dice qué tiene (y qué voces ya existen acá), sin tocar nada todavía."""
    COPIAS.mkdir(parents=True, exist_ok=True)
    for viejo in COPIAS.glob("*.zip"):
        if time.time() - viejo.stat().st_mtime > 3600:
            viejo.unlink(missing_ok=True)
    token = uuid.uuid4().hex
    destino = COPIAS / f"{token}.zip"
    with destino.open("wb") as o:
        while trozo := await archivo.read(1 << 20):
            o.write(trozo)
    try:
        z = zipfile.ZipFile(destino)
        info = json.loads(z.read("copia.json"))
        nombres = z.namelist()
    except (zipfile.BadZipFile, KeyError, ValueError):
        destino.unlink(missing_ok=True)
        raise HTTPException(400, "Ese archivo no es una copia de seguridad de Loqtor")
    voces = [{**v, "existe": (VOCES / v["id"]).exists()} for v in info.get("voces", []) if SEGURO.fullmatch(v.get("id", ""))
             and not _es_alfred_base(z, v["id"])]
    libros = [n for n in nombres if re.fullmatch(r"libros/[0-9a-f]{32}\.json", n)]
    return {"token": token, "fecha": info.get("fecha"), "voces": voces,
            "libros": len(libros), "libros_nuevos": sum(1 for n in libros if not (LIBROS / n.split("/")[1]).exists()),
            "diccionario": "diccionario.json" in nombres}


def _es_alfred_base(z: zipfile.ZipFile, vid: str) -> bool:
    """La voz Alfred que traía Loqtor cuando existía Charlar (en copias viejas): no se restaura."""
    try:
        return vid == "alfred" and hashlib.sha1(z.read("voces/alfred/ref.wav")).hexdigest() == "784e11023d4e8975728ef48e2e3a540a3acc73b8"
    except KeyError:
        return False


@app.post("/api/copia/restaurar")
def restaurar_copia(payload: dict):
    """Restaura una copia revisada. Las voces que ya existen se dejan como están, salvo que pida reemplazarlas."""
    token = str(payload.get("token", ""))
    reemplazar = payload.get("existentes") == "reemplazar"
    z = _abrir_copia(token)
    nombres = [n for n in z.namelist() if not n.endswith("/") and _seguro(n)]
    hecho = {"voces": [], "salteadas": [], "libros": 0, "palabras": 0}
    ids = sorted({n.split("/")[1] for n in nombres if n.startswith("voces/") and n.count("/") >= 2})
    for vid in ids:
        if f"voces/{vid}/ref.wav" not in nombres:
            continue
        # Copias de cuando existía Charlar: la voz Alfred que traía Loqtor no vuelve, y lo de Charlar de cada voz
        # (personalidad, herramientas) no se restaura. Las charlas de la copia se ignoran.
        if _es_alfred_base(z, vid):
            continue
        d = VOCES / vid
        if d.exists() and not reemplazar:
            hecho["salteadas"].append(vid)
            continue
        tmp = VOCES / f".{vid}.restaurando"
        shutil.rmtree(tmp, ignore_errors=True)
        for n in nombres:
            if n.startswith(f"voces/{vid}/") and n.split("/")[2] not in ("personalidad.txt", "herramientas"):
                f = tmp / n[len(f"voces/{vid}/"):]
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(z.read(n))
        if d.exists():
            shutil.rmtree(d)
        tmp.rename(d)
        hecho["voces"].append(vid)
    for n in nombres:
        if re.fullmatch(r"libros/[0-9a-f]{32}\.json", n) and not (LIBROS / n.split("/")[1]).exists():
            (LIBROS / n.split("/")[1]).write_bytes(z.read(n))
            hecho["libros"] += 1
    if "diccionario.json" in nombres:
        actual = json.loads(DICCIONARIO.read_text()) if DICCIONARIO.exists() else []
        hay = {e.get("de", "").lower() for e in actual}
        nuevas = [e for e in json.loads(z.read("diccionario.json")) if e.get("de") and e["de"].lower() not in hay]
        if nuevas:
            DICCIONARIO.write_text(json.dumps(actual + nuevas, ensure_ascii=False, indent=1))
        hecho["palabras"] = len(nuevas)
    if "config.json" in nombres:
        c, copia = cfg(), json.loads(z.read("config.json"))
        if reemplazar or not (VOCES / slug(c.get("voz", "")) / "ref.wav").exists():
            c.update({k: v for k, v in copia.items() if k in DEFAULT or k == "expresion"})
            CONFIG.write_text(json.dumps(c, ensure_ascii=False, indent=1))
    (COPIAS / f"{token}.zip").unlink(missing_ok=True)
    return hecho


# Modelos en la Mac: qué está cargado, cuánto ocupa y «Liberar memoria»
def _gb_en_disco(repo: str) -> float:
    """Lo que pesan los archivos del modelo: es más o menos lo que ocupa en la memoria."""
    d = Path.home() / ".cache" / "huggingface" / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots"
    total = sum(f.stat().st_size for f in d.glob("*/*.safetensors")) if d.exists() else 0
    return round(total / 1e9, 1)


def _estado_modelos() -> dict:
    import mlx.core as mx

    voz = _model["key"] or _clave_voz()
    lista = [
        {"id": "voz", "nombre": MODELOS[voz].split("/")[-1], "tarea": "La voz: lee en voz alta",
         "cargado": _model["obj"] is not None, "gb": _gb_en_disco(MODELOS[voz]), "regla": "Siempre cargado"},
        {"id": "e4b", "nombre": LLM.split("/")[-1], "tarea": "Tono automático (elige el tono de cada frase)",
         "cargado": _llm["obj"] is not None, "gb": _gb_en_disco(LLM),
         "regla": "Cargado mientras el tono automático esté prendido (sale un rato mientras se traduce)" if _e4b_fijo()
         else "Tono automático apagado: no se carga"},
        {"id": "trad", "nombre": LLM_TRADUCIR.split("/")[-1], "tarea": "Traducir al español",
         "cargado": _trad["obj"] is not None, "gb": _gb_en_disco(LLM_TRADUCIR),
         "regla": "Se descarga 5 min después de la última traducción"},
        {"id": "asr", "nombre": ASR.split("/")[-1], "tarea": "Pasar a texto la grabación de una voz nueva",
         "cargado": _asr["obj"] is not None, "gb": _gb_en_disco(ASR), "regla": "Se descarga a los 30 min sin uso"},
    ]
    for m in lista:
        m["carga_s"] = _cargas.get(m["id"])
    return {"modelos": lista, "en_uso_gb": round(mx.get_active_memory() / 1e9, 1),
            "reserva_gb": round(mx.get_cache_memory() / 1e9, 1), "traduciendo": _traduciendo()}


@app.get("/api/modelos")
def modelos_mac():
    return _estado_modelos()


@app.post("/api/modelos/liberar")
def liberar_memoria():
    """Descarga lo que no tiene que quedar fijo y no se está usando ahora, y suelta la memoria que MLX
    se guarda para reusar. No corta una lectura ni una traducción: espera su turno en el lock."""
    import mlx.core as mx

    antes = mx.get_active_memory() + mx.get_cache_memory()
    with _lock:
        if _asr["obj"] is not None:
            _descargar("asr")
        if _trad["obj"] is not None and not _traduciendo():
            _descargar("trad")
        if _llm["obj"] is not None and not _e4b_fijo():
            _descargar("e4b")
        _vaciar()
    despues = mx.get_active_memory() + mx.get_cache_memory()
    return {**_estado_modelos(), "liberado_gb": round(max(0, antes - despues) / 1e9, 1)}


# El control de memoria arranca al final, cuando ya está todo definido: precarga la voz y E4B.
threading.Thread(target=_reaper, daemon=True).start()
