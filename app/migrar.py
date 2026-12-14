"""Migración de datos: deja data/ de una versión vieja en condiciones para la nueva.

Corre al arrancar el servicio (así sirve para la Mac mini y para cualquier Mac que use el instalador). Cada paso
es idempotente: se puede correr dos veces sin romper nada. El número de esquema queda en data/version.

Antes de migrar se copia lo liviano que sigue en uso (config, pronunciación, metadatos de la Biblioteca, de las
traducciones y de los audios, nombres y textos de las voces) en data/archivo/pre-migracion-<fecha>/. Se conserva
solo la última de esas copias. Los audios no se copian.

Se prueba con tests/test_migrar.py (una «Mac vieja» de ejemplo, con cosas a medias).
"""
import hashlib
import json
import shutil
import time
from pathlib import Path

ESQUEMA = 3  # 2: sin Charlar · 3: huella de los libros importados de un archivo
# La voz Alfred que instalaba Loqtor cuando existía Charlar (sha1 de su ref.wav). Solo esa se borra.
ALFRED_BASE = "784e11023d4e8975728ef48e2e3a540a3acc73b8"
# Claves de config.json que ya no se usan (Charlar, Gemini, herramientas).
CONFIG_VIEJA = ("motor", "gemini_modelo", "herramientas", "searxng", "buscador")


def _leer(f: Path):
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return None


def _escribir(f: Path, d) -> None:
    tmp = f.with_name(f.name + ".migrando")
    tmp.write_text(json.dumps(d, ensure_ascii=False))
    tmp.replace(f)


def _borrar(p: Path) -> bool:
    if p.is_dir():
        shutil.rmtree(p, ignore_errors=True)
        return True
    if p.exists():
        p.unlink(missing_ok=True)
        return True
    return False


def version(data: Path) -> int:
    f = data / "version"
    try:
        return int(f.read_text().strip())
    except (OSError, ValueError):
        # Sin archivo: una instalación nueva (sin nada) ya está al día; si hay datos, es de antes del 2026-12-14.
        hay = ((data / "config.json").exists() or (data / "charlas").exists() or any(data.glob("libros/*.json"))
               or any(data.glob("voces/*/ref.wav")) or any(data.glob("traducciones/*.json")))
        return 1 if hay else ESQUEMA


def copia_previa(data: Path, hoy: str) -> Path:
    """Copia liviana de lo que sigue en uso. Borra las copias de migraciones anteriores."""
    archivo = data / "archivo"
    for viejo in archivo.glob("pre-migracion-*") if archivo.exists() else []:
        _borrar(viejo)
    dest = archivo / f"pre-migracion-{hoy}"
    for patron in ("config.json", "diccionario.json", "libros/*.json", "traducciones/*.json", "exportes/*/meta.json",
                   "exportes/*/pedido.json", "voces/*/nombre.txt", "voces/*/ref.txt", "voces/*/tonos/*/ref.txt"):
        for f in data.glob(patron):
            d = dest / f.relative_to(data)
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, d)
    # Lo quitado no se guarda ni en la copia: la config va sin las claves viejas (Charlar, Gemini, buscador).
    c = _leer(dest / "config.json")
    if isinstance(c, dict) and any(k in c for k in CONFIG_VIEJA):
        _escribir(dest / "config.json", {k: v for k, v in c.items() if k not in CONFIG_VIEJA})
    return dest


def _paso_quitar_charlar(data: Path, log) -> None:
    """Charlar se quitó el 2026-12-14: se borra lo que era solo de Charlar."""
    if _borrar(data / "charlas"):
        log("Borradas las charlas (data/charlas)")
    alfred = data / "voces" / "alfred" / "ref.wav"
    if alfred.exists() and hashlib.sha1(alfred.read_bytes()).hexdigest() == ALFRED_BASE:
        _borrar(alfred.parent)
        log("Borrada la voz Alfred que instalaba Loqtor")
    for f in ("gemini.clave", "voces-base.json"):
        if _borrar(data / f):
            log(f"Borrado data/{f}")
    for v in (data / "voces").glob("*") if (data / "voces").exists() else []:
        for f in ("personalidad.txt", "herramientas"):
            if _borrar(v / f):
                log(f"Borrado {v.name}/{f} (era de Charlar)")
    _borrar(data / "archivo" / "charlas")
    for p in (data / "archivo").glob("charlas-*") if (data / "archivo").exists() else []:
        _borrar(p)
    for p in (data / "archivo").glob("voz-alfred-*") if (data / "archivo").exists() else []:
        _borrar(p)


def _paso_config(data: Path, log) -> None:
    f = data / "config.json"
    c = _leer(f)
    if c is None:
        if f.exists():
            _borrar(f)
            log("config.json estaba roto: se usa la configuración por defecto")
        return
    cambios = [k for k in CONFIG_VIEJA if k in c]
    for k in cambios:
        c.pop(k)
    voces = sorted(p.name for p in (data / "voces").glob("*") if (p / "ref.wav").exists()) if (data / "voces").exists() else []
    if c.get("voz") and c["voz"] not in voces:
        nueva = "nico" if "nico" in voces else (voces[0] if voces else "")
        log(f"La voz por defecto «{c['voz']}» no existe: ahora es «{nueva or 'ninguna'}»")
        c["voz"] = nueva
        cambios.append("voz")
    if cambios:
        _escribir(f, c)
        log("config.json: " + ", ".join(cambios))


def _paso_libros(data: Path, log, cuenta_frases) -> None:
    """Completa campos que faltan y ajusta posiciones fuera de rango. Un JSON roto se saca de la Biblioteca."""
    for f in (data / "libros").glob("*.json") if (data / "libros").exists() else []:
        d = _leer(f)
        if not isinstance(d, dict) or not str(d.get("texto") or "").strip():
            _borrar(f)
            log(f"Biblioteca: {f.name} estaba roto o vacío, se quitó")
            continue
        antes = dict(d)
        ahora = time.strftime("%Y-%m-%d %H:%M")
        d.setdefault("id", f.stem)
        d["titulo"] = (str(d.get("titulo") or "").strip() or d["texto"][:60])[:200]
        d.setdefault("origen", "texto")
        d.setdefault("creado", d.get("actualizado") or ahora)
        d.setdefault("actualizado", d["creado"])
        if not isinstance(d.get("total"), int) or d["total"] <= 0:
            d["total"] = cuenta_frases(d["texto"])
        try:
            pos = int(d.get("pos") or 0)
        except (TypeError, ValueError):
            pos = 0
        d["pos"] = max(0, min(pos, d["total"]))
        if not isinstance(d.get("ajustes"), dict):
            d.pop("ajustes", None)
        if d.get("original") and not (data / "originales" / f"{d['original']}.pdf").exists():
            d.pop("original")
        if d != antes:
            _escribir(f, d)
            log(f"Biblioteca: «{d['titulo'][:40]}» normalizado")


def _paso_traducciones(data: Path, log) -> None:
    """Las traducciones a medias se reanudan solas al arrancar (desde lo que hay en disco). Acá solo se sacan las
    que no se pueden seguir (JSON roto o sin pedazos) y se recalcula el avance."""
    for f in (data / "traducciones").glob("*.json") if (data / "traducciones").exists() else []:
        d = _leer(f)
        if not isinstance(d, dict) or not isinstance(d.get("pedazos"), list) or not d["pedazos"]:
            _borrar(f)
            log(f"Traducción {f.stem[:8]}: no se podía seguir, se quitó")
            continue
        partes = d.get("partes") if isinstance(d.get("partes"), list) else []
        partes = [str(p) for p in partes][:len(d["pedazos"])]
        cambio = partes != d.get("partes")
        d["partes"] = partes
        for k, v in (("titulo", "Traducción"), ("origen", "texto"), ("guardar", False), ("motor", "mac")):
            if k not in d:
                d[k] = v
                cambio = True
        if d.get("libro_id") and not (data / "libros" / f"{d['libro_id']}.json").exists():
            if d.get("tipo") == "pdf":  # el PDF en español era de un libro que ya no está
                _borrar(f)
                log(f"PDF en español {f.stem[:8]}: su libro ya no está, se quitó")
                continue
            d["libro_id"] = None
            cambio = True
        if cambio:
            _escribir(f, d)
            log(f"Traducción «{str(d['titulo'])[:40]}»: sigue desde {len(partes)} de {len(d['pedazos'])}")
    for f in (data / "pdf_es").glob("*.tmp.pdf") if (data / "pdf_es").exists() else []:
        _borrar(f)
        log(f"Borrado un PDF en español a medio armar ({f.name}); se vuelve a armar al terminar la traducción")


def _paso_exportes(data: Path, log) -> None:
    """Audiolibros: el avance se recalcula con las frases que hay en disco. Los que estaban «generando» siguen
    solos al arrancar. Los que no tienen libro quedan como «Audios sueltos» (sin libro_id)."""
    for d in (data / "exportes").glob("*") if (data / "exportes").exists() else []:
        if not d.is_dir():
            continue
        _borrar(d / "meta.tmp")
        m = _leer(d / "meta.json")
        if not isinstance(m, dict):
            if (d / "completo.mp3").exists():
                m = {"id": d.name, "titulo": "Audio", "estado": "listo", "hechas": 1, "total": 1,
                     "creado": time.strftime("%Y-%m-%d %H:%M")}
                _escribir(d / "meta.json", m)
                log(f"Audio {d.name[:8]}: le faltaba la descripción, queda en Audios sueltos")
            else:
                _borrar(d)
                log(f"Audio {d.name[:8]}: estaba vacío, se borró")
            continue
        antes = dict(m)
        m.setdefault("id", d.name)
        # Sin fecha o sin estado, la cola de audiolibros no puede ordenarlos ni seguirlos.
        m.setdefault("creado", time.strftime("%Y-%m-%d %H:%M", time.localtime((d / "meta.json").stat().st_mtime)))
        m.setdefault("titulo", "Audio")
        if m.get("estado") not in ("generando", "listo", "error", "cancelado"):
            m["estado"] = "listo" if (d / "completo.mp3").exists() else "generando"
        if m.get("estado") == "generando":
            hechas = len(list((d / "f").glob("*.mp3"))) if (d / "f").exists() else 0
            m["hechas"] = min(hechas, m.get("total") or hechas)
            if not (d / "pedido.json").exists() or not (d / "texto.txt").exists():
                m.update(estado="error", error="Faltan datos para seguir: preparalo de nuevo.")
        lid = m.get("libro_id")
        if lid and not (data / "libros" / f"{lid}.json").exists():
            m.pop("libro_id")
        if m != antes:
            _escribir(d / "meta.json", m)
            log(f"Audio «{str(m.get('titulo'))[:40]}»: {m.get('estado')} ({m.get('hechas', 0)} de {m.get('total', 0)})")


def _paso_huellas(data: Path, log) -> None:
    """Esquema 3: cada libro con su PDF original guardado lleva la huella del archivo (sha256 de los bytes): si se
    vuelve a importar el mismo archivo, se reconoce y se abre el que ya está, en vez de duplicarlo."""
    n = 0
    for f in sorted((data / "libros").glob("*.json")) if (data / "libros").exists() else []:
        try:
            d = json.loads(f.read_text())
        except ValueError:
            continue
        orig = data / "originales" / f"{d.get('original')}.pdf"
        if d.get("huella") or not d.get("original") or not orig.exists():
            continue
        d["huella"] = "archivo:" + hashlib.sha256(orig.read_bytes()).hexdigest()
        f.write_text(json.dumps(d, ensure_ascii=False))
        n += 1
    if n:
        log(f"Huella del archivo en {n} {'libro' if n == 1 else 'libros'} (para reconocerlos si se vuelven a importar)")


def migrar(data: Path, tmp: Path | None = None, cuenta_frases=None, log=print) -> list[str]:
    """Lleva data/ al esquema actual. Devuelve lo que hizo (también lo escribe con log)."""
    hecho: list[str] = []

    def anotar(t: str):
        hecho.append(t)
        log("Migración: " + t)

    data.mkdir(parents=True, exist_ok=True)
    v = version(data)
    if v >= ESQUEMA:
        (data / "version").write_text(str(ESQUEMA))
        return hecho
    hoy = time.strftime("%Y-%m-%d")
    copia_previa(data, hoy)
    anotar(f"de la versión {v} de datos a la {ESQUEMA} (copia previa en data/archivo/pre-migracion-{hoy})")
    _paso_quitar_charlar(data, anotar)
    _paso_config(data, anotar)
    _paso_libros(data, anotar, cuenta_frases or (lambda t: max(1, t.count(".") + t.count("\n"))))
    _paso_traducciones(data, anotar)
    _paso_exportes(data, anotar)
    _paso_huellas(data, anotar)
    if tmp and (tmp / "copias").exists():  # copias de seguridad subidas y nunca restauradas
        for f in (tmp / "copias").glob("*"):
            _borrar(f)
    (data / "version").write_text(str(ESQUEMA))
    anotar("listo")
    return hecho
