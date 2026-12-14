"""Migración de datos con una «Mac vieja» de ejemplo (como la mini antes del 2026-12-14, con cosas a medias).
Correr: venv/bin/python tests/test_migrar.py"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import migrar  # noqa: E402

# La grabación real de Alfred no está en el repo: se usa una falsa y se le avisa a migrar.py su sha1.
ALFRED_WAV = b"RIFF-alfred-de-prueba"
migrar.ALFRED_BASE = __import__("hashlib").sha1(ALFRED_WAV).hexdigest()


def j(f: Path, d):
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(d))


def mac_vieja(data: Path):
    """Arma un data/ como el de una Mac con la versión de antes."""
    j(data / "config.json", {"voz": "alfred", "auto": True, "motor": "gemini", "gemini_modelo": "x", "velocidad": 1.0})
    (data / "gemini.clave").write_text("CLAVE-FALSA")
    j(data / "voces-base.json", ["alfred"])
    # Alfred base (si no está la grabación real en el repo, la prueba de Alfred se saltea)
    for v, wav in (("nico", b"RIFFnico"), ("alfred", ALFRED_WAV), ("alfred-mio", ALFRED_WAV)):
        d = data / "voces" / v
        d.mkdir(parents=True)
        (d / "ref.txt").write_text("hola")
        (d / "ref.wav").write_bytes(wav)
    (data / "voces" / "nico" / "personalidad.txt").write_text("Sos Nico")
    (data / "voces" / "nico" / "herramientas").write_text("dolar\n")
    j(data / "charlas" / "nico.json", {"mensajes": [{"rol": "yo", "texto": "hola"}]})
    (data / "charlas" / "audios").mkdir(parents=True)
    (data / "charlas" / "audios" / "a.m4a").write_bytes(b"x")
    # Biblioteca: uno bien, uno con posición fuera de rango y campos que faltan, uno roto
    j(data / "libros" / ("1" * 32 + ".json"), {"id": "1" * 32, "titulo": "Bien", "texto": "Uno. Dos.", "pos": 1, "total": 2,
                                               "creado": "2026-12-01 10:00", "actualizado": "2026-12-01 10:00", "origen": "texto"})
    j(data / "libros" / ("2" * 32 + ".json"), {"id": "2" * 32, "texto": "Uno. Dos. Tres.", "pos": 99, "original": "f" * 40})
    (data / "libros" / ("3" * 32 + ".json")).write_text("{roto")
    # Un PDF importado antes de las huellas, con su original guardado
    (data / "originales").mkdir(parents=True)
    (data / "originales" / ("e" * 40 + ".pdf")).write_bytes(b"%PDF-original")
    j(data / "libros" / ("7" * 32 + ".json"), {"id": "7" * 32, "titulo": "PDF", "texto": "Uno.", "pos": 0, "total": 1,
                                               "origen": "pdf", "original": "e" * 40})
    # Traducciones: una a medias, una rota, un PDF en español de un libro que ya no está
    j(data / "traducciones" / ("4" * 32 + ".json"), {"pedazos": ["a", "b", "c"], "partes": ["A"], "titulo": "Libro",
                                                     "origen": "texto", "guardar": True, "motor": "google"})
    (data / "traducciones" / ("5" * 32 + ".json")).write_text("nada")
    j(data / "traducciones" / ("6" * 32 + ".json"), {"pedazos": ["a"], "partes": [], "libro_id": "9" * 32, "tipo": "pdf"})
    (data / "pdf_es").mkdir(parents=True)
    (data / "pdf_es" / ("1" * 32 + ".tmp.pdf")).write_bytes(b"%PDF")
    # Audiolibros: uno generando con 2 frases en disco, uno sin meta pero con MP3, uno vacío, uno de un libro borrado
    e = data / "exportes"
    a = e / ("a" * 32); (a / "f").mkdir(parents=True)
    for k in range(2):
        (a / "f" / f"{k:05d}.mp3").write_bytes(b"x")
    j(a / "meta.json", {"estado": "generando", "hechas": 0, "total": 10, "libro_id": "1" * 32})  # sin fecha ni título
    j(a / "pedido.json", {}); (a / "texto.txt").write_text("x")
    (a / "meta.tmp").write_text("x")
    b = e / ("b" * 32); b.mkdir(); (b / "completo.mp3").write_bytes(b"x")
    (e / ("c" * 32)).mkdir()
    d = e / ("d" * 32); d.mkdir(); (d / "completo.mp3").write_bytes(b"x")
    j(d / "meta.json", {"titulo": "Suelto", "estado": "listo", "hechas": 1, "total": 1, "libro_id": "8" * 32})
    # Restos de una migración vieja y de Charlar archivado
    (data / "archivo" / "pre-migracion-2026-01-01").mkdir(parents=True)
    (data / "archivo" / "charlas-2026-12-14").mkdir(parents=True)


def probar():
    with tempfile.TemporaryDirectory() as t:
        data, tmp = Path(t) / "data", Path(t) / "tmp"
        mac_vieja(data)
        (tmp / "copias").mkdir(parents=True); (tmp / "copias" / "x.zip").write_bytes(b"x")
        assert migrar.version(data) == 1
        log = migrar.migrar(data, tmp, log=lambda _: None)
        assert log and log[-1] == "listo", log
        assert migrar.version(data) == migrar.ESQUEMA
        # Lo quitado, borrado
        assert not (data / "charlas").exists() and not (data / "gemini.clave").exists()
        assert not (data / "voces-base.json").exists()
        assert not (data / "voces" / "nico" / "personalidad.txt").exists()
        assert not (data / "voces" / "nico" / "herramientas").exists()
        assert not (data / "archivo" / "charlas-2026-12-14").exists()
        assert not (data / "voces" / "alfred").exists()
        assert (data / "voces" / "alfred-mio" / "ref.wav").exists()  # una voz del usuario con otro nombre no se toca
        c = json.loads((data / "config.json").read_text())
        assert "motor" not in c and "gemini_modelo" not in c
        assert c["voz"] == "nico", c
        # Copia previa: solo la última, sin lo quitado
        pre = list((data / "archivo").glob("pre-migracion-*"))
        assert len(pre) == 1 and (pre[0] / "config.json").exists() and not (pre[0] / "charlas").exists()
        assert "motor" not in json.loads((pre[0] / "config.json").read_text())  # lo quitado, ni en la copia
        # Biblioteca
        l2 = json.loads((data / "libros" / ("2" * 32 + ".json")).read_text())
        assert l2["pos"] == l2["total"] and l2["titulo"] and "creado" in l2 and "original" not in l2
        assert not (data / "libros" / ("3" * 32 + ".json")).exists()
        l7 = json.loads((data / "libros" / ("7" * 32 + ".json")).read_text())
        assert l7["huella"] == "archivo:" + hashlib.sha256(b"%PDF-original").hexdigest(), l7
        # Traducciones
        t4 = json.loads((data / "traducciones" / ("4" * 32 + ".json")).read_text())
        assert t4["partes"] == ["A"]
        assert not (data / "traducciones" / ("5" * 32 + ".json")).exists()
        assert not (data / "traducciones" / ("6" * 32 + ".json")).exists()
        assert not list((data / "pdf_es").glob("*.tmp.pdf"))
        # Audiolibros
        ma = json.loads((data / "exportes" / ("a" * 32) / "meta.json").read_text())
        assert ma["hechas"] == 2 and ma["estado"] == "generando" and ma["creado"] and ma["titulo"] and not (data / "exportes" / ("a" * 32) / "meta.tmp").exists()
        assert json.loads((data / "exportes" / ("b" * 32) / "meta.json").read_text())["estado"] == "listo"
        assert not (data / "exportes" / ("c" * 32)).exists()
        assert "libro_id" not in json.loads((data / "exportes" / ("d" * 32) / "meta.json").read_text())
        assert not list((tmp / "copias").iterdir())
        # Idempotente: otra vez no hace nada
        assert migrar.migrar(data, tmp, log=lambda _: None) == []
        # De la versión 2 (la de la Mac mini hoy) a la 3: solo agrega las huellas, sin borrar nada
        (data / "version").write_text("2")
        l7.pop("huella"); j(data / "libros" / ("7" * 32 + ".json"), l7)
        log = migrar.migrar(data, tmp, log=lambda _: None)
        assert any("Huella" in x for x in log) and json.loads((data / "libros" / ("7" * 32 + ".json")).read_text())["huella"], log
    # Instalación nueva: no migra
    with tempfile.TemporaryDirectory() as t:
        assert migrar.migrar(Path(t) / "data", log=lambda _: None) == []
    print("migración: ok")


if __name__ == "__main__":
    probar()
