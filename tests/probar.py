"""Pruebas de punta a punta de Loqtor, en una instancia aparte (puerto 18096) con un data/ de prueba.
Nunca toca los datos de verdad: copia solo una voz. Correr con scripts/probar.sh (antes de cada commit o reinicio).

Prueba: que la página cargue y su JavaScript compile, leer un texto (audio válido), traer un link, importar un
PDF y un EPUB, traducir una frase, armar un PDF en español de una página, la copia de seguridad, y que después de
reiniciar la precarga funcione y la voz genere (eso habría detectado el error de hilos de MLX).
"""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PUERTO = int(os.environ.get("PROBAR_PUERTO", "18096"))
URL = f"http://127.0.0.1:{PUERTO}"
VOZ = os.environ.get("PROBAR_VOZ", "nico")
fallas: list[str] = []
t_inicio = time.time()


def paso(nombre):
    def deco(fn):
        t0 = time.time()
        try:
            r = fn()
            print(f"  ok   {nombre} ({time.time() - t0:.1f} s){' · ' + r if r else ''}")
        except Exception as e:  # noqa: BLE001
            fallas.append(nombre)
            print(f"  FALLA {nombre}: {e}")
        return fn
    return deco


def pedir(ruta, datos=None, metodo=None, tipo="application/json", espera=120):
    if isinstance(datos, (dict, list)):
        datos = json.dumps(datos).encode()
    r = urllib.request.Request(URL + ruta, data=datos, method=metodo or ("POST" if datos is not None else "GET"))
    if datos is not None:
        r.add_header("Content-Type", tipo)
    with urllib.request.urlopen(r, timeout=espera) as resp:
        return resp.read()


def pedir_json(*a, **kw):
    return json.loads(pedir(*a, **kw))


def multipart(campos: dict) -> tuple[bytes, str]:
    b = "----loqtorprueba"
    out = io.BytesIO()
    for k, v in campos.items():
        out.write(f"--{b}\r\n".encode())
        if isinstance(v, tuple):
            out.write(f'Content-Disposition: form-data; name="{k}"; filename="{v[0]}"\r\n\r\n'.encode() + v[1] + b"\r\n")
        else:
            out.write(f'Content-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    out.write(f"--{b}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={b}"


def duracion(audio: bytes) -> float:
    with tempfile.NamedTemporaryFile(suffix=".m4a") as f:
        f.write(audio)
        f.flush()
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f.name],
                           capture_output=True, text=True)
    return float(r.stdout.strip() or 0)


def esperar(fn, segundos=150):
    fin = time.time() + segundos
    while time.time() < fin:
        r = fn()
        if r:
            return r
        time.sleep(0.5)
    raise TimeoutError(f"no terminó en {segundos} s")


def arrancar(data: Path, tmp: Path, log: Path):
    env = {**os.environ, "LOQTOR_DATA": str(data), "LOQTOR_TMP": str(tmp), "HF_HUB_OFFLINE": "1",
           "PATH": "/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"}
    p = subprocess.Popen([str(RAIZ / "venv/bin/python"), "-m", "uvicorn", "main:app", "--app-dir", str(RAIZ / "app"),
                          "--host", "127.0.0.1", "--port", str(PUERTO)], env=env, cwd=RAIZ,
                         stdout=log.open("a"), stderr=subprocess.STDOUT)

    def listo():
        if p.poll() is not None:
            raise RuntimeError("el servicio de prueba se cerró: ver " + str(log))
        try:
            return pedir_json("/api/opciones", espera=2)
        except OSError:
            return None
    esperar(listo, 90)
    return p


def muestra_pdf() -> bytes:
    import pymupdf
    d = pymupdf.open()
    pg = d.new_page()
    pg.insert_text((72, 90), "The weather is nice today.", fontsize=14)
    pg.insert_text((72, 120), "We are going to the park.", fontsize=11)
    return d.tobytes()


def muestra_epub() -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml", '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        z.writestr("OEBPS/content.opf", '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="2.0"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Libro de prueba</dc:title></metadata><manifest><item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="c1"/></spine></package>')
        z.writestr("OEBPS/c1.xhtml", '<html xmlns="http://www.w3.org/1999/xhtml"><body><h1>Capítulo uno</h1><p>Había una vez un libro de prueba.</p></body></html>')
    return b.getvalue()


def principal():
    raiz_prueba = Path(tempfile.mkdtemp(prefix="loqtor-prueba-"))
    data, tmp, log = raiz_prueba / "data", raiz_prueba / "tmp", raiz_prueba / "servicio.log"
    origen = RAIZ / "data" / "voces" / VOZ
    if not (origen / "ref.wav").exists():
        sys.exit(f"No está la voz «{VOZ}» en data/voces para probar (PROBAR_VOZ=...)")
    shutil.copytree(origen, data / "voces" / VOZ, ignore=shutil.ignore_patterns("tonos"))
    data.mkdir(exist_ok=True)
    # Tono automático apagado: así la prueba no carga Gemma E4B (menos memoria, más rápido).
    (data / "config.json").write_text(json.dumps({"voz": VOZ, "auto": False, "velocidad": 1.0, "rapido": False}))
    print(f"Pruebas en {URL} con datos en {raiz_prueba}")

    @paso("JavaScript de la página compila")
    def _():
        html = (RAIZ / "app" / "index.html").read_text()
        f = raiz_prueba / "pagina.js"
        f.write_text(html.split("<script>")[1].split("</script>")[0])
        r = subprocess.run(["deno", "eval", f"new Function(Deno.readTextFileSync({json.dumps(str(f))}))"],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "deno falló")

    srv = arrancar(data, tmp, log)
    try:
        @paso("la precarga cargó la voz al arrancar")
        def _():
            esperar(lambda: "Modelo voz cargado" in log.read_text(), 60)

        @paso("la página carga")
        def _():
            assert b"Loqtor" in pedir("/")

        @paso("leer un texto corto da audio válido")
        def _():
            d = duracion(pedir("/api/tts", {"texto": "Hola, esto es una prueba corta."}))
            assert d > 0.8, f"dura {d} s"
            return f"{d:.1f} s de audio"

        @paso("arranque inmediato: «Seguir leyendo» con las frases preparadas")
        def _():
            texto = ("Había una vez un pueblo chico al lado de un río.\nTodas las mañanas pasaba un tren de carga.\n"
                     "Los chicos corrían a verlo desde el puente.\nEl maquinista les tocaba la bocina dos veces.\n"
                     "Un día el tren no pasó y nadie supo por qué.\nEsa tarde llegó una carta al almacén del pueblo.\n")

            def primera(sufijo, desde):
                """Lo que hace el lector al tocar «Seguir leyendo»: pide la frase donde quedó y espera el audio."""
                lista = pedir_json("/api/dividir", {"texto": texto + sufijo})
                t0 = time.time()
                tid = pedir_json("/api/trabajos", {"semilla": 0, "desde": desde, "frases": lista[desde:desde + 1]})["id"]
                while pedir_json(f"/api/trabajos/{tid}")["partes"] < 1:
                    if time.time() - t0 > 60:
                        raise TimeoutError("la primera frase no llegó en 60 s")
                    time.sleep(0.05)
                return time.time() - t0

            def libro(sufijo):
                lid = pedir_json("/api/libros", {"titulo": "Arranque " + sufijo, "origen": "texto", "texto": texto + sufijo})["id"]
                pedir(f"/api/libros/{lid}/pos", {"pos": 3}, metodo="PUT")
                return lid

            antes = primera("Fin uno.", 3)
            libro("Fin dos.")
            lid = [b for b in pedir_json("/api/libros") if b["titulo"] == "Arranque Fin dos."][0]["id"]
            r = pedir_json(f"/api/libros/{lid}/preparar", {})
            assert r.get("ok") and r.get("desde") == 3, r
            esperar(lambda: "Preparado «Arranque Fin dos.»" in log.read_text(), 60)
            despues = primera("Fin dos.", 3)
            assert despues < 1.0, f"con la frase preparada tardó {despues:.1f} s"
            return f"primera frase: {antes:.1f} s sin preparar, {despues:.2f} s preparada"

        @paso("traer un link")
        def _():
            cuerpo, tipo = multipart({"url": "https://example.com"})
            r = pedir_json("/api/extraer", cuerpo, tipo=tipo, espera=40)
            assert len(r.get("texto", "")) > 20, r

        pdf = {}

        @paso("importar un PDF")
        def _():
            cuerpo, tipo = multipart({"archivo": ("muestra.pdf", muestra_pdf())})
            r = pedir_json("/api/extraer", cuerpo, tipo=tipo)
            assert "weather" in r["texto"] and r.get("original"), r
            pdf.update(r)

        @paso("lo ya importado se reconoce: no se duplica y sigue donde quedó")
        def _():
            datos = muestra_pdf() + b"\n% otra copia"  # otro archivo que el de la prueba anterior
            cuerpo, tipo = multipart({"archivo": ("copia.pdf", datos)})
            r = pedir_json("/api/extraer", cuerpo, tipo=tipo)
            assert r.get("huella", "").startswith("archivo:") and not r.get("ya_estaba"), r
            lib = pedir_json("/api/libros", {"titulo": r["titulo"], "origen": "pdf", "texto": r["texto"], "original": r["original"], "huella": r["huella"]})
            pedir(f"/api/libros/{lib['id']}/pos", {"pos": 1}, metodo="PUT")
            cuerpo, tipo = multipart({"archivo": ("con otro nombre.pdf", datos)})
            r2 = pedir_json("/api/extraer", cuerpo, tipo=tipo)
            assert r2.get("ya_estaba", {}).get("id") == lib["id"] and r2["ya_estaba"]["pos"] == 1, r2
            # Un link: el mismo (escrito distinto) con el mismo texto se reconoce
            cuerpo, tipo = multipart({"url": "https://example.com/?utm_source=x"})
            l1 = pedir_json("/api/extraer", cuerpo, tipo=tipo, espera=40)
            pedir_json("/api/libros", {"titulo": l1["titulo"], "origen": "link", "texto": l1["texto"], "huella": l1["huella"]})
            cuerpo, tipo = multipart({"url": "https://www.example.com"})
            l2 = pedir_json("/api/extraer", cuerpo, tipo=tipo, espera=40)
            assert l2.get("ya_estaba"), l2
            n = sum(1 for b in pedir_json("/api/libros") if b["titulo"] == lib["titulo"])
            assert n == 1, f"{n} copias del PDF"

        @paso("importar un EPUB")
        def _():
            cuerpo, tipo = multipart({"archivo": ("muestra.epub", muestra_epub())})
            r = pedir_json("/api/extraer", cuerpo, tipo=tipo)
            assert "libro de prueba" in r["texto"].lower(), r

        @paso("traducir una frase")
        def _():
            tid = pedir_json("/api/traducir", {"texto": "Good morning. The train leaves at noon."})["id"]
            r = esperar(lambda: (lambda d: d if d.get("listo") or d.get("error") else None)(pedir_json(f"/api/traducir/{tid}")))
            assert not r.get("error") and "tren" in r.get("texto", "").lower(), r
            return r["texto"]

        @paso("glosario: armarlo, corregirlo y que la traducción lo use")
        def _():
            texto = ("Snow White lived with Grumpy near the Dark Forest. Every day Grumpy went to the mine. "
                     "One day Snow White walked into the Dark Forest alone, and Grumpy looked for her.")
            lid = pedir_json("/api/libros", {"titulo": "Glosario", "origen": "texto", "texto": texto})["id"]
            g = pedir_json(f"/api/libros/{lid}/glosario/armar", b"", espera=180)
            de = {e["de"] for e in g["entradas"]}
            assert {"Snow White", "Grumpy"} <= de, g
            # Una corrección inventada (nadie la traduciría así sola): tiene que aparecer en la traducción.
            pedir(f"/api/libros/{lid}/glosario", [{"de": "Grumpy", "a": "Refunfuñón Mayor"}, {"de": "Snow White", "a": "Blancanieves"}], metodo="PUT")
            tid = pedir_json("/api/traducir", {"texto": texto, "libro": lid})["id"]
            r = esperar(lambda: (lambda d: d if d.get("listo") or d.get("error") else None)(pedir_json(f"/api/traducir/{tid}")))
            assert not r.get("error") and "Refunfuñón Mayor" in r["texto"] and "Blancanieves" in r["texto"], r.get("texto")
            return f"{len(g['entradas'])} términos · " + r["texto"][:70]

        @paso("caché de traducción: lo ya traducido no se vuelve a traducir")
        def _():
            texto = "The old lighthouse keeper climbed the stairs every night. His dog always waited at the door."
            res = []
            for _ in range(2):
                t0 = time.time()
                tid = pedir_json("/api/traducir", {"texto": texto})["id"]
                r = esperar(lambda: (lambda d: d if d.get("listo") or d.get("error") else None)(pedir_json(f"/api/traducir/{tid}")))
                assert not r.get("error"), r
                res.append((time.time() - t0, r["texto"]))
            assert res[0][1] == res[1][1] and res[1][0] < 1.5, res
            return f"{res[0][0]:.1f} s la primera vez, {res[1][0]:.2f} s la segunda"

        @paso("armar un PDF en español de una página")
        def _():
            lib = pedir_json("/api/libros", {"titulo": "Muestra", "origen": "pdf", "texto": pdf["texto"], "original": pdf["original"]})
            tid = pedir_json(f"/api/libros/{lib['id']}/pdf-es", b"")["id"]
            r = esperar(lambda: (lambda d: d if d.get("listo") or d.get("error") else None)(pedir_json(f"/api/traducir/{tid}")))
            assert not r.get("error"), r
            out = pedir(f"/api/libros/{lib['id']}/pdf-es")
            assert out[:4] == b"%PDF", "no es un PDF"

        @paso("copia de seguridad")
        def _():
            z = zipfile.ZipFile(io.BytesIO(pedir("/api/copia")))
            n = z.namelist()
            assert "copia.json" in n and any(x.startswith(f"voces/{VOZ}/") for x in n), n[:10]
    finally:
        srv.terminate()
        srv.wait(20)

    srv = arrancar(data, tmp, log)
    try:
        @paso("después de reiniciar: precarga y la voz genera")
        def _():
            esperar(lambda: log.read_text().count("Modelo voz cargado") >= 2, 60)
            d = duracion(pedir("/api/tts", {"texto": "Segunda prueba, después de reiniciar."}))
            assert d > 0.8, f"dura {d} s"

        @paso("sin errores en el log del servicio de prueba")
        def _():
            t = log.read_text()
            assert "Traceback" not in t and "There is no Stream" not in t, "hay un error: ver " + str(log)
    finally:
        srv.terminate()
        srv.wait(20)

    print(f"Tardó {time.time() - t_inicio:.0f} s.")
    if fallas:
        print(f"FALLARON {len(fallas)}: " + "; ".join(fallas) + f"\nDatos y log de la prueba en {raiz_prueba}")
        sys.exit(1)
    shutil.rmtree(raiz_prueba, ignore_errors=True)
    print("Todo bien.")


if __name__ == "__main__":
    principal()
