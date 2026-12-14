"""Texto de un PDF listo para leer en voz alta.

Con la posición y el tamaño de cada renglón (PyMuPDF) se saca lo que no se lee:
- encabezados y pies que se repiten en las páginas (el título del libro, el capítulo) y los números de página;
- notas al pie (renglones de letra más chica al pie de la página) y las llamadas a notas (números en superíndice);
- texto de figuras muy chico (rótulos de gráficos, ejes).
Y se arma el texto: une palabras cortadas con guion al final del renglón, une los renglones de un mismo párrafo
(también cuando el párrafo sigue en la página siguiente) y separa los párrafos con un salto de línea.

Se prueba con tests/test_limpiar_pdf.py.
"""
import re
from collections import Counter

import pymupdf

MARGEN = 0.09  # parte de arriba y de abajo de la página donde van encabezados y pies
FIN_FRASE = re.compile(r"[.?!…:»”\"')\]]$")
NUM_PAGINA = re.compile(r"^(p[áa]g(ina)?\.?\s*)?[\divxlcdm]{1,6}(\s*(/|de|of)\s*\d+)?$", re.I)


def _clave(t: str) -> str:
    """Para comparar encabezados entre páginas: sin números (cambian de página en página) ni espacios."""
    return re.sub(r"[\d\s]+", "", t.lower())


def _renglones(doc) -> list[list[dict]]:
    paginas = []
    for pg in doc:
        alto = pg.rect.height or 1
        lineas = []
        for b in pg.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
            if b.get("type") != 0:
                continue
            for n, l in enumerate(b["lines"]):
                spans = [s for s in l["spans"] if s["text"].strip()]
                if not spans:
                    continue
                tam = max(s["size"] for s in spans)
                # Llamadas a notas: números chicos en superíndice dentro del renglón (flag 1 = superíndice).
                texto = "".join(s["text"] for s in l["spans"]
                                if not ((s["flags"] & 1 or s["size"] < tam * 0.75) and re.fullmatch(r"\s*[\d*†]+\s*", s["text"])))
                texto = re.sub(r"\s+", " ", texto).strip()
                if not texto:
                    continue
                y0, y1 = l["bbox"][1], l["bbox"][3]
                lineas.append({"t": texto, "tam": round(sum(s["size"] for s in spans) / len(spans), 1),
                               "y0": y0 / alto, "y1": y1 / alto, "bloque": id(b), "primera": n == 0})
        paginas.append(lineas)
    return paginas


def limpiar(doc) -> str:
    paginas = _renglones(doc)
    todos = [l for p in paginas for l in p]
    if not todos:
        return ""
    # Tamaño de letra del cuerpo: el más común, pesado por largo de texto.
    cuerpo = Counter()
    for l in todos:
        cuerpo[l["tam"]] += len(l["t"])
    tam_cuerpo = cuerpo.most_common(1)[0][0]
    n_pag = len(paginas)
    # Encabezados y pies repetidos: el mismo texto (sin números) arriba o abajo en varias páginas.
    bordes = Counter(_clave(l["t"]) for p in paginas for l in p if (l["y1"] < MARGEN or l["y0"] > 1 - MARGEN) and _clave(l["t"]))
    repetidos = {k for k, c in bordes.items() if c >= max(3, n_pag * 0.3)} if n_pag >= 3 else set()

    parrafos: list[str] = []
    actual = ""
    ultimo_bloque = None
    titulo_antes = False
    for p in paginas:
        for l in p:
            en_borde = l["y1"] < MARGEN or l["y0"] > 1 - MARGEN
            t = l["t"]
            if en_borde and (NUM_PAGINA.match(t) or _clave(t) in repetidos):
                continue
            if l["tam"] < tam_cuerpo * 0.7:
                continue  # rótulos de figuras, texto muy chico
            # Notas al pie: letra más chica en la parte de abajo de la página.
            if l["tam"] < tam_cuerpo * 0.9 and l["y0"] > 0.6:
                continue
            nuevo_par = l["bloque"] != ultimo_bloque and l["primera"]
            ultimo_bloque = l["bloque"]
            titulo = l["tam"] > tam_cuerpo * 1.15  # títulos: letra más grande, van solos
            if actual and (titulo or titulo_antes or (nuevo_par and FIN_FRASE.search(actual) and not t[:1].islower())):
                if not (titulo and titulo_antes and not nuevo_par):  # un título en dos renglones sigue junto
                    parrafos.append(actual)
                    actual = ""
            titulo_antes = titulo
            if not actual:
                actual = t
            elif re.search(r"[A-Za-zÀ-ÿ]-$", actual) and t[:1].islower():
                actual = actual[:-1] + t  # palabra cortada con guion al final del renglón
            else:
                actual += " " + t
    if actual:
        parrafos.append(actual)
    return "\n".join(re.sub(r"\s+([,.;:?!])", r"\1", re.sub(r"\s{2,}", " ", x)).strip() for x in parrafos if x.strip())


def texto_de_pdf(datos: bytes) -> tuple[str, str, int]:
    """(título, texto limpio, páginas)."""
    with pymupdf.open(stream=datos, filetype="pdf") as doc:
        titulo = (doc.metadata or {}).get("title") or ""
        return titulo.strip(), limpiar(doc), len(doc)
