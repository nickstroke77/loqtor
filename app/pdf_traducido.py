"""El mismo PDF, con el texto traducido: cada bloque de texto se tapa y en su lugar va la traducción,
con el mismo tamaño de letra (achicándola si no entra). Imágenes, dibujos y diagramación quedan como estaban."""

import re
from pathlib import Path

import pymupdf as fitz


def _texto_bloque(b: dict) -> str:
    out = ""
    for line in b["lines"]:
        t = "".join(s["text"] for s in line["spans"]).strip()
        if not t:
            continue
        if out.endswith("-") and t[:1].islower():
            out = out[:-1] + t  # palabra cortada al final del renglón
        else:
            out += (" " if out else "") + t
    return re.sub(r"\s+", " ", out).strip()


def bloques(origen: Path) -> list[dict]:
    """Los bloques de texto de todas las páginas, en orden, con dónde están y cómo se ven."""
    res = []
    with fitz.open(origen) as doc:
        for n, pg in enumerate(doc):
            for b in pg.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)["blocks"]:
                if b.get("type") != 0:
                    continue
                texto = _texto_bloque(b)
                if not re.search(r"[A-Za-zÀ-ÿ]{2}", texto):
                    continue  # números de página, viñetas sueltas: quedan como están
                spans = [s for l in b["lines"] for s in l["spans"] if s["text"].strip()]
                tam = sorted(s["size"] for s in spans)[len(spans) // 2]
                prin = max(spans, key=lambda s: len(s["text"]))
                res.append({"pag": n, "rect": list(b["bbox"]), "texto": texto, "tam": round(tam, 1),
                            "negrita": bool(prin["flags"] & 16), "cursiva": bool(prin["flags"] & 2),
                            "color": prin["color"], "serif": bool(prin["flags"] & 4)})
    return res


def _espacio(rects: list, i: int, pagina) -> "fitz.Rect":
    """La traducción suele ser más larga: el bloque puede crecer hacia la derecha hasta el borde de su columna
    y hacia abajo hasta el bloque siguiente, sin pisar nada. Si igual no entra, la letra se achica."""
    r = fitz.Rect(rects[i])
    # Borde derecho de la columna: el más ancho de los bloques que empiezan a la misma altura del margen izquierdo.
    derecha = max((o.x1 for o in rects if abs(o.x0 - r.x0) < 6), default=r.x1)
    # Sin pisar bloques que estén a la derecha en los mismos renglones.
    for o in rects:
        if o is not rects[i] and o.x0 >= r.x1 - 1 and o.y0 < r.y1 and o.y1 > r.y0:
            derecha = min(derecha, o.x0 - 4)
    abajo = pagina.y1 - 20
    for o in rects:
        if o is not rects[i] and o.y0 >= r.y1 - 1 and o.x0 < derecha and o.x1 > r.x0:
            abajo = min(abajo, o.y0 - 2)
    return fitz.Rect(r.x0, r.y0, max(r.x1, derecha) + 2, max(r.y1, abajo))


def armar(origen: Path, bloques_: list[dict], traducciones: list[str], salida: Path):
    from html import escape

    with fitz.open(origen) as doc:
        por_pag: dict[int, list] = {}
        for b, t in zip(bloques_, traducciones):
            por_pag.setdefault(b["pag"], []).append((b, t))
        for n, items in por_pag.items():
            pg = doc[n]
            for b, _ in items:
                pg.add_redact_annot(fitz.Rect(b["rect"]))
            pg.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE,
                                text=fitz.PDF_REDACT_TEXT_REMOVE)
            rects = [fitz.Rect(b["rect"]) for b, _ in items]
            for i, (b, t) in enumerate(items):
                r = _espacio(rects, i, pg.rect)
                color = "#%06x" % b["color"]
                css = (f"* {{font-family: {'serif' if b['serif'] else 'sans-serif'}; font-size: {b['tam']}pt; color: {color};"
                       f" font-weight: {'bold' if b['negrita'] else 'normal'}; font-style: {'italic' if b['cursiva'] else 'normal'};"
                       " line-height: 1.15; margin: 0; }")
                pg.insert_htmlbox(r, escape(t), css=css)
        doc.save(salida, garbage=3, deflate=True)
