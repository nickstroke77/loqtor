"""Limpieza del texto de PDF: encabezados y pies repetidos, números de página, guiones, párrafos entre páginas,
notas al pie y texto de figuras. Correr: venv/bin/python tests/test_limpiar_pdf.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import pymupdf  # noqa: E402
import limpiar_pdf  # noqa: E402


def libro() -> bytes:
    d = pymupdf.open()
    cuerpo = [
        ["Capítulo uno", "Era una mañana tranquila en el pue-", "blo. Nadie sabía lo que iba a pasar¹ con el",
         "molino viejo.", "", "Juan salió temprano y caminó hasta la"],
        ["plaza, donde lo esperaba su hermana.", "Hablaron un rato largo."],
        ["Al otro día llovió.", "La tierra olía a pasto mojado."],
        ["Fin de la historia de prueba."],
    ]
    for n, renglones in enumerate(cuerpo, 1):
        pg = d.new_page(width=420, height=600)
        pg.insert_text((40, 30), "El libro de prueba", fontsize=8)  # encabezado repetido
        y = 90
        for r in renglones:
            if not r:
                y += 14
                continue
            if r.startswith("Capítulo"):
                pg.insert_text((40, y), r, fontsize=18)
                y += 30
                continue
            pg.insert_text((40, y), r.replace("¹", ""), fontsize=11)
            if "¹" in r:  # llamada a nota en superíndice
                x = 40 + pymupdf.get_text_length(r.split("¹")[0], fontsize=11)
                pg.insert_text((x, y - 4), "1", fontsize=6)
            y += 14
        if n == 1:
            pg.insert_text((40, 300), "Figura 1: eje x (km)", fontsize=6)  # rótulo de figura
            pg.insert_text((40, 540), "1 El molino era de 1890.", fontsize=8)  # nota al pie
        pg.insert_text((205, 580), str(n), fontsize=9)  # número de página
    return d.tobytes()


def probar():
    titulo, texto, paginas = limpiar_pdf.texto_de_pdf(libro())
    assert paginas == 4
    lineas = texto.split("\n")
    assert "El libro de prueba" not in texto, texto
    assert "Figura" not in texto and "1890" not in texto, texto
    assert "pueblo" in texto and "pue-" not in texto, texto
    assert "pasar con el molino" in texto, texto  # sin la llamada a la nota
    assert "caminó hasta la plaza, donde" in texto, texto  # el párrafo sigue en la otra página
    assert lineas[0] == "Capítulo uno", lineas
    assert not any(l.strip().isdigit() for l in lineas), lineas
    assert "Al otro día llovió. La tierra olía a pasto mojado." in lineas, lineas
    print("limpieza de PDF: ok")


if __name__ == "__main__":
    probar()
