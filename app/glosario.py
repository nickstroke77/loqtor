"""Glosario de traducción de un libro: los nombres y términos que tienen que traducirse siempre igual.

Se arma una vez por libro, antes de traducirlo: se buscan los nombres propios y términos que se repiten (palabras
con mayúscula en medio de la frase) y el modelo de traducción decide cómo va cada uno en castellano. A cada pedazo
que se traduce se le pasan solo las entradas que aparecen en ese pedazo. La persona lo ve y lo corrige en
«Nombres y términos» (menú ⋯ del libro); lo que corrige vale para lo que falta traducir.

Se prueba con tests/test_glosario.py (sin el modelo) y en tests/probar.py (con el modelo).
"""
import re
from collections import Counter

MAX_TERMINOS = 60
# Palabras con mayúscula que no son nombres (inglés, que es de donde más se traduce, y algunas comunes).
_COMUNES = set("""I I'm I'll I've I'd A An The This That These Those There Then Than He She It We You They His Her Its Our
Your Their Him Them My Me Mine But And Or Nor So Yet For If When While Where What Which Who Whom Whose Why How
Oh Ah Yes No Not Now Here Well Mr Mrs Ms Dr Sir Madam Lady Lord Chapter Part Book Page Volume One Two Three Four
Five Six Seven Eight Nine Ten Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March
April May June July August September October November December Is Was Are Were Be Been Do Does Did Has Have Had
Will Would Can Could Should Shall Must Might Let Just All Some Any Every Each Both Either Neither After Before
Again Once Upon At In On Of To From By With Without As Into Through Over Under Up Down Out Off Its Even Still
Perhaps Indeed However Meanwhile Suddenly Finally Yes OK Okay Mom Dad Mother Father God Christmas Sunday
El La Los Las Un Una Y O Pero Que Cuando Donde Como Si No Sí Él Ella Yo Tú Vos Usted Ellos Ellas Nosotros
Capítulo Parte Libro Señor Señora Don Doña""".split())
_PALABRA = r"[A-ZÀ-ÖØ-Þ][\w'’-]*[\w]"
_NOMBRE = re.compile(rf"\b{_PALABRA}(?:\s+(?:of|the|de|del|la|von|van|da|di|le)?\s*{_PALABRA}){{0,3}}\b")
_INICIO = re.compile(r"(^|[.!?…:;\"“”«»—–\n]\s*|^\s*[-—–]\s*)$")


def candidatos(texto: str, maximo: int = MAX_TERMINOS) -> list[str]:
    """Nombres propios y términos que se repiten: palabras (o grupos de hasta 4) con mayúscula que aparecen al menos
    dos veces, al menos una en medio de una frase. Los que solo aparecen al empezar una frase no cuentan (ahí todo va con mayúscula)."""
    medio, total = Counter(), Counter()
    for m in _NOMBRE.finditer(texto):
        t = m.group(0).strip()
        palabras = t.split()
        while palabras and palabras[0] in _COMUNES:  # «The Shire» → «Shire»; «When Frodo» → «Frodo»
            palabras = palabras[1:]
        while palabras and palabras[-1] in ("of", "the", "de", "del", "la"):
            palabras = palabras[:-1]
        if not palabras:
            continue
        t = re.sub(r"['’]s$", "", " ".join(palabras))  # «General's» → «General»
        if t in _COMUNES or len(t) < 2 or t.isupper() and len(t) <= 2:
            continue
        total[t] += 1
        antes = texto[max(0, m.start() - 4):m.start()]
        if not _INICIO.search(antes) or palabras != m.group(0).split():
            medio[t] += 1
    elegidos = [t for t, n in medio.most_common() if n >= 2 or total[t] >= 2]
    # Un nombre que es parte de otro más largo y casi siempre aparece con él («Baggins» en «Bilbo Baggins») queda
    # igual: el modelo lo decide al ver los dos.
    return elegidos[:maximo]


PROMPT = """Vas a traducir un libro al español de Argentina. Antes, decidí cómo se traduce cada nombre o término
de la lista, para usar siempre la misma traducción en todo el libro.
- Nombres de personas: quedan igual (salvo que tengan una traducción muy establecida, como los de los cuentos clásicos).
- Lugares, apodos, títulos y términos inventados con significado: con su traducción establecida si la tienen; si no, igual o traducidos de forma natural.
- Si algo de la lista no es un nombre ni un término importante (una palabra común que estaba con mayúscula), no lo pongas.
Respondé solo con la lista, un término por renglón, así:
original => traducción"""


def interpretar(respuesta: str, pedidos: list[str]) -> list[dict]:
    """De la respuesta del modelo («original => traducción» por renglón) a entradas del glosario."""
    validos = {p.lower(): p for p in pedidos}
    out, vistos = [], set()
    for linea in respuesta.splitlines():
        linea = re.sub(r"^[\s*\-•\d.)]+", "", linea).strip()
        partes = re.split(r"\s*(?:=>|→|->)\s*", linea, maxsplit=1)
        if len(partes) != 2:
            continue
        de, a = (p.strip(" *\"'«»`") for p in partes)
        de = validos.get(de.lower())
        if not de or not a or de in vistos or len(a) > 80:
            continue
        vistos.add(de)
        out.append({"de": de, "a": a})
    return out


def para_pedazo(glosario: list[dict], pedazo: str) -> str:
    """Las instrucciones del glosario para un pedazo: solo las entradas que aparecen en él ("" si ninguna)."""
    usadas = [e for e in glosario if e.get("de") and e.get("a")
              and re.search(r"(?<!\w)" + re.escape(e["de"]) + r"(?!\w)", pedazo)]
    if not usadas:
        return ""
    return ("\nNombres y términos de este libro: traducilos siempre así (respetá también el género y el número):\n"
            + "\n".join(f"- {e['de']} → {e['a']}" for e in usadas))
