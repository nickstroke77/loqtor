"""Texto escrito → texto para decir en voz alta, en español rioplatense.

Números (cardinales, años, decimales con coma, miles con punto), fechas, horas, porcentajes, monedas, unidades,
ordinales, abreviaturas comunes, números romanos (capítulos, siglos, tomos), siglas (se deletrean o se leen) y
links y mails (solo el dominio). Lo que se muestra en pantalla no cambia: esto se aplica solo a lo que se le pasa a
la voz, después del diccionario de pronunciación (que tiene prioridad: una palabra que la persona ya definió ahí
ya no está escrita igual cuando llega acá).

Se prueba con tests/test_normalizar.py.
"""
import re

_UNIDADES = ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once", "doce",
             "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho", "diecinueve", "veinte", "veintiuno",
             "veintidós", "veintitrés", "veinticuatro", "veinticinco", "veintiséis", "veintisiete", "veintiocho",
             "veintinueve"]
_DECENAS = {3: "treinta", 4: "cuarenta", 5: "cincuenta", 6: "sesenta", 7: "setenta", 8: "ochenta", 9: "noventa"}
_CENTENAS = {1: "ciento", 2: "doscientos", 3: "trescientos", 4: "cuatrocientos", 5: "quinientos", 6: "seiscientos",
             7: "setecientos", 8: "ochocientos", 9: "novecientos"}
_MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
          "noviembre", "diciembre"]


def _menor_mil(n: int) -> str:
    if n < 30:
        return _UNIDADES[n]
    if n < 100:
        d, u = divmod(n, 10)
        return _DECENAS[d] + (f" y {_UNIDADES[u]}" if u else "")
    if n == 100:
        return "cien"
    c, r = divmod(n, 100)
    return _CENTENAS[c] + (" " + _menor_mil(r) if r else "")


def _apocope(t: str) -> str:
    """«uno» → «un» delante de mil, millones o un sustantivo masculino («veintiún mil», «un libro»)."""
    if t.endswith("veintiuno"):
        return t[:-9] + "veintiún"
    if t.endswith("uno"):
        return t[:-3] + "un"
    return t


def cardinal(n: int) -> str:
    if n < 0:
        return "menos " + cardinal(-n)
    if n < 1000:
        return _menor_mil(n)
    if n < 1_000_000:
        m, r = divmod(n, 1000)
        txt = "mil" if m == 1 else _apocope(_menor_mil(m)) + " mil"
        return txt + (" " + _menor_mil(r) if r else "")
    if n < 1_000_000_000_000:
        m, r = divmod(n, 1_000_000)
        txt = "un millón" if m == 1 else _apocope(cardinal(m)) + " millones"
        return txt + (" " + cardinal(r) if r else "")
    return " ".join(_UNIDADES[int(d)] for d in str(n))  # números enormes: dígito por dígito


# Palabras que no son sustantivos: delante de ellas el número va entero («veintiuno de diciembre», «uno y dos»).
_NO_SUSTANTIVO = {"de", "del", "y", "e", "o", "u", "a", "al", "en", "por", "para", "con", "sin", "que", "entre",
                  "hasta", "desde", "sobre", "contra", "según", "es", "son", "fue", "más", "menos"}


def _con_genero(n: int, siguiente: str) -> str:
    """Delante de una palabra: «un libro», «una casa», «veintiún años», «doscientas personas»."""
    t = cardinal(n)
    s = siguiente.lower()
    if not re.match(r"[a-záéíóúñ]", s) or s in _NO_SUSTANTIVO:
        return t  # «el 21 de diciembre», «21 y 22»: «veintiuno», sin acortar
    fem = bool(re.match(r"[a-záéíóúñ]+as?\b", s)) and not re.match(
        r"(d[ií]as?|mapas?|problemas?|temas?|programas?|sistemas?|idiomas?|planetas?|climas?|poemas?)\b", s)
    if fem:
        t = t.replace("ientos", "ientas")
        return t[:-3] + "una" if t.endswith("uno") else t.replace("ún mil", "una mil").replace("un mil", "una mil")
    return _apocope(t)


_ORD = {1: "primero", 2: "segundo", 3: "tercero", 4: "cuarto", 5: "quinto", 6: "sexto", 7: "séptimo", 8: "octavo",
        9: "noveno", 10: "décimo", 20: "vigésimo", 30: "trigésimo", 40: "cuadragésimo", 50: "quincuagésimo",
        60: "sexagésimo", 70: "septuagésimo", 80: "octogésimo", 90: "nonagésimo", 100: "centésimo"}


def ordinal(n: int, fem: bool = False) -> str:
    if n in _ORD:
        t = _ORD[n]
    elif 10 < n < 20:
        t = "décimo " + _ORD[n - 10]
    elif 20 < n < 100:
        t = _ORD[n // 10 * 10] + " " + _ORD[n % 10]
    else:
        return cardinal(n)
    return " ".join(p[:-1] + "a" for p in t.split()) if fem else t


_ROMANO = re.compile(r"^M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$")


def romano(r: str) -> int | None:
    if not r or not _ROMANO.match(r):
        return None
    v = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    for a, b in zip(r, r[1:] + " "):
        total += -v[a] if b != " " and v[a] < v[b] else v[a]
    return total


def _decimal(entero: str, dec: str) -> str:
    e = cardinal(int(entero.replace(".", "")))
    d = dec.rstrip()
    if len(d) <= 2 and not d.startswith("0"):
        return f"{e} coma {cardinal(int(d))}"
    return f"{e} coma " + " ".join(_UNIDADES[int(c)] for c in d)


ABREVIATURAS = {
    "Dr.": "doctor", "Dra.": "doctora", "Dres.": "doctores", "Sr.": "señor", "Sra.": "señora", "Srta.": "señorita",
    "Sres.": "señores", "Lic.": "licenciado", "Ing.": "ingeniero", "Prof.": "profesor", "Profa.": "profesora",
    "Av.": "avenida", "Avda.": "avenida", "Ud.": "usted", "Uds.": "ustedes", "Vd.": "usted", "etc.": "etcétera",
    "p. ej.": "por ejemplo", "p.ej.": "por ejemplo", "pág.": "página", "págs.": "páginas", "pp.": "páginas",
    "n.º": "número", "nº": "número", "Nº": "número", "N.º": "número", "núm.": "número", "aprox.": "aproximadamente",
    "tel.": "teléfono", "cap.": "capítulo", "vol.": "volumen", "ej.": "ejemplo", "admin.": "administración",
    "Gral.": "general", "Cnel.": "coronel", "Pte.": "presidente", "Dto.": "departamento", "dpto.": "departamento",
    "S.A.": "ese a", "S.R.L.": "ese erre ele", "a.C.": "antes de Cristo", "d.C.": "después de Cristo",
    "EE.UU.": "Estados Unidos", "EEUU": "Estados Unidos", "Bs. As.": "Buenos Aires", "q.e.p.d.": "que en paz descanse",
}
# Abreviaturas que no cortan la frase al dividir el texto (se usa también en main.frases).
NO_CORTAN = tuple(k for k in ABREVIATURAS if k.endswith("."))

_LETRAS = {"A": "a", "B": "be", "C": "ce", "D": "de", "E": "e", "F": "efe", "G": "ge", "H": "hache", "I": "i",
           "J": "jota", "K": "ka", "L": "ele", "M": "eme", "N": "ene", "Ñ": "eñe", "O": "o", "P": "pe", "Q": "cu",
           "R": "erre", "S": "ese", "T": "te", "U": "u", "V": "ve", "W": "doble ve", "X": "equis", "Y": "i griega",
           "Z": "zeta"}
# Siglas que se leen como palabra.
SE_LEEN = {"ONU", "OTAN", "UNESCO", "UNICEF", "NASA", "FIFA", "OVNI", "PYME", "PYMES", "SIDA", "IVA", "AFIP", "ANSES",
           "CABA", "UBA", "UNAM", "INDEC", "CONICET", "INTA", "INTI", "ARBA", "MERCOSUR", "OPEP", "UEFA", "RAE",
           "ARSAT", "ENACOM", "ENARGAS", "PAMI", "SUBE", "OMS", "COVID", "LED", "PIN", "ONG", "FMI"}
SE_LEEN -= {"ONG", "FMI", "OMS"}  # estas se deletrean
_PALABRA_ESP = re.compile(r"^(?:[BCDFGHJKLMNPQRSTVWXYZ]?[LR]?[AEIOUÁÉÍÓÚ][NSRLDZ]?)+$")


def _sigla(s: str) -> str:
    if s in SE_LEEN:
        return s.capitalize()
    if len(s) >= 4 and _PALABRA_ESP.match(s):
        return s.capitalize()  # pronunciable: se lee
    return " ".join(_LETRAS.get(c, c) for c in s)


def _dominio(url: str) -> str:
    host = re.sub(r"^(https?://)?(www\.)?", "", url.lower()).split("/")[0].split("?")[0].split(":")[0]
    return " punto ".join(p for p in host.split(".") if p)


_UNIDAD = {"km/h": ("kilómetro por hora", "kilómetros por hora"), "km": ("kilómetro", "kilómetros"),
           "kg": ("kilo", "kilos"), "mm": ("milímetro", "milímetros"), "cm": ("centímetro", "centímetros"),
           "m²": ("metro cuadrado", "metros cuadrados"), "m2": ("metro cuadrado", "metros cuadrados"),
           "m³": ("metro cúbico", "metros cúbicos"), "km²": ("kilómetro cuadrado", "kilómetros cuadrados"),
           "ha": ("hectárea", "hectáreas"), "m": ("metro", "metros"), "g": ("gramo", "gramos"),
           "mg": ("miligramo", "miligramos"), "l": ("litro", "litros"), "ml": ("mililitro", "mililitros"),
           "°C": ("grado", "grados"), "ºC": ("grado", "grados"), "°": ("grado", "grados"), "GB": ("gigabáit", "gigabáits"),
           "MB": ("megabáit", "megabáits"), "TB": ("terabáit", "terabáits"), "kW": ("kilovatio", "kilovatios"),
           "kWh": ("kilovatio hora", "kilovatios hora"), "min": ("minuto", "minutos"), "seg": ("segundo", "segundos"),
           "hs": ("hora", "horas"), "h": ("hora", "horas")}
_FEM_UNIDAD = {"ha"}

_NUM = r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?"


def _a_numero(t: str) -> str:
    """«1.500» → «mil quinientos», «3,5» → «tres coma cinco»."""
    if "," in t:
        e, d = t.split(",", 1)
        return _decimal(e, d)
    return cardinal(int(t.replace(".", "")))


def _cantidad(t: str, sing: str, plur: str, fem: bool = False) -> str:
    if "," not in t and int(t.replace(".", "")) == 1:
        return ("una " if fem else "un ") + sing
    n = _a_numero(t)
    if n.endswith("uno") and "coma" not in n:
        n = n[:-3] + "una" if fem else _apocope(n)
    return f"{n} {plur}"


def normalizar(texto: str) -> str:
    t = texto
    # Links y mails: solo el dominio.
    t = re.sub(r"\b[\w.+-]+@([\w-]+(?:\.[\w-]+)+)\b", lambda m: "un mail de " + _dominio(m.group(1)), t)
    t = re.sub(r"\b(?:https?://|www\.)[^\s<>()«»\"]+[^\s<>()«»\".,;:!?]", lambda m: "un link a " + _dominio(m.group(0)), t)
    # Abreviaturas (las más largas primero).
    for k in sorted(ABREVIATURAS, key=len, reverse=True):
        t = re.sub(r"(?<![\w.])" + re.escape(k) + (r"(?!\w)" if k[-1].isalpha() else ""), ABREVIATURAS[k], t)
    # Fechas: 14/12/2026, 14-12-2026, 1/1/26.
    def fecha(m):
        d, me, a = int(m.group(1)), int(m.group(2)), m.group(3)
        if not (1 <= d <= 31 and 1 <= me <= 12):
            return m.group(0)
        dia = "primero" if d == 1 else cardinal(d)
        if a:
            an = int(a)
            an = an + 2000 if len(a) == 2 and an < 50 else an + 1900 if len(a) == 2 else an
            return f"{dia} de {_MESES[me - 1]} de {cardinal(an)}"
        return f"{dia} de {_MESES[me - 1]}"
    t = re.sub(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](\d{4}|\d{2}))?\b(?![/-]\d)", fecha, t)
    t = re.sub(r"\b1 de (" + "|".join(_MESES) + r")\b", r"primero de \1", t, flags=re.I)
    # Horas: 14:30, 9:05 hs, 14 h.
    def hora(m):
        h, mi = int(m.group(1)), int(m.group(2))
        if h > 24 or mi > 59:
            return m.group(0)
        if mi == 0:
            return cardinal(h) + (" horas" if h != 1 else " hora")
        return cardinal(h) + " y " + ("cuarto" if mi == 15 and not m.group(3) else "media" if mi == 30 and not m.group(3) else cardinal(mi))
    t = re.sub(r"\b(\d{1,2}):(\d{2})(\s*(?:h|hs|horas)\b)?", hora, t)
    # Monedas: $1.500, US$ 20, USD 20, u$s 20, € 5, 5 €, 20 dólares ya escrito queda igual.
    t = re.sub(r"(?:US\$|U\$S|u\$s|USD|U\$D)\s?(" + _NUM + r")", lambda m: _cantidad(m.group(1), "dólar", "dólares"), t)
    t = re.sub(r"(?:€|EUR)\s?(" + _NUM + r")|(" + _NUM + r")\s?€", lambda m: _cantidad(m.group(1) or m.group(2), "euro", "euros"), t)
    t = re.sub(r"\$\s?(" + _NUM + r")", lambda m: _cantidad(m.group(1), "peso", "pesos"), t)
    # Porcentajes.
    t = re.sub(r"(" + _NUM + r")\s?%", lambda m: _a_numero(m.group(1)) + " por ciento", t)
    # Ordinales: 1.º, 2.ª, 3º, 21.ª
    t = re.sub(r"\b([13])er\b", lambda m: "primer" if m.group(1) == "1" else "tercer", t)
    t = re.sub(r"\b(\d{1,3})\.?([ºª])", lambda m: ordinal(int(m.group(1)), m.group(2) == "ª"), t)
    # Unidades después de un número.
    unidades = sorted(_UNIDAD, key=len, reverse=True)
    t = re.sub(r"(" + _NUM + r")\s?(" + "|".join(re.escape(u) for u in unidades) + r")(?![\wáéíóú²³])",
               lambda m: _cantidad(m.group(1), *_UNIDAD[m.group(2)], fem=m.group(2) in _FEM_UNIDAD), t)
    # Romanos: siglos, capítulos, tomos… y un renglón que es solo un número romano.
    t = re.sub(r"\b(siglos?|cap[ií]tulos?|tomos?|partes?|libros?|actos?|vol[uú]menes|volumen|t[ií]tulos?|escenas?|cantos?)\s+([IVXLCDM]+)\b",
               lambda m: m.group(1) + " " + (cardinal(romano(m.group(2))) if romano(m.group(2)) else m.group(2)), t, flags=re.I)
    t = re.sub(r"(?m)^\s*([IVXLCDM]{1,7})\.?\s*$", lambda m: cardinal(romano(m.group(1))) if romano(m.group(1)) else m.group(0), t)
    # Siglas (2 a 6 mayúsculas). Un texto todo en mayúsculas (títulos gritados) no se deletrea.
    if not re.search(r"(?:\b[A-ZÁÉÍÓÚÑ]{2,}\b\W+){4}", t):
        t = re.sub(r"\b([A-ZÑ]{2,6})s?\b", lambda m: _sigla(m.group(1)) if m.group(1) not in ("II", "III") else m.group(0), t)
    # Números sueltos: negativos, decimales, miles con punto, y «1 casa» → «una casa».
    t = re.sub(r"(?<![\w,.])-(\d+(?:,\d+)?)\b", lambda m: "menos " + _a_numero(m.group(1)), t)
    t = re.sub(r"\b(\d{1,3}(?:\.\d{3})+|\d+),(\d+)\b", lambda m: _decimal(m.group(1), m.group(2)), t)
    t = re.sub(r"\b(\d+)\.(\d{1,2})\b(?!\.\d)", lambda m: _decimal(m.group(1), m.group(2)), t)  # 3.5 (en textos en inglés)
    t = re.sub(r"\b(\d{1,3}(?:\.\d{3})+|\d+)\b(\s+)([A-Za-záéíóúñÁÉÍÓÚÑ]+)?",
               lambda m: (_con_genero(int(m.group(1).replace(".", "")), m.group(3) or "") if m.group(3) else
                          cardinal(int(m.group(1).replace(".", "")))) + m.group(2) + (m.group(3) or ""), t)
    t = re.sub(r"\b(\d{1,3}(?:\.\d{3})+|\d+)\b", lambda m: cardinal(int(m.group(1).replace(".", ""))), t)
    return re.sub(r"[ \t]{2,}", " ", t)
