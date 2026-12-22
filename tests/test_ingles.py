"""Palabras en inglés como suenan. Correr: venv/bin/python tests/test_ingles.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from ingles import ingles  # noqa: E402
from normalizar import normalizar  # noqa: E402

CASOS = [
    ("Estoy online todo el día.", "Estoy onlain todo el día."),
    ("Online y offline.", "Onlain y oflain."),
    ("Mandame un e-mail o un mail.", "Mandame un imeil o un meil."),
    ("Los emails y las apps.", "Los imeils y las aps."),
    ("Dame like, muchos likes.", "Dame laik, muchos laiks."),
    ("Trabajo en home office el weekend.", "Trabajo en jóum ófis el uíkend."),
    ("Tiene wifi y Wi-Fi.", "Tiene uaifai y Uaifai."),
    ("ONLINE", "Onlain"),
    ("La reunión online-gratis", "La reunión onlain-gratis"),
    # palabras que también son españolas o que contienen una inglesa: no se tocan
    ("Real es una palabra; el sale a las once.", "Real es una palabra; el sale a las once."),
    ("Las hojas del mailing.", "Las hojas del mailing."),
    ("La red social", "La red social"),
]


def main():
    mal = 0
    for de, a in CASOS:
        r = ingles(de)
        if r != a:
            mal += 1
            print(f"  MAL: {de!r} → {r!r} (esperaba {a!r})")
    # «OK» no se deletrea como sigla
    r = normalizar(ingles("OK, dale."))
    if r != "Okéi, dale.":
        mal += 1
        print(f"  MAL: 'OK, dale.' → {r!r}")
    print(f"ingles: {len(CASOS) + 1 - mal}/{len(CASOS) + 1} bien")
    sys.exit(1 if mal else 0)


if __name__ == "__main__":
    main()
