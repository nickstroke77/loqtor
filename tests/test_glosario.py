"""Glosario de traducción (sin el modelo): candidatos, lectura de la respuesta y lo que va en cada pedazo.
Correr: venv/bin/python tests/test_glosario.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import glosario  # noqa: E402

TEXTO = """Chapter One
The hobbit lived in the Shire. Bilbo Baggins was a rich hobbit, and everybody in the Shire knew him.
One morning Gandalf came to Bag End. "Good morning," said Bilbo Baggins. Gandalf smiled.
Then Gandalf talked about the Lonely Mountain and the dragon. Bilbo had never seen the Lonely Mountain.
When the dwarves arrived at Bag End, Bilbo was not ready. The Shire was quiet that night.
Monday came. He said: Well, that is all. I think Gandalf knew it."""


def probar():
    c = glosario.candidatos(TEXTO)
    for t in ("Shire", "Bilbo Baggins", "Gandalf", "Bag End", "Lonely Mountain"):
        assert t in c, (t, c)
    for t in ("The", "Chapter One", "Monday", "Well", "I", "One", "When", "Then", "Good"):
        assert t not in c, (t, c)

    r = "Aquí va:\n- Shire => la Comarca\n* Gandalf → Gandalf\nBag End -> Bolsón Cerrado\nInventado => Nada\nsin flecha"
    e = glosario.interpretar(r, ["Shire", "Gandalf", "Bag End"])
    assert e == [{"de": "Shire", "a": "la Comarca"}, {"de": "Gandalf", "a": "Gandalf"}, {"de": "Bag End", "a": "Bolsón Cerrado"}], e

    p = glosario.para_pedazo(e, "They walked to Bag End.")
    assert "Bag End → Bolsón Cerrado" in p and "Shire" not in p, p
    assert glosario.para_pedazo(e, "Nothing here.") == ""
    assert glosario.para_pedazo(e, "Shirebrook is not the place.") == ""  # palabra entera
    print(f"glosario: ok ({len(c)} candidatos)")


if __name__ == "__main__":
    probar()
