"""Normalización para leer en voz alta. Correr: venv/bin/python tests/test_normalizar.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from normalizar import normalizar, cardinal  # noqa: E402

CASOS = [
    # cardinales y años
    ("Tengo 3 perros.", "Tengo tres perros."),
    ("Nació en 1990.", "Nació en mil novecientos noventa."),
    ("Estamos en 2026.", "Estamos en dos mil veintiséis."),
    ("Son 1.500 personas.", "Son mil quinientas personas."),
    ("Viven 2.345.678 habitantes.", "Viven dos millones trescientos cuarenta y cinco mil seiscientos setenta y ocho habitantes."),
    ("Hay 21 casas y 1 auto.", "Hay veintiuna casas y un auto."),
    ("Pasaron 31 días.", "Pasaron treinta y un días."),
    ("Mide 3,5 metros.", "Mide tres coma cinco metros."),
    ("Hace -5 grados afuera.", "Hace menos cinco grados afuera."),
    ("El número 100.", "El número cien."),
    ("Ganó 101 premios.", "Ganó ciento un premios."),
    # fechas y horas
    ("Fue el 14/12/2026.", "Fue el catorce de diciembre de dos mil veintiséis."),
    ("El 1 de enero llueve.", "El primero de enero llueve."),
    ("Vence el 9/7.", "Vence el nueve de julio."),
    ("Nació el 21 de diciembre.", "Nació el veintiuno de diciembre."),
    ("Llegaron 31 de los 40.", "Llegaron treinta y uno de los cuarenta."),
    ("Fue el 21/12.", "Fue el veintiuno de diciembre."),
    ("Llego a las 14:30.", "Llego a las catorce y media."),
    ("Abre a las 9:05 hs.", "Abre a las nueve y cinco."),
    ("Empieza a las 20:00.", "Empieza a las veinte horas."),
    # porcentajes y monedas
    ("Subió un 25%.", "Subió un veinticinco por ciento."),
    ("Bajó 3,5 %.", "Bajó tres coma cinco por ciento."),
    ("Cuesta $1.500.", "Cuesta mil quinientos pesos."),
    ("Sale US$ 20.", "Sale veinte dólares."),
    ("Vale 1 €.", "Vale un euro."),
    ("Son € 21.", "Son veintiún euros."),
    # unidades
    ("Corrí 5 km.", "Corrí cinco kilómetros."),
    ("Pesa 1 kg.", "Pesa un kilo."),
    ("Hacen 30 °C.", "Hacen treinta grados."),
    ("Un depto de 45 m².", "Un depto de cuarenta y cinco metros cuadrados."),
    ("Iba a 120 km/h.", "Iba a ciento veinte kilómetros por hora."),
    # ordinales
    ("Salió 1.º en la carrera.", "Salió primero en la carrera."),
    ("Es la 2.ª vez.", "Es la segunda vez."),
    ("El 3er puesto.", "El tercer puesto."),
    # abreviaturas
    ("El Dr. Pérez llegó.", "El doctor Pérez llegó."),
    ("La Sra. García, etc.", "La señora García, etcétera"),
    ("Ver pág. 4.", "Ver página cuatro."),
    ("Frutas, p. ej. manzanas.", "Frutas, por ejemplo manzanas."),
    ("Vive en Av. Corrientes n.º 1234.", "Vive en avenida Corrientes número mil doscientos treinta y cuatro."),
    # romanos
    ("En el siglo XX hubo guerras.", "En el siglo veinte hubo guerras."),
    ("Capítulo IV", "Capítulo cuatro"),
    ("IX", "nueve"),
    # siglas
    ("Pedí el DNI.", "Pedí el de ene i."),
    ("La ONU votó.", "La Onu votó."),
    ("Mandame el PDF.", "Mandame el pe de efe."),
    ("Viajó a EE.UU. en mayo.", "Viajó a Estados Unidos en mayo."),
    # links y mails
    ("Entrá a https://www.lanacion.com.ar/politica/nota-123 ahora.", "Entrá a un link a lanacion punto com punto ar ahora."),
    ("Escribí a nico@gmail.com.", "Escribí a un mail de gmail punto com."),
    # no tocar
    ("Hola, ¿cómo estás?", "Hola, ¿cómo estás?"),
    ("ESTE ES UN TÍTULO EN MAYÚSCULAS GRITADO", "ESTE ES UN TÍTULO EN MAYÚSCULAS GRITADO"),
]


def probar():
    assert cardinal(0) == "cero" and cardinal(21000) == "veintiún mil" and cardinal(1_000_000) == "un millón"
    assert cardinal(2_000_001) == "dos millones uno" and cardinal(500) == "quinientos" and cardinal(1000) == "mil"
    mal = [(e, normalizar(e), q) for e, q in CASOS if normalizar(e) != q]
    for e, r, q in mal:
        print(f"  {e!r}\n    da:     {r!r}\n    espera: {q!r}")
    assert not mal, f"{len(mal)} de {len(CASOS)} casos mal"
    print(f"normalización: ok ({len(CASOS)} casos)")


if __name__ == "__main__":
    probar()
