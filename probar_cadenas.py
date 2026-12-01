"""
El profesor define la cadena el día de la clase, así que hay que estar listos
para cualquiera que empiece y termine en español. Este script:

1. Matriz de pares: para cada par de idiomas (X -> Y, incluido el regreso al
   español) mide con LaBSE si conserva más el significado directo o pasando
   por inglés. Guarda en salidas/pivote_por_par_<traductor>.json los pares
   donde el inglés ayudó; eso usa el pivote "auto" (config.PIVOTE).
   Cualquier cadena es una sucesión de pares, así que con esta matriz se sabe
   de antemano qué pasos son difíciles.

2. Todas las cadenas: corre la cadena re-anclada con cada orden posible de
   los idiomas del profesor (sin repetir: 4 + 12 + 24 + 24 = 64 cadenas con
   pt/ja/ko/hi), cada una terminando en español, y reporta las peores.

    python Traductor.py cadenas [--modelo translategemma] [--solo-pares]
                                [--limite 3] [--largos 1 2 3 4] [--muestra 20]
                                [--pivotes no auto mezcla]

Tiempo aproximado con TranslateGemma en una T4: la matriz de pares ~5 min con
20 frases; las cadenas ~1 min por cadena y por frase en modo re-anclado. Con
--muestra se prueba solo una parte de las cadenas, elegidas al azar.
"""

import itertools
import json
import random
import time
from pathlib import Path

import pandas as pd

import config
from cadena import completar_cadena
from comparar_modelos import correr_frases, resumir
from evaluar import MODOS, leer_frases


def _rutas(clave: str):
    s = config.RUTA_SALIDAS
    return (s / f"matriz_pares_{clave}.csv", s / f"cadenas_{clave}.csv",
            s / f"cadenas_{clave}_detalle.csv")


def matriz_pares(traductor, verificador, frases: list[str], idiomas: list[str] | None = None) -> pd.DataFrame:
    """Similitud LaBSE con la frase original para cada par X -> Y, directo y
    por inglés. Para tener el texto en X se traduce primero del español."""
    from modelos import ruta_pivote_auto

    origen, pivote = config.IDIOMA_ORIGEN, config.IDIOMA_PIVOTE
    idiomas = [origen, *(idiomas or config.IDIOMAS_CADENA)]
    textos = {origen: frases}
    for x in idiomas[1:]:
        print(f"Preparando textos en {config.IDIOMAS[x]}...")
        textos[x] = traductor.traducir_lote(frases, origen, x)

    filas = []
    for x, y in itertools.permutations(idiomas, 2):  # incluye es -> Y (primer paso) y X -> es (regreso)
        inicio = time.time()
        directo = traductor.traducir_lote(textos[x], x, y)
        puente = traductor.traducir_lote(traductor.traducir_lote(textos[x], x, pivote), pivote, y)
        s_directo = sum(verificador.similitudes_por_par(frases, directo)) / len(frases)
        s_puente = sum(verificador.similitudes_por_par(frases, puente)) / len(frases)
        filas.append({
            "origen": config.IDIOMAS[x], "destino": config.IDIOMAS[y], "par": f"{x}-{y}",
            "similitud_directo": s_directo, "similitud_ingles": s_puente,
            "mejora_ingles": s_puente - s_directo,
            "usar_ingles": s_puente - s_directo >= config.MEJORA_MINIMA_PIVOTE,
        })
        print(f"{x} -> {y}: directo {s_directo:.3f} | por inglés {s_puente:.3f} ({time.time() - inicio:.0f}s)")

    matriz = pd.DataFrame(filas)
    clave = getattr(traductor, "clave", "translategemma")
    ruta_matriz, _, _ = _rutas(clave)
    config.RUTA_SALIDAS.mkdir(parents=True, exist_ok=True)
    matriz.to_csv(ruta_matriz, index=False, encoding="utf-8-sig")
    con_pivote = matriz.loc[matriz["usar_ingles"], "par"].tolist()
    ruta_pivote_auto(clave).write_text(json.dumps({
        "traductor": clave, "frases": len(frases), "mejora_minima": config.MEJORA_MINIMA_PIVOTE,
        "con_pivote": con_pivote,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    pd.set_option("display.width", 200)
    print("\n=== Similitud directa (fila = origen, columna = destino) ===")
    print(matriz.pivot(index="origen", columns="destino", values="similitud_directo").to_string(float_format="{:.3f}".format))
    print("\n=== Mejora al pasar por inglés (positivo = ayuda) ===")
    print(matriz.pivot(index="origen", columns="destino", values="mejora_ingles").to_string(float_format="{:+.3f}".format))
    print(f"\nEl inglés ayuda en {len(con_pivote)} de {len(matriz)} pares: {', '.join(con_pivote) or 'ninguno'}")
    print(f"Guardado en '{ruta_matriz}' y '{ruta_pivote_auto(clave)}'")
    return matriz


def todas_las_cadenas(largos=(1, 2, 3, 4), idiomas: list[str] | None = None) -> list[list[str]]:
    """Todos los órdenes sin repetir idioma, de los largos dados (sin el
    regreso al español, que se agrega solo)."""
    idiomas = idiomas or config.IDIOMAS_CADENA
    return [list(c) for n in largos for c in itertools.permutations(idiomas, n)]


def probar_cadenas(traductor, verificador, frases: list[str], cadenas: list[list[str]],
                   pivotes=("auto",), modo: str = "re-anclada") -> pd.DataFrame:
    from modelos import con_pivote

    clave = getattr(traductor, "clave", "translategemma")
    _, ruta_resumen, ruta_detalle = _rutas(clave)
    filas = []
    total = len(cadenas) * len(pivotes)
    for n, (pivote, cadena) in enumerate(itertools.product(pivotes, cadenas), start=1):
        cadena = completar_cadena(cadena)
        nombre = " -> ".join([config.IDIOMA_ORIGEN, *cadena])
        t = con_pivote(traductor, None if pivote == "no" else pivote)
        filas += correr_frases(frases, cadena, t, verificador, MODOS[modo], f"{n}/{total} {nombre} | pivote {pivote}",
                               {"modelo": clave, "pivote": pivote, "cadena": nombre, "largo": len(cadena) - 1})
        pd.DataFrame(filas).to_csv(ruta_detalle, index=False, encoding="utf-8-sig")  # por si se corta

    detalle = pd.DataFrame(filas)
    resumen = resumir(detalle, ["pivote", "cadena", "largo"]).sort_values("similitud_final")
    resumen.to_csv(ruta_resumen, index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250, "display.max_columns", None)
    columnas = ["pivote", "cadena", "similitud_final", "chrf_final", "similitud_minima"]
    print("\n=== Las 10 cadenas que peor conservan el significado ===")
    print(resumen[columnas].head(10).to_string(index=False, float_format="{:.3f}".format))
    print("\n=== Promedio por pivote y largo de la cadena ===")
    print(resumen.groupby(["pivote", "largo"])[["similitud_final", "chrf_final"]].mean()
          .to_string(float_format="{:.3f}".format))
    print(f"\nGuardado en '{ruta_resumen}' y '{ruta_detalle}'")
    return resumen


def main(modelo: str = "translategemma", solo_pares: bool = False, limite: int | None = 3,
         largos=(1, 2, 3, 4), muestra: int | None = None, pivotes=("auto",),
         ruta_frases: str | Path = config.RUTA_FRASES_PRUEBA, traductor=None, verificador=None):
    from modelos import Verificador, crear_traductor

    traductor = traductor or crear_traductor(modelo)
    verificador = verificador or Verificador()
    ruta_frases = Path(ruta_frases)
    if not ruta_frases.is_absolute():
        ruta_frases = config.RAIZ / ruta_frases
    frases = leer_frases(ruta_frases)

    # La matriz usa todas las frases (va por lotes, es rápida); las cadenas, solo `limite`.
    matriz_pares(traductor, verificador, frases)
    if solo_pares:
        return
    cadenas = todas_las_cadenas(largos)
    if muestra and muestra < len(cadenas):
        cadenas = random.Random(config.SEMILLA).sample(cadenas, muestra)
    print(f"\nProbando {len(cadenas)} cadenas x {len(pivotes)} pivote(s) x {len(frases[:limite])} frases...")
    return probar_cadenas(traductor, verificador, frases[:limite], cadenas, pivotes)
