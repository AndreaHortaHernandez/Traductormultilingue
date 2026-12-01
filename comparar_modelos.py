"""
Compara distintos Transformers como traductor de la cadena, con las mismas
frases, la misma cadena de idiomas y el mismo verificador (LaBSE).

    python Traductor.py modelos [--modelos translategemma nllb qwen] [--limite 10]
                                [--frases frases_prueba.txt] [--modos ingenua re-anclada]
                                [--pivotes no siempre auto] [--cadena pt ja ko hi]

Traductores (config.MODELOS_TRADUCCION):
- translategemma: TranslateGemma 4B, solo decoder, afinado solo para traducir.
- nllb:           NLLB-200 1.3B, encoder-decoder hecho para traducir.
- qwen:           Qwen2.5 7B Instruct, LLM general al que se le pide traducir.

Modos (los mismos de evaluar.py):
- ingenua:    cada paso solo traduce la salida anterior. Mide al traductor solo.
- re-anclada: el sistema del proyecto (candidatos + LaBSE + ida y vuelta).

Pivotes: "no" (directo), "siempre" (todo pasa por inglés) y "auto" (solo los
pares donde el inglés ayudó; necesita la matriz de pares de probar_cadenas.py
hecha con el mismo traductor).

La cadena siempre termina en español (config.TERMINAR_EN_ORIGEN), así que la
"similitud final" y el "chrF final" comparan directamente la frase que regresa
con la original.

Los modelos se cargan de uno en uno y se liberan al terminar, porque en la T4
de Colab no caben los tres. Después de cada modelo se guarda lo que lleva, por
si Colab se desconecta.
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sacrebleu.metrics import CHRF

import config
from cadena import completar_cadena, traducir_en_cadena
from evaluar import MODOS, leer_frases

RUTA_DETALLE = config.RUTA_SALIDAS / "comparacion_modelos_detalle.csv"
RUTA_RESUMEN = config.RUTA_SALIDAS / "comparacion_modelos.csv"
RUTA_POR_IDIOMA = config.RUTA_SALIDAS / "comparacion_modelos_por_idioma.csv"
RUTA_GRAFICA = config.RUTA_SALIDAS / "comparacion_modelos.png"
LLAVES = ["modelo", "pivote", "modo"]


def comparar_modelos(
    modelos: list[str] | None = None,
    verificador=None,
    ruta_frases: str | Path = config.RUTA_FRASES_PRUEBA,
    limite: int | None = None,
    modos: list[str] | None = None,
    cadena: list[str] | None = None,
    pivotes: list[str] | None = None,
) -> pd.DataFrame:
    from modelos import Verificador, con_pivote, crear_traductor

    modelos = modelos or list(config.MODELOS_TRADUCCION)
    modos = modos or list(MODOS)
    pivotes = pivotes or ["no"]
    cadena = completar_cadena(cadena or config.CADENA_POR_DEFECTO)
    ruta_frases = Path(ruta_frases)
    if not ruta_frases.is_absolute():
        ruta_frases = config.RAIZ / ruta_frases
    frases = leer_frases(ruta_frases)[:limite]
    verificador = verificador or Verificador()
    config.RUTA_SALIDAS.mkdir(parents=True, exist_ok=True)
    filas = []

    print("Cadena: " + " -> ".join(config.IDIOMAS[c] for c in [config.IDIOMA_ORIGEN, *cadena]))
    for clave in modelos:
        inicio_modelo = time.time()
        traductor = crear_traductor(clave)
        try:
            for pivote in pivotes:
                t = con_pivote(traductor, None if pivote == "no" else pivote)
                for modo in modos:
                    etiqueta = f"{clave} | pivote {pivote} | {modo}"
                    filas += correr_frases(frases, cadena, t, verificador, MODOS[modo], etiqueta,
                                           {"modelo": clave, "pivote": pivote, "modo": modo})
        finally:
            traductor.liberar()
            del traductor
        pd.DataFrame(filas).to_csv(RUTA_DETALLE, index=False, encoding="utf-8-sig")
        print(f"[{clave}] terminó en {(time.time() - inicio_modelo) / 60:.1f} min\n")

    detalle = pd.DataFrame(filas)
    resumen = resumir(detalle, LLAVES)
    por_idioma = detalle.pivot_table(index=LLAVES, columns="idioma", values="similitud",
                                     aggfunc="mean", sort=False)
    resumen.to_csv(RUTA_RESUMEN, index=False, encoding="utf-8-sig")
    por_idioma.to_csv(RUTA_POR_IDIOMA, encoding="utf-8-sig")
    _graficar(detalle, cadena)
    _imprimir(detalle, resumen, por_idioma)
    return resumen


def correr_frases(frases, cadena, traductor, verificador, parametros, etiqueta, columnas) -> list[dict]:
    """Corre la cadena con cada frase y regresa una fila por paso."""
    chrf = CHRF()
    filas = []
    for i, frase in enumerate(frases, start=1):
        inicio = time.time()
        pasos = traducir_en_cadena(frase, cadena, traductor, verificador, **parametros)
        segundos = time.time() - inicio
        print(f"[{etiqueta}] {i}/{len(frases)} ({segundos:.0f}s): {frase}")
        for paso in pasos:
            filas.append({
                **columnas,
                "frase": frase,
                "paso": paso.numero,
                "ultimo": paso.numero == len(pasos),
                "idioma": config.IDIOMAS[paso.idioma_salida],
                "salida": paso.texto,
                "regreso_es": paso.regreso_es,
                "similitud": paso.similitud,
                "chrf_regreso": chrf.sentence_score(paso.regreso_es, [frase]).score,
                "corregido": paso.corregido,
                "segundos_frase": segundos,
            })
    return filas


def resumir(detalle: pd.DataFrame, llaves: list[str]) -> pd.DataFrame:
    filas = []
    for valores, d in detalle.groupby(llaves, sort=False):
        final = d[d["ultimo"]]
        filas.append({
            **dict(zip(llaves, valores if isinstance(valores, tuple) else (valores,))),
            "similitud_final": final["similitud"].mean(),
            "chrf_final": final["chrf_regreso"].mean(),
            "similitud_media": d["similitud"].mean(),
            "similitud_minima": d["similitud"].min(),
            f"pct_arriba_{config.UMBRAL_SIMILITUD}": 100 * (d["similitud"] >= config.UMBRAL_SIMILITUD).mean(),
            "pct_corregidos": 100 * d["corregido"].mean(),
            "seg_por_frase": d.groupby("frase")["segundos_frase"].first().mean(),
        })
    return pd.DataFrame(filas)


def _graficar(detalle: pd.DataFrame, cadena: list[str]) -> None:
    fig, eje = plt.subplots(figsize=(9, 5))
    medias = detalle.groupby(LLAVES + ["paso"], sort=False)["similitud"].mean()
    colores = {}
    for (modelo, pivote, modo), serie in medias.groupby(level=[0, 1, 2], sort=False):
        color = colores.setdefault((modelo, pivote), f"C{len(colores)}")
        eje.plot(
            serie.index.get_level_values("paso"), serie.values, marker="o", color=color,
            linestyle="-" if modo == "re-anclada" else "--",
            label=f"{modelo}{'' if pivote == 'no' else ' + inglés ' + pivote} ({modo})",
        )
    eje.axhline(config.UMBRAL_SIMILITUD, color="gray", linestyle=":", label="Umbral")
    eje.set_xticks(range(1, len(cadena) + 1))
    eje.set_xticklabels([f"{i}\n{config.IDIOMAS[c]}" for i, c in enumerate(cadena, start=1)])
    eje.set_ylim(0, 1)
    eje.set_xlabel("Paso de la cadena")
    eje.set_ylabel("Similitud LaBSE con el original")
    eje.set_title("¿Qué traductor conserva mejor el significado?")
    eje.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RUTA_GRAFICA, dpi=150)
    plt.close(fig)


def _imprimir(detalle, resumen, por_idioma) -> None:
    pd.set_option("display.width", 250, "display.max_columns", None, "display.max_colwidth", 70)
    print("=== Resumen (similitud_final y chrf_final: la frase que regresa al español) ===")
    print(resumen.sort_values("similitud_final", ascending=False).to_string(index=False, float_format="{:.3f}".format))
    print("\n=== Similitud media por idioma ===")
    print(por_idioma.to_string(float_format="{:.3f}".format))

    final = detalle[detalle["ultimo"] & (detalle["modo"] == detalle["modo"].iloc[-1])]
    print(f"\n=== Frase que regresa al español ({final['modo'].iloc[0]}) ===")
    for frase, grupo in final.groupby("frase", sort=False):
        print(f"\n{frase}")
        for _, fila in grupo.iterrows():
            nombre = f"{fila['modelo']} (pivote {fila['pivote']})"
            print(f"   {nombre:<34} {fila['similitud']:.3f}  {fila['regreso_es']}")
    print(f"\nGuardado en '{RUTA_RESUMEN}', '{RUTA_POR_IDIOMA}', '{RUTA_DETALLE}' y '{RUTA_GRAFICA}'")
