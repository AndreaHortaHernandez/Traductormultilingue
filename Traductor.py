"""
Punto de entrada único del traductor en cadena.

    python Traductor.py traducir "El perro duerme bajo la mesa."
    python Traductor.py traducir "El perro duerme." --cadena pt ja ko hi
    python Traductor.py interactivo
    python Traductor.py interfaz [--compartir]   # interfaz web (Gradio)
    python Traductor.py comparar [--limite 10]   # compara configuraciones con frases complejas
    python Traductor.py modelos [--modelos nllb qwen] [--limite 10]  # compara traductores
    python Traductor.py cadenas [--solo-pares] [--limite 3]  # prueba todas las cadenas es -> ... -> es
    python Traductor.py evaluar [--limite 5] [--frases frases_complejas.txt]
    python Traductor.py opus          # descarga y prepara los datos de OPUS
    python Traductor.py afinar        # fine-tuning del latín con OPUS (necesita GPU)
    python Traductor.py evaluar_opus  # BLEU / chrF++ contra traducciones humanas
"""

import argparse
import sys

import config


def _cadena(argumento: list[str] | None) -> list[str]:
    cadena = argumento or config.CADENA_POR_DEFECTO
    invalidos = [c for c in cadena if c not in config.IDIOMAS_DESTINO + [config.IDIOMA_ORIGEN]]
    if invalidos:
        raise SystemExit(f"Idiomas no válidos: {invalidos}. Usa: {', '.join(config.IDIOMAS_DESTINO)}")
    return cadena


def main():
    # La consola de Windows (cp1252) no puede imprimir japonés, coreano ni hindi.
    for flujo in (sys.stdout, sys.stderr):
        if hasattr(flujo, "reconfigure"):
            flujo.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Traductor en cadena español -> portugués / japonés / coreano / hindi.")
    sub = parser.add_subparsers(dest="comando", required=True)

    p_traducir = sub.add_parser("traducir", help="Traduce una frase en cadena.")
    p_traducir.add_argument("frase")
    p_traducir.add_argument("--cadena", nargs="+", help="Orden de idiomas, ej. pt ja ko hi")

    p_interactivo = sub.add_parser("interactivo", help="Pide frases hasta que escribas 'salir'.")
    p_interactivo.add_argument("--cadena", nargs="+")

    p_evaluar = sub.add_parser("evaluar", help="Mide la conservación del significado con frases_prueba.txt.")
    p_evaluar.add_argument("--cadena", nargs="+")
    p_evaluar.add_argument("--limite", type=int, help="Usar solo las primeras N frases.")
    p_evaluar.add_argument("--frases", default=str(config.RUTA_FRASES_PRUEBA),
                           help="Archivo de frases, ej. frases_complejas.txt.")

    p_comparar = sub.add_parser("comparar", help="Compara configuraciones sobre las mismas frases (sin entrenar).")
    p_comparar.add_argument("--frases", default="frases_complejas.txt")
    p_comparar.add_argument("--limite", type=int)

    p_modelos = sub.add_parser("modelos", help="Compara traductores (TranslateGemma, NLLB, Qwen) en la cadena.")
    p_modelos.add_argument("--modelos", nargs="+", choices=list(config.MODELOS_TRADUCCION))
    p_modelos.add_argument("--modos", nargs="+", choices=["ingenua", "re-anclada"])
    p_modelos.add_argument("--frases", default=str(config.RUTA_FRASES_PRUEBA))
    p_modelos.add_argument("--limite", type=int)
    p_modelos.add_argument("--cadena", nargs="+")

    p_cadenas = sub.add_parser("cadenas", help="Mide cada par de idiomas (directo vs. por inglés) y prueba "
                                                "todas las cadenas que empiezan y terminan en español.")
    p_cadenas.add_argument("--modelo", default=config.TRADUCTOR, choices=list(config.MODELOS_TRADUCCION))
    p_cadenas.add_argument("--solo-pares", action="store_true", help="Solo la matriz de pares (rápido).")
    p_cadenas.add_argument("--limite", type=int, default=3, help="Frases por cadena.")
    p_cadenas.add_argument("--largos", type=int, nargs="+", default=[1, 2, 3, 4])
    p_cadenas.add_argument("--muestra", type=int, help="Probar solo N cadenas al azar.")
    p_cadenas.add_argument("--pivotes", nargs="+", default=["auto"], choices=["no", "auto", "mezcla", "siempre"])

    p_interfaz = sub.add_parser("interfaz", help="Abre la interfaz web (Gradio).")
    p_interfaz.add_argument("--compartir", action="store_true", help="Crea un enlace público temporal.")

    sub.add_parser("opus", help="Descarga y prepara los datos de OPUS.")
    sub.add_parser("afinar", help="Fine-tuning del latín con los datos de OPUS (GPU).")
    sub.add_parser("afinar_v2", help="Sigue el adaptador de latín con frases largas, en adaptador_latin_v2/ (GPU).")
    sub.add_parser("evaluar_opus", help="BLEU / chrF++ contra las traducciones humanas de OPUS.")

    args = parser.parse_args()

    if args.comando == "comparar":
        import comparar
        comparar.comparar(ruta_frases=args.frases, limite=args.limite)
        return
    if args.comando == "modelos":
        import comparar_modelos
        comparar_modelos.comparar_modelos(args.modelos, ruta_frases=args.frases, limite=args.limite,
                                          modos=args.modos, cadena=_cadena(args.cadena))
        return
    if args.comando == "cadenas":
        import probar_cadenas
        probar_cadenas.main(args.modelo, args.solo_pares, args.limite, args.largos, args.muestra, args.pivotes)
        return
    if args.comando == "interfaz":
        import interfaz
        interfaz.lanzar(compartir=args.compartir, bloquear=True)
        return
    if args.comando == "opus":
        import opus
        opus.preparar()
        return
    if args.comando == "afinar":
        import afinar_latin
        afinar_latin.afinar()
        return
    if args.comando == "afinar_v2":
        import afinar_latin
        afinar_latin.afinar_v2()
        return
    if args.comando == "evaluar_opus":
        import evaluar_opus
        evaluar_opus.evaluar_opus()
        return

    cadena = _cadena(args.cadena)

    if args.comando == "evaluar":
        import evaluar
        evaluar.evaluar(cadena, args.limite, ruta_frases=args.frases)
        return

    from cadena import imprimir_pasos, traducir_en_cadena
    from cadena import completar_cadena
    from modelos import Verificador, con_pivote, crear_traductor

    traductor, verificador = con_pivote(crear_traductor()), Verificador()
    print("Cadena: " + " -> ".join(config.IDIOMAS[c] for c in [config.IDIOMA_ORIGEN, *completar_cadena(cadena)]))

    if args.comando == "traducir":
        imprimir_pasos(args.frase, traducir_en_cadena(args.frase, cadena, traductor, verificador))
        return

    while True:
        frase = input("\nFrase en español ('salir' para terminar): ").strip()
        if frase.lower() == "salir":
            break
        if frase:
            imprimir_pasos(frase, traducir_en_cadena(frase, cadena, traductor, verificador))


if __name__ == "__main__":
    main()
