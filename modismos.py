"""
Paso 0 de la cadena: "interpretar" los modismos mexicanos.

TranslateGemma traduce casi palabra por palabra, y los modismos regionales
("me agarraron en curva", "me anda comiendo el mandado", "échame la mano")
casi no aparecen en sus datos de entrenamiento: los traduce literal y el
significado se pierde desde el primer paso. Peor aún, el re-anclaje con LaBSE
y chrF compara contra la frase literal, así que PREMIA la traducción literal.

Por eso, antes de la cadena, cada modismo se reescribe en español neutro con
el mismo significado (lo que haría un traductor humano: primero entender,
luego traducir). La cadena traduce esa versión y se re-ancla a ella.

    "Ahorita que llegue, échame la mano con el trabajo, porque me agarraron en
     curva y ya me anda comiendo el mandado."
 -> "Cuando llegue, ayúdame con el trabajo, porque me sorprendieron sin estar
     preparado y ya alguien se me está adelantando."

El reemplazo tiene que ser español LITERAL, no otro modismo ni una frase
ambigua: "me tomaron desprevenido" o "ya me está ganando" (¿quién gana?)
también se desvían en la cadena (al japonés "no me esperaban", al hindi
"estoy perdiendo"). Por eso los reemplazos dicen quién hace qué y evitan
expresiones hechas ("echarse para atrás", "seguir la corriente", "manos a la
obra") y palabras con doble sentido ("listo", "tipo").

Cómo está hecho:
- Cada regla es (patrón, reemplazo) con expresiones regulares.
- Los modismos con verbo se conjugan solos (_verbal): se da el verbo del
  modismo y el del reemplazo, y se generan los dos en ~20 formas (presente,
  pretérito, copretérito, subjuntivo, infinitivo, gerundio...). Así una regla
  cubre "le tiró la onda", "le tira la onda", "le va a tirar la onda" ->
  "le coqueteó", "le coquetea", "le va a coquetear".
- Las palabras con doble sentido solo se cambian en contextos que no dejan
  duda ("es padre de tres hijos" no se toca; "estuvo bien padre" sí).

Para probar: python modismos.py "frase"     (una frase)
             python modismos.py --probar    (todas las pruebas de abajo)
"""

import re
import sys

_I = re.IGNORECASE


def _con_mayuscula(original: str, nuevo: str) -> str:
    """Si el modismo empezaba con mayúscula (inicio de oración), el reemplazo también."""
    if original[:1].isupper() and nuevo:
        return nuevo[0].upper() + nuevo[1:]
    return nuevo


# =========================================================
# CONJUGACIÓN
# =========================================================
# Mismas "etiquetas" para todos los verbos: p = presente, i = pretérito,
# c = copretérito, s = subjuntivo; 1/2/3/4/6 = yo/tú/él/nosotros/ellos.

_TERMINACIONES = {
    "ar": dict(p1="o", p2="as", p3="a", p4="amos", p6="an", i1="é", i2="aste", i3="ó",
               i4="amos", i6="aron", inf="ar", ger="ando", c1="aba", c2="abas", c4="ábamos",
               c6="aban", part="ado", s1="e", s2="es", s4="emos", s6="en"),
    "er": dict(p1="o", p2="es", p3="e", p4="emos", p6="en", i1="í", i2="iste", i3="ió",
               i4="imos", i6="ieron", inf="er", ger="iendo", c1="ía", c2="ías", c4="íamos",
               c6="ían", part="ido", s1="a", s2="as", s4="amos", s6="an"),
    "ir": dict(p1="o", p2="es", p3="e", p4="imos", p6="en", i1="í", i2="iste", i3="ió",
               i4="imos", i6="ieron", inf="ir", ger="iendo", c1="ía", c2="ías", c4="íamos",
               c6="ían", part="ido", s1="a", s2="as", s4="amos", s6="an"),
}


def _formas(raiz: str, clase: str) -> dict[str, str]:
    """Conjugación de un verbo regular, con los cambios de ortografía antes de
    e (sacar -> saqué, pegar -> pegué, esforzar -> esforcé)."""
    formas = {}
    for etiqueta, final in _TERMINACIONES[clase].items():
        r = raiz
        if clase == "ar" and final[0] in "eé":
            for antes, despues in (("c", "qu"), ("g", "gu"), ("z", "c")):
                if r.endswith(antes):
                    r = r[: -len(antes)] + despues
                    break
        formas[etiqueta] = r + final
    return formas


def _irregular(*formas: str) -> dict[str, str]:
    """Las 21 formas en el orden de _TERMINACIONES."""
    return dict(zip(_TERMINACIONES["ar"], formas))


DAR = _irregular("doy", "das", "da", "damos", "dan", "di", "diste", "dio", "dimos", "dieron",
                 "dar", "dando", "daba", "dabas", "dábamos", "daban", "dado", "dé", "des", "demos", "den")
HACER = _irregular("hago", "haces", "hace", "hacemos", "hacen", "hice", "hiciste", "hizo", "hicimos",
                   "hicieron", "hacer", "haciendo", "hacía", "hacías", "hacíamos", "hacían", "hecho",
                   "haga", "hagas", "hagamos", "hagan")
PONER = _irregular("pongo", "pones", "pone", "ponemos", "ponen", "puse", "pusiste", "puso", "pusimos",
                   "pusieron", "poner", "poniendo", "ponía", "ponías", "poníamos", "ponían", "puesto",
                   "ponga", "pongas", "pongamos", "pongan")
SEGUIR = _irregular("sigo", "sigues", "sigue", "seguimos", "siguen", "seguí", "seguiste", "siguió",
                    "seguimos", "siguieron", "seguir", "siguiendo", "seguía", "seguías", "seguíamos",
                    "seguían", "seguido", "siga", "sigas", "sigamos", "sigan")
ESFORZAR = _irregular("esfuerzo", "esfuerzas", "esfuerza", "esforzamos", "esfuerzan", "esforcé",
                      "esforzaste", "esforzó", "esforzamos", "esforzaron", "esforzar", "esforzando",
                      "esforzaba", "esforzabas", "esforzábamos", "esforzaban", "esforzado", "esfuerce",
                      "esfuerces", "esforcemos", "esfuercen")
ENTENDER = _irregular("entiendo", "entiendes", "entiende", "entendemos", "entienden", "entendí",
                      "entendiste", "entendió", "entendimos", "entendieron", "entender", "entendiendo",
                      "entendía", "entendías", "entendíamos", "entendían", "entendido", "entienda",
                      "entiendas", "entendamos", "entiendan")
PARECER = _irregular("parezco", "pareces", "parece", "parecemos", "parecen", "parecí", "pareciste",
                     "pareció", "parecimos", "parecieron", "parecer", "pareciendo", "parecía", "parecías",
                     "parecíamos", "parecían", "parecido", "parezca", "parezcas", "parezcamos", "parezcan")

RENDIR = _irregular("rindo", "rindes", "rinde", "rendimos", "rinden", "rendí", "rendiste", "rindió",
                    "rendimos", "rindieron", "rendir", "rindiendo", "rendía", "rendías", "rendíamos",
                    "rendían", "rendido", "rinda", "rindas", "rindamos", "rindan")
FINGIR = _irregular("finjo", "finges", "finge", "fingimos", "fingen", "fingí", "fingiste", "fingió",
                    "fingimos", "fingieron", "fingir", "fingiendo", "fingía", "fingías", "fingíamos",
                    "fingían", "fingido", "finja", "finjas", "finjamos", "finjan")

_CLITICOS = ("me", "te", "se", "le", "les", "lo", "la", "nos")


def _acentuar_gerundio(gerundio: str) -> str:
    """"dando" -> "dándo", "haciendo" -> "haciéndo" (para pegarle un pronombre)."""
    if gerundio.endswith("ando"):
        return gerundio[:-4] + "ándo"
    if gerundio.endswith("endo"):
        return gerundio[:-4] + "éndo"
    return gerundio


def _mapa(origen, destino, quitar_reflexivo=False) -> dict[str, str]:
    """Forma del verbo del modismo -> misma forma del verbo del reemplazo.
    origen/destino: (raíz, "ar"/"er"/"ir") o un dict de _irregular."""
    o = origen if isinstance(origen, dict) else _formas(*origen)
    d = destino if isinstance(destino, dict) else _formas(*destino)
    mapa = {}
    for etiqueta in o:
        mapa.setdefault(o[etiqueta].lower(), d[etiqueta])
    for clitico in _CLITICOS:
        quitar = quitar_reflexivo and clitico in ("me", "te", "se", "nos")
        # infinitivo con pronombre pegado: "darle" -> "seguirle"
        mapa.setdefault(o["inf"] + clitico, d["inf"] + ("" if quitar else clitico))
        # gerundio con pronombre pegado (lleva tilde): "dándome" -> "abandonándome"
        mapa.setdefault(_acentuar_gerundio(o["ger"]) + clitico,
                        d["ger"] if quitar else _acentuar_gerundio(d["ger"]) + clitico)
    return mapa


_PRONOMBRES = r"me|te|se|le|les|lo|la|los|las|nos"


def _verbal(origen, cola: str, destino, despues: str = "", quitar_reflexivo: bool = False,
            pronombres: str | None = None):
    """Regla para un modismo con verbo: "<pronombre> <verbo conjugado> <cola>".

    - despues: lo que va tras el verbo del reemplazo (" la corriente").
    - quitar_reflexivo: "me eché la hueva" -> "flojeé" (sin el "me").
    - pronombres: si se da, el pronombre es obligatorio y solo esos.
    """
    mapa = _mapa(origen, destino, quitar_reflexivo)
    verbos = "|".join(sorted(map(re.escape, mapa), key=len, reverse=True))
    pron = rf"(?P<p>{pronombres})\s+" if pronombres else rf"(?:(?P<p>{_PRONOMBRES})\s+)?"
    patron = rf"\b{pron}(?P<v>{verbos})" + (rf"\s+{cola}" if cola else "") + r"(?!\w)"

    def reemplazar(m: re.Match) -> str:
        partes = []
        p = m.group("p")
        if p and not (quitar_reflexivo and p.lower() in ("me", "te", "se", "nos")):
            partes.append(p.lower())
        partes.append(mapa[m.group("v").lower()] + despues)
        return _con_mayuscula(m.group(0), " ".join(partes))

    return patron, reemplazar


def _palabras(tabla: dict[str, str], antes: str = r"\b", despues: str = r"\b"):
    """Regla para palabras sueltas, con su plural/femenino en la tabla."""
    claves = "|".join(sorted(map(re.escape, tabla), key=len, reverse=True))
    patron = rf"{antes}(?P<w>{claves}){despues}"
    return patron, lambda m: _con_mayuscula(m.group("w"), tabla[m.group("w").lower()])


def _tras(previas: dict[str, str], patron_modismo: str, reemplazo: str):
    """Regla "<palabra previa> <modismo>" donde la palabra previa también
    cambia (concordancia): "mucha lana" -> "mucho dinero", "una bronca" ->
    "un problema"."""
    claves = "|".join(sorted(map(re.escape, previas), key=len, reverse=True))
    patron = rf"\b(?P<a>{claves})\s+{patron_modismo}"

    def reemplazar(m: re.Match) -> str:
        a = m.group("a")
        nuevo = previas[re.sub(r"\s+", " ", a.lower())]
        return _con_mayuscula(a, (nuevo + " " if nuevo else "") + reemplazo)

    return patron, reemplazar


# =========================================================
# REGLAS ESPECIALES DE LA FRASE DEL PROFESOR
# =========================================================

# "échame la mano" -> "ayúdame", "écheme la mano" -> "ayúdeme", "me echó la mano" -> "me ayudó"
_ECHAR_MANO = {
    "échame": "ayúdame", "échale": "ayúdale", "échanos": "ayúdanos", "échales": "ayúdales",
    "échate": "ayúdate", "écheme": "ayúdeme", "échele": "ayúdele", "échenos": "ayúdenos",
    "échenme": "ayúdenme",
    **_mapa(("ech", "ar"), ("ayud", "ar")),
}

# "comerle el mandado a alguien" = adelantársele, ganarle algo que era suyo.
# Se pasa a "adelantarse" con sujeto explícito ("alguien se me adelanta"):
# "ya me está ganando" no dice quién gana ni qué, y la cadena lo volvía
# "estoy perdiendo".
_COMER = {**_mapa(("com", "er"), ("adelant", "ar")), "va a comer": "va a adelantar",
          "van a comer": "van a adelantar"}
# Persona del verbo (para el reflexivo de "adelantarse" y para el "alguien").
_COMER_PERSONA = {f: e[-1] if e[-1] in "123456" else "3"
                  for e, f in _formas("com", "er").items()}
_COMER_PERSONA.update({"comía": "3", "comían": "6", "va a comer": "3", "van a comer": "6",
                       "coma": "3", "coman": "6"})
_REFLEXIVO = {"1": "me", "2": "te", "3": "se", "4": "nos", "6": "se"}

# Auxiliares coloquiales que se pasan a la forma neutra.
_ANDAR = {"anda": "está", "andan": "están", "andas": "estás", "ando": "estoy", "andamos": "estamos"}


def _echar_mano(m: re.Match) -> str:
    verbo = m.group(1)
    return _con_mayuscula(verbo, _ECHAR_MANO.get(verbo.lower(), "ayudar"))


_AUX_PERSONA = {"ando": "1", "estoy": "1", "andas": "2", "estás": "2", "anda": "3", "está": "3",
                "andamos": "4", "estamos": "4", "andan": "6", "están": "6"}


def _comer_mandado(m: re.Match) -> str:
    """"me anda comiendo el mandado" -> "alguien se me está adelantando",
    "le comieron el mandado" -> "se le adelantaron", "no me comas el mandado"
    -> "no te me adelantes"."""
    pronombre, auxiliar, verbo = m.group(2).lower(), m.group(3), m.group(4).lower()
    persona = _AUX_PERSONA[auxiliar.lower()] if auxiliar else _COMER_PERSONA.get(verbo, "3")
    partes = []
    if persona == "3" and not m.group("neg"):
        partes.append("alguien")
    partes += [_REFLEXIVO[persona], pronombre]
    if auxiliar:
        partes.append(_ANDAR.get(auxiliar.lower(), auxiliar))
    partes.append(_COMER.get(verbo, "adelantando"))
    if m.group("neg"):
        partes.insert(0, "nadie" if persona == "3" else "no")
    return _con_mayuscula(m.group(0), " ".join(partes))


# "agarrar en curva" = sorprender a alguien sin que esté preparado.
# "tomar desprevenido" sigue siendo expresión hecha: al japonés llegó como
# "no me esperaban".
_PREPARADO = {"me": "preparado", "te": "preparado", "le": "preparado", "lo": "preparado",
              "la": "preparada", "nos": "preparados", "les": "preparados", "los": "preparados",
              "las": "preparadas"}
_AGARRAR_SORPRENDER = _mapa(("agarr", "ar"), ("sorprend", "er"))


def _agarrar_curva(m: re.Match) -> str:
    pronombre = (m.group("p") or "").lower()
    verbo = _AGARRAR_SORPRENDER[m.group("v").lower()]
    nuevo = (pronombre + " " if pronombre else "") + verbo
    return _con_mayuscula(m.group(0), nuevo + " sin estar " + _PREPARADO.get(pronombre, "preparado"))


# "darle el avión a alguien" = fingir que se le escucha / que se está de acuerdo.
# "seguir la corriente" es otra expresión hecha.
_DAR_FINGIR = _mapa(DAR, FINGIR)
_DAR_FINGIR.update({"da": "finge", "dé": "finja"})  # imperativos: "dale", "dele"
# Formas con el pronombre pegado: "dale", "denles", "darme".
_DAR_AVION_FORMAS = sorted({v + c for v in _DAR_FINGIR for c in ("", "le", "les", "me", "nos")
                            if v.isalpha() and not v.endswith(_CLITICOS)} | set(_DAR_FINGIR),
                           key=len, reverse=True)


def _dar_avion(m: re.Match) -> str:
    pronombre = (m.group("p") or "").lower()
    verbo = m.group("v").lower()
    if verbo not in _DAR_FINGIR or verbo.endswith(_CLITICOS):
        for clitico in ("les", "le", "me", "nos", "te"):
            if verbo.endswith(clitico) and verbo[: -len(clitico)] in _DAR_FINGIR:
                pronombre, verbo = clitico, verbo[: -len(clitico)]
                break
    pronombre = {"les": "los", "le": "lo"}.get(pronombre, pronombre)
    if re.match(r"\s+al?\s", m.string[m.end():]):  # "le dimos el avión al profe": "fingimos escuchar al profe"
        pronombre = ""
    return _con_mayuscula(m.group(0), _DAR_FINGIR[verbo] + " escuchar" + pronombre)


# "caer gordo" -> "desagradar mucho" ("caer mal" también es expresión hecha).
_CAER_DESAGRADAR = {"cae": "desagrada", "caen": "desagradan", "caes": "desagradas",
                    "caía": "desagradaba", "caían": "desagradaban", "cayó": "desagradó",
                    "cayeron": "desagradaron", "caigo": "desagrado"}


# "buzo": "es buzo" = astuto; "ponte buzo" = atento ("listo" es ambiguo:
# preparado o inteligente).
def _buzo(m: re.Match) -> str:
    verbo, intensidad, adjetivo = m.group(1), m.group(2), m.group(3).lower()
    raiz = "astut" if verbo.lower() in ("es", "son", "eres", "ser") else "atent"
    return _con_mayuscula(m.group(0), f"{verbo} {'muy ' if intensidad else ''}{raiz}{adjetivo[3:]}")


# "échale ganas" = esfuérzate: cambia el pronombre, así que va frase por frase.
# "le eché ganas al examen" -> "me esforcé en el examen" (no "al examen").
_ECHAR_GANAS = {
    "échale": "esfuérzate", "échele": "esfuércese", "échenle": "esfuércense",
    "le echo": "me esfuerzo", "le echas": "te esfuerzas", "le echa": "se esfuerza",
    "le echamos": "nos esforzamos", "le echan": "se esfuerzan",
    "le eché": "me esforcé", "le echaste": "te esforzaste", "le echó": "se esforzó",
    "le echaron": "se esforzaron", "echarle": "esforzarse", "echándole": "esforzándose",
    "le estoy echando": "me estoy esforzando", "le está echando": "se está esforzando",
    "le están echando": "se están esforzando", "le estamos echando": "nos estamos esforzando",
    "le eches": "te esfuerces", "le echen": "se esfuercen",
}

# estar/andar -> tener ("ando crudo" -> "tengo resaca"). Solo 1a y 2a persona
# y "anda": "la carne está cruda" / "la sopa está salada" no se tocan.
_ESTAR_A_TENER = {
    "estoy": "tengo", "ando": "tengo", "estás": "tienes", "andas": "tienes", "anda": "tiene",
    "andan": "tienen", "estamos": "tenemos", "andamos": "tenemos", "andaba": "tenía",
    "amanecí": "amanecí con", "amaneció": "amaneció con", "amanecimos": "amanecimos con",
}
_TRAER_A_TENER = {
    "tengo": "tengo", "traigo": "tengo", "tienes": "tienes", "traes": "tienes", "tiene": "tiene",
    "trae": "tiene", "tenemos": "tenemos", "traemos": "tenemos", "tenía": "tenía", "traía": "tenía",
}


def _estar_tener(cola: str) -> tuple[str, object]:
    verbos = "|".join(sorted(_ESTAR_A_TENER, key=len, reverse=True))
    patron = rf"\b(?P<v>{verbos})\s+(?:bien\s+|muy\s+|todo\s+|toda\s+)?{cola}\b"
    return patron, None  # el reemplazo se arma en _reemplazo_tener


def _reemplazo_tener(sustantivo: str, tabla=_ESTAR_A_TENER):
    return lambda m: _con_mayuscula(m.group(0), tabla[m.group("v").lower()] + " " + sustantivo)


# =========================================================
# LAS REGLAS (el orden importa: lo largo/específico antes que lo corto)
# =========================================================

_REGLAS_TEXTO: list[tuple[str, object]] = [
    # --- la frase del profesor ---
    (r"\bah?orita\s+que\b", "cuando"),
    (r"\bahoritita\b", "ahora mismo"),
    (r"\bah?orita\b", "ahora"),
    (r"\b(" + "|".join(sorted(map(re.escape, _ECHAR_GANAS), key=len, reverse=True)) + r")\s+ganas\b"
     r"(?:\s+(al?)\b)?",
     lambda m: _con_mayuscula(m.group(0), _ECHAR_GANAS[re.sub(r"\s+", " ", m.group(1).lower())]
                              + {None: "", "a": " en", "al": " en el"}[m.group(2) and m.group(2).lower()])),
    (r"\b((?:[ée]ch|ech)\w*)\s+(?:la|una)\s+manita\b", _echar_mano),
    (r"\b((?:[ée]ch|ech)\w*)\s+(?:la|una)\s+mano\b", _echar_mano),
    (r"\b(?:(?P<p>me|te|le|lo|la|nos|les|los|las)\s+)?(?P<v>"
     + "|".join(sorted(map(re.escape, _AGARRAR_SORPRENDER), key=len, reverse=True))
     + r")\s+(?:bien\s+|todo\s+)?en\s+curva\b", _agarrar_curva),
    (r"\b(?:(?P<neg>no)\s+)?(me|te|le|nos|les)\s+(?:(anda|andan|andas|ando|andamos|está|están|estás|estoy|estamos)\s+)?"
     r"(" + "|".join(sorted(map(re.escape, _COMER), key=len, reverse=True)) + r")"
     r"\s+el\s+mandado\b", _comer_mandado),

    # --- modismos con verbo (se conjugan solos) ---
    _verbal(("agarr", "ar"), r"la\s+onda", ENTENDER),
    _verbal(("tir", "ar"), r"(?:la\s+)?onda", ("coquete", "ar")),
    _verbal(("ech", "ar"), r"los\s+perros", ("coquete", "ar")),
    _verbal(("sac", "ar"), r"de\s+onda", ("confund", "ir")),
    _verbal(("ech", "ar"), r"(?:la|una)\s+hueva", ("holgazane", "ar"), quitar_reflexivo=True),
    _verbal(("ech", "ar"), r"un\s+coyotito", ("tom", "ar"), " una siesta", quitar_reflexivo=True),
    _verbal(("ech", "ar"), r"aguas", ("vigil", "ar")),
    (r"\b(?:(?P<p>me|te|le|les|nos)\s+)?(?P<v>"
     + "|".join(map(re.escape, _DAR_AVION_FORMAS))
     + r")\s+(?:el\s+)?avi[óo]n\b", _dar_avion),
    _verbal(DAR, r"atole\s+con\s+el\s+dedo", ("engañ", "ar")),
    _verbal(DAR, r"un\s+aventón", ("llev", "ar"), " en coche"),
    _verbal(DAR, r"lata", ("molest", "ar")),
    _verbal(DAR, r"el\s+gatazo", PARECER, " bueno"),
    _verbal(HACER, r"bolas", ("confund", "ir")),
    _verbal(HACER, r"(?:el|un|tremendo)\s+oso", ("pas", "ar"), " vergüenza"),
    _verbal(HACER, r"la\s+barba", ("adul", "ar")),
    _verbal(PONER, r"las\s+pilas", ESFORZAR),
    _verbal(("pas", "ar"), r"de\s+lanza", ("abus", "ar"), quitar_reflexivo=True),
    _verbal(("pas", "ar"), r"de\s+rosca", ("exager", "ar"), quitar_reflexivo=True),
    _verbal(("raj", "ar"), "", RENDIR, pronombres=r"me|te|se|nos"),
    (r"\bponte\s+las\s+pilas\b", "esfuérzate"),
    (r"\bpóngase\s+las\s+pilas\b", "esfuércese"),
    (r"\bpónganse\s+las\s+pilas\b", "esfuércense"),
    (r"\bpongámonos\s+las\s+pilas\b", "esforcémonos"),
    (r"\bcotorre(a|as|an|amos|ar|ando|aba|aban|ó|aron|aste|o)\b", r"convers\1"),
    (r"\bchambe(a|as|an|amos|ar|ando|aba|aban|ó|aron|aste|o)\b", r"trabaj\1"),
    (r"\b(me|te|le|nos|les|lo|la|los|las)\s+trans(ó|aron|a|an|aste|ar)\b", r"\1 estaf\2"),
    (r"\bno\s+(me|te|le|nos|les)\s+(" + "|".join(_mapa(("pel", "ar"), HACER)) + r")\b",
     lambda m: _con_mayuscula(m.group(0), f"no {m.group(1).lower()} {_mapa(('pel', 'ar'), HACER)[m.group(2).lower()]} caso")),
    # "me pelé" = me fui; "me pelé la rodilla" no.
    (r"\b(me|te|se|nos)\s+pel(é|aste|ó|amos|aron)\b(?!\s+(?:el|la|los|las|un|una|mi|tu|su|sus|mis|tus)\b)",
     lambda m: _con_mayuscula(m.group(0), m.group(1).lower() + " " + {
         "é": "fui", "aste": "fuiste", "ó": "fue", "amos": "fuimos", "aron": "fueron"}[m.group(2).lower()])),
    (r"\bla\s+(hace|hacen|hizo|hicieron|hiciste|hice|haces|hago|hagas|haga|hagan)\s+de\s+tos\b",
     r"\1 un escándalo"),
    (r"\bhacerla\s+de\s+tos\b", "hacer un escándalo"),
    (r"\b(me|te|le|nos|les)\s+cay[óo]\s+el\s+veinte\b",
     lambda m: _con_mayuscula(m.group(0), {"me": "entendí", "te": "entendiste", "le": "entendió",
                                           "nos": "entendimos", "les": "entendieron"}[m.group(1).lower()])),
    (r"\b(ca(?:e|en|es|ía|ían|yó|yeron|igo))\s+(?:bien\s+|muy\s+)?(?:gord[oa]s?|de\s+peso|como\s+patada(?:\s+de\s+mula)?)",
     lambda m: _con_mayuscula(m.group(0), _CAER_DESAGRADAR[m.group(1).lower()] + " mucho")),
    (r"\bse\s+(me|te|le|nos|les)\s+hace\s+agua\s+la\s+boca\b", r"se \1 antoja mucho"),
    (r"\bse\s+(me|te|le|nos|les)\s+hizo\s+agua\s+la\s+boca\b", r"se \1 antojó mucho"),
    (r"\bno\s+tiene\s+ni\s+en\s+qu[ée]\s+caerse\s+muerto\b", "es muy pobre"),
    (r"\bno\s+tienen\s+ni\s+en\s+qu[ée]\s+caerse\s+muertos?\b", "son muy pobres"),
    (r"\bno\s+tengo\s+ni\s+en\s+qu[ée]\s+caerme\s+muerto\b", "soy muy pobre"),

    # --- valer / importar ---
    (r"\bme\s+vale\s+(?:madres?|gorro|queso|sorbete|cacahuate|pepino)\b", "no me importa"),
    (r"\b(te|le|les|nos)\s+vale\s+(?:madres?|gorro|queso|sorbete|cacahuate|pepino)\b",
     lambda m: _con_mayuscula(m.group(0), f"no {m.group(1).lower()} importa")),
    (r"\b(?:ya\s+)?vali[óo]\s+(?:madres?|gorro|queso|sorbete|cacahuate|pepino)\b", "se arruinó"),
    (r"\bya\s+valimos\b", "ya no tenemos salvación"),
    (r"\bya\s+val[ií]\b", "ya no tengo salvación"),
    (r"\bme\s+vale(?=\s*[.,;!?]|\s*$)", "no me importa"),

    # --- estados ---
    (r"\b(estoy|estás|está|estamos|están|ando|andas|anda)\s+hasta\s+(?:la\s+madre|el\s+gorro|el\s+copete|la\s+coronilla|las\s+narices)\b",
     r"\1 harto"),
    (r"\b(estoy|estás|ando|andas|andamos|estamos|ponte|se\s+puso|me\s+puse)\s+(?:bien\s+|muy\s+)?"
     r"(?:pedo|pedos|cuete|cuetes|jarra|jarras)\b", r"\1 borracho"),
    (r"\b(está|están|andaba|andaban|estaba|estaban|iba|venía)\s+(?:bien\s+|muy\s+)?(?:pedo|pedos|cuete|cuetes)\b",
     r"\1 borracho"),
    (r"\bhasta\s+las\s+chanclas\b", "muy borracho"),
    (r"\b(" + "|".join(_ESTAR_A_TENER) + r")\s+(?:bien\s+|muy\s+|todo\s+|toda\s+)?crud[oa]s?\b", "__CRUDO__"),
    (r"\b(" + "|".join(_TRAER_A_TENER) + r")\s+(?:una\s+)?(?:bien\s+|tremenda\s+)?cruda\b", "__CRUDA__"),
    (r"\b(estoy|ando|estás|andas|andamos|estamos)\s+(?:bien\s+|muy\s+)?salad[oa]s?\b", "__SALADO__"),
    (r"\bcomo\s+agua\s+para\s+chocolate\b", "furioso"),
    (r"\b(es|son|eres|está|estás|ponte|pónganse|ser|estar)\s+(bien\s+|muy\s+)?(buz[oa]s?)\b", _buzo),
    (r"\bal\s+tiro\b", "atento"),
    (r"\bal\s+brinco\b", "agresivo"),
    (r"\bde\s+malas\b", "de mal humor"),
    (r"\bde\s+pocas\s+pulgas\b", "de muy mal carácter"),
    (r"\bno\s+te\s+agüites\b", "no te pongas triste"),
    (r"\bno\s+se\s+agüiten\b", "no se pongan tristes"),
    (r"\b(me|te|se|nos)\s+agüit(é|aste|ó|amos|aron)\b",
     lambda m: _con_mayuscula(m.group(0), m.group(1).lower() + " " + {
         "é": "puse", "aste": "pusiste", "ó": "puso", "amos": "pusimos", "aron": "pusieron"}[m.group(2).lower()] + " triste")),
    (r"\bagüitad[oa]s?\b", "triste"),

    # --- valoraciones ---
    (r"\bqu[ée]\s+poca\s+madre\b", "qué descaro"),
    (r"\bde\s+poca\s+madre\b", "excelente"),
    (r"\b(est\w*|fue|es|son|era|se\s+ve)\s+de\s+pelos\b", r"\1 excelente"),
    (r"\ba\s+todo\s+dar\b", "excelente"),
    (r"\ba\s+todo\s+mecate\b", "al máximo"),
    (r"\bde\s+la\s+(?:patada|fregada|chingada)\b", "muy mal"),
    (r"\ba\s+la\s+(?:fregada|chingada|goma|porra|verga)\b", "al diablo"),
    (r"\bqu[ée]\s+padre\b", "qué bien"),
    (r"\b(est[áa]|es|son|estuvo|estaba|fue|era|se\s+ve)\s+(?:bien\s+|muy\s+)?padr[ií]simo\b", r"\1 excelente"),
    # "es padre de tres hijos" / "es padre y esposo" sí es papá: se excluye.
    (r"\b(est[áa]|es|estuvo|estaba|fue|era|se\s+ve)\s+(?:bien\s+|muy\s+)?padre\b(?!\s+(?:de|del|y)\b)",
     r"\1 muy bien"),
    (r"\b(est[áa]|es|estuvo|estaba|fue|era)\s+(?:bien\s+|muy\s+)?cañ[óo]n\b", r"\1 muy difícil"),
    (r"\b(est[áa]|es|estuvo|estaba|fue|era|se\s+ve)\s+(?:bien\s+|muy\s+)?gach[oa]\b", r"\1 muy feo"),
    (r"\b(es|son|eres|soy|era)\s+(?:bien\s+|muy\s+)?cod[oa]s?\b", r"\1 muy tacaño"),
    (r"\b(es|son|eres|era|bien|muy|tan|una|un)\s+fresas?\b", r"\1 esnob"),
    (r"\bqu[ée]\s+chido\b", "qué bien"),
    _palabras({"chido": "bueno", "chida": "buena", "chidos": "buenos", "chidas": "buenas",
               "chingón": "excelente", "chingona": "excelente", "chingones": "excelentes",
               "chingonas": "excelentes", "fregón": "excelente", "fregona": "excelente",
               "fregones": "excelentes", "chafa": "de mala calidad", "chafas": "de mala calidad",
               "chingadera": "porquería", "chingaderas": "porquerías",
               "naco": "vulgar", "naca": "vulgar", "nacos": "vulgares", "nacas": "vulgares",
               "fodongo": "desarreglado", "fodonga": "desarreglada"}),

    # --- cantidades ---
    # "un chorro de" no: "un chorro de agua" es literal.
    (r"\bun\s+(?:buen|chingo|friego)\s+de\b", "un montón de"),
    (r"\bun\s+chingo\b", "muchísimo"),
    (r"\bun\s+(?:buen|chorro|friego)\b(?=\s*[.,;!?]|\s*$)", "mucho"),
    _tras({"mucha": "mucho", "poca": "poco", "harta": "harto", "tanta": "tanto", "bastante": "bastante",
           "sin": "sin", "nada de": "nada de", "mi": "mi", "tu": "tu", "su": "su", "la": "el",
           "una buena": "buen", "buena": "buen", "más": "más", "menos": "menos"},
          r"lana\b(?!\s+de\s+(?:oveja|borrego|alpaca))", "dinero"),
    _tras({"una": "un", "la": "el", "esa": "ese", "esta": "este", "qué": "qué", "que": "qué",
           "mi": "mi", "tu": "tu", "su": "su", "otra": "otro", "tremenda": "tremendo"},
          r"bronca\b", "problema"),
    _tras({"un": "una", "el": "la", "otro": "otra", "mi": "mi", "tu": "tu", "su": "su", "ningún": "ninguna",
           "dame": "dame una", "dar": "dar una", "darle": "darle una", "den": "den una", "dé": "dé una",
           "des": "des una", "danos": "danos una", "denme": "denme una"},
          r"chance\b", "oportunidad"),
    (r"\bchance\s+y\b", "quizás"),
    (r"\bchance\b", "oportunidad"),

    # --- exclamaciones y muletillas ---
    (r"\bno\s+te\s+hagas\s+(?:el\s+)?(?:g[üu]ey|wey|tont[oa]|mens[oa]|pendej[oa])\b", "no finjas que no sabes"),
    (r"\bhacerse\s+(?:el\s+)?(?:g[üu]ey|wey|tont[oa]|mens[oa]|pendej[oa])\b", "fingir que no sabe"),
    (r"\bno\s+te\s+hagas\b", "no finjas"),
    (r"\bay\s+(?:g[üu]ey|wey)\b", "vaya"),
    (r"\bh[íi]jole\b", "vaya"),
    (r"\bno\s+(?:mames|mamen|manches|manchen)\b", "no puede ser"),
    (r"\bno\s+(?:friegues|fregues|frieguen)\b", "no molestes"),
    (r"\bni\s+(?:de\s+chiste|madres|maiz|maíz)\b", "de ninguna manera"),
    (r"\bqu[ée]\s+oso\b", "qué vergüenza"),
    (r"\bqu[ée]\s+(?:onda|tranza|pedo)\b", "qué tal"),
    (r"\b(?:quiubo|quihubo|qu[ée]\s+hubo)\b", "hola"),
    (r"¡\s*a\s+(?:hu|g[üu])evo\s*!", "¡claro!"),
    (r"\ba\s+(?:hu|g[üu])evo\s+que\b", "claro que"),
    (r"\ba\s+(?:hu|g[üu])evo\b", "a la fuerza"),
    (r"¿\s*a\s+poco\s+no\s*\?", "¿verdad que sí?"),
    (r"¿\s*a\s+poco\b", "¿de verdad"),
    (r"\bla\s+neta\b", "la verdad"),
    (r"¿\s*neta\s*\?", "¿en serio?"),
    (r"\bneta\b", "en serio"),
    (r"\bal\s+chile\b", "honestamente"),
    (r"\bni\s+modo\b", "ya no se puede hacer nada"),
    (r"\bse\s+me\s+hace\s+que\b", "creo que"),
    (r"\bme\s+late\s+que\b", "creo que"),
    (r"\b(me|te|le|nos|les)\s+late(n)?\b", r"\1 gusta\2"),
    (r"\bsale\s+y\s+vale\b", "de acuerdo"),
    (r"¡\s*sobres\s*!", "¡de acuerdo!"),
    (r"\b[óo]rale\b", "de acuerdo"),
    (r"\bándale\b", "vamos"),
    (r"¡\s*aguas\s*!", "¡cuidado!"),
    (r"¿\s*jalas\b", "¿vienes"),
    (r"¿\s*mande\s*\?", "¿perdón?"),
    (r"\bzafo\b", "yo no"),
    (r"\bnel\b", "no"),
    (r"\bno\s+hay\s+(?:bronca|pedo|clavo|tos)\b", "no hay problema"),
    (r"\b(un|el|ese|este|mi|tu|su|otro|ningún|qué)\s+pedo\b", r"\1 problema"),

    # --- tiempo ---
    (r"\bya\s+mero\b", "casi"),
    (r"\bal\s+rato\b", "más tarde"),
    (r"\bluego\s+luego\b", "inmediatamente"),
    (r"\bde\s+volada\b", "muy rápido"),
    (r"\ben\s+chinga\b", "muy rápido"),
    (r"\ba\s+la\s+mera\s+hora\b", "en el último momento"),
    (r"\bla\s+mera\s+verdad\b", "la verdad"),
    (r"\bel\s+mero\s+mero\b", "el jefe"),
    (r"\bahí\s+nos\s+vidrios\b", "nos vemos"),
    (r"\bnomás\b", "solamente"),

    # --- otras expresiones ---
    (r"\bde\s+pinta\b", "de paseo en lugar de ir a clases"),
    (r"\ba\s+la\s+brava\b", "a la fuerza"),
    (r"\bal\s+aventón\b", "sin cuidado"),
    (r"\bqu[ée]\s+hueva\b", "qué pereza"),
    (r"\bcomo\s+el\s+perro\s+de\s+las\s+dos\s+tortas\b", "sin ninguna de las dos cosas"),
    (r"\b(la|una|esa|otra)\s+peda\b", r"\1 borrachera"),
    (r"\bde\s+cotorreo\b", "por diversión"),
    (r"\bpinches?\s+", ""),

    # --- personas y cosas ---
    (r"\b(mi|tu|su|el|un|este|ese)\s+carnal(?:it[oa])?\b", r"\1 hermano"),
    (r"\b(mi|tu|su|la|una|esta|esa)\s+carnala\b", r"\1 hermana"),
    (r"\b(un|el|mi|tu|su|ese|este|nuevo|otro|buen)\s+jale\b", r"\1 trabajo"),
    (r"\bla\s+chamba\b", "el trabajo"),
    (r"\buna\s+chamba\b", "un trabajo"),
    _palabras({"chamba": "trabajo", "cuate": "amigo", "cuates": "amigos", "cuata": "amiga",
               "compa": "amigo", "compas": "amigos", "chamaco": "niño", "chamaca": "niña",
               "chamacos": "niños", "chamacas": "niñas", "escuincle": "niño", "escuincla": "niña",
               "escuincles": "niños", "morro": "muchacho", "morra": "muchacha", "morros": "muchachos",
               "morras": "muchachas", "chavo": "muchacho", "chava": "muchacha", "chavos": "muchachos",
               "chavas": "muchachas", "vato": "hombre", "vatos": "hombres", "bato": "hombre", "batos": "hombres",
               "güero": "rubio", "güera": "rubia", "güeros": "rubios", "güeras": "rubias",
               "chela": "cerveza", "chelas": "cervezas", "cheve": "cerveza", "cheves": "cervezas",
               "chamarra": "chaqueta", "chamarras": "chaquetas", "pachanga": "fiesta",
               "pachangas": "fiestas", "antro": "club nocturno", "antros": "clubes nocturnos",
               "desmadre": "desorden", "relajo": "desorden"}),
    # "güey" al hablarle a alguien ("¿qué onda, güey?") es "amigo"; si no,
    # "hombre" ("tipo" es ambiguo: también es "clase"). Va después de
    # "hacerse güey" y "ay güey".
    (r"(?:(?<=,\s)|(?<=,)|(?<=¿)|(?<=¡)|^)(?:g[üu]ey|wey)\b|\b(?:g[üu]ey|wey)(?=\s*[,!?¿¡])", "amigo"),
    (r"\bg[üu]ey\b|\bwey\b", "hombre"),
]


# =========================================================
# AMPLIACIÓN: más modismos
# =========================================================

ESTAR = _irregular("estoy", "estás", "está", "estamos", "están", "estuve", "estuviste", "estuvo",
                   "estuvimos", "estuvieron", "estar", "estando", "estaba", "estabas", "estábamos",
                   "estaban", "estado", "esté", "estés", "estemos", "estén")
SER = _irregular("soy", "eres", "es", "somos", "son", "fui", "fuiste", "fue", "fuimos", "fueron",
                 "ser", "siendo", "era", "eras", "éramos", "eran", "sido", "sea", "seas", "seamos", "sean")

# Pretérito de "lucirse" para "te rifaste" / "te volaste la barda".
_LUCIR = {"é": "lucí", "aste": "luciste", "ó": "lució", "amos": "lucimos", "aron": "lucieron"}

# Frases fijas: se buscan tal cual (sin importar mayúsculas ni espacios de más).
FIJOS = {
    "qué buena onda": "qué bien", "qué mala onda": "qué mal",
    "buena onda": "amable", "mala onda": "desagradable",
    "bájale de huevos": "cálmate", "bájale dos rayitas": "cálmate un poco",
    "bájale de crema a tus tacos": "no exageres",
    "ahí la llevamos": "estamos más o menos bien", "ahí la llevo": "estoy más o menos bien",
    "al chas chas": "al contado", "a darle que es mole de olla": "empecemos a trabajar",
    "a ver si como roncas duermes": "a ver si haces lo que dices",
    "con todo y chivas": "con todas sus cosas", "cuando las ranas críen pelo": "nunca",
    "de a gratis": "gratis", "de a tiro": "completamente", "de perdis": "por lo menos",
    "de pilón": "además", "en friega": "muy rápido", "en un dos por tres": "rápidamente",
    "de la cachetada": "muy mal", "hecho la mocha": "muy rápido", "hecho madres": "muy rápido",
    "me lleva la que me trajo": "estoy en un gran problema",
    "me lleva el tren": "estoy en un gran problema", "me lleva la chingada": "estoy en un gran problema",
    "llévatela tranquila": "no te preocupes", "ni fu ni fa": "ni bien ni mal",
    "ni yendo a bailar a chalma": "de ninguna manera",
    "no hay de queso, nomás de papa": "no hay lo que pides",
    "no me cuadra": "no me convence", "no tiene llenadera": "nunca está satisfecho",
    "pa' luego es tarde": "hay que hacerlo ya", "pa luego es tarde": "hay que hacerlo ya",
    "pa' su mecha": "vaya", "pa su mecha": "vaya",
    "se armó la gorda": "se desató un gran problema", "se armó el desmadre": "se desató un gran desorden",
    "se armó la bronca": "se desató una pelea", "sepa la bola": "nadie sabe",
    "vas que vuelas": "vas muy rápido", "y ahí muere": "y ya no hablemos más de eso",
    "ya chole": "ya basta", "ya estuvo bueno": "ya basta", "ya estuvo suave": "ya basta",
    "ya ni la amuelas": "ya exageraste", "ya ni la friegas": "ya exageraste",
    "ni la amuelas": "no exageres", "ni la friegas": "no exageres",
    "y que la burra no era arisca": "ya lo sabía", "eso que ni qué": "por supuesto",
    "de pata de perro": "de paseo", "a la de tres": "al contar tres", "al ahí se va": "sin cuidado",
    "de pura chiripa": "por pura suerte", "por las puras": "sin razón", "de oquis": "en vano",
    "a la gorra": "sin pagar", "a todo lo que da": "al máximo", "un madral": "muchísimo",
    "nel pastel": "no", "qué rollo": "qué tal", "qué show": "qué tal", "qué milanesa": "qué tal",
    "qué gacho": "qué mal", "guácala": "qué asco", "guacala": "qué asco", "guácatelas": "qué asco",
    "ni pedo": "ya no se puede hacer nada", "ahuevo": "claro", "cuál es el pedo": "cuál es el problema",
    "no hay pendiente": "no te preocupes", "con el pendiente": "con la preocupación",
    "la chota": "la policía", "una buena peda": "una gran borrachera",
    "me quedé jetón": "me quedé dormido", "me quedé jetona": "me quedé dormida",
    "se quedó jetón": "se quedó dormido", "se quedó jetona": "se quedó dormida",
    "hacerse el occiso": "fingir no darse cuenta", "se hizo el occiso": "fingió no darse cuenta",
    "te haces el occiso": "finges no darte cuenta", "me hice el occiso": "fingí no darme cuenta",
    "pedir aventón": "pedir que lo lleven", "pidió aventón": "pidió que lo llevaran",
    "¡cámara!": "¡de acuerdo!", "¡simón!": "¡sí!", "simón que sí": "claro que sí",
    "aguas con": "cuidado con", "me cae de madre": "te lo juro",
    "hazme el paro": "ayúdame", "hazme un paro": "ayúdame", "hágame el paro": "ayúdeme",
    "háganme el paro": "ayúdenme", "tírame un paro": "ayúdame", "tíreme un paro": "ayúdeme",
    "hay que chingarle": "hay que trabajar duro", "chingándole": "trabajando duro",
    "no seas gacho": "no seas malo", "no seas gacha": "no seas mala", "no sean gachos": "no sean malos",
    "no seas codo": "no seas tacaño", "no seas coda": "no seas tacaña", "no sean codos": "no sean tacaños",
    "ponte chango": "ponte atento", "pónganse changos": "pónganse atentos",
    # imperativo con pronombre pegado (el _verbal de "changuitos" no lo cubre)
    "hazme changuitos": "deséame suerte", "hazle changuitos": "deséale suerte",
    "háganme changuitos": "deséenme suerte", "hágame changuitos": "deséeme suerte",
    "aguántame tantito": "espérame un momento", "aguántenme tantito": "espérenme un momento",
    "espérame tantito": "espérame un momento", "en lo que me desocupo": "mientras termino lo que estoy haciendo",
}


def _fija(frase: str) -> str:
    patron = r"\s+".join(map(re.escape, frase.split()))
    if frase[0].isalnum():
        patron = r"\b" + patron
    if frase[-1].isalnum():
        patron += r"(?!\w)"
    return patron


_AMPLIACION: list[tuple[str, object]] = [
    *[(_fija(k), v) for k, v in sorted(FIJOS.items(), key=lambda kv: -len(kv[0]))],
    (r"\bno\s+le\s+hace\b(?=\s*[.,;!?]|\s*$)", "no importa"),  # "no le hace daño" no
    (r"\botro\s+rollo\b(?!\s+de\b)", "otro asunto"),             # "otro rollo de papel" no
    (r"\b(estoy|estaba|está|andaba|ando|anda|quedó|quedé|acabó|acabé|terminó|terminé)\s+hasta\s+atrás\b",
     r"\1 muy borracho"),
    (r"\b(es|fue|son|está)\s+una\s+chinga\b", r"\1 muy agotador"),
    (r"\bchingarle\b", "trabajar duro"),
    (r"\bpa'\s*", "para "),
    # verbos
    _verbal(DAR, r"el\s+ancho", SER, " suficientemente bueno"),
    _verbal(DAR, r"el\s+viejazo", ("envejec", "er"), " de golpe"),
    _verbal(PONER, r"los\s+cuernos", SER, " infiel"),
    _verbal(PONER, r"gorro", ("molest", "ar")),
    _verbal(HACER, r"(?:un\s+)?pancho", HACER, " un escándalo"),
    _verbal(HACER, r"de\s+chivo\s+los\s+tamales", ("engañ", "ar")),
    # "cruzar los dedos" es otro gesto; "desear suerte" es literal.
    _verbal(HACER, r"changuitos", ("dese", "ar"), " suerte"),
    _verbal(HACER, r"ojo\s+de\s+hormiga", ("desaparec", "er")),
    _verbal(HACER, r"(?:el|un)\s+paro", ("ayud", "ar")),
    _verbal(("tir", "ar"), r"(?:el|un)\s+paro", ("ayud", "ar")),
    _verbal(("tir", "ar"), r"a\s+le[óo]n", ("ignor", "ar")),
    _verbal(("tir", "ar"), r"de\s+a\s+loco", ("ignor", "ar")),
    _verbal(("sac", "ar"), r"la\s+vuelta", ("evit", "ar")),
    _verbal(("estir", "ar"), r"la\s+pata", ("fallec", "er")),
    _verbal(("aguant", "ar"), r"vara", ("aguant", "ar"), " la presión"),
    _verbal(("ech", "ar"), r"porras", ("anim", "ar")),
    _verbal(("ech", "ar"), r"carrilla", ("burl", "ar"), quitar_reflexivo=True),
    _verbal(("ech", "ar"), r"(?:relajo|desmadre)", ("brome", "ar")),
    _verbal(("ech", "ar"), r"(?:un\s+)?taco\s+de\s+ojo", ("mir", "ar"), " a gente atractiva",
            quitar_reflexivo=True),
    _verbal(("ech", "ar"), r"(?:una\s+jeta|un\s+pestañazo)", ("tom", "ar"), " una siesta",
            quitar_reflexivo=True),
    _verbal(("part", "ir"), r"la\s+madre", ("golpe", "ar"), " muy fuerte"),
    _verbal(("romp", "er"), r"la\s+madre", ("golpe", "ar"), " muy fuerte"),
    _verbal(("apapach", "ar"), "", ("abraz", "ar")),
    _verbal(("achicopal", "ar"), "", ("desanim", "ar")),
    _verbal(("apantall", "ar"), "", ("impresion", "ar")),
    _verbal(("ningune", "ar"), "", ("menospreci", "ar")),
    _verbal(("guacare", "ar"), "", ("vomit", "ar")),
    _verbal(("chique", "ar"), "", ("mim", "ar")),
    _verbal(("encuer", "ar"), "", ("desnud", "ar")),
    _verbal(("piste", "ar"), "", ("beb", "er"), " alcohol"),
    _verbal(("madre", "ar"), "", ("golpe", "ar")),
    _verbal(("pendeje", "ar"), "", ("holgazane", "ar")),
    (r"\bcolg(ó|aron|ar)\s+los\s+tenis\b",
     lambda m: _con_mayuscula(m.group(0), {"ó": "falleció", "aron": "fallecieron", "ar": "fallecer"}[m.group(1).lower()])),
    (r"\btron(é|aste|ó|amos|aron)\s+(el|la)\s+(examen|materia|clase|parcial|final)\b", r"reprob\1 \2 \3"),
    (r"\b(me|te|se|nos)\s+rif(é|aste|ó|amos|aron)\b",
     lambda m: _con_mayuscula(m.group(0), f"{m.group(1).lower()} {_LUCIR[m.group(2).lower()]}")),
    (r"\b(me|te|se|nos)\s+vol(é|aste|ó|amos|aron)\s+la\s+barda\b",
     lambda m: _con_mayuscula(m.group(0), f"{m.group(1).lower()} {_LUCIR[m.group(2).lower()]}")),
    (r"\b(?:me|te|se|nos)\s+ray(é|aste|ó|amos|aron)\b(?!\s+(?:el|la|los|las|un|una|mi|tu|su)\b)",
     lambda m: _con_mayuscula(m.group(0), {"é": "tuve", "aste": "tuviste", "ó": "tuvo", "amos": "tuvimos",
                                           "aron": "tuvieron"}[m.group(1).lower()] + " mucha suerte")),
    (r"\bla\s+(cagué|cagaste|cagó|cagamos|cagaron|regué|regaste|regó|regamos|regaron)\b",
     lambda m: _con_mayuscula(m.group(0), {
         "é": "me equivoqué", "aste": "te equivocaste", "ó": "se equivocó", "amos": "nos equivocamos",
         "aron": "se equivocaron"}[re.sub(r"^(cag|reg)", "", m.group(1).lower()).replace("ué", "é")])),
    (r"\bse\s+(me|te|le|nos|les)\s+fue\s+el\s+avi[óo]n\b", r"se \1 olvidó"),
    (r"\bse\s+(me|te|le|nos|les)\s+bot[óo]\s+la\s+canica\b",
     lambda m: _con_mayuscula(m.group(0), {"me": "me volví loco", "te": "te volviste loco", "le": "se volvió loco",
                                           "nos": "nos volvimos locos", "les": "se volvieron locos"}[m.group(1).lower()])),
    (r"\bse\s+(me|te|le|nos|les)\s+chispote[óo]\b", r"se \1 escapó sin querer"),
    (r"\bse\s+(me|te|le|nos|les)\s+ceb[óo]\b", r"se \1 arruinó"),
    (r"\b(me|te|le|nos|les)\s+agarr[óo]\s+la\s+noche\b",
     lambda m: _con_mayuscula(m.group(0), f"se {m.group(1).lower()} hizo tarde")),
    (r"\b(me|te|le|nos|les)\s+choca(n)?\b", r"\1 molesta\2"),  # "me chocó un carro" no
    (r"\b(me|te|le|nos|les)\s+(da|dio|daba|dan|dieron)\s+cosa\b", r"\1 \2 miedo"),
    (r"\b(me|te|le|nos|les)\s+(da|dio|daba|dan|dieron)\s+pena\b", r"\1 \2 vergüenza"),
    (r"\b(me|te|le|nos|les)\s+(da|dio|daba|dan|dieron)\s+ñ[áa]ñaras\b", r"\1 \2 escalofríos"),
    (r"\bla\s+(hace|hacen|hizo|hicieron|hiciste|hice|haces|hago|hagas|haga|hagan)\s+de\s+jamón\b",
     r"lo \1 más complicado"),
    # valoraciones (con el verbo antes, para no tocar "una papa", "el cura", "una trucha")
    (r"\b(est[áa]|estuvo|es|fue|era)\s+(?:bien\s+|muy\s+)?papa\b", r"\1 muy fácil"),
    (r"\b(est[áa]|estuvo|estaba)\s+de\s+huevos\b", r"\1 excelente"),
    (r"\b(est[áa]|es|estuvo|fue|era)\s+(?:bien\s+|muy\s+)?cabr[óo]n\b", r"\1 muy difícil"),
    (r"\bun\s+cabr[óo]n\b", "un desgraciado"),
    (r"\b(ponte|ponerse|pónganse|bien|muy|estar)\s+(?:trucha|truchas|abusad[oa]s?)\b", r"\1 atento"),
    (r"\b(qu[ée]|bien|muy)\s+(?:cura|cagad[oa])\b",
     lambda m: _con_mayuscula(m.group(0), ("qué" if m.group(1).lower().startswith("qu") else "muy") + " gracioso")),
    (r"\b(estoy|estás|está|estamos|están|ando|andas|anda)\s+(?:bien\s+|todo\s+|toda\s+)?hech[oa]s?\s+bolas\b",
     r"\1 confundido"),
    # dinero y lugares
    _tras({"traes": "traes", "tienes": "tienes", "tengo": "tengo", "traigo": "traigo", "sin": "sin",
           "nada de": "nada de", "poca": "poco", "mucha": "mucho", "una buena": "buen", "la": "el"},
          r"feria\b(?!\s+del?\b)", "dinero"),
    (r"\bni\s+un\s+(?:varo|baro)\b", "ni un peso"),
    (r"\bsin\s+(?:varo|baro|varos|baros)\b", "sin dinero"),
    (r"\bun\s+(?:varo|baro)\b", "un peso"),
    (r"\b(?:varos|baros)\b", "pesos"),
    (r"\b(el|al|del)\s+gabacho\b",
     lambda m: _con_mayuscula(m.group(0), {"el": "", "al": "a ", "del": "de "}[m.group(1).lower()] + "Estados Unidos")),
    (r"\btantito\b", "un poco"),
]

_PALABRAS_NUEVAS = _palabras({
    "menso": "tonto", "mensa": "tonta", "mensos": "tontos", "mensas": "tontas",
    "pendejo": "tonto", "pendeja": "tonta", "pendejos": "tontos", "pendejas": "tontas",
    "pendejada": "tontería", "pendejadas": "tonterías", "metiche": "entrometido", "metiches": "entrometidos",
    "mitote": "escándalo", "sangrón": "antipático", "sangrona": "antipática", "sangrones": "antipáticos",
    "mamón": "presumido", "mamona": "presumida", "mamones": "presumidos",
    "rajón": "cobarde", "rajona": "cobarde", "rajones": "cobardes",
    "ruco": "viejo", "ruca": "vieja", "rucos": "viejos", "rucas": "viejas",
    "tianguis": "mercado ambulante", "tlapalería": "ferretería", "troca": "camioneta", "trocas": "camionetas",
    "chilango": "capitalino", "chilanga": "capitalina", "chilangos": "capitalinos", "chilangas": "capitalinas",
    "gabacho": "estadounidense", "gabacha": "estadounidense", "gabachos": "estadounidenses",
    "huerco": "niño", "huerca": "niña", "huercos": "niños", "huercas": "niñas", "plebada": "muchachada",
    "botana": "aperitivo", "botanas": "aperitivos", "caguama": "cerveza grande", "caguamas": "cervezas grandes",
    "papalote": "cometa", "papalotes": "cometas", "pichicato": "tacaño", "pichicata": "tacaña",
    "sacatón": "cobarde", "hocicón": "hablador", "hocicona": "habladora",
    "lambiscón": "adulador", "lambiscona": "aduladora", "gandalla": "abusivo", "gandallas": "abusivos",
    "ñero": "vulgar", "ñera": "vulgar", "ñeros": "vulgares",
    "chulo": "bonito", "chula": "bonita", "chulos": "bonitos", "chulas": "bonitas",
    "despapaye": "desorden", "madrazo": "golpe fuerte", "madrazos": "golpes fuertes",
    "agarrón": "pleito", "agarrones": "pleitos", "jefecita": "mamá", "jefita": "mamá",
    "jetón": "dormido", "jetona": "dormida", "cuico": "policía", "cuicos": "policías",
})

# =========================================================
# EXPRESIONES HECHAS DEL ESPAÑOL GENERAL (no solo mexicanas)
# =========================================================
# Las frases 4 y 5 del profesor no tienen modismos mexicanos pero sí
# expresiones hechas que TranslateGemma traduce literal ("rascarnos la
# barriga", "hacer de tripas corazón", "un ojo de la cara") y una ironía.

TENDER = _irregular("tiendo", "tiendes", "tiende", "tendemos", "tienden", "tendí", "tendiste", "tendió",
                    "tendimos", "tendieron", "tender", "tendiendo", "tendía", "tendías", "tendíamos",
                    "tendían", "tendido", "tienda", "tiendas", "tendamos", "tiendan")

_LLEGAR = {"eres": "Llegas", "es": "Llega", "son": "Llegan", "sois": "Llegáis"}
_HABLAR_CLARO = {"tengo": "hablo", "tienes": "hablas", "tiene": "habla", "tenemos": "hablamos",
                 "tienen": "hablan"}

_GENERALES: list[tuple[str, object]] = [
    # ironía: "¡Qué puntual eres! ... llevamos una hora esperándote" = llegas tarde.
    # Solo si la misma frase habla de estar esperando; si no, es un elogio.
    (r"¡\s*qu[ée]\s+puntual\s+(eres|es|son|sois)\s*!(?=.{0,80}\besper(?:ándote|ándolo|ándola|ándolos|ándote|ando)\b)",
     lambda m: f"¡{_LLEGAR[m.group(1).lower()]} muy tarde!"),
    (r"\bapenas\s+(llevamos|llevo|lleva|llevan)\b(?=[^.!?]{0,40}\besper)", r"ya \1"),
    (r"(?<=,)\s*total\s*,", " de todos modos,"),
    (r"\btodo\s+el\s+tiempo\s+del\s+mundo\b", "muchísimo tiempo"),
    (r"\bno\s+hay\s+mal\s+que\s+por\s+bien\s+no\s+venga\b", "de algo malo siempre sale algo bueno"),
    (r"\bpor\s+si\s+las\s+moscas\b", "por si acaso"),
    (r"\bde\s+buenas\s+a\s+primeras\b", "de repente"),
    (r"\b(est\w*)\s+entre\s+la\s+espada\s+y\s+la\s+pared\b", r"\1 en una situación muy difícil"),
    (r"\b(est\w*)\s+en\s+las\s+nubes\b", r"\1 distraído"),
    (r"\b(es|son|fue|era|será|está|estuvo)\s+pan\s+comido\b", r"\1 muy fácil"),
    (r"\b(llueve|llovía|llovió|lloverá|lloviendo)\s+a\s+cántaros\b", r"\1 muchísimo"),
    (r"\bno\s+(tengo|tienes|tiene|tenemos|tienen)\s+pelos\s+en\s+la\s+lengua\b",
     lambda m: _con_mayuscula(m.group(0), _HABLAR_CLARO[m.group(1).lower()] + " con total franqueza")),
    (r"\b(cuesta|cuestan|costó|costaron|costaba|costaban|costado|costar|cueste|cuesten|costaría|costará)"
     r"\s+un\s+(?:ojo(?:\s+de\s+la\s+cara)?|riñón)\b", r"\1 muchísimo"),
    (r"\bun\s+ojo\s+de\s+la\s+cara\b", "muchísimo"),
    # con verbo (se conjugan solos, también "dándome", "tomándome")
    _verbal(TENDER, r"la\s+mano\b(?!\s+para\s+salud)", ("ayud", "ar")),  # saludar de mano no
    _verbal(DAR, r"la\s+espalda", ("abandon", "ar")),
    _verbal(HACER, r"de\s+tripas\s+coraz[óo]n", SER, " valiente"),
    _verbal(HACER, r"de\s+rogar", ("tard", "ar"), " a propósito", quitar_reflexivo=True),
    _verbal(("rasc", "ar"), r"la\s+(?:barriga|panza)", ("holgazane", "ar"), quitar_reflexivo=True),
    _verbal(("met", "er"), r"la\s+pata", ("comet", "er"), " un error"),
    _verbal(("tom", "ar"), r"el\s+pelo", ("engañ", "ar")),
    _verbal(DAR, r"gato\s+por\s+liebre", ("engañ", "ar")),
]

# =========================================================
# MODISMOS DE LAS PRUEBAS DEL EQUIPO (41 frases, dic 2026)
# =========================================================
# Los que la cadena tradujo literal o, peor, al revés: "se hizo de la vista
# gorda" regresó como "nos vigiló" y "tiene mano izquierda" como "no tiene
# habilidad".

ACERTAR = _irregular("acierto", "aciertas", "acierta", "acertamos", "aciertan", "acerté", "acertaste",
                     "acertó", "acertamos", "acertaron", "acertar", "acertando", "acertaba", "acertabas",
                     "acertábamos", "acertaban", "acertado", "acierte", "aciertes", "acertemos", "acierten")
DESCUBRIR = {**_formas("descubr", "ir"), "part": "descubierto"}

_OBJETO_A_TONICO = {"me": "mí", "te": "ti", "le": "él", "lo": "él", "la": "ella", "nos": "nosotros",
                    "les": "ellos", "los": "ellos", "las": "ellas"}
_OBJETO_DIRECTO = {"le": "lo", "les": "los"}
_TRAER_DESCONFIAR = {"trae": ("desconfía", "vigila"), "traen": ("desconfían", "vigilan"),
                     "traía": ("desconfiaba", "vigilaba"), "traían": ("desconfiaban", "vigilaban"),
                     "tiene": ("desconfía", "vigila"), "tienen": ("desconfían", "vigilan"),
                     "traes": ("desconfías", "vigilas"), "traigo": ("desconfío", "vigilo")}


def _ceja(m: re.Match) -> str:
    """"el jefe nos trae entre ceja y ceja" -> "el jefe desconfía de nosotros y nos vigila"."""
    p, v = m.group(1).lower(), m.group(2).lower()
    desconfiar, vigilar = _TRAER_DESCONFIAR[v]
    return _con_mayuscula(m.group(0), f"{desconfiar} de {_OBJETO_A_TONICO[p]} y "
                                      f"{_OBJETO_DIRECTO.get(p, p)} {vigilar}")


_ECHAR_HABLAR = {"echó": "habló", "echa": "habla", "echan": "hablan", "echaron": "hablaron",
                 "echaste": "hablaste", "eché": "hablé", "echaba": "hablaba", "echando": "hablando"}


def _echar_tierra(m: re.Match) -> str:
    """"me echó tierra con la maestra" -> "habló mal de mí con la maestra"."""
    p, aux, v = m.group(1).lower(), m.group(2) or "", m.group(3).lower()
    return _con_mayuscula(m.group(0), f"{aux}{_ECHAR_HABLAR[v]} mal de {_OBJETO_A_TONICO[p]}")


_ESTAR_AUX = "estoy|estás|está|estamos|están|ando|andas|anda|andamos|andan|estaba|estabas|estaban"


def _dar_avion_aux(m: re.Match) -> str:
    """"me estás dando el avión" -> "estás fingiendo escucharme" (el pronombre
    va pegado a "escuchar"; antes quedaba "me estás fingiendo escuchar")."""
    p, aux = m.group(1).lower(), m.group(2).lower()
    return _con_mayuscula(m.group(0), f"{_ANDAR.get(aux, aux)} fingiendo escuchar{_OBJETO_DIRECTO.get(p, p)}")


_CARGAR_ABUSAR = _mapa(("carg", "ar"), ("abus", "ar"))
_CARGAR_SER = _mapa(("carg", "ar"), SER)
_CARGAR_FORMAS = "|".join(sorted(map(re.escape, _CARGAR_ABUSAR), key=len, reverse=True))


def _cargar_palo(m: re.Match) -> str:
    """"cargar el palo" / "cargar la mano" = ser abusivo, pasarse con alguien.
    Con pronombre dice con quién: "le cargó el palo" -> "abusó de él";
    sin pronombre: "cargar el palo" -> "ser abusivo"."""
    p, v = (m.group("p") or "").lower(), m.group("v").lower()
    if m.group("a"):  # "le cargó el palo a su hermano" -> "abusó de su hermano"
        return _con_mayuscula(m.group(0), _CARGAR_ABUSAR[v] + (" del" if m.group("a").lower() == "al" else " de"))
    if p:
        return _con_mayuscula(m.group(0), f"{_CARGAR_ABUSAR[v]} de {_OBJETO_A_TONICO[p]}")
    return _con_mayuscula(m.group(0), _CARGAR_SER[v] + " abusivo")


_PRUEBAS_EQUIPO: list[tuple[str, object]] = [
    (r"\b(?:(?P<p>me|te|le|nos|les)\s+)?(?P<v>" + _CARGAR_FORMAS + r")\s+(?:el\s+(?:pinche\s+)?palo|la\s+mano)\b(?:\s+(?P<a>al?)\b)?",
     _cargar_palo),
    (r"\b(me|te|le|nos|les)\s+(" + _ESTAR_AUX + r")\s+dando\s+(?:el\s+)?avi[óo]n\b", _dar_avion_aux),
    (r"\b(me|te|le|lo|la|nos|les|los|las)\s+(trae|traen|traía|traían|traes|traigo|tiene|tienen)"
     r"\s+entre\s+ceja\s+y\s+ceja\b", _ceja),
    (r"\b(me|te|le|nos|les)\s+((?:está|están|anda|andan)\s+)?(echó|echa|echan|echaron|echaste|eché|echaba|echando)"
     r"\s+tierra\b", _echar_tierra),
    _verbal(("cach", "ar"), r"en\s+la\s+movida", DESCUBRIR, " haciendo algo indebido"),
    (r"\b(ir|va\s+a\s+ir|van\s+a\s+ir|fue|iba|irá|vaya)\s+como\s+en\s+feria\b", r"\1 muy mal"),
    (r"\b(traigo|traes|trae|traemos|traen|tengo|tienes|tiene|tenemos|tienen)\s+la\s+cabeza\s+hecha\s+bolas\b",
     lambda m: _con_mayuscula(m.group(0), {"traigo": "estoy", "tengo": "estoy", "traes": "estás",
                                           "tienes": "estás", "trae": "está", "tiene": "está",
                                           "traemos": "estamos", "tenemos": "estamos", "traen": "están",
                                           "tienen": "están"}[m.group(1).lower()] + " confundido")),
    (r"\bno\s+(doy|das|da|damos|dan|di|diste|dio|daba|daban)\s+(?:pie\s+con\s+bola|una(?=\s*(?:con|en)\b|\s*[.,;!?]|\s*$))",
     lambda m: _con_mayuscula(m.group(0), "no " + _mapa(DAR, HACER)[m.group(1).lower()] + " nada bien")),
    # sarcasmo: "clarísima como el agua de charco" = nada clara
    (r"\b(quedó|quedaron|está|están|es|son|estuvo|fue)\s+clar(?:ísim)?([oa]s?)\s+como\s+(?:el\s+)?agua\s+de\s+charco\b",
     lambda m: _con_mayuscula(m.group(0), f"no {m.group(1).lower()} nada clar{m.group(2).lower()}")),
    _verbal(("tir", "ar"), r"la\s+toalla(?!\s+(?:al|en|sobre|por)\b)", ("abandon", "ar")),
    (r"\ba\s+la\s+primera\s+de\s+cambio\b", "a la primera dificultad"),
    _verbal(PONER, r"toda\s+la\s+carne\s+en\s+el\s+asador", ("arriesg", "ar"), " todo"),
    (r"\ba\s+lo\s+hecho,?\s+pecho\b", "hay que aceptar las consecuencias de lo que ya pasó"),
    (r"\b(estoy|estás|estamos|ando|andas|andamos|estaré|estarás|estaremos)\s+frit[oa]s?\b",
     r"\1 en un gran problema"),
    _verbal(DAR, r"en\s+el\s+clavo", ACERTAR),
    (r"\b(sali[óo]|sale|salir|salen|salieron)\s+con\s+su\s+domingo\s+siete\b",
     lambda m: _con_mayuscula(m.group(0), {"salió": "quedó", "salio": "quedó", "sale": "queda",
                                           "salir": "quedar", "salen": "quedan", "salieron": "quedaron"}
                              [m.group(1).lower()] + " embarazada sin estar casada")),
    (r"\b((?:est|and)\w*)\s+(?:en\s+las\s+nubes|en\s+la\s+baba|en\s+la\s+luna|chiflando\s+en\s+la\s+loma)\b",
     r"\1 distraído"),
    _verbal(HACER, r"de\s+la\s+vista\s+gorda", FINGIR, " no ver", quitar_reflexivo=True),
    (r"\b(tengo|tienes|tiene|tenemos|tienen|tenía|tenían|tener)\s+la\s+sart[ée]n\s+por\s+el\s+mango\b",
     r"\1 el control"),
    (r"\b((?:est|and)\w*)\s+de\s+capa\s+ca[íi]da\b", r"\1 desanimado"),
    (r"\b(qued\w+)\s+con\s+los\s+brazos\s+cruzados\b", r"\1 sin hacer nada"),
    (r"\b(tengo|tienes|tiene|tenemos|tienen|tenía|tenían|tener)\s+(?:mucha\s+)?mano\s+izquierda\b",
     r"\1 mucha habilidad diplomática"),
    (r"\b(ve|vaya|vayan|vamos|ir|va|fue|vete)\s+al\s+grano\b",
     lambda m: _con_mayuscula(m.group(0), {"ve": "habla", "vete": "habla", "vaya": "hable", "vayan": "hablen",
                                           "vamos": "hablemos", "ir": "hablar", "va": "habla", "fue": "habló"}
                              [m.group(1).lower()] + " directamente")),
    (r"\ben\s+la\s+cuerda\s+floja\b", "en riesgo"),
    _verbal(HACER, r"leña\s+del\s+árbol\s+caído", ("atac", "ar"), " a alguien que ya estaba derrotado"),
    _verbal(("sac", "ar"), r"los\s+trapitos\s+(?:sucios\s+)?al\s+sol", ("revel", "ar"), " los secretos vergonzosos"),
    _verbal(("mord", "er"), r"la\s+lengua", ("call", "ar")),
    (r"\bun\s+humor\s+de\s+perros\b", "un humor muy malo"),
    _verbal(PONER, r"el\s+dedo\s+en\s+la\s+llaga", ("mencion", "ar"), " el tema más doloroso"),
    (r"\b(me|te|se|nos)\s+(voy|vas|va|vamos|van|fui|fuiste|fue|fueron|iba|iban)\s+por\s+la\s+tangente\b",
     lambda m: _con_mayuscula(m.group(0), {"voy": "evado", "vas": "evades", "va": "evade", "vamos": "evadimos",
                                           "van": "evaden", "fui": "evadí", "fuiste": "evadiste", "fue": "evadió",
                                           "fueron": "evadieron", "iba": "evadía", "iban": "evadían"}
                              [m.group(2).lower()] + " el tema")),
    (r"\bment(ar|ando|ó|aron|a|an|é|aste)\s+(?:la|su)\s+madre\b", r"insult\1"),
    # "ahí viene la choncha" = la maestra (lo dicen los niños en la escuela).
    # "concha" solo junto a viene/llegó/ahí está: "una concha de mar" o el pan no.
    (r"\bla\s+choncha\b", "la maestra"),
    (r"\b(viene|vino|llega|llegó|ahí\s+está|ya\s+está|ya\s+viene)\s+la\s+concha\b", r"\1 la maestra"),
    (r"\bcomo\s+gord[oa]\s+en\s+tobog[áa]n\b", "muy rápido"),
    # el "tantito" suelto va al final de _AMPLIACION, después de "aguántame tantito"
]

# Primero las expresiones generales y la ampliación (frases largas y
# específicas); las palabras sueltas nuevas al final, antes de "güey".
# Las de las pruebas del equipo van antes que todo: "dando el avión" con
# auxiliar tiene que ganarle a la regla general de "dar el avión".
_REGLAS_TEXTO = (_PRUEBAS_EQUIPO + _GENERALES + _AMPLIACION + _REGLAS_TEXTO[:-2]
                 + [_PALABRAS_NUEVAS, *_REGLAS_TEXTO[-2:]])


def _compilar():
    reglas = []
    for patron, reemplazo in _REGLAS_TEXTO:
        if reemplazo == "__CRUDO__":
            reemplazo = lambda m: _con_mayuscula(m.group(0), _ESTAR_A_TENER[m.group(1).lower()] + " resaca")
        elif reemplazo == "__CRUDA__":
            reemplazo = lambda m: _con_mayuscula(m.group(0), _TRAER_A_TENER[m.group(1).lower()] + " resaca")
        elif reemplazo == "__SALADO__":
            reemplazo = lambda m: _con_mayuscula(m.group(0), _ESTAR_A_TENER[m.group(1).lower()] + " mala suerte")
        reglas.append((re.compile(patron, _I), reemplazo))
    return reglas


REGLAS = _compilar()


def interpretar(frase: str) -> tuple[str, list[tuple[str, str]]]:
    """Regresa la frase con los modismos en español neutro y la lista de
    cambios (modismo, reemplazo), para mostrarlos. Sin modismos regresa la
    frase igual y una lista vacía."""
    cambios = []

    def aplicar(regla_reemplazo):
        def reemplazar(m: re.Match) -> str:
            if callable(regla_reemplazo):
                nuevo = regla_reemplazo(m)
            else:
                nuevo = _con_mayuscula(m.group(0), m.expand(regla_reemplazo))
            cambios.append((m.group(0), nuevo))
            return nuevo
        return reemplazar

    texto = frase
    for patron, reemplazo in REGLAS:
        texto = patron.sub(aplicar(reemplazo), texto)
    texto = re.sub(r"\s{2,}", " ", texto)
    return texto, cambios


# =========================================================
# PRUEBAS: (entrada, lo que debe salir). Las que deben quedar IGUAL son las
# trampas: palabras con doble sentido usadas en su sentido normal.
# =========================================================

PRUEBAS = [
    # la frase del profesor y variaciones
    ("Ahorita que llegue, échame la mano con el trabajo, porque me agarraron en curva y ya me anda comiendo el mandado.",
     "Cuando llegue, ayúdame con el trabajo, porque me sorprendieron sin estar preparado y ya alguien se me está adelantando."),
    ("Nos agarró en curva el examen y ya nos anda comiendo el mandado.",
     "Nos sorprendió sin estar preparados el examen y ya alguien se nos está adelantando."),
    ("Écheme la manita con esto.", "Ayúdeme con esto."),
    ("Me echaron la mano mis cuates.", "Me ayudaron mis amigos."),
    ("Ya le comieron el mandado a mi primo.", "Ya se le adelantaron a mi primo."),
    ("No me comas el mandado.", "No te me adelantes."),
    ("Me agarraron bien en curva.", "Me sorprendieron sin estar preparado."),
    ("La agarró en curva.", "La sorprendió sin estar preparada."),
    # verbos conjugados
    ("Le tiró la onda a Ana.", "Le coqueteó a Ana."),
    ("Le va a tirar la onda.", "Le va a coquetear."),
    ("Le está echando los perros a mi hermana.", "Le está coqueteando a mi hermana."),
    ("No agarré la onda.", "No entendí."),
    ("¿Agarras la onda?", "¿Entiendes?"),
    ("Me sacó de onda lo que dijiste.", "Me confundió lo que dijiste."),
    ("Me eché la hueva todo el día.", "Holgazaneé todo el día."),
    ("Me dio el avión.", "Fingió escucharme."),
    ("Les dimos el avión.", "Fingimos escucharlos."),
    ("Le dimos el avión al profe.", "Fingimos escuchar al profe."),
    ("Me estás comiendo el mandado.", "Te me estás adelantando."),
    ("Güey, ¿me haces un paro?", "Amigo, ¿me ayudas?"),
    ("Dale el avión.", "Finge escucharlo."),
    ("Nos dieron atole con el dedo.", "Nos engañaron."),
    ("¿Me das un aventón?", "¿Me llevas en coche?"),
    ("Me hice bolas con la tarea.", "Me confundí con la tarea."),
    ("Hice el oso enfrente de todos.", "Pasé vergüenza enfrente de todos."),
    ("Me puse las pilas.", "Me esforcé."),
    ("Ponte las pilas.", "Esfuérzate."),
    ("Échale ganas.", "Esfuérzate."),
    ("Le eché ganas al examen.", "Me esforcé en el examen."),
    ("Échale ganas a la escuela.", "Esfuérzate en la escuela."),
    ("Te pasaste de lanza.", "Abusaste."),
    ("No te rajes.", "No te rindas."),
    ("Se rajó a la mera hora.", "Se rindió en el último momento."),
    ("Me cayó el veinte hasta ayer.", "Entendí hasta ayer."),
    ("Ese tipo me cae gordo.", "Ese tipo me desagrada mucho."),
    ("Me cayeron gordos.", "Me desagradaron mucho."),
    ("No me pela.", "No me hace caso."),
    ("Me pelé temprano.", "Me fui temprano."),
    ("Se me hace agua la boca.", "Se me antoja mucho."),
    ("Ya valió madre.", "Se arruinó."),
    # estados
    ("Ando bien crudo.", "Tengo resaca."),
    ("Traigo una cruda horrible.", "Tengo resaca horrible."),
    ("Ando bien salado.", "Tengo mala suerte."),
    ("Estaba bien pedo.", "Estaba borracho."),
    ("Estoy hasta la madre de este trabajo.", "Estoy harto de este trabajo."),
    ("No te agüites.", "No te pongas triste."),
    # valoraciones y cantidades
    ("La fiesta estuvo bien padre.", "La fiesta estuvo muy bien."),
    ("Está de poca madre.", "Está excelente."),
    ("Es bien codo.", "Es muy tacaño."),
    ("Gana mucha lana.", "Gana mucho dinero."),
    ("Tengo una bronca.", "Tengo un problema."),
    ("Dame chance.", "Dame una oportunidad."),
    ("Me gustó un chorro.", "Me gustó mucho."),
    ("Había un buen de gente.", "Había un montón de gente."),
    ("No mames, ¿neta?", "No puede ser, ¿en serio?"),
    ("¿Qué onda, güey?", "¿Qué tal, amigo?"),
    ("Ese güey me debe dinero.", "Ese hombre me debe dinero."),
    ("Es bien buzo.", "Es muy astuto."),
    ("Ponte buza.", "Ponte atenta."),
    ("Ya valimos.", "Ya no tenemos salvación."),
    ("Nos estuvimos cotorreando.", "Nos estuvimos conversando."),
    ("Nos fuimos de pinta.", "Nos fuimos de paseo en lugar de ir a clases."),
    ("Vamos por unas chelas al antro.", "Vamos por unas cervezas al club nocturno."),
    # TRAMPAS: no deben cambiar
    ("Mi padre es muy estricto.", None),
    ("Juan es padre de tres hijos.", None),
    ("Salió un chorro de agua de la llave.", None),
    ("Me duele el codo.", None),
    ("La carne está cruda.", None),
    ("La sopa está salada.", None),
    ("Compré un suéter de lana de oveja.", None),
    ("Me pelé la rodilla.", None),
    ("Me comí unas fresas.", None),
    ("Hizo un buen trabajo.", None),
    ("Me senté en el banco frente al banco mientras esperaba que me aprobaran el préstamo.", None),
    ("Mañana iremos al mercado a comprar algunas frutas, siempre y cuando no llueva.", None),
    # --- ampliación ---
    ("Es muy buena onda.", "Es muy amable."),
    ("Qué mala onda que no viniste.", "Qué mal que no viniste."),
    ("¿Me tiras un paro?", "¿Me ayudas?"),
    ("Hazme el paro.", "Ayúdame."),
    ("Me hizo el paro con la tarea.", "Me ayudó con la tarea."),
    ("Me tiró a león.", "Me ignoró."),
    ("Me saca la vuelta.", "Me evita."),
    ("No da el ancho.", "No es suficientemente bueno."),
    ("Le puso los cuernos.", "Le fue infiel."),
    ("Ya estiró la pata.", "Ya falleció."),
    ("Me pone gorro.", "Me molesta."),
    ("Hizo un pancho.", "Hizo un escándalo."),
    ("Nos hizo de chivo los tamales.", "Nos engañó."),
    ("Hay que aguantar vara.", "Hay que aguantar la presión."),
    ("Le echamos porras.", "Le animamos."),
    ("Se echó un taco de ojo.", "Miró a gente atractiva."),
    ("Me voy a echar una jeta.", "Me voy a tomar una siesta."),
    ("Dame un apapacho.", "Dame un abrazo."),
    ("Se achicopaló.", "Se desanimó."),
    ("Me ningunearon.", "Me menospreciaron."),
    ("Te rifaste.", "Te luciste."),
    ("La cagué.", "Me equivoqué."),
    ("Se me fue el avión.", "Se me olvidó."),
    ("Se le botó la canica.", "Se volvió loco."),
    ("Se me chispoteó.", "Se me escapó sin querer."),
    ("Me agarró la noche.", "Se me hizo tarde."),
    ("Me choca que hagas eso.", "Me molesta que hagas eso."),
    ("Me da pena hablar en público.", "Me da vergüenza hablar en público."),
    ("El examen estuvo papa.", "El examen estuvo muy fácil."),
    ("Está cabrón.", "Está muy difícil."),
    ("Ponte trucha.", "Ponte atento."),
    ("Está bien cura.", "Está muy gracioso."),
    ("Estoy hecho bolas.", "Estoy confundido."),
    ("No seas gacho.", "No seas malo."),
    ("No seas mamón.", "No seas presumido."),
    ("No te hagas pendejo.", "No finjas que no sabes."),
    ("¿Traes feria?", "¿Traes dinero?"),
    ("No tengo ni un varo.", "No tengo ni un peso."),
    ("Se fue al gabacho.", "Se fue a Estados Unidos."),
    ("Troné la materia.", "Reprobé la materia."),
    ("Ya chole con eso.", "Ya basta con eso."),
    ("Lo hizo de a gratis.", "Lo hizo gratis."),
    ("Sepa la bola.", "Nadie sabe."),
    ("Guácala, qué es eso.", "Qué asco, qué es eso."),
    ("Fuimos al tianguis.", "Fuimos al mercado ambulante."),
    ("Pa' luego es tarde.", "Hay que hacerlo ya."),
    ("Vamos pa' la casa.", "Vamos para la casa."),
    ("Le partió la madre.", "Le golpeó muy fuerte."),
    ("Acabó hasta atrás.", "Acabó muy borracho."),
    ("No le hace.", "No importa."),
    # expresiones del español general (frases 4 y 5 del profesor)
    ("¡Qué puntual eres! Apenas llevamos una hora esperándote. Pero no te preocupes, total, tenemos todo "
     "el tiempo del mundo para rascarnos la barriga mientras tú te haces de rogar.",
     "¡Llegas muy tarde! Ya llevamos una hora esperándote. Pero no te preocupes, de todos modos, tenemos "
     "muchísimo tiempo para holgazanear mientras tú tardas a propósito."),
    ("Si hubiera sabido que quien me tendió la mano terminaría dándome la espalda, habría hecho de tripas "
     "corazón y seguido adelante, aunque me hubiera costado un ojo de la cara; después de todo, no hay mal "
     "que por bien no venga.",
     "Si hubiera sabido que quien me ayudó terminaría abandonándome, habría sido valiente y seguido "
     "adelante, aunque me hubiera costado muchísimo; después de todo, de algo malo siempre sale algo bueno."),
    ("Me estás tomando el pelo.", "Me estás engañando."),
    ("Metí la pata.", "Cometí un error."),
    ("Estoy hasta las narices.", "Estoy harto."),
    ("No tiene pelos en la lengua.", "Habla con total franqueza."),
    ("Está lloviendo a cántaros.", "Está lloviendo muchísimo."),
    ("El examen fue pan comido.", "El examen fue muy fácil."),
    ("Siempre está en las nubes.", "Siempre está distraído."),
    ("Lleva paraguas por si las moscas.", "Lleva paraguas por si acaso."),
    # trampas de las expresiones generales
    ("Le tendió la mano para saludarlo.", None),
    ("¡Qué puntual eres! Llegaste antes que todos.", None),
    ("Apenas llevamos dos días en la ciudad.", None),
    ("Total, son cinco pesos.", None),
    ("Me duele la espalda.", None),
    # trampas de la ampliación
    ("El cura de la iglesia es amable.", None),
    ("Pescamos una trucha en el río.", None),
    ("Fuimos a la feria del pueblo.", None),
    ("Comí una papa al horno.", None),
    ("Mi jefe es muy estricto.", None),
    ("Me compré unos tenis.", None),
    ("Le eché sal a la sopa.", None),
    ("Tiró la basura.", None),
    ("Dio un paso adelante.", None),
    ("Puso los platos en la mesa.", None),
    ("Saqué la basura.", None),
    ("El carro chocó contra el poste.", None),
    ("Estiró las piernas.", None),
    ("Hizo la tarea.", None),
    ("Eso no le hace daño.", None),
    ("Compré otro rollo de papel.", None),
    ("Se sentó hasta atrás del salón.", None),
    ("Me pegó la pelota.", None),
    ("Rayé la pared sin querer.", None),
    # pruebas del equipo (dic 2026): 31 frases del Excel y 10 frases difíciles
    ("Hazme changuitos para que me den el trabajo.", "Deséame suerte para que me den el trabajo."),
    ("Le hice changuitos.", "Le deseé suerte."),
    ("¿Por qué me estás dando el avión?", "¿Por qué estás fingiendo escucharme?"),
    ("Le están dando el avión.", "Están fingiendo escucharlo."),
    ("Andas en las nubes, ni me escuchaste.", "Andas distraído, ni me escuchaste."),
    ("Ya deja de estar en la baba y pon atención.", "Ya deja de estar distraído y pon atención."),
    ("Mi hermano siempre anda chiflando en la loma.", "Mi hermano siempre anda distraído."),
    ("Aguántame tantito en lo que me desocupo.", "Espérame un momento mientras termino lo que estoy haciendo."),
    ("Dame tantito.", "Dame un poco."),
    ("Hoy traigo la cabeza hecha bolas y no doy una con este proyecto.",
     "Hoy estoy confundido y no hago nada bien con este proyecto."),
    ("Hoy no doy pie con bola en el examen.", "Hoy no hago nada bien en el examen."),
    ("El jefe ya nos trae entre ceja y ceja.", "El jefe ya desconfía de nosotros y nos vigila."),
    ("Si nos vuelve a cachar en la movida, nos va a ir como en feria.",
     "Si nos vuelve a descubrir haciendo algo indebido, nos va a ir muy mal."),
    ("Quedó clarísima como el agua de charco.", "No quedó nada clara."),
    ("Ibas a tirar la toalla a la primera de cambio.", "Ibas a abandonar a la primera dificultad."),
    ("No habría puesto toda la carne en el asador.", "No habría arriesgado todo."),
    ("Pero bueno, a lo hecho, pecho.", "Pero bueno, hay que aceptar las consecuencias de lo que ya pasó."),
    ("Si el jefe ve este error, estoy frito.", "Si el jefe ve este error, estoy en un gran problema."),
    ("Diste en el clavo.", "Acertaste."),
    ("Salió con su domingo siete.", "Quedó embarazada sin estar casada."),
    ("El guardia se hizo de la vista gorda.", "El guardia fingió no ver."),
    ("Tenemos la sartén por el mango.", "Tenemos el control."),
    ("Anda de capa caída.", "Anda desanimado."),
    ("No te quedes con los brazos cruzados.", "No te quedes sin hacer nada."),
    ("Mi compañera me echó tierra con la maestra.", "Mi compañera habló mal de mí con la maestra."),
    ("Mi papá tiene mano izquierda con los clientes.", "Mi papá tiene mucha habilidad diplomática con los clientes."),
    ("Ve al grano.", "Habla directamente."),
    ("Mi puesto está en la cuerda floja.", "Mi puesto está en riesgo."),
    ("Hicieron leña del árbol caído.", "Atacaron a alguien que ya estaba derrotado."),
    ("Sacó los trapitos al sol.", "Reveló los secretos vergonzosos."),
    ("Me mordí la lengua.", "Me callé."),
    ("Trae un humor de perros.", "Trae un humor muy malo."),
    ("Le puso el dedo en la llaga.", "Le mencionó el tema más doloroso."),
    ("Se va por la tangente.", "Evade el tema."),
    ("Te están mentando la madre.", "Te están insultando."),
    ("Tengo unas ganas de cargar el pinche palo.", "Tengo unas ganas de ser abusivo."),
    ("Le cargó el palo a su hermano.", "Abusó de su hermano."),
    ("Les cargan la mano a los nuevos.", "Abusan de los nuevos."),
    ("No me cargues la mano.", "No abuses de mí."),
    ("Siempre carga el palo.", "Siempre es abusivo."),
    ("Ahí viene la choncha.", "Ahí viene la maestra."),
    ("Allí viene la concha.", "Allí viene la maestra."),
    ("Se fue como gorda en tobogán.", "Se fue muy rápido."),
    # trampas de las pruebas del equipo
    ("Encontré una concha en la playa.", None),
    ("Compré una concha de vainilla.", None),
    ("Cargó la caja hasta el coche.", None),
    ("Cargaba un palo de escoba.", None),
    ("El pescado está frito.", None),
    ("Tiró la toalla al piso.", None),
    ("No doy una respuesta sin pensar.", None),
    ("Ve al mercado por tortillas.", None),
    ("Tiene la mano izquierda lastimada.", None),
    ("Clavó el clavo en la pared.", None),
]


def probar() -> bool:
    fallas = 0
    for entrada, esperado in PRUEBAS:
        esperado = entrada if esperado is None else esperado
        salida, _ = interpretar(entrada)
        if salida != esperado:
            fallas += 1
            print(f"FALLA: {entrada}\n   sale:    {salida}\n   esperado: {esperado}")
    print(f"{len(PRUEBAS) - fallas}/{len(PRUEBAS)} pruebas bien ({len(REGLAS)} reglas).")
    return fallas == 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["--probar"]:
        sys.exit(0 if probar() else 1)
    for linea in sys.argv[1:] or [PRUEBAS[0][0]]:
        nueva, cambios = interpretar(linea)
        print(linea, "\n->", nueva)
        for viejo, nuevo in cambios:
            print(f"   '{viejo}' -> '{nuevo}'")
