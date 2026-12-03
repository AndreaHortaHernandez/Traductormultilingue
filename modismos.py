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
 -> "Cuando llegue, ayúdame con el trabajo, porque me tomaron desprevenido y
     ya me está ganando."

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

_CLITICOS = ("me", "te", "se", "le", "les", "lo", "la", "nos")


def _mapa(origen, destino, quitar_reflexivo=False) -> dict[str, str]:
    """Forma del verbo del modismo -> misma forma del verbo del reemplazo.
    origen/destino: (raíz, "ar"/"er"/"ir") o un dict de _irregular."""
    o = origen if isinstance(origen, dict) else _formas(*origen)
    d = destino if isinstance(destino, dict) else _formas(*destino)
    mapa = {}
    for etiqueta in o:
        mapa.setdefault(o[etiqueta].lower(), d[etiqueta])
    for clitico in _CLITICOS:  # infinitivo con pronombre pegado: "darle" -> "seguirle"
        quitar = quitar_reflexivo and clitico in ("me", "te", "se", "nos")
        mapa.setdefault(o["inf"] + clitico, d["inf"] + ("" if quitar else clitico))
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

# "comer el mandado" = ganarle a alguien, adelantársele.
_COMER = {**_mapa(("com", "er"), ("gan", "ar")), "va a comer": "va a ganar", "van a comer": "van a ganar"}

# Auxiliares coloquiales que se pasan a la forma neutra.
_ANDAR = {"anda": "está", "andan": "están", "andas": "estás", "ando": "estoy", "andamos": "estamos"}


def _echar_mano(m: re.Match) -> str:
    verbo = m.group(1)
    return _con_mayuscula(verbo, _ECHAR_MANO.get(verbo.lower(), "ayudar"))


def _comer_mandado(m: re.Match) -> str:
    pronombre, auxiliar, verbo = m.group(1), m.group(2), m.group(3)
    partes = [pronombre.lower()]
    if auxiliar:
        partes.append(_ANDAR.get(auxiliar.lower(), auxiliar))
    partes.append(_COMER.get(verbo.lower(), "ganando"))
    return _con_mayuscula(m.group(0), " ".join(partes))


# "échale ganas" = esfuérzate: cambia el pronombre, así que va frase por frase.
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
    (r"\b(" + "|".join(sorted(map(re.escape, _ECHAR_GANAS), key=len, reverse=True)) + r")\s+ganas\b",
     lambda m: _con_mayuscula(m.group(0), _ECHAR_GANAS[re.sub(r"\s+", " ", m.group(1).lower())])),
    (r"\b((?:[ée]ch|ech)\w*)\s+(?:la|una)\s+manita\b", _echar_mano),
    (r"\b((?:[ée]ch|ech)\w*)\s+(?:la|una)\s+mano\b", _echar_mano),
    (r"\bagarr(\w+)\s+(?:bien\s+|todo\s+)?en\s+curva\b", r"tom\1 desprevenido"),
    (r"\b(me|te|le|nos|les)\s+(?:(anda|andan|andas|ando|andamos|está|están|estás)\s+)?"
     r"(" + "|".join(sorted(map(re.escape, _COMER), key=len, reverse=True)) + r")"
     r"\s+el\s+mandado\b", _comer_mandado),

    # --- modismos con verbo (se conjugan solos) ---
    _verbal(("agarr", "ar"), r"la\s+onda", ENTENDER),
    _verbal(("tir", "ar"), r"(?:la\s+)?onda", ("coquete", "ar")),
    _verbal(("ech", "ar"), r"los\s+perros", ("coquete", "ar")),
    _verbal(("sac", "ar"), r"de\s+onda", ("confund", "ir")),
    _verbal(("ech", "ar"), r"(?:la|una)\s+hueva", ("floje", "ar"), quitar_reflexivo=True),
    _verbal(("ech", "ar"), r"un\s+coyotito", ("tom", "ar"), " una siesta", quitar_reflexivo=True),
    _verbal(("ech", "ar"), r"aguas", ("vigil", "ar")),
    _verbal(DAR, r"(?:el\s+)?avi[óo]n", SEGUIR, " la corriente"),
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
    _verbal(("raj", "ar"), "", ("ech", "ar"), " para atrás", pronombres=r"me|te|nos"),
    (r"\bponte\s+las\s+pilas\b", "esfuérzate"),
    (r"\bpóngase\s+las\s+pilas\b", "esfuércese"),
    (r"\bpónganse\s+las\s+pilas\b", "esfuércense"),
    (r"\bpongámonos\s+las\s+pilas\b", "esforcémonos"),
    (r"\bcotorre(a|as|an|amos|ar|ando|aba|aban|ó|aron|aste|o)\b", r"platic\1"),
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
    (r"\b(ca(?:e|en|es|ía|ían|yó|yeron))\s+(?:bien\s+|muy\s+)?(?:gord[oa]s?|de\s+peso|como\s+patada(?:\s+de\s+mula)?)",
     r"\1 muy mal"),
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
    (r"\bya\s+valimos\b", "ya estamos perdidos"),
    (r"\bya\s+val[ií]\b", "ya estoy perdido"),
    (r"\bme\s+vale(?=\s*[.,;!?]|\s*$)", "no me importa"),

    # --- estados ---
    (r"\b(estoy|estás|está|estamos|están|ando|andas|anda)\s+hasta\s+(?:la\s+madre|el\s+gorro|el\s+copete|la\s+coronilla)\b",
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
    (r"\b(es|son|eres|está|estás|ponte|pónganse|ser|estar)\s+(?:bien\s+|muy\s+)?buz[oa]s?\b", r"\1 listo"),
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
           "dame": "dame", "dar": "dar", "darle": "darle", "den": "den", "dé": "dé", "des": "des"},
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
    (r"\bqu[ée]\s+hueva\b", "qué flojera"),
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
               "chavas": "muchachas", "vato": "tipo", "vatos": "tipos", "bato": "tipo", "batos": "tipos",
               "güero": "rubio", "güera": "rubia", "güeros": "rubios", "güeras": "rubias",
               "chela": "cerveza", "chelas": "cervezas", "cheve": "cerveza", "cheves": "cervezas",
               "chamarra": "chaqueta", "chamarras": "chaquetas", "pachanga": "fiesta",
               "pachangas": "fiestas", "antro": "club nocturno", "antros": "clubes nocturnos",
               "desmadre": "desorden", "relajo": "desorden"}),
    (r"\bg[üu]ey\b|\bwey\b", "tipo"),  # después de "hacerse güey" y "ay güey"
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
    "ahí la llevamos": "vamos más o menos bien", "ahí la llevo": "voy más o menos bien",
    "al chas chas": "al contado", "a darle que es mole de olla": "manos a la obra",
    "a ver si como roncas duermes": "a ver si haces lo que dices",
    "con todo y chivas": "con todas sus cosas", "cuando las ranas críen pelo": "nunca",
    "de a gratis": "gratis", "de a tiro": "completamente", "de perdis": "por lo menos",
    "de pilón": "además", "en friega": "muy rápido", "en un dos por tres": "rápidamente",
    "de la cachetada": "muy mal", "hecho la mocha": "muy rápido", "hecho madres": "muy rápido",
    "me lleva la que me trajo": "estoy en un gran problema",
    "me lleva el tren": "estoy en un gran problema", "me lleva la chingada": "estoy en un gran problema",
    "llévatela tranquila": "tómalo con calma", "ni fu ni fa": "ni bien ni mal",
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
    (r"\b(es|fue|son|está)\s+una\s+chinga\b", r"\1 muy cansado"),
    (r"\bchingarle\b", "trabajar duro"),
    (r"\bpa'\s*", "para "),
    # verbos
    _verbal(DAR, r"el\s+ancho", ESTAR, " a la altura"),
    _verbal(DAR, r"el\s+viejazo", ("envejec", "er"), " de golpe"),
    _verbal(PONER, r"los\s+cuernos", SER, " infiel"),
    _verbal(PONER, r"gorro", ("molest", "ar")),
    _verbal(HACER, r"(?:un\s+)?pancho", HACER, " un escándalo"),
    _verbal(HACER, r"de\s+chivo\s+los\s+tamales", ("engañ", "ar")),
    _verbal(HACER, r"changuitos", ("cruz", "ar"), " los dedos"),
    _verbal(HACER, r"ojo\s+de\s+hormiga", ("desaparec", "er")),
    _verbal(HACER, r"(?:el|un)\s+paro", ("ayud", "ar")),
    _verbal(("tir", "ar"), r"(?:el|un)\s+paro", ("ayud", "ar")),
    _verbal(("tir", "ar"), r"a\s+le[óo]n", ("ignor", "ar")),
    _verbal(("tir", "ar"), r"de\s+a\s+loco", ("ignor", "ar")),
    _verbal(("sac", "ar"), r"la\s+vuelta", ("evit", "ar")),
    _verbal(("estir", "ar"), r"la\s+pata", ("fallec", "er")),
    _verbal(("aguant", "ar"), r"vara", ("aguant", "ar"), " la presión"),
    _verbal(("ech", "ar"), r"porras", ("anim", "ar")),
    _verbal(("ech", "ar"), r"carrilla", ("molest", "ar")),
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
    _verbal(("pendeje", "ar"), "", ("floje", "ar")),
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

# La ampliación va al principio (son frases largas y específicas) y las
# palabras sueltas nuevas al final, antes de la regla de "güey".
_REGLAS_TEXTO = _AMPLIACION + _REGLAS_TEXTO[:-1] + [_PALABRAS_NUEVAS, _REGLAS_TEXTO[-1]]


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
     "Cuando llegue, ayúdame con el trabajo, porque me tomaron desprevenido y ya me está ganando."),
    ("Nos agarró en curva el examen y ya nos anda comiendo el mandado.",
     "Nos tomó desprevenido el examen y ya nos está ganando."),
    ("Écheme la manita con esto.", "Ayúdeme con esto."),
    ("Me echaron la mano mis cuates.", "Me ayudaron mis amigos."),
    ("Ya le comieron el mandado a mi primo.", "Ya le ganaron a mi primo."),
    ("Me agarraron bien en curva.", "Me tomaron desprevenido."),
    # verbos conjugados
    ("Le tiró la onda a Ana.", "Le coqueteó a Ana."),
    ("Le va a tirar la onda.", "Le va a coquetear."),
    ("Le está echando los perros a mi hermana.", "Le está coqueteando a mi hermana."),
    ("No agarré la onda.", "No entendí."),
    ("¿Agarras la onda?", "¿Entiendes?"),
    ("Me sacó de onda lo que dijiste.", "Me confundió lo que dijiste."),
    ("Me eché la hueva todo el día.", "Flojeé todo el día."),
    ("Me dio el avión.", "Me siguió la corriente."),
    ("Nos dieron atole con el dedo.", "Nos engañaron."),
    ("¿Me das un aventón?", "¿Me llevas en coche?"),
    ("Me hice bolas con la tarea.", "Me confundí con la tarea."),
    ("Hice el oso enfrente de todos.", "Pasé vergüenza enfrente de todos."),
    ("Me puse las pilas.", "Me esforcé."),
    ("Ponte las pilas.", "Esfuérzate."),
    ("Échale ganas.", "Esfuérzate."),
    ("Le eché ganas al examen.", "Me esforcé al examen."),
    ("Te pasaste de lanza.", "Abusaste."),
    ("No te rajes.", "No te eches para atrás."),
    ("Me cayó el veinte hasta ayer.", "Entendí hasta ayer."),
    ("Ese tipo me cae gordo.", "Ese tipo me cae muy mal."),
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
    ("Dame chance.", "Dame oportunidad."),
    ("Me gustó un chorro.", "Me gustó mucho."),
    ("Había un buen de gente.", "Había un montón de gente."),
    ("No mames, ¿neta?", "No puede ser, ¿en serio?"),
    ("¿Qué onda, güey?", "¿Qué tal, tipo?"),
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
    ("No da el ancho.", "No está a la altura."),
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
