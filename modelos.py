"""
Los dos Transformers del proyecto:

- Traductor: TranslateGemma 4B (solo decoder, basado en Gemma 3). Recibe una
  instrucción "traduce de X a Y: <texto>" y genera la traducción token por
  token; en cada token, la auto-atención "mira" toda la frase de entrada y
  lo que ya lleva traducido. Si existe el adaptador LoRA afinado con OPUS
  (afinar_latin.py), se activa en los pasos que involucran latín.
- Traductores alternativos, para comparar (comparar_modelos.py):
  NLLB-200 1.3B (encoder-decoder, solo traduce) y Qwen2.5 7B Instruct (LLM
  general tipo chat). Se crean con crear_traductor("nllb" / "qwen").
- Verificador: LaBSE (solo encoder, tipo BERT). Convierte una frase en un
  vector de 768 números; la similitud coseno entre dos vectores dice qué tan
  parecido es su significado, aunque estén en idiomas distintos.
"""

import gc
import re
from contextlib import contextmanager, nullcontext

import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForImageTextToText, AutoTokenizer

import config


def cargar_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(config.MODELO_TRADUCCION)
    tokenizer.padding_side = "left"  # en generación por lotes el relleno va a la izquierda
    return tokenizer


def cargar_modelo_base():
    # TranslateGemma también traduce texto de imágenes, por eso la clase es
    # "ImageTextToText"; aquí solo se le pasa texto. device_map carga los
    # pesos directo al dispositivo, sin pasar una copia completa por la RAM
    # (en Colab gratuito la RAM es menor que la memoria de la GPU).
    modelo = AutoModelForImageTextToText.from_pretrained(
        config.MODELO_TRADUCCION, dtype=config.TIPO_DATOS, device_map=str(config.DISPOSITIVO),
    )
    modelo.generation_config.max_length = None  # se usa max_new_tokens
    return modelo


def instruccion(tokenizer, texto: str, idioma_origen: str, idioma_destino: str) -> str:
    """
    La instrucción completa que recibe el modelo, en el formato de su
    plantilla de chat ("You are a professional <origen> to <destino>
    translator... " + texto). Se usa igual al traducir y al afinar.
    """
    mensaje = f"<<<source>>>{idioma_origen}<<<target>>>{idioma_destino}<<<text>>>{texto}"
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": mensaje}], tokenize=False, add_generation_prompt=True,
    )


class Traductor:
    def __init__(self, usar_adaptador: bool = config.USAR_ADAPTADOR_LATIN):
        print(f"Cargando traductor '{config.MODELO_TRADUCCION}' en {config.DISPOSITIVO}...")
        self.tokenizer = cargar_tokenizer()
        self.modelo = cargar_modelo_base()
        self.con_adaptador = False
        if usar_adaptador and (config.RUTA_ADAPTADOR_LATIN / "adapter_config.json").exists():
            from peft import PeftModel
            print(f"Usando el adaptador de latín afinado con OPUS ({config.RUTA_ADAPTADOR_LATIN.name}/).")
            self.modelo = PeftModel.from_pretrained(self.modelo, config.RUTA_ADAPTADOR_LATIN)
            self.con_adaptador = True
        self.modelo.eval()
        self.adaptadores_extra: list[str] = []
        self.clave = "translategemma"

    def agregar_adaptador(self, nombre: str, ruta) -> bool:
        """Carga otro adaptador (p. ej. el v2) junto al que ya está, sin
        recargar el modelo; se usa pasando usar_adaptador=nombre."""
        if not (ruta / "adapter_config.json").exists():
            print(f"No hay adaptador en '{ruta}'.")
            return False
        if self.con_adaptador:
            self.modelo.load_adapter(ruta, adapter_name=nombre)
        else:
            from peft import PeftModel
            self.modelo = PeftModel.from_pretrained(self.modelo, ruta, adapter_name=nombre)
            self.con_adaptador = True
            self._activo = nombre
        self.modelo.eval()
        self.adaptadores_extra.append(nombre)
        print(f"Adaptador '{nombre}' cargado ({ruta.name}/).")
        return True

    @contextmanager
    def _usar(self, nombre: str):
        anterior = self.modelo.active_adapter
        self.modelo.set_adapter(nombre)
        try:
            yield
        finally:
            self.modelo.set_adapter(anterior)

    def _contexto(self, idioma_origen: str, idioma_destino: str, usar_adaptador):
        """El adaptador solo se aprendió con español<->latín: en los demás
        pares se apaga para que el modelo traduzca exactamente como el original.
        usar_adaptador: True = el adaptador principal, False = ninguno, o el
        nombre de uno cargado con agregar_adaptador."""
        if not self.con_adaptador:
            return nullcontext()
        if not (usar_adaptador and "la" in (idioma_origen, idioma_destino)):
            return self.modelo.disable_adapter()
        if isinstance(usar_adaptador, str):
            return self._usar(usar_adaptador)
        if getattr(self, "_activo", None):  # solo hay adaptadores extra: True no tiene a cuál ir
            return self.modelo.disable_adapter()
        return nullcontext()

    def _generar(self, textos, idioma_origen, idioma_destino, num_candidatos, usar_adaptador):
        entrada = self.tokenizer(
            [instruccion(self.tokenizer, t, idioma_origen, idioma_destino) for t in textos],
            return_tensors="pt", padding=True, add_special_tokens=False,
        ).to(config.DISPOSITIVO)
        with torch.inference_mode(), self._contexto(idioma_origen, idioma_destino, usar_adaptador):
            salida = self.modelo.generate(
                **entrada,
                max_new_tokens=config.MAX_TOKENS_NUEVOS,
                num_beams=num_candidatos,
                num_return_sequences=num_candidatos,
                do_sample=False,
            )
        # El modelo regresa instrucción + respuesta; solo interesa la respuesta.
        largo_entrada = entrada["input_ids"].shape[1]
        return [t.strip() for t in self.tokenizer.batch_decode(
            salida[:, largo_entrada:], skip_special_tokens=True,
        )]

    def traducir(self, texto: str, idioma_origen: str, idioma_destino: str,
                 num_candidatos: int = 1, usar_adaptador: bool = True) -> list[str]:
        """
        Regresa hasta `num_candidatos` traducciones distintas de `texto`, de la
        más probable a la menos probable según el modelo (beam search).
        """
        candidatos = self._generar([texto], idioma_origen, idioma_destino, num_candidatos, usar_adaptador)
        # El beam search a veces da candidatos repetidos; se quitan sin perder el orden.
        return list(dict.fromkeys(candidatos))

    def traducir_lote(self, textos: list[str], idioma_origen: str, idioma_destino: str,
                      usar_adaptador: bool = True) -> list[str]:
        """Una traducción (la más probable) por texto, procesando varios a la vez."""
        resultado = []
        for i in range(0, len(textos), config.TAM_LOTE_TRADUCCION):
            lote = textos[i:i + config.TAM_LOTE_TRADUCCION]
            resultado += self._generar(lote, idioma_origen, idioma_destino, 1, usar_adaptador)
        return resultado

    def liberar(self) -> None:
        """Saca el modelo de la GPU para poder cargar otro (en una T4 no caben
        los tres traductores a la vez)."""
        self.modelo = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class TraductorNLLB(Traductor):
    """NLLB-200 (Meta): Transformer encoder-decoder hecho solo para traducir.
    El encoder lee la frase completa y el decoder escribe la traducción; el
    idioma de destino se le indica forzando su código como primer token."""

    def __init__(self, nombre_hf: str = config.MODELOS_TRADUCCION["nllb"]):
        from transformers import AutoModelForSeq2SeqLM
        print(f"Cargando traductor '{nombre_hf}' en {config.DISPOSITIVO}...")
        self.tokenizer = AutoTokenizer.from_pretrained(nombre_hf)
        # NLLB no usa bfloat16 como Gemma: en la T4 float16 es mucho más rápido.
        tipo = torch.float16 if config.DISPOSITIVO.type == "cuda" else torch.float32
        self.modelo = AutoModelForSeq2SeqLM.from_pretrained(nombre_hf, dtype=tipo).to(config.DISPOSITIVO)
        self.modelo.eval()
        self.con_adaptador = False
        self.adaptadores_extra = []
        self.clave = "nllb"

    @staticmethod
    def _codigo(idioma: str) -> str:
        if idioma not in config.CODIGOS_NLLB:
            raise ValueError(f"NLLB no tiene el idioma '{idioma}'. Tiene: {', '.join(config.CODIGOS_NLLB)}")
        return config.CODIGOS_NLLB[idioma]

    def _generar(self, textos, idioma_origen, idioma_destino, num_candidatos, usar_adaptador=None):
        self.tokenizer.src_lang = self._codigo(idioma_origen)
        entrada = self.tokenizer(textos, return_tensors="pt", padding=True).to(config.DISPOSITIVO)
        destino = self.tokenizer.convert_tokens_to_ids(self._codigo(idioma_destino))
        with torch.inference_mode():
            salida = self.modelo.generate(
                **entrada,
                forced_bos_token_id=destino,
                max_new_tokens=config.MAX_TOKENS_NUEVOS,
                num_beams=num_candidatos,
                num_return_sequences=num_candidatos,
                do_sample=False,
            )
        # En encoder-decoder la salida es solo la traducción (no repite la entrada).
        return [t.strip() for t in self.tokenizer.batch_decode(salida, skip_special_tokens=True)]


class TraductorLLM(Traductor):
    """LLM general tipo chat (Qwen2.5 7B Instruct, solo decoder). No está
    afinado para traducir: se le pide con una instrucción y se limpia la
    respuesta, porque a veces agrega "Translation:", comillas o notas."""

    INSTRUCCION_SISTEMA = (
        "You are a professional translator. Reply with the translation only: "
        "no explanations, notes, quotes, romanization or alternatives."
    )

    def __init__(self, nombre_hf: str = config.MODELOS_TRADUCCION["qwen"]):
        from transformers import AutoModelForCausalLM
        print(f"Cargando traductor '{nombre_hf}' en {config.DISPOSITIVO}...")
        self.tokenizer = AutoTokenizer.from_pretrained(nombre_hf)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if config.DISPOSITIVO.type == "cuda":
            # 7,600 millones de parámetros: en 4 bits ocupan ~5.5 GB (en float16 serían ~15 GB).
            from transformers import BitsAndBytesConfig
            cuantizacion = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
            )
            self.modelo = AutoModelForCausalLM.from_pretrained(
                nombre_hf, quantization_config=cuantizacion, device_map="cuda",
            )
        else:
            print("Aviso: sin GPU Qwen 7B necesita ~30 GB de RAM y es muy lento.")
            self.modelo = AutoModelForCausalLM.from_pretrained(nombre_hf, dtype=torch.float32)
        self.modelo.generation_config.max_length = None
        self.modelo.eval()
        self.con_adaptador = False
        self.adaptadores_extra = []
        self.clave = "qwen"

    def _instruccion(self, texto, idioma_origen, idioma_destino) -> str:
        pedido = (
            f"Translate the following text from {config.NOMBRES_INGLES[idioma_origen]} "
            f"to {config.NOMBRES_INGLES[idioma_destino]}.\n\n{texto}"
        )
        return self.tokenizer.apply_chat_template(
            [{"role": "system", "content": self.INSTRUCCION_SISTEMA}, {"role": "user", "content": pedido}],
            tokenize=False, add_generation_prompt=True,
        )

    @staticmethod
    def _limpiar(respuesta: str) -> str:
        """Se queda con la primera línea con texto y le quita etiquetas y comillas."""
        lineas = [l.strip() for l in respuesta.strip().splitlines() if l.strip()]
        if not lineas:
            return ""
        texto = re.sub(r"^(translation|traducci[oó]n)\s*:\s*", "", lineas[0], flags=re.IGNORECASE)
        for abre, cierra in ('""', "“”", "''", "「」", "«»"):
            if len(texto) > 2 and texto[0] == abre and texto[-1] == cierra:
                texto = texto[1:-1].strip()
        return texto

    def _generar(self, textos, idioma_origen, idioma_destino, num_candidatos, usar_adaptador=None):
        entrada = self.tokenizer(
            [self._instruccion(t, idioma_origen, idioma_destino) for t in textos],
            return_tensors="pt", padding=True, add_special_tokens=False,
        ).to(self.modelo.device)
        with torch.inference_mode():
            salida = self.modelo.generate(
                **entrada,
                max_new_tokens=config.MAX_TOKENS_NUEVOS,
                num_beams=num_candidatos,
                num_return_sequences=num_candidatos,
                do_sample=False, temperature=None, top_p=None, top_k=None,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        largo_entrada = entrada["input_ids"].shape[1]
        return [self._limpiar(t) for t in self.tokenizer.batch_decode(
            salida[:, largo_entrada:], skip_special_tokens=True,
        )]


def crear_traductor(clave: str = config.TRADUCTOR, **kwargs) -> Traductor:
    """Carga el traductor por su clave en config.MODELOS_TRADUCCION."""
    if clave == "translategemma":
        return Traductor(**kwargs)
    if clave == "nllb":
        return TraductorNLLB()
    if clave == "qwen":
        return TraductorLLM()
    raise ValueError(f"Traductor desconocido '{clave}'. Hay: {', '.join(config.MODELOS_TRADUCCION)}")


def ruta_pivote_auto(clave: str):
    return config.RUTA_SALIDAS / f"pivote_por_par_{clave}.json"


def leer_pivote_auto(clave: str = "translategemma") -> set[tuple[str, str]]:
    """Pares (origen, destino) en los que el puente por inglés ayudó con ese
    traductor, según la matriz de pares de probar_cadenas.py."""
    import json
    ruta = ruta_pivote_auto(clave)
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe '{ruta}'. Corre primero: python Traductor.py cadenas --solo-pares --modelo {clave}"
        )
    return {tuple(par.split("-")) for par in json.loads(ruta.read_text(encoding="utf-8"))["con_pivote"]}


class ConPivote:
    """Envuelve a un traductor para que X -> Y se haga X -> inglés -> Y.

    - "siempre": en todos los pares.
    - "auto": solo en los pares de `pares` (por defecto, los que midió
      probar_cadenas.py para este traductor).
    - "mezcla": regresa candidatos directos Y por inglés; el re-anclaje de la
      cadena elige entre todos (traducir_lote, que solo da uno, va directo).
    Del primer salto se toma la mejor traducción y del segundo los candidatos
    que se pidan, así la cadena re-anclada sigue eligiendo entre varios."""

    def __init__(self, traductor, modo: str = "siempre", pares: set[tuple[str, str]] | None = None,
                 pivote: str = config.IDIOMA_PIVOTE):
        if modo not in ("siempre", "auto", "mezcla"):
            raise ValueError("modo de pivote: 'siempre', 'auto' o 'mezcla'")
        self.base, self.modo, self.pivote = traductor, modo, pivote
        if modo == "auto" and pares is None:
            pares = leer_pivote_auto(getattr(traductor, "clave", "translategemma"))
        self.pares = pares or set()

    def __getattr__(self, nombre):  # con_adaptador, liberar, agregar_adaptador...
        return getattr(self.base, nombre)

    def usa_pivote(self, origen: str, destino: str) -> bool:
        if self.pivote in (origen, destino) or origen == destino:
            return False
        return self.modo in ("siempre", "mezcla") or (origen, destino) in self.pares

    def traducir(self, texto, origen, destino, num_candidatos=1, usar_adaptador=True):
        if not self.usa_pivote(origen, destino):
            return self.base.traducir(texto, origen, destino, num_candidatos, usar_adaptador)
        puente = self.base.traducir(texto, origen, self.pivote, 1, usar_adaptador)[0]
        por_ingles = self.base.traducir(puente, self.pivote, destino, num_candidatos, usar_adaptador)
        if self.modo != "mezcla":
            return por_ingles
        directos = self.base.traducir(texto, origen, destino, num_candidatos, usar_adaptador)
        return list(dict.fromkeys(directos + por_ingles))

    def traducir_lote(self, textos, origen, destino, usar_adaptador=True):
        if self.modo == "mezcla" or not self.usa_pivote(origen, destino):
            return self.base.traducir_lote(textos, origen, destino, usar_adaptador)
        puentes = self.base.traducir_lote(textos, origen, self.pivote, usar_adaptador)
        return self.base.traducir_lote(puentes, self.pivote, destino, usar_adaptador)


def con_pivote(traductor, modo: str | None = config.PIVOTE):
    """El traductor tal cual (modo None) o envuelto con el puente por inglés.
    En modo "auto" sin la matriz de pares medida, se queda directo y avisa."""
    if not modo or modo == "no" or isinstance(traductor, ConPivote):
        return traductor
    try:
        return ConPivote(traductor, modo)
    except FileNotFoundError as error:
        print(f"Aviso: sin pivote automático ({error}). Se traduce directo.")
        return traductor


class Verificador:
    def __init__(self):
        print(f"Cargando verificador de significado '{config.MODELO_SIMILITUD}'...")
        self.modelo = SentenceTransformer(config.MODELO_SIMILITUD, device=str(config.DISPOSITIVO))

    def similitudes(self, referencia: str, frases: list[str]) -> list[float]:
        """Similitud coseno (de -1 a 1) entre `referencia` y cada frase."""
        vectores = self.modelo.encode([referencia, *frases], normalize_embeddings=True)
        return [float(v) for v in vectores[1:] @ vectores[0]]

    def similitudes_por_par(self, frases_a: list[str], frases_b: list[str]) -> list[float]:
        """Similitud coseno entre frases_a[i] y frases_b[i], para cada i."""
        a = self.modelo.encode(frases_a, normalize_embeddings=True, batch_size=64)
        b = self.modelo.encode(frases_b, normalize_embeddings=True, batch_size=64)
        return [float(s) for s in (a * b).sum(axis=1)]
