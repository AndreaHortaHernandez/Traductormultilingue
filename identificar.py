"""
Identificar personas con el modelo final (ensamble) y decir con cuánta confianza.

El ensamble es el de p2_ensamble_rostros/ensamble.json: ArcFace + Ridge,
FaceNet afinado (B1) y ResNet18 afinado (B2). Cada modelo da una probabilidad
por persona y se promedian; la CONFIANZA es esa probabilidad promedio de la
persona elegida (de 0 a 100 %). La predicción es la misma de siempre (la
persona con mayor probabilidad): la confianza solo se muestra, no cambia nada.

Uso:
    python identificar.py foto.jpg [otra.jpg ...]   # fotos o carpetas
    python identificar.py carpeta/ --guardar salida/ # además guarda las fotos con el nombre y el %
    python identificar.py --camara                   # cámara web (ESC para salir)
    python identificar.py foto.jpg --por-modelo      # también la confianza de cada modelo

Las fotos pueden ser normales (se detecta la cara y se recorta un cuadro
alrededor, como los recortes de MediaPipe del dataset) o caras ya recortadas
de 112x112 (como las de escom_caras), que se usan tal cual.

Confianza calibrada: las redes se entrenaron con label smoothing 0.1, así que
su probabilidad casi nunca pasa de ~90 % aunque acierten. Si ensamble.json trae
"temperatura" (la calcula el notebook con validación), las probabilidades se
re-escalan con ella para que el % corresponda a qué tan seguido acierta. La
persona elegida no cambia.

Necesita: torch, torchvision, scikit-learn, opencv-python, onnxruntime
(o solo OpenCV) y facenet-pytorch (pip install facenet-pytorch --no-deps).
"""

import argparse
import json
import sys
import urllib.request
import warnings
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision.transforms import v2

CARPETA = Path(__file__).resolve().parent / "p2_ensamble_rostros"
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Plantilla de ArcFace (InsightFace): dónde caen ojos, nariz y comisuras en la cara de 112x112.
PLANTILLA = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                      [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")


# ------------------------------------------------------------------ detección y alineación
# Recorte: cuadro de ESCALA_CAJA x el lado de la caja detectada, subido DESPLAZAMIENTO_Y x lado.
# Se eligió el que da más confianza con las fotos originales de una persona del dataset
# (alinear con los 5 puntos de ArcFace dio casi lo mismo).
ESCALA_CAJA, DESPLAZAMIENTO_Y = 1.15, -0.05


class Alineador:
    """Detecta caras con YuNet (OpenCV) y las recorta a 112x112."""

    def __init__(self, modo: str = "caja"):
        self.modo = modo
        ruta = CARPETA / "face_detection_yunet_2023mar.onnx"
        if not ruta.exists():
            print("Descargando el detector de caras YuNet (~230 KB) ...")
            urllib.request.urlretrieve(YUNET_URL, ruta)
        self.detector = cv2.FaceDetectorYN.create(str(ruta), "", (320, 320), 0.7, 0.3, 50)

    def caras(self, bgr: np.ndarray) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
        """Devuelve [(cara RGB 112x112 uint8, caja x, y, ancho, alto)], de la más grande a la más chica."""
        alto, ancho = bgr.shape[:2]
        self.detector.setInputSize((ancho, alto))
        # Con disfraz (lentes oscuros, cubrebocas) el detector puede no encontrar la cara al primer intento:
        # se vuelve a buscar con umbrales más permisivos.
        for umbral in (0.7, 0.45, 0.25):
            self.detector.setScoreThreshold(umbral)
            _, detecciones = self.detector.detect(bgr)
            if detecciones is not None and len(detecciones):
                break
        self.detector.setScoreThreshold(0.7)
        salida = []
        for d in [] if detecciones is None else detecciones:
            caja = tuple(int(v) for v in d[:4])
            if self.modo == "caja":
                salida.append((self._caja(bgr, d[:4]), caja))
                continue
            puntos = d[4:14].reshape(5, 2)
            ojos = puntos[:2][np.argsort(puntos[:2, 0])]     # ojo de la izquierda de la imagen primero
            boca = puntos[3:5][np.argsort(puntos[3:5, 0])]
            puntos = np.vstack([ojos, puntos[2:3], boca]).astype(np.float32)
            matriz, _ = cv2.estimateAffinePartial2D(puntos, PLANTILLA, method=cv2.LMEDS)
            cara = cv2.warpAffine(bgr, matriz, (112, 112), borderValue=0)
            salida.append((cv2.cvtColor(cara, cv2.COLOR_BGR2RGB), caja))
        return sorted(salida, key=lambda c: -c[1][2] * c[1][3])

    @staticmethod
    def _caja(bgr: np.ndarray, caja) -> np.ndarray:
        x, y, w, h = caja
        lado = ESCALA_CAJA * max(w, h)
        cx, cy = x + w / 2, y + h / 2 + DESPLAZAMIENTO_Y * lado
        L = int(round(lado))
        x0, y0 = int(round(cx - lado / 2)), int(round(cy - lado / 2))
        borde = cv2.copyMakeBorder(bgr, L, L, L, L, cv2.BORDER_CONSTANT, value=0)
        cara = borde[y0 + L:y0 + 2 * L, x0 + L:x0 + 2 * L]
        cara = cv2.resize(cara, (112, 112), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(cara, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------ modelos
class ArcFace:
    def __init__(self, ruta: Path):
        try:
            import onnxruntime as ort
            ort.set_default_logger_severity(3)
            self.sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
            self.entrada = self.sesion.get_inputs()[0].name
            self.red = None
        except ImportError:   # sin onnxruntime, OpenCV da los mismos vectores
            self.red = cv2.dnn.readNetFromONNX(str(ruta))

    def vectores(self, X: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(((X.astype(np.float32) - 127.5) / 127.5).transpose(0, 3, 1, 2))
        if self.red is not None:
            self.red.setInput(x)
            v = self.red.forward()
        else:
            v = np.vstack([self.sesion.run(None, {self.entrada: x[i:i + 1]})[0] for i in range(len(x))])
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def _bloque(ci: int, co: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
        nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))


class CNNCero(nn.Module):
    """La CNN desde cero (C) del notebook, por si el ensamble la elige."""

    def __init__(self, n_clases: int):
        super().__init__()
        self.features = nn.Sequential(_bloque(3, 32), _bloque(32, 64), _bloque(64, 128), _bloque(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, n_clases))

    def forward(self, x):
        return self.head(self.features(x))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class Ensamble:
    def __init__(self, carpeta: Path = CARPETA):
        info = json.loads((carpeta / "ensamble.json").read_text(encoding="utf-8"))
        self.clases = info["clases"]
        self.miembros = info["miembros"]
        self.normas = info["normas"]
        self.temperatura = float(info.get("temperatura", 1.0))
        self.arcface = ArcFace(carpeta / "arcface_glintr100.onnx")
        self.redes, self.sklearn = {}, {}
        for nombre in self.miembros:
            if nombre.startswith("A_"):
                with warnings.catch_warnings():   # guardado con otra versión de sklearn; Ridge es lineal y no cambia
                    warnings.simplefilter("ignore")
                    self.sklearn[nombre] = joblib.load(carpeta / f"{nombre}.joblib")
            else:
                self.redes[nombre] = self._cargar_red(nombre, carpeta / nombre / "modelo.pt")

    def _cargar_red(self, nombre: str, ruta: Path) -> nn.Module:
        n = len(self.clases)
        if nombre == "B1_facenet_ft":
            from facenet_pytorch import InceptionResnetV1
            red = InceptionResnetV1(pretrained=None, classify=True, num_classes=n)
        elif nombre == "B2_resnet18_ft":
            red = torchvision.models.resnet18(weights=None)
            red.fc = nn.Linear(red.fc.in_features, n)
        elif nombre == "C_cnn_cero":
            red = CNNCero(n)
        else:
            raise ValueError(f"Modelo no soportado: {nombre}")
        guardado = torch.load(ruta, map_location="cpu", weights_only=False)
        red.load_state_dict(guardado["estado"])
        return red.eval()

    def _transformar(self, nombre: str):
        n = self.normas[nombre]   # igual que transformaciones(nombre, entrenar=False) del notebook
        return v2.Compose([v2.Resize(n["lado"], antialias=True), v2.ToDtype(torch.float32, scale=True),
                           v2.Normalize(n["media"], n["desv"])])

    @torch.no_grad()
    def probabilidades(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """X: (N, 112, 112, 3) uint8 RGB alineadas. Devuelve {modelo: (N, clases)}."""
        salida = {}
        if self.sklearn:
            V = self.arcface.vectores(X)
            for nombre, clf in self.sklearn.items():
                if hasattr(clf, "predict_proba"):
                    salida[nombre] = clf.predict_proba(V)
                else:   # Ridge no da probabilidades: softmax(decision / std), la regla de ensamble.json
                    d = clf.decision_function(V)
                    salida[nombre] = _softmax(d / d.std(1, keepdims=True))
        for nombre, red in self.redes.items():
            tf = self._transformar(nombre)
            x = torch.stack([tf(torch.from_numpy(c).permute(2, 0, 1)) for c in X])
            salida[nombre] = red(x).softmax(1).numpy()
        return salida

    def identificar(self, X: np.ndarray, top: int = 3) -> list[dict]:
        por_modelo = self.probabilidades(X)
        promedio = np.mean([por_modelo[m] for m in self.miembros], axis=0)
        if self.temperatura != 1.0:   # confianza calibrada; el orden de las personas no cambia
            promedio = _softmax(np.log(np.clip(promedio, 1e-12, None)) / self.temperatura)
        resultados = []
        for i, p in enumerate(promedio):
            orden = np.argsort(-p)[:top]
            resultados.append(dict(
                persona=self.clases[orden[0]],
                confianza=float(p[orden[0]]),
                top=[(self.clases[j], float(p[j])) for j in orden],
                por_modelo={m: (self.clases[int(q[i].argmax())], float(q[i].max())) for m, q in por_modelo.items()},
            ))
        return resultados


# ------------------------------------------------------------------ uso
def _leer(ruta: Path) -> np.ndarray | None:
    datos = np.fromfile(str(ruta), np.uint8)   # imdecode acepta rutas con acentos (OneDrive)
    return cv2.imdecode(datos, cv2.IMREAD_COLOR) if datos.size else None


def _etiqueta(img: np.ndarray, caja, texto: str, color=(80, 200, 80)) -> None:
    x, y, w, h = caja
    k = max(1.0, max(img.shape[:2]) / 800)   # letra más grande en fotos grandes de celular
    g = max(1, int(round(k)))
    cv2.rectangle(img, (x, y), (x + w, y + h), color, 2 * g)
    pos = (x, max(int(25 * k), y - int(8 * k)))
    cv2.putText(img, texto, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * k, (0, 0, 0), 4 * g, cv2.LINE_AA)
    cv2.putText(img, texto, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * k, (255, 255, 255), g + 1, cv2.LINE_AA)


def _caras_de(img: np.ndarray, alineador: Alineador):
    if img.shape[:2] == (112, 112):   # ya es una cara alineada del dataset
        return [(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (0, 0, 112, 112))]
    return alineador.caras(img)


def fotos(rutas: list[Path], ensamble: Ensamble, guardar: Path | None, por_modelo: bool,
          recorte: str = "caja") -> None:
    alineador = Alineador(recorte)
    archivos = []
    for r in rutas:
        archivos += sorted(p for p in r.rglob("*") if p.suffix.lower() in EXTENSIONES
                           and not p.stem.endswith("_identificada")) if r.is_dir() else [r]
    otros = sorted({p.suffix.lower() for r in rutas if r.is_dir() for p in r.rglob("*.*")} - EXTENSIONES - {".csv", ".txt"})
    if otros:
        print(f"OJO: hay archivos que no se leen ({', '.join(otros)}); pásalos a .jpg (p. ej. mándalos por WhatsApp).")
    if guardar:
        guardar.mkdir(parents=True, exist_ok=True)
    filas = []
    print()
    for ruta in archivos:
        img = _leer(ruta)
        if img is None:
            print(f"{ruta.name}: no se pudo leer")
            filas.append(dict(foto=ruta.name, cara="", persona="NO SE PUDO LEER", confianza=""))
            continue
        caras = _caras_de(img, alineador)
        if not caras:
            print(f"{ruta.name}: no se encontró ninguna cara")
            filas.append(dict(foto=ruta.name, cara="", persona="SIN CARA", confianza=""))
            continue
        resultados = ensamble.identificar(np.stack([c for c, _ in caras]))
        for k, ((_, caja), r) in enumerate(zip(caras, resultados)):
            # La cara más grande es la persona de la foto; las demás suelen ser del fondo.
            cara = "" if len(caras) == 1 else (" (cara principal)" if k == 0 else f" (otra cara {k}, fondo)")
            otras = ", ".join(f"{p} {c:.1%}" for p, c in r["top"][1:])
            print(f"{ruta.name}{cara}: {r['persona']} con {r['confianza']:.1%} de confianza   [luego: {otras}]")
            if por_modelo:
                for m, (p, c) in r["por_modelo"].items():
                    print(f"      {m:16s} {p} {c:.1%}")
            _etiqueta(img, caja, f"{r['persona']} {r['confianza']:.1%}",
                      (80, 200, 80) if k == 0 else (160, 160, 160))
            filas.append(dict(foto=ruta.name, cara="principal" if k == 0 else f"fondo {k}", persona=r["persona"],
                              confianza=f"{r['confianza']:.1%}",
                              segunda=f"{r['top'][1][0]} {r['top'][1][1]:.1%}",
                              tercera=f"{r['top'][2][0]} {r['top'][2][1]:.1%}"))
        if guardar:
            cv2.imencode(".jpg", img)[1].tofile(str(guardar / f"{ruta.stem}_identificada.jpg"))
    if guardar and filas:
        import csv
        with open(guardar / "resultados.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["foto", "cara", "persona", "confianza", "segunda", "tercera"])
            w.writeheader(); w.writerows(filas)
        print(f"\nFotos marcadas y resultados.csv en: {guardar}")


def camara(ensamble: Ensamble, indice: int = 0, recorte: str = "caja") -> None:
    alineador = Alineador(recorte)
    cap = cv2.VideoCapture(indice)
    if not cap.isOpened():
        sys.exit("No se pudo abrir la cámara.")
    print("Cámara abierta. ESC para salir.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        caras = alineador.caras(frame)
        if caras:
            for (_, caja), r in zip(caras, ensamble.identificar(np.stack([c for c, _ in caras]))):
                _etiqueta(frame, caja, f"{r['persona']} {r['confianza']:.0%}")
        cv2.imshow("Reconocimiento de rostros (ESC para salir)", frame)
        if cv2.waitKey(1) == 27:
            break
    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Identifica personas y muestra la confianza del ensamble.")
    ap.add_argument("rutas", nargs="*", type=Path, help="fotos o carpetas")
    ap.add_argument("--camara", action="store_true", help="usar la cámara web")
    ap.add_argument("--indice-camara", type=int, default=0)
    ap.add_argument("--guardar", type=Path, help="carpeta donde guardar las fotos con nombre y %%")
    ap.add_argument("--por-modelo", action="store_true", help="mostrar también la confianza de cada modelo")
    ap.add_argument("--recorte", choices=["caja", "alineado"], default="caja",
                    help="caja (como MediaPipe, por defecto) o alineado con los 5 puntos de ArcFace")
    args = ap.parse_args()
    if not args.camara and not args.rutas:
        ap.error("da una foto o carpeta, o usa --camara")
    torch.set_grad_enabled(False)
    print("Cargando el ensamble ...")
    ensamble = Ensamble()
    if ensamble.temperatura == 1.0:
        print("(ensamble.json no trae temperatura: confianza sin calibrar, tope ~90 % por el label smoothing)")
    if args.camara:
        camara(ensamble, args.indice_camara, args.recorte)
    else:
        fotos(args.rutas, ensamble, args.guardar, args.por_modelo, args.recorte)


if __name__ == "__main__":
    main()
