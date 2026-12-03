# Práctica 2 · Reconocimiento de rostros

Rama aparte del repo, solo con código (sin fotos: los datos se quedan en el Drive del equipo).

## Corrida final (la que da el modelo de la entrega)

**Abrir en Colab:**
https://colab.research.google.com/github/AndreaHortaHernandez/Traductormultilingue/blob/p2-rostros/colab/Comparacion_rostros_Colab.ipynb

1. **Entorno de ejecución → Cambiar tipo → GPU (T4).**
2. En Drive, `escom_caras` con la **versión final de las fotos** debe estar en *Mi unidad* (si está en *Compartido
   conmigo*: clic derecho → Organizar → Agregar acceso directo → Mi unidad). Si hay varias copias, pon la ruta de la
   buena en `CARPETA_DRIVE` (sección 1).
3. **Entorno de ejecución → Ejecutar todas.** Al montar Drive, elige la cuenta que tiene `escom_caras` y marca todas
   las casillas.
4. En la sección 3, revisa la línea `Manifest: ... | modificado ... | 29 personas | N caras`: que sea la versión final.
5. Tarda ~1.5–2 h. Al final (sección 12) se descargan dos zips; **pásalos al equipo**:
   - `resultados_comparacion_por_set.zip`: comparación, curvas, robustez, ensamble y confianza.
   - `p2_ensamble_rostros.zip` (~400 MB): el modelo final. Va en `p2/modelo_final/p2_ensamble_rostros/`.

   Todo se queda también en el Drive, en `escom_caras/resultados_comparacion_por_set/`.

Qué hace: compara A (ArcFace + Ridge/SVM/KNN), B1 (FaceNet afinado), B2 (ResNet-18 afinado) y C (CNN desde cero) con
la misma división por sets, prueba robustez (lentes, gorra, cubrebocas, borrosa, poca luz, baja resolución), arma el
**ensamble** elegido en validación y calibra su **confianza** (temperature scaling: las redes se entrenaron con label
smoothing y sin calibrar no pasan de ~90 %).

## Identificar una foto con su confianza

```
pip install torch torchvision scikit-learn opencv-python onnxruntime joblib
pip install facenet-pytorch --no-deps
python identificar.py foto.jpg                 # persona, % de confianza y las 2 siguientes
python identificar.py carpeta/ --guardar salida/ --por-modelo
python identificar.py --camara                 # cámara web, ESC para salir
```

Busca el modelo en `p2_ensamble_rostros/` junto al script. Detecta la cara con YuNet (OpenCV), la recorta como las
del dataset y da la probabilidad del ensamble para la persona elegida. La confianza no cambia la predicción: siempre
responde una de las 29 personas, pero con un % bajo avisa que puede ser alguien de fuera (o un dibujo del fondo).

## Anexo

`colab/CNN_vs_MobileNet_v2_Colab.ipynb`: la primera comparación (CNN desde cero contra MobileNetV2 en Keras).
