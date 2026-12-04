# Service du détecteur, image x86 (intégration continue et essais sur un PC). Construire depuis le dossier vision/ :
#   docker build -f service/Dockerfile -t bx7-vision-piezas .
#   docker run --rm -p 8022:8022 -e P22_PESOS=/modelo/best.onnx -v $PWD/cache/modelos:/modelo bx7-vision-piezas
# Sans P22_PESOS, il démarre avec le faux détecteur (pour essayer l'API).
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY servicio/requirements.txt servicio/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
 && pip install --no-cache-dir -r servicio/requirements.txt onnxruntime pytest httpx
COPY catalogo.json detector.py localizar_3d.py seguimiento.py ./
COPY servicio/ servicio/
COPY pruebas/ pruebas/
EXPOSE 8022
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8022/salud')"
CMD ["uvicorn", "servicio.app:app", "--host", "0.0.0.0", "--port", "8022"]
