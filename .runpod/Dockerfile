# Runpod's ComfyUI worker, with a current ComfyUI and setup from the endpoint's settings.
# Build from the repository root: docker build -f .runpod/Dockerfile .
FROM runpod/worker-comfyui:5.10.0-base@sha256:e9d18d3db15839ebb10c10c824109fc2956f31ef7bf21916220c008855b0d538

RUN cd /comfyui \
 && git fetch -q --depth 1 origin tag v0.50.0 \
 && git checkout -q v0.50.0 \
 && uv pip install --python /opt/venv/bin/python -r requirements.txt

COPY .runpod/handler.py .runpod/worker.py /setup/.runpod/
COPY serverless_bridge /setup/serverless_bridge

CMD ["/opt/venv/bin/python", "-u", "/setup/.runpod/handler.py"]
