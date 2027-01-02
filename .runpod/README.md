# ComfyUI Distributed

Run your own ComfyUI **image** workflow on Runpod Serverless. List the custom nodes and models it needs, and the worker installs them when it starts. You don't need Docker.

Made for [ComfyUI-Distributed](https://github.com/robertvoy/ComfyUI-Distributed), which sends work from your own ComfyUI to this endpoint and brings the images back. It also accepts the same requests as Runpod's [ComfyUI worker](https://github.com/runpod-workers/worker-comfyui), which it's built on.

## Settings

| Setting | What to enter |
| --- | --- |
| `CUSTOM_NODES` | `https://github.com/OWNER/PACK@COMMIT`, separated by spaces. Use the full commit or a tag. |
| `MODELS` | `FOLDER/FILE=https://link#sha256=CHECKSUM`, separated by spaces. The folder is the one inside ComfyUI's `models`. The checksum is optional but recommended. |
| `HF_TOKEN` | Only for private or gated Hugging Face models. Store it as a [Runpod secret](https://docs.runpod.io/pods/templates/secrets). |
| `COMFYUI_VERSION` | Match your own ComfyUI, for example `v0.50.0`. Leave empty to use the version in the image. |

Example:

```text
CUSTOM_NODES=https://github.com/kijai/ComfyUI-KJNodes@01cec8f4519e35fdbd4f3e40c8e72bcf3fe692db
MODELS=upscale_models/RealESRGAN_x4plus.safetensors=https://huggingface.co/Comfy-Org/Real-ESRGAN_repackaged/resolve/5fd49b7b278836f48af63ecd314d0f98ab336105/RealESRGAN_x4plus.safetensors#sha256=37f9a931c215f040aa6d50f711f2cb115f713c46df1d0d6469a8bd7bfe9a60bb
```

If a file name contains a space, write it as `%20`.

## Keep the cost down

- **Setup time is billed.** Custom nodes are installed each time a new worker starts.
- **Attach a network volume for large models.** They're then downloaded once and kept. Without one, every new worker downloads them again. Volumes have their own storage charge.
- Start with **0 active workers** and **1 max worker**. Raise the maximum after the first image works, so several workers don't download the same model at once.

## If a job fails

When setup fails, the job's error says why, such as a wrong link, commit or checksum. Fix the setting and send the job again. The worker doesn't keep restarting.

Custom nodes are code that runs on your worker, so only list packs you trust. Jobs can't change these settings.
