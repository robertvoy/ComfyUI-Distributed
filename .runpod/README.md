# ComfyUI Distributed

Run your own ComfyUI image, video or audio workflow on Runpod Serverless. List the custom nodes and models it needs, and the worker installs them when it starts. You don't need Docker.

Made for [ComfyUI-Distributed](https://github.com/robertvoy/ComfyUI-Distributed), which sends work from your own ComfyUI to this endpoint and brings the results back. It also accepts the same requests as Runpod's [ComfyUI worker](https://github.com/runpod-workers/worker-comfyui), which it's built on.

## Settings

| Setting | What to enter |
| --- | --- |
| `CUSTOM_NODES` | `https://github.com/OWNER/PACK@COMMIT`, separated by spaces. Use the full commit or a tag. |
| `MODELS` | `FOLDER/FILE=https://link#sha256=CHECKSUM`, separated by spaces. The folder is the one inside ComfyUI's `models`. The checksum is optional but recommended. |
| `HF_TOKEN` | Only for private or gated Hugging Face models. Store it as a [Runpod secret](https://docs.runpod.io/pods/templates/secrets). |
| `RUNPOD_INIT_TIMEOUT` | How many seconds setup may take. See [Large models](#large-models). |
| `COMFYUI_VERSION` | Match your own ComfyUI, for example `v0.50.0`, which is the default. Older versions may not accept a video as input. |

Example:

```text
CUSTOM_NODES=https://github.com/kijai/ComfyUI-KJNodes@01cec8f4519e35fdbd4f3e40c8e72bcf3fe692db
MODELS=upscale_models/RealESRGAN_x4plus.safetensors=https://huggingface.co/Comfy-Org/Real-ESRGAN_repackaged/resolve/5fd49b7b278836f48af63ecd314d0f98ab336105/RealESRGAN_x4plus.safetensors#sha256=37f9a931c215f040aa6d50f711f2cb115f713c46df1d0d6469a8bd7bfe9a60bb
```

If a file name contains a space, write it as `%20`.

## Video and audio

In ComfyUI-Distributed:

1. In the worker's settings, set **Endpoint media profile** to **Typed media v1**.
2. Connect your frames and sound to **Distributed Collector**, and set `transfer_format` to `h264`. Start with a `transfer_quality` of `80`.
3. Combine them into a video file after the Collector, as you would without Runpod.

**Limits:** everything one job returns must fit in about 7 MB. In our tests, 5 seconds of 720p video took between 1 and 4 MB. Stereo sound adds about 0.35 MB per second. Files you send, such as a source video, have the same limit.

## Large models

Runpod stops a worker that isn't ready in time, then starts another, and **you pay for each attempt**. Its normal limit is 7 minutes, which large downloads can exceed.

- Set **Initialization timeout** in the endpoint's settings, or `RUNPOD_INIT_TIMEOUT`, to `1800` (30 minutes). Allow more for over about 30 GB of models.
- ComfyUI-Distributed's own **Timeout** for the worker also includes setup. Make it longer than setup and the job together.

## Keep the cost down

- **Setup time is billed.** Custom nodes are installed each time a new worker starts.
- **Attach a network volume for large models.** Workers sharing a cache entry wait for one download. Use a network volume that supports file locking and atomic renames, not a global volume. Without a volume, every new worker downloads the models again. Storage is billed separately. Remove unused files from `comfyui-distributed/models` only when the workers are stopped.
- **Include SHA-256 checksums.** Each new worker reads and checks those files before use and replaces a damaged copy. Allow time for this in the initialization timeout. Without a checksum the worker only knows the URL, not whether the contents have changed.
- Start with **0 active workers** and **1 max worker**. Raise the maximum after the first job works. Workers waiting on a download are still billed.

## If a job fails

When setup fails, the job's error says why, such as a wrong link, commit or checksum. Fix the setting and send the job again. The setup handler returns the error without asking Runpod to restart the worker. [Running out of setup time](#large-models) can still trigger a restart.

Once setup succeeds, a cancelled or timed-out image job, an error from Runpod's image handler or an unconfirmed media job can leave ComfyUI running. The template stops ComfyUI, refuses further work on that worker and asks Runpod for a replacement. A replacement can incur setup charges. Check the job in Runpod before retrying.

Custom nodes are code that runs on your worker, so only list packs you trust. Jobs can't change these settings.
