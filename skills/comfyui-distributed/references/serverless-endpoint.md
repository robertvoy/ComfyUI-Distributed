# Build a Serverless endpoint

Build a Runpod endpoint that has everything one image, short video or audio workflow needs, then use it as a worker. It costs nothing until step 6, unless you add a network volume. There's no tunnel to set up, and the endpoint doesn't need Distributed installed.

## Check it will work

- **The master runs on Linux or macOS.** Windows can't store the Runpod key.
- **The workflow returns images, video frames or audio through Distributed Collector.** Combining frames and sound into a video file happens afterwards, on the master. Ultimate SD Upscale Distributed and the batch dividers aren't supported.
- **Input files use ComfyUI's own Load Image, Load Audio or Load Video nodes.** Other loaders' files can't be sent.
- **Each job is small enough.** What it sends and what it returns must each fit in about 7 MB. See [Video and audio](#video-and-audio).
- **The user has a Runpod account.** They should handle sign-in, billing and keys themselves. If they don't have one, give them [this sign-up link](https://get.runpod.io/0bw29uf3ug0p). Don't suggest a new account to someone who already has one.

The `get.runpod.io` links in this guide are partner links that support ComfyUI-Distributed. Tell the user that when you share one.

Runpod's [ComfyUI-to-API](https://docs.runpod.io/community-solutions/comfyui-to-api/overview) can also draft a Dockerfile. If the user starts with that, still do steps 1, 3 and 4. It can't see which versions they have installed.

## 1. List what the workflow needs

Start from a workflow that already works on the user's computer.

1. Connect finished images or frames to `images` on **Distributed Collector**, usually after VAE Decode. For sound, connect `audio` instead or as well. Run it once, then use **File > Export (API)**. Save it as `workflow_api.json` in a new, empty folder.
2. Copy [`scripts/check_workflow.py`](../scripts/check_workflow.py) into that folder and run it against the working ComfyUI:

   ```bash
   python3 check_workflow.py workflow_api.json --url http://127.0.0.1:8188
   ```

It lists the custom node packs and model files the endpoint needs, and ignores nodes that only run on the master. Fix anything it lists as **Missing** before continuing. **Check by hand** items don't stop the build, but read each one. Input files listed there are fine: they're sent with each job.

For each item, write down the exact version in use:

| Item | Where to find it |
| --- | --- |
| ComfyUI version | `system.comfyui_version` in `GET <master>/system_stats` |
| Custom node with a `.git` folder | `git remote get-url origin` and `git rev-parse HEAD`. Run `git status` too, because local edits won't be in the download. |
| Custom node without one | Name, version and repository in its `pyproject.toml`. Find the matching tag or commit. |
| Model | Its folder under `models/`, file name, size and `sha256sum` |

Find a download for each model with the **same checksum**. Hugging Face shows the SHA-256 on each file's page. A matching name isn't enough.

The checker can't see files a custom node downloads while it runs. Check the pack's README for those.

## 2. Choose the template or your own image

| Route | Use it when |
| --- | --- |
| **Ready-made template** (simplest) | The user wants to try an endpoint without Docker. It installs the custom nodes each time a worker starts, and that time is billed. |
| **Your own image** | The endpoint will be used often, or a custom node needs system packages. Everything is already installed, so workers start faster. Skip to [step 3](#3-choose-where-models-go). |

### Use the template

Nothing to build: it runs on Runpod's public ComfyUI image, and returns images, video frames and audio. [Its README](https://github.com/robertvoy/ComfyUI-Distributed/blob/main/.runpod/README.md) explains the settings.

1. Turn the list from step 1 into `CUSTOM_NODES`, `MODELS` and `COMFYUI_VERSION`. Use full commits, and include the checksums.
2. Get the newest commit with `git ls-remote https://github.com/robertvoy/ComfyUI-Distributed main`. Put it in place of `COMMIT` in the start command below, so the setup can't change later.
3. Use these container settings when you [create the endpoint](#5-create-the-endpoint):

   | Setting | Value |
   | --- | --- |
   | Container image | `runpod/worker-comfyui:5.10.0-base` |
   | Start command | The command below |
   | Container disk | Room for the models plus 20 GB. With a network volume, 20 GB. |
   | Environment | `CUSTOM_NODES`, `MODELS` and `COMFYUI_VERSION`. The user adds `HF_TOKEN` themselves, as a Runpod secret, if a model needs it. |

   ```text
   bash -c "mkdir -p /setup && wget -qO- https://github.com/robertvoy/ComfyUI-Distributed/archive/COMMIT.tar.gz | tar xz -C /setup --strip-components=1 && exec python -u /setup/.runpod/handler.py"
   ```

4. For more than a few GB of models, attach a network volume with file locking and atomic renames, not a global volume. Workers share downloads and check files against supplied checksums on each start. Waiting and verification count towards billed setup time. Without a volume, every new worker downloads the models again.

The template can't check the workflow before the first paid job, so make sure the checker in step 1 reported nothing missing. Then go to [step 5](#5-create-the-endpoint).

## 3. Choose where models go

| Option | Use it when |
| --- | --- |
| **In the image** (simplest) | The models are public downloads and add up to less than about 30 GB. Runpod's base image already takes about 40 GB, and its GitHub builds stop at 80 GB. |
| **Network volume** | Models are private, need a login, are very large or change often. Storage is charged even when nothing runs, and it ties the endpoint to one data centre. |

On a volume, put files under `models/` in these folders: `checkpoints`, `clip`, `clip_vision`, `configs`, `controlnet`, `embeddings`, `loras`, `unet`, `upscale_models` or `vae`. Text encoders go in `clip` and diffusion models go in `unet`. Runpod's image doesn't look in other folders.

**Never put a token in the Dockerfile**, including `ARG` and `ENV`. It can be read from the finished image.

## 4. Build it

Use Runpod's ComfyUI image, which already includes the part that receives jobs. Pick the newest plain `<version>-base` tag that's [on Docker Hub](https://hub.docker.com/r/runpod/worker-comfyui/tags). A GitHub release doesn't always have a matching image.

Its ComfyUI can be much older than the user's, so set the version. Replace the versions, commits, links and checksums in this example with the ones from step 1:

```dockerfile
FROM runpod/worker-comfyui:5.10.0-base

# Same ComfyUI version as the master
RUN cd /comfyui \
 && git fetch -q --depth 1 origin tag v0.50.0 \
 && git checkout -q v0.50.0 \
 && uv pip install --python /opt/venv/bin/python -r requirements.txt

# Same custom node, at the same commit. Repeat for each pack.
RUN cd /comfyui/custom_nodes \
 && git clone -q https://github.com/OWNER/PACK.git \
 && git -C PACK checkout -q FULL_COMMIT \
 && uv pip install --python /opt/venv/bin/python -r PACK/requirements.txt

# Same model, in the same models/ folder as on the master. Repeat for each file.
RUN wget -q -O /comfyui/models/FOLDER/MODEL.safetensors \
      https://huggingface.co/OWNER/REPO/resolve/FULL_COMMIT/MODEL.safetensors \
 && echo "64_CHARACTER_CHECKSUM  /comfyui/models/FOLDER/MODEL.safetensors" | sha256sum -c

# Stop the build if the workflow is missing anything
COPY check_workflow.py workflow_api.json /check/
RUN python /check/check_workflow.py /check/workflow_api.json --comfy /comfyui

# Only for video or audio: newest ComfyUI-Distributed commit
RUN mkdir -p /setup \
 && wget -qO- https://github.com/robertvoy/ComfyUI-Distributed/archive/FULL_COMMIT.tar.gz | tar xz -C /setup --strip-components=1
CMD ["/opt/venv/bin/python", "-u", "/setup/.runpod/handler.py"]
```

- **Keep `--python /opt/venv/bin/python`.** The image has two Python environments and ComfyUI runs from this one. `comfy-node-install` can report success after installing a pack's requirements in the other one, so the node loads but fails when it runs.
- Leave out the last line of a custom node step if the pack has no `requirements.txt`. If it has an `install.py`, read it first, then run it with `/opt/venv/bin/python`.
- If the models are on a volume, skip the model step and add `--models-on-volume` to the check.
- Keep the image once it works. Building again later can pull in newer versions of a pack's Python requirements.
- The workflow is stored in the image. Remove private prompt text from `workflow_api.json` first.

Choose how to build it:

| Route | Good for | Limits |
| --- | --- | --- |
| **Runpod builds it** from a private GitHub repository | Users without Docker | The Docker build must finish within 30 minutes and the image must be under 80 GB. Connecting GitHub happens in the Runpod console. |
| **Build it locally**, then push to a private registry | Large images, or testing first | Needs Docker and at least 60 GB free, plus the models. On Apple Silicon or other ARM computers, add `--platform linux/amd64`. |

Commit only the `Dockerfile`, `check_workflow.py` and `workflow_api.json`. Ask before creating the repository or pushing anything.

The build is ready when the check prints `OK`. This proves the nodes and files are there. It doesn't prove the model fits on the GPU or that the picture looks right.

## 5. Create the endpoint

Show the user the settings, the **Serverless** price for that GPU group on [Runpod's pricing page](https://get.runpod.io/comfyui-distributed-pricing) and an estimate. [Billing runs from when a worker starts until it stops](https://docs.runpod.io/serverless/pricing), so include starting ComfyUI, loading the model, making the image and the idle timeout. Downloading the image to Runpod's machine normally isn't billed, but it can make the first job wait. Get a yes before creating it.

| Setting | Start with |
| --- | --- |
| Type | Queue |
| GPU | Enough memory for the workflow, based on what it uses on the user's own GPU |
| Active workers | `0`, so nothing runs between jobs |
| Max workers | `1` until the test passes |
| Idle timeout | 5 seconds |
| Execution timeout | Longer than the slowest expected job, including loading the model |
| Initialization timeout | `1800` seconds with the template. Runpod's default is 420, and it stops and replaces a worker that isn't ready in time, **charging for each attempt**. Allow more for over about 30 GB of models. In Runpod's API it's `workers.initTimeout`. |
| CUDA versions | 12.8 and newer |
| Network volume | Only if you chose one |

Use the [Runpod console](https://get.runpod.io/comfyui-distributed-serverless), or Runpod tools the user has already connected. Write down the endpoint ID.

## 6. Connect it and run one job

1. In the Distributed panel, add a **Serverless (Runpod)** worker with the endpoint ID. Keep **Images per run** at `1`. **Timeout** includes waiting for a GPU and setup, so raise it above 1800 for large downloads. For video or audio, set up [these options](#video-and-audio) too.
2. Ask the **user** to enter the API key in the panel. Suggest a key limited to this endpoint.
3. Approve it in the master's `workers.json`, [as for other workers](connect-workers.md#approve-it). It doesn't need a callback:

   ```json
   {"id": "worker-id-from-config", "type": "serverless", "endpoint_id": "ENDPOINT_ID", "paid": true}
   ```

4. Click **Test Saved Endpoint**. This is free and checks the key and endpoint, not the workflow.
5. Tell the user the next step costs money, and get a yes. Turn the worker on.
6. Queue the workflow once through [the same API as the worker test](connect-workers.md#test-the-worker), with the real workflow as `prompt`, only this worker's ID in `enabled_worker_ids` and `"delegate_master": true`. The master won't generate anything, so the result can only come from the endpoint.

The first job can wait several minutes while Runpod downloads the image. Check `GET <master>/distributed/serverless/status/<worker-id>`. **Don't queue it again while you wait**, or the user may pay twice.

It passes when the master's history has the expected result and the user is happy with it. For video, check the number of frames, and that the sound plays in time. Then raise **Max workers** and **Images per run** together if they want more at once.

## Video and audio

1. In the worker's settings, set **Endpoint media profile** to **Typed media v1**. This works with the template, or with an image that includes the last step of the Dockerfile above.
2. For audio only, connect `audio` on **Distributed Collector**. For video, connect frames to `images` and optionally connect `audio`. Set `transfer_format` to `h264` for video and start with a `transfer_quality` of `80`. The default sends every frame as a PNG, which is too large for almost any clip.
3. For video, combine the frames and any sound after the Collector at the workflow’s own frame rate.

Everything one job returns must fit in about 7 MB:

- **Video:** in our tests, 5 seconds of 720p took 1 to 4 MB, depending on detail and quality.
- **Sound:** stereo at 44.1 kHz takes about 0.35 MB per second. It's sent without loss.
- **Length:** up to 960 frames, or fewer at larger sizes. At 720p the limit is about 360.

If a clip is too large, lower `transfer_quality`, or make it smaller or shorter. The master also needs enough free memory to hold the frames: 121 frames at 720p take about 1.3 GB.

## If it fails

Read the job's error and the worker's log in the Runpod console before changing anything.

| Error | Likely cause |
| --- | --- |
| `ComfyUI rejected the workflow` | The message names the node and setting. Usually a model or custom node is missing. |
| `Serverless media profile/request mismatch`, or an unknown `media` input | The endpoint doesn't have video and audio support. Use the template, or add the last step of the Dockerfile. |
| `Worker setup failed` | A template setting is wrong. The message names it. The worker reports the error without requesting a restart. Correct the endpoint settings before sending another job. |
| `Value not in list`, `not found` or a missing node | The workflow changed after the build. Export it again, rebuild and check. |
| `ModuleNotFoundError` while a node runs | Its requirements went into the wrong Python environment. Check step 4. |
| `ComfyUI server (127.0.0.1:8188) not reachable` | ComfyUI crashed while starting. The cause is earlier in the worker's log. |
| `GPU is not available` or `no kernel image is available` | The GPU or its driver doesn't suit the image. Check the CUDA setting. |
| Out of memory | Choose a GPU with more memory |
| `The result is too large to send back` | See [Video and audio](#video-and-audio). |
| An image finishes but is missing or too large | Large PNGs can exceed Runpod's response limit. Try a smaller image, or set up the S3 option in [Runpod's worker settings](https://github.com/runpod-workers/worker-comfyui/blob/main/docs/configuration.md). |
| `ComfyUI media directories are unavailable` | On Distributed 1.8.1 or earlier, the master has no `output` folder yet. Create it, or update. Nothing was sent to Runpod. |
| Workers keep starting but the job stays queued | Setup is taking longer than the Initialization timeout. Turn the worker off, cancel the job, then raise the timeout or use a network volume. |
| Still queued | The image is downloading, or the worker is **throttled** because no GPU of that type is free. Wait, or offer to add another GPU group and explain its price. |

## Finish

Tell the user the endpoint ID, its settings, what the test cost if Runpod shows it, and how to stop paying:

- **Switching the worker off** in Distributed stops new jobs. It doesn't cancel jobs already sent.
- **With no active workers**, an idle endpoint has no GPU charge. A network volume still does cost money.
- **Deleting the endpoint or volume** is the user's decision.
