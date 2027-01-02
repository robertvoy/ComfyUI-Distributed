---
name: comfyui-distributed
description: Use when installing ComfyUI-Distributed, connecting local, remote or cloud GPU workers, using the Runpod Pod template, building a Runpod Serverless endpoint for a ComfyUI workflow, or finding out why a worker is offline, unapproved or not returning images.
license: Apache-2.0
metadata:
  hermes:
    tags: [comfyui, gpu, distributed, workers, runpod, serverless]
---

# ComfyUI-Distributed

The **master** is the ComfyUI instance where the user queues work. A **worker** is another ComfyUI instance, normally on its own GPU. The master sends a worker its part of the job, and the worker sends the images back to the master. Connections must work in **both directions**.

## Pick a guide

Read only the guide you need:

| Task | Guide |
| --- | --- |
| Install or update the extension | [references/install.md](references/install.md) |
| Add and test a local, remote or cloud worker | [references/connect-workers.md](references/connect-workers.md) |
| A worker is offline, unapproved, idle or its images never arrive | [references/diagnose.md](references/diagnose.md) |
| Use the Runpod Pod template, on its own or as a cloud worker | [references/runpod-pod.md](references/runpod-pod.md) |
| Build a Runpod Serverless endpoint for an image, video or audio workflow | [references/serverless-endpoint.md](references/serverless-endpoint.md) |

To connect a Runpod Serverless endpoint that already works, follow `docs/serverless-workers.md`.

**Finding files:** `references/` and `scripts/` are next to this file. `docs/` and `workflows/` are in the extension's folder, usually `custom_nodes/ComfyUI-Distributed`. If you opened this file from a URL, or a file isn't there, add its path to one of these:

- `references/` and `scripts/`: `https://raw.githubusercontent.com/robertvoy/ComfyUI-Distributed/main/skills/comfyui-distributed/`
- `docs/` and `workflows/`: `https://raw.githubusercontent.com/robertvoy/ComfyUI-Distributed/main/`

## Is it the right tool?

Check this before changing anything. Distributed makes **more images or videos at once**. It doesn't:

- make one ordinary image or video finish sooner
- combine the memory of several GPUs, or split one model between them

Upscaling is the exception: **Ultimate SD Upscale Distributed** shares the tiles of one image or video between GPUs. If the user wants something Distributed can't do, tell them before installing it.

## Look first

Start read-only. Find out:

1. How ComfyUI runs: portable, venv, Desktop, Docker or a service. Note its folder, Python, port and launch command.
2. The GPUs on each machine, and which one the master uses.
3. The Distributed version on each machine, from `version` in the extension's `pyproject.toml`.
4. Existing workers, from `GET <master>/distributed/config`. This doesn't return API keys.

Then tell the user what you found and what you plan to change.

## Ask first

Get a clear yes before you:

- restart ComfyUI or stop a worker. Check `GET /queue` on that instance first. A restart loses running and queued jobs.
- create or edit `workers.json`. It controls which machines can receive work, so show the user the exact JSON.
- change a firewall, `--listen` address or port, or open a tunnel
- download models, or install other custom nodes
- start, change or delete anything that costs money, or set `paid: true`
- create a repository, or upload an image, workflow or model

Approval for one of these doesn't cover the others.

## Always

- **Never put ComfyUI on the public internet.** Anyone who can open it can run code on that machine. Use a trusted LAN, a VPN or a protected tunnel. The Runpod Pod template opens public links with no login, so [warn the user first](references/runpod-pod.md#warn-the-user-first).
- Ask the user to enter passwords and API keys themselves. Keep them out of chat, commands, workflows and `workers.json`.
- Don't queue a job again after a timeout until you've checked whether the first one ran.
- Don't edit the extension's code to get past a problem. If it looks like a bug, help the user report it.

Many older videos, forum posts and GitHub issues predate version 1.8. Ignore advice to add `--enable-cors-header`, put launch flags in **Extra Args**, or change a timeout in `constants.py`.

## Finish with proof

These do **not** prove a worker is working: a green light, **Ready** (it only means approved and switched on), `worker_count`, or a job marked successful. If a worker can't return its image, the master can still finish successfully with only its own.

Run the [worker test](references/connect-workers.md#test-the-worker) and report:

- which workers ran the job and returned an image
- what you changed, and where
- what you didn't test
