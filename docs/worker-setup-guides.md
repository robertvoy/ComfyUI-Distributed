# Worker Setup Guide

Queue workflows on the **master**. Each **worker** runs its part and sends the results back.

## Types of Workers

- **[Local](#local-workers)** — another GPU in the same computer.
- **[Remote](#remote-workers)** — another computer on your LAN or VPN.
- **[Cloud](#cloud-workers)** — a ComfyUI instance on a rented machine, such as a Runpod Pod.
- **[Serverless (Runpod)](#serverless-runpod)** — a queue endpoint, not a ComfyUI host you connect to directly.

<img width="600" alt="Distributed panel showing Local, Remote and Cloud workers" src="https://github.com/user-attachments/assets/609c42aa-8a1c-4a3f-939e-f3552fa1d54f" />

For Local, Remote and Cloud, [install the same Distributed version](../README.md#installation) on every ComfyUI instance. Restart both ends together, then hard-refresh ComfyUI. The panel handles [request tokens](comfyui-distributed-api.md#request-protection) automatically. Models and custom nodes don't sync automatically.

## Approve workers on the host (1.8)

Saving or discovering a worker doesn't approve it. [Review worker permissions on the host](worker-permissions.md), then click **Refresh permissions**. **Ready** means approved and enabled, not necessarily online.

**Master only?** Leave the master on and switch off all worker cards, including any discovered automatically. No permissions file is needed.

## Local workers

<img align="right" width="160" alt="" src="https://github.com/user-attachments/assets/651e4912-7c23-4e32-bd88-250f5175e129" />

1. Open **Distributed** in the sidebar. Use the card created for each extra GPU on first setup.
2. Missing a GPU? Choose **Add New Worker → Local**. Enter a name, a **CUDA Device** index from `nvidia-smi` other than the master's and an unused **Port**.
3. Check **VRAM mode** and leave **Allow LAN** off for same-machine use. Save any changes.
4. To start it from the panel, [approve the profile](worker-permissions.md) with `launch: true`. Refresh permissions, enable the worker and click **Launch**.

[Local tutorial](https://youtu.be/p6eE3IlAbOs?si=K7Km0_flmPHwRQwz&t=43) · [Check your first run](#check-your-first-run)

## Remote workers

<img align="right" width="160" alt="" src="https://github.com/user-attachments/assets/84291921-c44e-4556-94f2-a3b16500f4f9" />

Both machines must reach each other. Example on a trusted LAN:

- **Jobs:** the master connects to the worker at `http://192.168.1.20:8188`.
- **Results:** the worker calls back to the master at `http://192.168.1.10:8188`.

Replace these addresses and ports with yours. Don't use `localhost` for the other computer.

1. **On both machines**, restrict ComfyUI to trusted peers in the firewall. Start each instance on loopback and its own private address. For the example worker, add `--listen 127.0.0.1,192.168.1.20 --port 8188` to its launch command.
2. **On the master**, open the master card, set **Host** to `http://192.168.1.10:8188` and save.
3. Choose **Add New Worker → Remote**. Enter a name, **Host** `192.168.1.20` and **Port** `8188`. Save.
4. [Approve the worker address on the master and the callback on both machines](worker-permissions.md#returning-results). Refresh permissions and enable the worker.

**More GPUs?** Start one worker per extra GPU on the remote computer. **Allow LAN** listens on all IPv4 interfaces, so restrict access first. On the original master, add a separate Remote card for each port (e.g. `8191` and `8192` on `192.168.1.20`). Repeat the approvals for each.

[Remote tutorial](https://youtu.be/p6eE3IlAbOs?si=Oxj3EzPyf4jKDvfG&t=140) · [Check your first run](#check-your-first-run)

## Cloud workers

<img align="right" width="160" alt="" src="https://github.com/user-attachments/assets/a053f3ae-22f0-4e1c-8f2e-f26a1f660adf" />

> **Keep both ends private.** A Cloudflare Quick Tunnel or public Runpod proxy can expose the entire ComfyUI service. HTTPS encrypts traffic but doesn't decide who can connect. Worker permissions don't authenticate callers.

Use a private network or protected tunnel in both directions. For HTTP over a VPN, choose [Remote](#remote-workers) instead of Cloud.

### Deploy Cloud Worker on Runpod

**New to Runpod?** [Sign up here](https://get.runpod.io/0bw29uf3ug0p) first. It's a partner link that supports this project.

1. Open the [ComfyUI Distributed Pod template](https://console.runpod.io/deploy?template=m21ynvo8yo) or your own image. Check its CUDA requirements, VRAM and exposed ports before deploying.
2. Optional: mount a [network volume](https://docs.runpod.io/pods/storage/create-network-volumes) at `/workspace` to keep models between Pods. Storage charges continue after you terminate the Pod.
3. Deploy the Pod. In JupyterLab, check the Distributed version, install any missing custom nodes and put models in the matching folders under `/workspace/ComfyUI/models/`. Restart ComfyUI after installing nodes.
4. [Connect the worker](#connect-the-cloud-worker). When finished, save your results and stop or terminate the Pod.

For gated models, current `comfy-cli` reads [HF_API_TOKEN](https://huggingface.co/settings/tokens) and [CIVITAI_API_TOKEN](https://civitai.com/user/account) from the environment. Use secrets and remove token-setting flags from [generated scripts](model-download-script.md) to avoid storing keys in the CLI configuration.

[Runpod tutorial](https://www.youtube.com/watch?v=wxKKWMQhYTk) — follow the current security and permission steps here instead of exposing a public URL.

### Deploy Cloud Worker on Other Platforms

Install ComfyUI, Distributed and the workflow dependencies on the rented machine. Start one instance per GPU, each with its own protected address.

### Connect the cloud worker

1. Start the master. In the master card, set **Host** to the protected return address, e.g. `https://master.example.com`, and save. On version 1.8.1 or earlier, add `:443` to the address. If using **Enable Cloudflare Tunnel**, read the [public tunnel requirements](worker-permissions.md#public-tunnels) first.
2. Choose **Add New Worker → Cloud**. Enter a name, the worker's HTTPS hostname (for example `gpu.example.com`) and port (usually `443`). Save.
3. [Approve the worker and callback](worker-permissions.md#returning-results), refresh permissions and enable the worker. Review the approvals whenever either address changes.

Allow HTTP and WebSocket traffic between the two machines without a browser login or redirect. For large results, see [compressed and exact transfers](compressed-result-transfer.md).

## Serverless (Runpod)

Follow the [Serverless setup guide](serverless-workers.md) on a Linux or macOS master. Use an endpoint ID and API key, not a host, port or tunnel. **Test Saved Endpoint** checks authentication and health, not inference. Grant `paid: true` only if you intend to allow paid jobs.

## Check your first run

1. Enable the master and one Local, Remote or Cloud worker. Turn all other workers off.
2. Open the [basic image workflow](../workflows/distributed-txt2img.json), pick a checkpoint available to both and leave `load_balance` off.
3. Queue once. Look for the job in the worker's ComfyUI history and **two images** in the master preview. A local result alone doesn't prove the worker ran.

If the worker finishes but nothing comes back, check the [return address and callback permissions](worker-permissions.md#returning-results).

## Master participation modes

Leave the master on to share the work. Switch the master card off for **orchestrator-only** mode:

- **Collector:** if all direct workers are offline, a standard run can fall back to the master. An unavailable selected Serverless pool blocks the run instead.
- **Image List:** the master still prepares inputs and runs downstream nodes. It won't take over per-image work if no eligible worker is available.
- **Distributed upscaling:** the master still runs the full prompt. The toggle doesn't prevent local rendering here.
