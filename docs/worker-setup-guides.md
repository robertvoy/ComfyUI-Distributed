## Worker Setup Guide

**Master**: The main ComfyUI instance that coordinates and distributes work. This is where you load workflows, manage the queue, and view results.

**Worker**: A ComfyUI instance that receives and processes tasks from the master. Workers handle just the GPU computation and send results back to the master. You can have multiple workers connected to a single master, each utilizing their own GPU.

<img width="600" src="https://github.com/user-attachments/assets/609c42aa-8a1c-4a3f-939e-f3552fa1d54f" />

### Approve workers on the host (1.8)

**Saving a worker is not approval.** You can run the master alone without a permission file. New and upgraded installations show discovered and saved workers but do not automatically trust them. A panel user can operate approved capabilities, including switching an approved paid pool back on. This is not user authentication or a spending cap. Restrict access to ComfyUI and its files.

1. Before upgrading, drain work and securely back up `gpu_config.json`, the credential store and job records outside the extension. Upgrade both ends and reload old browser tabs. Keep existing IDs, workflows, names and keys. Save any new worker settings in the panel.
2. Open **Review worker permissions**. Compare every ID and destination with the actual machines; someone with panel access may have edited them. The read-only JSON is a proposal, not a trusted backup. New entries can request `launch: true` or `paid: true`. Remove unwanted entries and set capabilities you do not intend to allow to `false`. Review `allow_lan`, `callbacks` and `allow_tunnel` separately. Do not add passwords or API keys. See the [example for headless setup](worker-policy.example.json); replace sample values, don't install them as-is.
3. On the ComfyUI host, save the reviewed JSON as `~/.config/comfyui-distributed/workers.json` for the account running ComfyUI. Alternatively set `COMFYUI_DISTRIBUTED_POLICY` to its absolute path before starting ComfyUI. Use a regular, non-symlink file in an owner-controlled directory, outside the extension and ComfyUI's user, input, output and temp folders. On POSIX use `chmod 600` and a private directory; the file must belong to the service account or root and not be group/world writable. On Windows restrict write access with filesystem permissions.
4. Click **Refresh permissions**. A matching enabled worker shows **Ready**; a matching disabled one shows **Off**. **Needs approval** means the grant is missing, mismatched or insufficient. **Settings need review** means correct the worker settings first. Rename without reapproval; changing an origin, GPU, port, LAN exposure or endpoint needs a matching grant. Use the installed file to revoke access. Missing or invalid policy blocks new protected actions, not master-only work. A previous page cannot grant permission.

**Upgrading local workers.** Extra Args is replaced by **Allow LAN access** (off by default), VRAM mode (`default`, `lowvram`, `normalvram`, `highvram`, `novram`) and a switch for disabling smart memory. Normal VRAM uses ComfyUI’s default on versions that have removed `--normalvram`. Older versions that recognise the option still receive it. Recognised legacy flags such as `--listen` are previewed, not forwarded as arbitrary command text. Check network exposure before approving. Keep a copy of unsupported or conflicting options before saving. If custom flags are essential, start ComfyUI yourself and approve the destination without granting managed launch (`launch: false` for a local profile). Keep custom process options outside Distributed.

**Returning results.** A managed local child receives the master's loopback origin. For an independently started worker, allow the exact master origin in the worker's `callbacks`, for example `{"version":1,"callbacks":["http://master.lan:8188"]}`. Use the master's actual reachable address. For LAN and external tunnels, also approve that origin in `callbacks` on the master. Use scheme, hostname and non-default port only, not a path or wildcard. On the master approve each direct worker's exact origin separately. A replaced Pod or rotated external address needs a fresh review.

**Public tunnels.** The optional managed button requires `allow_tunnel: true` on the master and exposes the local ComfyUI service at a public URL. A tunnel alone is not access control. Protect the service before enabling this. Only the running managed tunnel's current URL can be issued automatically; approve that return origin on the Pod and update it on rotation. Remove obsolete callback grants. Externally managed tunnels use the explicit callback procedure; Serverless needs no tunnel. Set `CLOUDFLARED_PATH` to an absolute, executable, non-symlink file you installed and trust, or use the managed, SHA-256-checked release `2026.12.2` on Linux amd64/arm64 or Windows amd64. Other platforms, including macOS, need manual installation. On a failed integrity check, do not use the rejected binary. No PATH or latest-release fallback.

**Recovery.** Correct the policy or restore the last reviewed version, then refresh. For a downgrade, drain jobs, stop tunnels and workers, preserve the current ledger and credentials, and restore compatible code and backed-up settings together on an isolated host. Never overwrite newer job records with a snapshot or automatically resubmit unfinished paid work. Older versions do not enforce the 1.8 policy.

### Master participation modes

The master can either contribute GPU work or stay in **orchestrator-only** mode:

- **Participating**: Master renders alongside workers, useful when you want every available GPU.
- **Orchestrator-only**: Master sends jobs to selected workers but skips local rendering. Enable this by opening the Distributed panel and unchecking the master toggle. The master card will display *“Master disabled: running as orchestrator only.”*
- **Fallback**: If orchestrator-only is enabled but no workers remain selected, the master automatically re-enables execution to guarantee the workflow still runs. The UI shows a green *“Master fallback execution active”* badge so you know work is executing locally again.

### Types of Workers

- **Local workers**: Additional GPUs on the same machine as the master
- **Remote workers**: GPUs on different computers within your network
- **Cloud workers**: GPUs hosted on cloud services like Runpod

## Local workers

<img align="right" width="200" src="https://github.com/user-attachments/assets/651e4912-7c23-4e32-bd88-250f5175e129" />

> These are added automatically on first launch, but you can add them manually if you need to.


📺 [Watch Tutorial](https://youtu.be/p6eE3IlAbOs?si=K7Km0_flmPHwRQwz&t=43)

1. **Open** the Distributed GPU panel.
2. **Click** "Add Worker" in the UI.
3. **Configure** your local worker:
   - **Name**: A descriptive name for the worker (e.g., "Studio PC 1")
   - **Port**: A unique port number for this worker (e.g., 8189, 8190...).
   - **CUDA Device**: The GPU index from `nvidia-smi` (e.g., 0, 1).
   - **Launch settings**: choose VRAM mode and memory options. Leave LAN access off unless required.
4. **Save**, approve the profile on the host, then launch the local worker.

## Remote workers

<img align="right" width="200"  src="https://github.com/user-attachments/assets/84291921-c44e-4556-94f2-a3b16500f4f9" />


> ComfyUI instances running on completely different computers on your network. These allow you to harness GPU power from other machines. Remote workers must be manually started on their respective computers and are connected via IP address.

📺 [Watch Tutorial](https://youtu.be/p6eE3IlAbOs?si=Oxj3EzPyf4jKDvfG&t=140)

**On the Remote Worker Machine:**
1. **Launch** ComfyUI on the required trusted interface and approve the master callback on this worker.
   - This ComfyUI instance will serve as a worker for your main master.
2. *Optionally* add additional local workers on this machine if it has multiple GPUs:
   - Access the Distributed GPU panel in this ComfyUI instance
   - Add workers for any additional GPUs (if they haven't been added automatically)
   - Approve **Allow LAN access** for workers that require it
   - Launch them
3. **Restrict** access to the master for the ComfyUI port (e.g., 8188) and any additional worker ports (e.g., 8189, 8190) in the firewall.
  
**On the Main Machine:**
1. **Launch** ComfyUI and configure its reachable return address.
2. **Open** the Distributed GPU panel (sidebar on the left).
3. **Click** "Add Worker."
4. **Choose** "Remote".
5. **Configure** your remote worker:
   - **Name**: A descriptive name for the worker (e.g., "Server Rack GPU 0")
   - **Host**: The remote worker's IP address.
   - **Port**: The port number used when launching ComfyUI on the remote master/worker (e.g., 8188).
6. **Save** and approve this exact destination and the appropriate callback as described above.
  
## Cloud workers

<img align="right" width="200"  src="https://github.com/user-attachments/assets/a053f3ae-22f0-4e1c-8f2e-f26a1f660adf" />

> ComfyUI instances running on a cloud service like Runpod. 

For faster result transfers and lower bandwidth usage, see [Compressed Result Transfer](compressed-result-transfer.md).

### Deploy Cloud Worker on Runpod

📺 [Watch Tutorial](https://www.youtube.com/watch?v=wxKKWMQhYTk)

**On Runpod:**
> If using your own template, bind ComfyUI to the protected Pod interface and clone `ComfyUI-Distributed` into `custom_nodes`. ⚠️ **Required!**

1. Register a [Runpod](https://get.runpod.io/0bw29uf3ug0p) account.
2. On Runpod, go to Storage > New Network Volume and create a volume that will store the models you need. Start with 40 GB, you can always add more later. Learn more [about Network Volumes](https://docs.runpod.io/pods/storage/create-network-volumes).
3. Use the [ComfyUI Distributed Pod](https://console.runpod.io/deploy?template=m21ynvo8yo&ref=0bw29uf3ug0p) template.
4. Make sure your Network Volume is mounted and choose a suitable GPU.
> ⚠️ To use the ComfyUI Distributed Pod template, you will need to filter instances by CUDA 12.8 (add filter in Additional Filters).
6. Press Edit Template to configure the pod's Environment Variables:
	- CIVITAI_API_TOKEN: [get your token here](https://civitai.com/user/account)
	- HF_API_TOKEN: [get your token here](https://huggingface.co/settings/tokens)
	- SAGE_ATTENTION: optional optimisation (set to true/false)
5. Deploy your pod.
6. Connect to your pod using JupyterLabs. This gives us access to the pod's file system.
7. Download models into `/workspace/ComfyUI/models/` (these will remain on your network drive even after you terminate the pod). Example commands below:
```
# Download from CivitAI
comfy model download --url https://civitai.com/api/download/models/1759168 --relative-path /workspace/ComfyUI/models/checkpoints --set-civitai-api-token $CIVITAI_API_TOKEN
# Download model from Hugging Face
comfy model download --url https://huggingface.co/black-forest-labs/FLUX.1-dev/resolve/main/flux1-dev.safetensors --relative-path /workspace/ComfyUI/models/unet --set-hf-api-token $HF_API_TOKEN
```
> ℹ️ Use [this guide](model-download-script.md) to make this process easy. It will generate a shell script that automatically downloads the models for a given workflow.
9. Access ComfyUI through the Runpod URL.
10. Download any additional custom nodes you need using the ComfyUI Manager.

**On the Main Machine:**
1. Configure a protected return URL (managed or external tunnel; see the approval steps above).
2. Copy the active return origin and approve it on the worker.
3. **Launch** ComfyUI and configure its reachable return address.
4. **Open** the Distributed GPU panel (sidebar on the left).
5. **Edit** the Master's settings to change the host address to the approved return origin.
6. **Click** "Add Worker."
7. **Choose** "Cloud".
8. **Configure** your cloud worker:
	- **Host**: The ComfyUI Runpod address. For example: `wcegfo9tbbml9l-8188.proxy.runpod.net`
	- **Port**: 443
9. **Save** and approve this exact destination and the appropriate callback as described above.

---

### Deploy Cloud Worker on Other Platforms

**On the Cloud Worker machine:**
   - Your cloud worker container needs to have the same models and custom nodes as the workflow you want to run on your local machine.
   - If your cloud platform doesn't provide a secure connection, use Cloudflare to create a tunnel for the worker. Each GPU needs their own tunnel for their respective port.
	- For example: `./cloudflared tunnel --url http://localhost:8188`
1. **Launch** ComfyUI on the required trusted interface and approve the master callback on this worker.
2. **Add** workers in the UI panel if the cloud machine has more than one GPU.
   - Approve **Allow LAN access** on each worker that needs it.
   - Then launch them.
  
**On the Main Machine:**
1. Configure a protected return URL (managed or external tunnel; see the approval steps above).
2. Copy the active return origin and approve it on the worker.
3. **Launch** ComfyUI and configure its reachable return address.
4. **Open** the Distributed GPU panel (sidebar on the left).
5. **Edit** the Master's host address and replace it with the approved return origin.
6. **Click** "Add Worker."
7. **Choose** "Cloud".
8. **Configure** your cloud worker:
   - **Host**: The remote worker's IP address/domain
   - **Port**: 443
9. **Save** and approve this exact destination and the appropriate callback as described above.