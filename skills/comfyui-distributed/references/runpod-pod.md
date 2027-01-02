# Use a Runpod Pod

The [ComfyUI Distributed Pod template](https://get.runpod.io/comfyui-distributed) starts a rented machine with ComfyUI, ComfyUI-Manager and Distributed already installed. This is a partner link that supports ComfyUI-Distributed. Tell the user that when you share it.

A Pod is billed for as long as it runs, even when idle. To pay only while jobs run, [build a Serverless endpoint](serverless-endpoint.md) instead.

## Choose the setup

| Setup | Use it when |
| --- | --- |
| **Everything on the Pod** (simplest) | The user wants several GPUs and will open ComfyUI on the Pod. One GPU runs the master and each extra GPU is a local worker. |
| **Pod as a cloud worker** | The user wants to keep working in ComfyUI on their own computer. It needs a protected connection in both directions, which the template doesn't include. |

## Warn the user first

**The template's links have no login.** Anyone who has the Pod's ComfyUI or JupyterLab link can run code on the Pod and read its files. Tell the user this and get a clear yes before deploying.

- They shouldn't share the links or screenshots that show them, or put private files or keys on the Pod.
- For a private setup, remove the HTTP ports in the template's settings before deploying, and use a VPN or protected tunnel instead. The image doesn't include one.

## Deploy it

Show the user the GPUs, the hourly price and the storage cost, and get a yes. They should handle sign-in, billing and keys themselves.

1. Open the [template](https://get.runpod.io/comfyui-distributed).
2. Choose a GPU on a host with **CUDA 13.0 or newer**. The template doesn't accept older ones. For local workers, choose two or more GPUs.
3. Set environment variables if needed:

   | Variable | Use |
   | --- | --- |
   | `DISTRIBUTED_BRANCH` | A Distributed version, such as `v1.9.0`. Without it, the Pod installs the latest release. Set it to the master's version when the Pod is a cloud worker. |
   | `PRESET_…` | Set one to `true` to download a set of models. The [template's README](https://github.com/robertvoy/ComfyUI-Distributed-Pod#model-presets) lists them. |
   | `HF_API_TOKEN` | Only for models that need a Hugging Face login. The user adds it themselves, as a Runpod secret. |

4. Deploy, then open port 8188 from the Pod's **Connect** menu. ComfyUI was ready in 3 to 4 minutes in our tests. Large presets take longer. Until then, the page shows an error or a waiting message.

To see what it's doing, read the Pod's logs in the Runpod console.

## Find things on the Pod

Open JupyterLab from the **Connect** menu, then a **Terminal**.

| Item | Location |
| --- | --- |
| ComfyUI | `/ComfyUI` |
| Distributed | `/ComfyUI/custom_nodes/ComfyUI-Distributed` |
| Models | `/workspace/ComfyUI/models/`, in the usual folders |
| ComfyUI log | `/ComfyUI/user/comfyui.log` |
| Local worker logs | `/ComfyUI/logs/workers/` |

## Start the extra GPUs

Distributed adds a worker for each extra GPU when its panel is first opened, but none can launch until it's approved.

1. Open the **Distributed** panel, expand **Review worker permissions** and click **Copy JSON**. Check it with the user.
2. In the JupyterLab terminal, run:

   ```bash
   mkdir -p ~/.config/comfyui-distributed
   cat > ~/.config/comfyui-distributed/workers.json
   ```

3. Paste the JSON, press **Enter**, then **Ctrl+D**.
4. Click **Refresh permissions**, then launch each worker.
5. Run the [worker test](connect-workers.md#test-the-worker).

## Install custom nodes

- Use **Extensions** in ComfyUI's toolbar, then **Custom Nodes Manager**. Install the nodes, then click **Restart** and confirm.
- Manager can take about 4 minutes after each start to load every version from the Comfy Registry. Until then, versions show as `unknown`.
- **Install via Git URL** is off. Setting `MANAGER_GIT_URL_INSTALL` to `true` before deploying allows it. Only do that on a Pod nobody else can open.
- After installing nodes, restart the local workers too. They load custom nodes only when they start.

## Use it as a cloud worker

Set up the protected connection first, then follow [Remote or cloud](connect-workers.md#remote-or-cloud). Don't use the Pod's public `proxy.runpod.net` link as the worker address. The Pod needs the same Distributed version, models and custom nodes as the master.

## Stopping the Pod

**Stopping a Pod clears everything outside `/workspace`.** That includes worker approvals, worker settings, installed custom nodes and the images in `/ComfyUI/output`. Save the results first. After starting it again, install the nodes and approve the workers again.

- **Stop:** ends the GPU charge. Storage for `/workspace` still costs money.
- **Terminate:** deletes the Pod and its `/workspace`, unless that's a network volume, which is charged until it's deleted.

Stopping or terminating is the user's decision. Before you finish, tell them whether the Pod is still running and what it costs.

## If it fails

| Problem | What to do |
| --- | --- |
| No instances available | Try another GPU type or fewer GPUs. Check that no filter excludes CUDA 13.0 or newer. |
| The page shows `502` or keeps waiting | It's still starting or downloading models. Check the Pod's logs. |
| `Worker … needs owner approval in workers.json` | [Approve the workers](#start-the-extra-gpus). After a stop, do it again. |
| `WARNING: could not download` or `was not found` in the logs | That preset model is missing. Gated models need `HF_API_TOKEN` and accepted terms on Hugging Face. |

For anything else, go to [diagnose](diagnose.md).
