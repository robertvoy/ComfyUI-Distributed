# Install or update

Distributed goes on the master and on every remote or cloud worker, using the **same version** everywhere. Local workers share the master's copy. Runpod Serverless endpoints don't need it.

## 1. Find the right folder

Use the `custom_nodes` folder that the running ComfyUI loads. A machine can have several copies of ComfyUI, so check the running process or startup log.

| Setup | What to check |
| --- | --- |
| Portable or venv | Usually `<ComfyUI>/custom_nodes`, unless it was launched with `--base-directory` |
| Desktop app | The app's code and the user's data are in separate folders. Use `custom_nodes` in the **data folder** chosen during setup. |
| Docker | Install into a mounted `custom_nodes` folder, or the extension disappears when the container is replaced. |

If Distributed is already there, don't add a second copy. Update it instead.

## 2. Install

Use one method:

- **ComfyUI-Manager:** search for `ComfyUI-Distributed` by `robertvoy`.
- **Git**, from the `custom_nodes` folder:

  ```bash
  git clone https://github.com/robertvoy/ComfyUI-Distributed.git
  ```

**Matching another machine:** if the other computer should stay on its current version, install that version here. For example, for 1.8.1:

  ```bash
  git clone --branch v1.8.1 https://github.com/robertvoy/ComfyUI-Distributed.git
  ```

There are no extra Python packages to install and nothing to build.

## 3. Update

Worker settings are saved in `gpu_config.json` **inside the extension's folder**. Deleting or replacing the folder deletes them, so copy that file somewhere safe first.

Update with the method used to install it. For a Git copy, run `git status` first. If there are local changes, stop and ask. Otherwise:

- **On a branch:** run `git pull --ff-only`.
- **Pinned to a version** (`git status` says `Not currently on any branch` or `HEAD detached`): `git pull` fails here. Switch to the version you want instead:

  ```bash
  git fetch --tags
  git switch --detach v1.9.0
  ```

On the Runpod Pod template, Distributed's version is chosen each time the Pod starts. Set it with `DISTRIBUTED_BRANCH` instead. See [Use a Runpod Pod](runpod-pod.md#deploy-it).

Update the master and all its remote and cloud workers together. When moving from a version before 1.8, read `docs/worker-permissions.md`: existing workers need approval once.

## 4. Restart and check

1. Check the queue, ask, then restart each ComfyUI you changed, the way the user normally starts it. Leave the others running. If several instances run on one computer, use the port and folder to pick the right process.
2. Ask the user to hard-refresh any open ComfyUI tabs.
3. On each instance, check that `GET /distributed/system_info` returns `"status": "success"`. If you get a `404`, check that the extension is in the `custom_nodes` folder this instance uses. If it is, look for its import error in the startup log.

Next: [connect a worker](connect-workers.md). To use only the master, switch every worker off. No permissions file is needed.
