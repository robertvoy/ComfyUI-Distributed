# Connect workers

Connect and test one worker before adding more. The full setup steps are in `docs/worker-setup-guides.md`. This guide covers what to choose, what to check and how to prove it works. If you can't use the panel, see [Without the panel](#without-the-panel).

## Choose the type

| Worker | Use it for |
| --- | --- |
| Local | Another GPU in the master's computer |
| Remote | A computer on the same LAN or VPN |
| Cloud | A rented machine with a protected HTTPS address. For Runpod, start with [the Pod template](runpod-pod.md). |

The master already uses one GPU. **Don't add the master as a worker.** On a computer with two GPUs, add one worker, not two.

## Local

1. Get the GPU numbers from `nvidia-smi` and find out which one the master uses. If `CUDA_VISIBLE_DEVICES` is set, check the numbering carefully.
2. Use the card Distributed created for the other GPU, or add a **Local** worker. Give it the other GPU's number and an unused port.
3. Leave **Allow LAN** off.
4. [Approve it](#approve-it) with `launch: true`, then start it from the panel.

**Docker:** the container needs access to both GPUs. Local workers run inside the master's container and talk to it there, so their ports don't need publishing.

## Remote or cloud

Both machines need the same Distributed version, and the worker needs every model and custom node used in its part of the workflow. Distributed doesn't copy them.

Write down two addresses:

- **Worker address:** where the master sends jobs, such as `http://192.168.1.20:8188`
- **Return address:** where the worker sends images, such as `http://192.168.1.10:8188`. Enter this as **Host** on the master's card, and always include the port. For HTTPS, use `https://master.example.com:443`.

Distributed saves the host without `http://`, so don't worry when that prefix disappears. Version 1.8.1 and earlier drop `https://` too, and then treat a custom address without `:443` as `http://` on the master's own port.

Only the master needs these settings. On the worker, you only add an approval.

Don't use `localhost`, `0.0.0.0` or a Docker-only address such as `172.17.0.2` for another computer.

**Test both directions before approving anything.** Run each command on the machine shown:

```bash
# On the master
curl -sS -m 5 http://192.168.1.20:8188/distributed/system_info

# On the worker
curl -sS -m 5 http://192.168.1.10:8188/distributed/system_info
```

Each should return `"status": "success"`, and `hostname` should be the **other** machine's. Opening the page in a browser on your own computer doesn't test this connection.

If it fails, check that ComfyUI is listening on the private address, then check the firewall. Allow only the other machine, not everyone. Cloud addresses must also work without a browser login page or redirect.

## Approve it

Saving a worker doesn't approve it. Approvals live in `workers.json` on each ComfyUI computer:

- Default location: `~/.config/comfyui-distributed/workers.json`, for the account that runs ComfyUI. In Docker, that's the account inside the container, so keep the file on a mount.
- If ComfyUI was started with `COMFYUI_DISTRIBUTED_POLICY` set, use that file instead. Check its start script, service or container settings.

`callbacks` lists the **master's** return address on both computers. Never put the worker's address there.

1. Save the worker in the panel first. Then read `worker_policy.example` from `GET <master>/distributed/config`. It's a suggestion built from the saved settings, so check every address against the real machines. It doesn't add a new return address to `callbacks` for you.
2. Remove workers the user doesn't want. Keep any existing approvals they still need.
3. For a remote or cloud worker, add the return address to `callbacks` in **both** files. The worker may not have a file yet, so create one.
4. Show the user the final JSON for each computer and wait for a yes.
5. Save it. On Linux and macOS, run `chmod 600` on the file. It must be a real file, not a symlink, and outside the ComfyUI folders.
6. Click **Refresh permissions** in the master's panel, or read `/distributed/config` again on both computers. Neither needs a restart.

Example for one remote worker. Replace the ID and addresses:

**On the master**

```json
{
  "version": 1,
  "workers": [
    {"id": "worker-id-from-config", "type": "remote", "origin": "http://192.168.1.20:8188"}
  ],
  "callbacks": ["http://192.168.1.10:8188"],
  "allow_tunnel": false
}
```

**On the worker**

```json
{
  "version": 1,
  "callbacks": ["http://192.168.1.10:8188"]
}
```

`worker_policy.error` should now be `null` on both computers, and the master should show the worker as `ready`. If it shows `off`, switch it on. Changing an address, port or GPU later means approving it again. All the rules are in `docs/worker-permissions.md`.

## Without the panel

Use the master's HTTP API, which the panel uses too. Don't edit `gpu_config.json` while ComfyUI is running.

Every `POST` needs a token. Read `token` from `GET <master>/distributed/request-token`, sent with the header `X-Distributed-Request: 1`. Then send it as the header `X-Distributed-Token`. It changes when ComfyUI restarts.

| To | Send |
| --- | --- |
| Set the return address | `POST /distributed/config/update_master` with `{"host": "http://192.168.1.10:8188"}` |
| Add a worker | `POST /distributed/config/update_worker` with the JSON below |
| Switch a worker on | `POST /distributed/config/update_worker` with `{"worker_id": "studio-pc", "enabled": true}` |
| Start a local worker | `POST /distributed/launch_worker` with `{"worker_id": "gpu-1"}` |

For a new worker, choose a unique ID:

```json
{"worker_id": "studio-pc", "name": "Studio PC", "type": "remote", "host": "192.168.1.20", "port": 8188, "cuda_device": null, "enabled": false}
```

For a local worker, use `"type": "local"`, leave out `host` and set `cuda_device` to its GPU number. All the other fields are required for a new worker, including `cuda_device`.

## Test the worker

This test doesn't need a model. It makes one small image on the master and one on the worker, so it separates connection problems from model problems.

1. Pick one worker and get its ID from `/distributed/config`. Note the newest job in `GET <worker>/history`, if there is one.
2. Get a token from `GET <master>/distributed/request-token`, with the header `X-Distributed-Request: 1`. It's in the `token` field.
3. Send this to `POST <master>/distributed/queue` with the header `X-Distributed-Token: <token>`. Use the real worker ID.

   ```json
   {
     "client_id": "worker-test",
     "enabled_worker_ids": ["worker-id-from-config"],
     "delegate_master": false,
     "prompt": {
       "1": {"class_type": "EmptyImage", "inputs": {"width": 64, "height": 64, "batch_size": 1, "color": 3368652}},
       "2": {"class_type": "DistributedCollector", "inputs": {"images": ["1", 0], "load_balance": false}},
       "3": {"class_type": "PreviewImage", "inputs": {"images": ["2", 0]}}
     }
   }
   ```

4. Wait for the returned `prompt_id` to appear in `GET <master>/history/<prompt_id>`. If the worker fails, this can take as long as the **Worker Timeout** setting, 60 seconds by default.

**It passes only if both are true:**

- node `3` has **two images** in the master's history
- the worker's `/history` has a **new** job with `status.status_str` set to `success`. Its `outputs` are normally empty.

One image means the worker's result didn't arrive, even if the master says `success`. Go to [diagnose](diagnose.md).

Test each worker on its own, then all of them together. Expect one image from the master plus one from each worker.

## Then try a real workflow

Open `workflows/distributed-txt2img.json`. Choose a checkpoint that both machines have under the same name, leave `load_balance` off and queue it once. Again, look for one image per GPU.

To adapt the user's own workflow:

- connect **Distributed Seed** to the sampler's seed. Without it, every GPU can make the same image.
- put **Distributed Collector** after VAE Decode
