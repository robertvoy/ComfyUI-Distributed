# Diagnose a worker

Find the first step that fails. Fix that one thing, then run the [worker test](connect-workers.md#test-the-worker) again. Everything in the first two sections is read-only.

## Collect

From the **master's** computer:

| Request | What it tells you |
| --- | --- |
| `GET <master>/distributed/config` | Saved workers, the master's return address (`master.host`), and approval under `worker_policy` |
| `GET <worker>/distributed/config` | Under `worker_policy`, whether the worker has a valid approval file, and its approved `callbacks` in `example` |
| `GET <worker>/prompt` | ComfyUI is running and reachable |
| `GET <worker>/distributed/system_info` | Distributed is loaded there. Also shows the computer's `hostname`. |
| `GET <worker>/history` | Whether the worker got the job, and any error. The job's own inputs show the `master_url` it was told to use. |

From the **worker's** computer, request `<master.host>/distributed/system_info`. Most missing images come from this direction. You need access to that computer, or the user can run it and paste the result.

Logs, requested from the master:

- Local worker started from the panel: `/distributed/worker_log/<worker-id>`. The file is in `<ComfyUI>/logs/workers/`.
- Remote or cloud worker: `/distributed/remote_worker_log/<worker-id>`
- The master itself: `/distributed/local_log`

If those don't help, read the log or terminal where that ComfyUI was started.

Search the logs for `Distributed`, `Failed to send`, `approval` and `Traceback`. You can ignore warnings about routes without the `/api` prefix.

## Find the first failure

1. **Is the return address right?** For a remote or cloud worker, `master.host` must be the **master's** address and port, as seen from the worker. It's saved without `http://`, and version 1.8.1 or earlier drops `https://` too. A wrong address can still be approved and show `ready`.
2. **Is it approved?** Look at `worker_policy` for this worker on the master.
   - `needs_approval`: its address, port, GPU or ID doesn't match `workers.json`. Changing any of them means approving it again.
   - `review`: its settings are invalid. Old **Extra Args** are a common cause.
   - `off`: it's approved but switched off.
   - `worker_policy.error` has text: the file is missing, invalid, in the wrong place or has unsafe permissions.
   - For a remote or cloud worker, check `worker_policy` on the **worker** too. Its `callbacks` must include the master's return address.
3. **Can the master reach it?** If `/prompt` fails, check that ComfyUI is running, then the port, listening address and firewall.
4. **Is Distributed loaded there?** If `/prompt` works but `/distributed/system_info` gives `404`, it isn't installed or failed to load. This worker can still look **online**.
5. **Is it a different instance?** If the worker's address leads to the master itself, the master was added as its own worker. The same `hostname` is fine for a separate ComfyUI process with its own port and GPU.
6. **Did it get the job?** Look for a new entry in the worker's `/history`. If there isn't one, read the reply from `/distributed/queue` and the master's log.
7. **Did it finish?** Read `status` in the worker's history, including `exception_message`. An error on `DistributedCollector` usually means the image was made but couldn't be sent back: the return address is wrong, unreachable or not approved. An error on another node points to the workflow, a model or a custom node.

## Match the message

| Message or symptom | Likely cause | What to do |
| --- | --- | --- |
| `Worker … needs owner approval in workers.json` | The master's file doesn't match this worker | Compare the worker with its entry, then [approve it](connect-workers.md#approve-it) |
| `Master return address needs owner approval in workers.json callbacks` | The return address is missing from `callbacks`. If it's in the **worker's** log, the worker's file is missing it. | [Add the exact address](connect-workers.md#approve-it) on that computer. Create the file if there isn't one. |
| `Distributed request token unavailable` | The other computer has an old version, doesn't have Distributed, or has a proxy blocking it | Check `/distributed/system_info` and versions on both |
| `Node '…' not found` | That custom node isn't on the worker | Install the same version there |
| `Value not in list` | The model isn't on the worker, or has a different name or folder | Match the file name and subfolder |
| `Failed to send …` with `Cannot connect to host` | The worker can't reach the return address | Test it from the worker. Look for `localhost` or a Docker-only address. |
| `404` from `/distributed/job_complete` | The address leads to the wrong ComfyUI, **or** the master's job had already ended | Compare the address in the error with the real master. If it's wrong, correct the master's **Host** and `callbacks` in both files. If it's right, look for a timeout, cancellation or restart on the master. |
| `403` from `/distributed/job_complete` | A proxy login or changed headers, or versions that don't match | Check the proxy and both versions |
| `Could not find main.py` | Distributed can't find ComfyUI's code, often in Docker | Set `COMFYUI_ROOT` to the folder containing `main.py`, then restart the master |
| `Worker port … is already in use` | Another program has that port | Choose a free port, then approve the change |
| CUDA or out-of-memory error | Wrong GPU number, a GPU shared with the master, or a model too big for that card | Run the same workflow directly on the worker. Distributed can't combine GPU memory. |
| `Heartbeat timeout` in the master's log | The worker stopped, or failed to send its result | Read the worker's log. Raise **Worker Timeout** only if the worker is healthy and just slow. |
| Every image is the same | **Distributed Seed** isn't connected to the sampler | Connect it |
| Only one GPU works per run | `load_balance` is on, which sends each run to one GPU | Turn it off to use every GPU for each run |
| It works, but one image isn't faster | That's expected | Explain what Distributed does and doesn't speed up |

If nothing matches, run the worker test, which needs no model. If it passes, the connection is fine and the problem is in the workflow, models or custom nodes. Run the workflow directly on the worker to see the error.

## Fix and prove it

1. Tell the user the cause, the evidence and the smallest fix.
2. Get approval where [SKILL.md](../SKILL.md#ask-first) says to.
3. Make the change, then run the worker test again.

Don't reinstall, delete `gpu_config.json`, replace all approvals or open the firewall to everyone as a first attempt. Those can remove working settings or expose the machine, and they hide the cause.

## Report a bug

If the setup is right and the test still fails, search the [existing issues](https://github.com/robertvoy/ComfyUI-Distributed/issues?q=is%3Aissue), then draft a report with:

- ComfyUI and Distributed versions on every machine, operating systems and worker type
- the smallest workflow that fails
- the matching part of both logs, and the result of the worker test

Remove keys, public addresses, user names and private paths. Let the user review it before posting.
