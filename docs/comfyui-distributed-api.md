# ComfyUI-Distributed API (Experimental)

This document describes the **public HTTP API** added to ComfyUI-Distributed to allow queueing *distributed* workflows from external tools (scripts, services, CI jobs, render farms, etc.) without using the ComfyUI web UI.

## Demo

- Video walkthrough: https://youtu.be/yiQlPd0MzLk

## Examples Repository

- Examples repo: https://github.com/umanets/ComfyUI-Distributed-API-examples.git

---

## Overview

### What this adds

- `POST /distributed/queue` — queues a workflow using the same distributed orchestration rules as the UI:
  - Detects distributed nodes in the prompt (`DistributedCollector`, `UltimateSDUpscaleDistributed`).
  - Resolves enabled/selected workers.
  - Probes and dispatches workers through `/distributed/worker_ws` by default.
  - If `settings.websocket_orchestration=false`, probes with `GET /prompt` and dispatches with `POST /prompt` instead.
  - Queues the master workflow in ComfyUI’s prompt queue.
  - If any `DistributedCollector` has `load_balance=true`, runs the prompt on one free participant. When every participant is busy, the prompt waits in the master queue (under the returned `prompt_id`) and is handed to whichever worker frees up first, or taken by the master when it participates. When a participating master hands a run to a worker, the master's collect-only prompt is queued only once the worker's result arrives, so the master GPU keeps running other queued prompts meanwhile; until then the `prompt_id` is not in `/queue` or `/history`. Prompts with `UltimateSDUpscaleDistributed` nodes or serverless workers keep the queue-depth selection instead.

If a load-balanced worker submission loses its acknowledgement, the master holds the run until a result arrives or that job is found in the worker's queue/history. Missing history—even on repeated checks—does not prove rejection: history may have been truncated, cleared, or lost on restart. Such a run is **not automatically retried or dropped** and may remain on hold indefinitely; the master logs this condition. Check the worker's actual execution/output before manually submitting a replacement, which could otherwise duplicate completed work.

### What it does *not* add

- Authentication/authorization.
- A separate “job status” API for distributed results (you still use ComfyUI’s normal prompt history / websocket flow, and the existing `/distributed/queue_status/{job_id}` behavior for collector queues).

---

## Request protection

The panel handles this automatically. Upgrade the master and all direct workers together, restart them and hard-refresh open ComfyUI tabs. Existing workflows and [worker approvals](worker-permissions.md) need no new fields. Runpod Serverless endpoints do not need this handshake.

**Scripts and integrations:**

1. Send `GET /distributed/request-token` with `X-Distributed-Request: 1` to the ComfyUI instance you will call. Read `token` from the JSON response.
2. Send `X-Distributed-Token: <token>` on every Distributed write (including queue, control, callbacks and deletes) and on the `/distributed/worker_ws` handshake. The same rules apply under `/api/distributed/`. Ordinary GETs and core ComfyUI requests such as `/prompt` do not need the token.
3. Keep the token in memory only, scoped to that instance. Never put it in a URL, workflow or log, follow redirects with it, or forward it to a provider. A restart changes the token. Only a `403` with `X-Distributed-Guard: invalid-token` means the guard stopped the request before the handler ran. In that case, fetch a new token and try once more. Don't replay jobs after timeouts or other errors.

**This blocks cross-site browser requests, not untrusted clients.** Anyone who can directly access ComfyUI can fetch the token. Keep ComfyUI private or put authentication in front of it. Serve the panel and API from the same origin. A reverse proxy must preserve the public `Host` (including any non-default port), browser origin headers and the `X-Distributed-*` headers. Don't cache the token response.

## Endpoint: `POST /distributed/queue`

Queue a workflow for distributed execution.

### URL

- `http://<master-host>:<master-port>/distributed/queue`

### Headers

- `Content-Type: application/json`
- `X-Distributed-Token: <token>` from the [master](#request-protection)

### Request Body

```json
{
  "prompt": { "<node_id>": { "class_type": "...", "inputs": { } } },
  "workflow": { },
  "client_id": "external-client",
  "delegate_master": false,
  "enabled_worker_ids": ["1", "2"],
  "workers": ["1", "2"],
  "auto_prepare": true,
  "trace_execution_id": "exec_1700000000_ab12cd"
}
```

#### Fields

- `prompt` (required unless `workflow.prompt` is present, object)
  - A complete ComfyUI API-format prompt graph, using the same shape as `POST /prompt`.
  - This is not the normal visual workflow export from the ComfyUI editor.
- `workflow` (optional, object)
  - Workflow metadata that ComfyUI normally stores in `extra_pnginfo.workflow`.
  - If you don’t care about UI metadata, you can omit it.
- `client_id` (required, string)
  - Passed through as `extra_data.client_id` (useful if you consume ComfyUI websocket events).
- `delegate_master` (optional, boolean)
  - If `true`, attempts “workers-only” execution for workflows based on `DistributedCollector`.
  - Current limitation: delegate-only mode **does not support** `UltimateSDUpscaleDistributed` and will fall back to running the full prompt on master.
- `enabled_worker_ids` (required, array of strings)
  - Pass an explicit list or the legacy `workers` alias. `[]` means no workers. Unknown or unapproved IDs and explicitly disabled Serverless pools reject the whole selection at admission, including mixed requests. Approved direct workers can still be selected explicitly when off. Implicit selection where supported only uses approved enabled entries.
- `workers` (optional, array of strings or objects with `id`)
  - Transitional alias for `enabled_worker_ids` used by older clients.
- `auto_prepare` (optional, boolean)
  - Kept for wire compatibility.
  - Backend orchestration always runs with auto-prepare semantics.
  - If top-level `prompt` is omitted, backend will attempt `workflow.prompt`.
- `trace_execution_id` (optional, string)
  - Passed through to orchestration logs.
  - Server log lines include the marker as `[exec:<trace_execution_id>]`.

##### How to get `enabled_worker_ids`

Worker IDs come from the plugin config (`GET /distributed/config`) under `workers[].id`. Match them to `worker_policy.workers[]` by ID to inspect `approved`, `target`, `state` and `can_launch`. These are read-only decisions, not permission tokens. The [host policy](worker-permissions.md) is checked again on protected actions. A settings save or a client-supplied URL cannot authorise a recipient. Refresh after settings changes; do not retry a rejected mixed request locally without checking the selection.

Turning off a paid pool stops new submissions, including deferred items. It does not cancel submitted work. Inspect job status before retrying uncertain submissions.

Example (bash + `jq`):

```bash
curl -s "http://127.0.0.1:8188/distributed/config" \
  | jq -r '.workers[] | "id=\(.id)\tname=\(.name)\tenabled=\(.enabled)\thost=\(.host)\tport=\(.port)\ttype=\(.type)"'
```

Example (PowerShell):

```powershell
$cfg = Invoke-RestMethod "http://127.0.0.1:8188/distributed/config"
$cfg.workers | Select-Object id,name,enabled,host,port,type | Format-Table -AutoSize
```

### Response Body

```json
{
  "prompt_id": "<uuid>",
  "worker_count": 2,
  "auto_prepare_supported": true
}
```

- `prompt_id` — the master prompt id queued into ComfyUI.
- `worker_count` — number of workers that received a dispatched prompt (only those that passed the health check).

### Status Codes

- `200` — queued.
- `400` — invalid body, workflow or selection.
- `403` — [request protection](#request-protection), missing worker approval or an explicitly disabled Serverless pool. Check the reason before resubmitting.
- `500` — orchestration/dispatch failure (see server logs for details).

---

## Worker requirements (important)

The master must be able to fetch a request token from each direct worker. Workers returning results must be able to fetch a separate token from the approved master callback address. Both sides do this automatically. By default:

- WebSocket probe and dispatch: `<worker-base>/distributed/worker_ws` must accept the connection.

If `settings.websocket_orchestration=false`:

- Health check: `GET <worker-base>/prompt` must return HTTP 200.
- Dispatch: `POST <worker-base>/prompt` must accept the prompt.

Also, for collector-based flows:

- Workers will send results back to the master via `POST /distributed/job_complete` (that route must be reachable from workers).

---

## Endpoint: `POST /distributed/job_complete`

Submit direct-worker image/audio results to the master Collector queue. The route
accepts canonical JSON completions or multipart image chunks, including opt-in
exact floating-point IMAGE transport. Serverless typed results use their separate
bridge/provider contract.

### URL

- `http://<master-host>:<master-port>/distributed/job_complete`

### Headers

- `X-Distributed-Token: <token>` from the [master](#request-protection) for both JSON and multipart requests.

### JSON request body

```json
{
  "job_id": "exec_1234567890_17",
  "worker_id": "worker-1",
  "batch_idx": 0,
  "image": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA...",
  "is_last": false
}
```

### Canonical envelope (required fields)

- `job_id` (string, required)
- `worker_id` (string, required)
- `batch_idx` (integer >= 0, required)
- `image` (string, optional if `audio` is present)
  - PNG payload as either:
    - data URL: `data:image/png;base64,...`
    - raw base64 PNG bytes
- `is_last` (boolean, required)

At least one of `image` or `audio` must be present. Optional `audio` is an object
with `sample_rate` (positive integer), `shape` (`[batch, channels, samples]`),
`dtype: "float32"`, and `data` (base64 waveform bytes). Audio-only completions
still include `batch_idx`; the Collector uses `0` and `is_last: true`.

### Multipart image chunks

Send `multipart/form-data` with a JSON `envelope` field and repeated binary
`media` file fields. The envelope contains `job_id`, `worker_id`, `format`,
`start_index` (nonnegative integer), `count`, `width`, `height`, `is_last`, and
optional canonical `audio`.

- `png`, `jpeg`, `webp`: one `media` part per frame.
- `ffv1`, `h264`, `h265` (experimental), `av1`: one video part per chunk.
- `exact`: one raw tensor part per frame and an envelope `descriptors` list with
  one `tensor-le-v1` IMAGE descriptor per part. Each descriptor shape must be
  `[1, height, width, channels]`; decoding preserves supported float dtype and
  values instead of quantizing to 8-bit.

`legacy_png` uses JSON, not multipart. Exact transport requires support on both
sides and never retries as an 8-bit format when an older master rejects it.
See [result transfer](compressed-result-transfer.md) for format controls,
non-exact compatibility fallbacks and request limits.

### CORS note

Cross-origin browser writes are refused even with permissive CORS. Serve the browser app from the master’s own origin or use an authenticated server-side integration.

---

## Log Endpoints

### `GET /distributed/worker_log/{worker_id}`

Read log files for workers launched locally by the master UI process manager.

- Intended for managed local workers.
- Query param: `lines` (optional, default `1000`).

### `GET /distributed/local_log`

Read this ComfyUI instance's in-memory runtime log buffer.

- Available on any ComfyUI-Distributed instance (master or worker).
- Query param: `lines` (optional, default `300`, max `3000`).

### `GET /distributed/remote_worker_log/{worker_id}`

Proxy endpoint on master that fetches logs from a configured remote/cloud worker's
`/distributed/local_log`.

- Intended for remote/cloud workers in master config.
- Query param: `lines` (optional, default `300`, max `3000`).

---

## Examples

### 1) Minimal `curl` request envelope

Requires `jq`. Read the token into a header through stdin, not a command-line argument.

```bash
base=http://127.0.0.1:8188/distributed
token=$(curl -fsS -H 'X-Distributed-Request: 1' "$base/request-token" | jq -er '.token') &&
  printf 'X-Distributed-Token: %s\n' "$token" |
  curl -fsS -H @- -H 'Content-Type: application/json' --data-binary @payload.json "$base/queue"
```

`payload.json` must contain a complete ComfyUI API-format prompt. The abbreviated envelope below illustrates the request shape but is not directly executable:

```json
{
  "prompt": {
    "<node_id>": {
      "class_type": "<node class>",
      "inputs": {"<required_input>": "<value or connection>"}
    }
  },
  "enabled_worker_ids": [],
  "client_id": "external-client"
}
```

Export or construct a valid API-format prompt with all required node inputs and at least one output node before submitting it.

### 2) Python (`requests`)

```python
import json
from pathlib import Path
import requests

base = "http://127.0.0.1:8188/distributed"
payload = json.loads(Path("payload.json").read_text(encoding="utf-8"))
r = requests.get(f"{base}/request-token", headers={"X-Distributed-Request": "1"},
                 timeout=5, allow_redirects=False)
r.raise_for_status()
token = r.json()["token"]
r = requests.post(f"{base}/queue", headers={"X-Distributed-Token": token},
                  json=payload, timeout=60, allow_redirects=False)
r.raise_for_status()
print(r.json())
```

### 3) JavaScript (`fetch` from the master's origin)

```js
async function queueDistributed(payload) {
  const options = { mode: "same-origin", redirect: "error", cache: "no-store" };
  const reply = await fetch("/distributed/request-token", {
    ...options, headers: { "X-Distributed-Request": "1" },
  });
  if (!reply.ok) throw new Error("Cannot get a Distributed request token");
  const { token } = await reply.json();
  const response = await fetch("/distributed/queue", {
    ...options, method: "POST",
    headers: { "Content-Type": "application/json", "X-Distributed-Token": token },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}
```

---

## Operational notes / gotchas

- If the workflow contains **no distributed nodes**, the endpoint falls back to normal master queueing and returns `worker_count: 0`.
- Worker selection is “best-effort”: offline workers are skipped.
- For public URLs/tunnels: prefer configuring `master.host` with an explicit scheme (`https://...`) to avoid ambiguity.

---

## Changelog (this feature)

- Added `POST /distributed/queue` endpoint.
- Added orchestration module used by the endpoint.