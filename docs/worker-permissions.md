# Approve workers on the host (1.8)

**Saving a worker is not approval.** You can run the master alone without a permission file. New and upgraded installations show discovered and saved workers but do not automatically trust them. A panel user can operate approved capabilities, including switching an approved paid pool back on. This is not user authentication or a spending cap. Restrict access to ComfyUI and its files.

1. Before upgrading, drain work and securely back up `gpu_config.json`, the credential store and job records outside the extension. Upgrade both ends and reload old browser tabs. Keep existing IDs, workflows, names and keys. Save any new worker settings in the panel.
2. Open **Review worker permissions**. Compare every ID and destination with the actual machines; someone with panel access may have edited them. The read-only JSON is a proposal, not a trusted backup. New entries can request `launch: true` or `paid: true`. Remove unwanted entries and set capabilities you do not intend to allow to `false`. Review `allow_lan`, `callbacks` and `allow_tunnel` separately. Do not add passwords or API keys. See the [example for headless setup](worker-policy.example.json); replace sample values, don't install them as-is.
3. On the ComfyUI host, save the reviewed JSON as `~/.config/comfyui-distributed/workers.json` for the account running ComfyUI. Alternatively set `COMFYUI_DISTRIBUTED_POLICY` to its absolute path before starting ComfyUI. Use a regular, non-symlink file in an owner-controlled directory, outside the extension and ComfyUI's user, input, output and temp folders. On POSIX use `chmod 600` and a private directory; the file must belong to the service account or root and not be group/world writable. On Windows restrict write access with filesystem permissions.
4. Click **Refresh permissions**. A matching enabled worker shows **Ready**; a matching disabled one shows **Off**. **Needs approval** means the grant is missing, mismatched or insufficient. **Settings need review** means correct the worker settings first. Rename without reapproval; changing an origin, GPU, port, LAN exposure or endpoint needs a matching grant. Use the installed file to revoke access. Missing or invalid policy blocks new protected actions, not master-only work. A previous page cannot grant permission.

## Upgrading local workers

Extra Args is replaced by **Allow LAN access** (off by default), VRAM mode (`default`, `lowvram`, `normalvram`, `highvram`, `novram`) and a switch for disabling smart memory. Normal VRAM uses ComfyUI’s default on versions that have removed `--normalvram`. Older versions that recognise the option still receive it. Recognised legacy flags such as `--listen` are previewed, not forwarded as arbitrary command text. Check network exposure before approving. Keep a copy of unsupported or conflicting options before saving. If custom flags are essential, start ComfyUI yourself and approve the destination without granting managed launch (`launch: false` for a local profile). Keep custom process options outside Distributed.

## Returning results

A managed local child receives the master's loopback origin. For an independently started worker, allow the exact master origin in the worker's `callbacks`, for example `{"version":1,"callbacks":["http://master.lan:8188"]}`. Use the master's actual reachable address. For LAN and external tunnels, also approve that origin in `callbacks` on the master. Use scheme, hostname and non-default port only, not a path or wildcard. On the master approve each direct worker's exact origin separately. A replaced Pod or rotated external address needs a fresh review.

## Public tunnels

The optional managed button requires `allow_tunnel: true` on the master and exposes the local ComfyUI service at a public URL. A tunnel alone is not access control. Protect the service before enabling this. Only the running managed tunnel's current URL can be issued automatically; approve that return origin on the Pod and update it on rotation. Remove obsolete callback grants. Externally managed tunnels use the explicit callback procedure; Serverless needs no tunnel. Set `CLOUDFLARED_PATH` to an absolute, executable, non-symlink file you installed and trust, or use the managed, SHA-256-checked release `2026.12.2` on Linux amd64/arm64 or Windows amd64. Other platforms, including macOS, need manual installation. On a failed integrity check, do not use the rejected binary. No PATH or latest-release fallback.

## Recovery

Correct the policy or restore the last reviewed version, then refresh. For a downgrade, drain jobs, stop tunnels and workers, preserve the current ledger and credentials, and restore compatible code and backed-up settings together on an isolated host. Never overwrite newer job records with a snapshot or automatically resubmit unfinished paid work. Older versions do not enforce the 1.8 policy.

[Back to the worker setup guide](worker-setup-guides.md)
