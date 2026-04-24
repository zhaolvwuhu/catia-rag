# SfdBridge (.NET 8 reference)

Minimal **Windows**-buildable HTTP service that mirrors the Python bridge (`python -m catia_rag.sfd.bridge_server`) routes:

- `GET /health`
- `POST /context` — body = ExportGridIndex JSON
- `POST /execute` — body = `{ "steps": [ { "op", "args" }, ... ] }`

Optional env:

- `SFD_BRIDGE_BIND` (default `127.0.0.1`)
- `SFD_BRIDGE_PORT` (default `8765`)
- `SFD_BRIDGE_TOKEN` — if set, require header `X-SFD-Token`

```bash
cd sfd_bridge_dotnet/SfdBridge
dotnet run
```

Production **in-process CATIA Add-in** should embed the same contract; this project is a standalone stub for Windows teams without Python.
