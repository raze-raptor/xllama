# Appliance gateway and dashboard

One small service on Citadel (or Bastion) that is the only door to the console. Clients on the LAN or WireGuard talk OpenAI or Ollama to it; it forwards to the console's LAN API and serves a dashboard. Stdlib Python, no dependencies.

What it does:

- **Auth both ways.** Clients need `GATEWAY_TOKEN`. The gateway sends the console its own token (`LocalState\api-token.txt`, see [api-endpoint.md](../docs/api-endpoint.md#access-token-api-tokentxt)). Browsers never see the console token.
- **Bounded queue.** `MAX_INFLIGHT` inference requests run, `MAX_QUEUE` wait, the rest get `503` at once.
- **Fallback.** `/v1/chat/completions`, `/v1/models` and `/v1/embeddings` go to `FALLBACK_API` (llama-server on the Vega56 box) when the console is down or answers `503`. Pull, delete, preferences and training never fall back. The response header `X-Xllama-Backend` says which one answered.
- **Watchdog.** Polls `/health` every `POLL_S`. After `FAIL_THRESHOLD` failures in a row it relaunches the app through Device Portal, at most `MAX_RESTARTS_PER_HOUR` times; past that it only reports.
- **Dashboard** at `/`: console state, health latency graph, chat with TTFT and rate, models, catalogue pull, preferences, gateway events, console log tail, relaunch.
- **Metrics** at `/metrics` (Prometheus text). `/healthz` is the unauthenticated liveness probe.

## Run

```bash
cd appliance
cp gateway.env.example gateway.env && chmod 600 gateway.env   # fill it in
GATEWAY_BIND=10.8.0.1 docker compose up -d --build              # your LAN/WireGuard address
```

Without Docker: `env $(grep -v '^#' gateway.env | xargs) python3 gateway/gateway.py`.

The gateway serves plain HTTP. Bind it to the LAN or WireGuard address, never a public interface, and put it behind the existing TLS reverse proxy if one fronts Citadel.

## Console side

On the console, once it is in Developer Mode and xllama is installed:

1. `source ~/.config/xllama/xbox-env && scripts/appliance-provision-token.sh`. It writes a fresh token to `LocalState\api-token.txt`, turns the API on with `api.flag`, relaunches the app, and saves the token to `~/.config/xllama/api-token` (mode 0600). Put that string in `XBOX_API_TOKEN`.
2. If the app was already running with the API on and did not relaunch, toggle **Settings → LAN API** off and on so the listener reads the token.
3. Check the log line `api: token required (43 characters)`, then `curl http://<console>:11434/v1/models` should give `401` and the gateway dashboard should show **console up**.

## Fallback on the Vega56 box

Any OpenAI-compatible server works. With llama.cpp's Vulkan build on Windows:

```bash
llama-server -m model.gguf -ngl 99 -c 8192 --host 0.0.0.0 --port 8080 --api-key <token> --jinja
```

Set `FALLBACK_API=http://<vega-box>:8080` and `FALLBACK_API_TOKEN=<token>`.

## Tests

`python3 tests/test_appliance_gateway.py` runs the gateway against fake console and fallback servers: auth, forwarding with the console token, fallback, busy fallback, streaming, the bounded queue and the restart bound.

## Rollback

`docker compose down` removes the gateway; nothing on the console depends on it. Deleting `api-token.txt` on the console and toggling the LAN API returns the endpoint to its old unauthenticated behaviour.
