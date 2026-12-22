## 0.0.45
*INCOMPLETE*

## 0.0.44
+ Added `--verbose` flag (`MUNA_SERVER_VERBOSE`) for logging detailed predictor loading and sidecar timings.
+ Added logging for model preparation and load timings, and for prediction streams that end early.
+ Upgraded `muna` to 0.0.45, which downloads sidecar predictors when caching models to the disk.
+ Upgraded `corby` to 0.0.2.

## 0.0.43
+ Minor improvements.

## 0.0.42
+ Added support for `extra_body` arguments in OpenAI and Anthropic endpoint handlers.
+ Upgraded `muna` to 0.0.44.

## 0.0.41
+ Improved resource download speeds when caching new models to the disk.
+ Upgraded `muna` to 0.0.43.

## 0.0.40
+ Upgraded `muna` to 0.0.42.

## 0.0.39
+ Added CUDA runtime startup validation, reporting fatal GPU initialization failures to the control plane before exiting.
+ Fixed inflated VRAM accounting when models initialize concurrently on overlapping GPUs.
+ Prioritized resource downloads for pending inference requests, including models still being prepared for disk residency.
+ Improved ranged resource downloads with bounded timeouts, retries for transient failures, and resource change detection.

## 0.0.38
+ Fixed cold start telemetry events not being reported for models that cold start very quickly.
+ Disabled OpenAI and Anthropic inference endpoints when running in standalone mode.

## 0.0.37
+ Added resumable, priority-scheduled resource downloads for faster cold starts.

## 0.0.36
+ Minor updates.

## 0.0.35
+ Improved resource accounting when establishing disk residency for models.

## 0.0.34
+ Upgraded `muna` to 0.0.41.

## 0.0.33
+ Added support for deploying new revisions of a given compiled model in managed mode.
+ Upgraded `muna` to 0.0.40.

## 0.0.32
+ Minor updates.

## 0.0.31
+ Upgraded `muna` to 0.0.39.

## 0.0.30
+ Upgraded `muna` to 0.0.38.

## 0.0.29
+ Added crash reporting.
+ Updated `/v1/images/edits` to accept JSON payload.

## 0.0.28
+ Added `/v1/images/edits` OpenAI-compatible image editing endpoint.
+ Upgraded `muna` to 0.0.37.

## 0.0.27
+ Minor improvements.

## 0.0.26
+ Upgraded `muna` to 0.0.36.

## 0.0.25
+ Minor improvements.

## 0.0.24
+ Added `/v1/audio/transcriptions` endpoint for OpenAI-compatible transcriptions.
+ Upgraded `muna` to 0.0.35.

## 0.0.23
+ Added `compute_architecture` to heartbeat node status, so the control plane can discover which models have implementations for the node's GPUs.
+ Added `devices` to heartbeat goal descriptors: the node loads the model's engine on the given GPUs, and reloads it when the assignment changes.
+ Added `policy` to heartbeat goal descriptors, the per-model inputs to the local lease-weight solver.
+ Added `device_ids` and `build` to heartbeat model status.
+ Updated device-lease weights to be solved locally every second from live lease demand and each model's policy. Models without a policy are weighted equally.
+ Updated the load-time VRAM measurement to cover only the model's assigned GPUs.
+ Upgraded `muna` to 0.0.34.

## 0.0.22
+ Added support for Anthropic `image` blocks in `/v1/messages`, with `base64` or `url` sources.
+ Updated the request body limit from 2 MB to 64 MB to accommodate base64-encoded images.
+ Updated oversized request bodies to return `413` with a `request_too_large` error in the OpenAI or Anthropic envelope, instead of `400`.
+ Updated `/v1/chat/completions` and `/v1/messages` to fetch remote images on the server and pass them to the model inline.
+ Upgraded `muna` to 0.0.29.

## 0.0.21
+ Fixed `/v1/messages` (Anthropic client) returning `400` when a request replays `thinking` blocks from a prior response.
+ Updated `/v1/messages` to return a descriptive `400` for unsupported `image`, `document`, and unrecognized content blocks.
+ Upgraded `muna` to 0.0.28.

## 0.0.20
+ Added `max_input_tokens`, `max_tokens`, and `capabilities` to `/v1/models` rows, derived from the predictor signature, satisfying the Anthropic API shape.
+ Added `GET /v1/models/{tag}` for retrieving a single model.
+ Upgraded `muna` to 0.0.27.

## 0.0.19
+ Added support for `thinking` and `output_config.effort` in `/v1/messages` (Anthropic client).
+ Added support for `temperature`, `top_p`, `seed`, and `reasoning_effort` in `/v1/chat/completions` (OpenAI client).
+ Upgraded `muna` to 0.0.26.

## 0.0.18
+ Upgraded `muna` to 0.0.25.

## 0.0.17
+ Process-tier model downloads now run ahead of disk-tier prefetch, so a model the control plane wants loaded is ready sooner on nodes with slow disks.
+ Resource downloads are published as soon as they are in memory instead of waiting for the disk to absorb them allowing for faster model cold starts.
+ Upgraded `muna` to 0.0.24.

## 0.0.16
+ Upgraded `muna` to 0.0.23.

## 0.0.15
+ Updated streaming chat completions and messages endpoints to propagate input errors with `400` status code.
+ Upgraded `muna` to 0.0.22.

## 0.0.14
+ Fixed a sporadic segmentation fault when two requests to a static or dynamically batched model overlapped.

## 0.0.13
+ Added `platform` module including driver initialization on load.
+ Upgraded `muna` to 0.0.21.

## 0.0.12
+ Minor telemetry updates.

## 0.0.11
+ Upgraded `muna` to 0.0.19.

## 0.0.10
+ Added support for tool calling in OpenAI-compatible chat completions.
+ Added support for tool calling in Anthropic-compatible messages.
+ Added support for OpenAI content parts in chat completion messages.
+ Upgraded `muna` to 0.0.18.

## 0.0.9
+ Added CORS support so browser-based clients (e.g. OpenWebUI direct connections) can call the server.
+ Added `H200` and `B200` GPU families to node status metrics.
+ Updated malformed JSON request bodies to return `400` with an OpenAI-style error envelope (Anthropic-style on `/v1/messages`) instead of axum's plain-text `422`.
+ Fixed a file-descriptor leak in the KV event relay when an LLM engine's KV event publishing endpoint is unbound.

## 0.0.8
+ Minor updates.

## 0.0.7
+ Added support for Anthropic-compatible messages at `/v1/messages`.
+ Upgraded `muna` to 0.0.17.

## 0.0.6
+ Removed the `preload` subcommand. Pin models with `--models` to load them eagerly at boot instead.
+ Removed the `serve` subcommand. Serving is now the sole top-level command: `muna-server [flags]`.

## 0.0.5
+ Added `reasoning_content` passthrough for reasoning models in OpenAI-compatible chat completions.
+ Added download progress reporting for model resources.
+ Fixed parallel-safe resource downloads: concurrent model loads sharing a resource file no longer race.
+ Updated requests for a model that is still loading to return `429` with `Retry-After` instead of `503`.
+ Updated requests for models not in the `--models` allowlist to return `404` with OpenAI's `model_not_found` error shape.
+ Updated model loading to begin eagerly at boot for models pinned via `--models`.
+ Renamed server environment variables to the `MUNA_SERVER_` prefix (e.g. `MUNA_SERVER_MODELS`, `MUNA_SERVER_ID`, `MUNA_SERVER_TOKEN`).
+ Upgraded `muna` to 0.0.16.

## 0.0.4
+ Added `--models` CLI option to eagerly load and restrict the models that can be served.

## 0.0.3
+ Added support for OpenAI-compatible image generation at `/v1/images/generations`.
+ Added support for KV-aware routed compiled models.
+ Added support for invoking compiled models that use continuous, static, and dynamic batching.
+ Fixed model inference being synchronized across all requests (#2).

## 0.0.2
+ Upgraded `muna` to 0.0.12.

## 0.0.1
+ First pre-release.
