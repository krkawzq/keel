# Security Policy

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, use GitHub's **Private Vulnerability Reporting** feature on this
repository (Security → Advisories → Report a vulnerability) so maintainers can
investigate and coordinate a fix before public disclosure.

Include as much of the following as possible:

- Affected component (gateway, router, node, transport/RDMA, Engine IPC, Python
  SDK, or `engines/vllm/`).
- Steps to reproduce or a minimal proof of concept.
- Expected impact and any suggested mitigations.

## Operational Security Guidance

- Keep cluster control-plane (`link_listen`), admin (`admin_bind`), and
  dashboard (`webui_bind`) listeners bound to private, trusted networks.
- Do not place external storage, ClickHouse, or OTLP credentials inside worker
  node configurations; only the master requires history/telemetry backend
  access.
- Review SSRF and multimodal media fetch settings before enabling remote URL
  fetching on public gateways (see
  [Multimodal Processing](docs/concepts/multimodal-processing.md#input-sources);
  service configuration exposes only fetch size and timeout limits, while
  remote fetchers and loopback/private IP policies are controlled in embedded
  preprocessing configuration).
