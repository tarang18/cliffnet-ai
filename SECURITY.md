# Security Policy

## Reporting a Vulnerability
If you discover a security issue (especially a sandbox escape inside `src/oracle/worker.py`, path traversal, or unsafe input handling in `cliffnet/api.py`), please open a private security advisory on GitHub at:
https://github.com/tarang18/cliffnet-ai/security/advisories/new

Please do **not** post exploit payloads in public issues before a fix is available.

## Oracle Sandbox Scope
`src/oracle/worker.py` runs target Python functions inside a separate subprocess with a restricted builtins whitelist, minimal environment variables, hard wall-time caps, memory caps, and superlinear early abort. It is designed for **controlled offline benchmarking of trusted/semi-trusted open-source Python code** — not as an OS-level container/VM boundary for hostile untrusted binaries. For untrusted code execution, wrap the CLI/oracle inside Docker, gVisor, or Firecracker.

## Supported Versions
| Version | Status |
|---|---|
| `4.x` (`src/` empirical oracle + predictor) | Supported |
| `2.x` (`cliffnet/` + `CliffLM v1` live studio) | Supported |
| `< 2.0` | Unsupported |
