# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` | ✅ Actively supported |

## Reporting a Vulnerability

WarpFabric is written in memory-safe Rust specifically to eliminate classes of memory-corruption CVEs (use-after-free, buffer overflows, malformed checkpoint exploits) found in legacy C/C++ AI runtimes.

If you discover a security vulnerability (for example, a malformed `.safetensors` DoS/bounds bypass, path traversal in NVMe KV spillover, or unsafe FFI issue):

1. **Do NOT open a public GitHub issue.**
2. Report it privately via GitHub Security Advisories (`Security -> Advisories -> Report a vulnerability`) or via [https://www.rahulchaube1.com/contact](https://www.rahulchaube1.com/contact).
3. Include a minimal reproducer and affected version. We aim to acknowledge reports within 48 hours and ship fixes promptly.
