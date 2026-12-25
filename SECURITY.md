# Security policy

## Trust model

Extensa is a **single-user, local inference server**. By default `extensa serve` binds `127.0.0.1:8087` and has no authentication, on the assumption that the person who started it is the only one using it. Anyone who can run code as that user, or reach that address, is trusted.

Extensa does not isolate requests from one another. Prompts share one engine, its prefix cache and its on-disk caches, so a request can be slowed down by others, and cached prefixes can affect timing. Do not serve mutually untrusting users from one instance.

Model directories, LoRA adapters and DFlash drafters are loaded as trusted input. Only load weights you trust.

## Network exposure

- **Loopback (default).** An unauthenticated server bound to a `127.x` address accepts requests without a `Host` header for compatibility with raw HTTP clients. When present, `Host` must occur exactly once and name `127.0.0.1` or `localhost` with an optional port. Duplicate or disallowed values get `403 Forbidden` on every route. This blocks DNS-rebinding attacks, in which a web page in your browser points its own domain name at `127.0.0.1` to reach the server.
- **Non-loopback binds** (`--host 0.0.0.0` or a LAN address) need `--api-key-file PATH`. Without it, anyone who can reach the address can use the API. `serve` prints a warning in that case but still starts; treat that as a misconfiguration.
- **API keys.** The key file holds one key per line; blank lines and lines starting with `#` are skipped. Keys are compared in constant time against `Authorization: Bearer <key>` or `x-api-key: <key>`. Authentication applies to every route except `GET /health`, `GET /` and CORS `OPTIONS` preflight, and is checked right after the headers are read, before any request body is accepted. On POSIX, `serve` warns if the key file is readable by group or others; keep it `chmod 600`.
- **CORS** is off unless `--cors-origin ORIGIN` is given. Set it only to an origin you trust.
- Extensa speaks plain HTTP. For access beyond your machine, put it behind a TLS-terminating reverse proxy or a private network such as a VPN, and still use `--api-key-file`.

## Files on disk

On POSIX systems:

- Cache directories Extensa creates (the disk prefix cache, the KV spill directory, the NPU vision cache) are set to `0700`. Directories you already created keep their permissions.
- Cache, spill and lock files are created `0600`, with `O_NOFOLLOW` where a path could be swapped for a symlink. Writes go to a temporary file that is then renamed into place.
- `extensa setup --apply` writes agent configuration files atomically with mode `0600`, and refuses to overwrite conflicting existing entries unless `--force` is given.

The prefix cache and KV spill files hold token data derived from your prompts. Delete the cache directory (by default under `$XDG_CACHE_HOME/extensa/`, else `~/.cache/extensa/`) to remove it.

On Windows these permission bits do not apply; the files inherit the ACLs of the user's profile directory.

## Supported versions

Security fixes go into the latest release. Older releases are not patched.

## Reporting a vulnerability

Report vulnerabilities privately through **GitHub Security Advisories**: on the repository, open **Security → Advisories → Report a vulnerability** ([direct link](https://github.com/dialectmaterial/extensa/security/advisories/new)). Do not open a public issue, PR or discussion for a security problem.

Please include the affected version (`extensa --version`), platform and GPU, the command line or request that triggers the problem, and what an attacker could achieve. The report stays private between you and the maintainers until a fix is released. The advisory is then published, crediting you unless you ask not to be named.

Examples of what we treat as vulnerabilities: authentication bypass, a remote crash or memory corruption from a crafted HTTP request, reading or writing files outside Extensa's own directories, and secrets leaking into logs or caches. A loopback server being usable by other local processes of the same user is expected behaviour under the trust model above.
