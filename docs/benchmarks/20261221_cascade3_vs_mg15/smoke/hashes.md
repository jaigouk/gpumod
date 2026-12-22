# Model file hashes — cascade3-30b-iq4nl (gpumod-fbx6)

Pinned HuggingFace revision: `9ef754b41df550f6d2c766ad7388b62e4aa642f4`
(`PatriotOSS/Patriot-Nemotron-Cascade-3-30B-A3B-GGUF`, main @ 2026-12-21).
The sha256 below is both the HF LFS object hash and the local
`sha256sum` of the downloaded file; verified against the repo's
`SHA256SUMS.txt` before use (download dir: `~/bin/models/Cascade-3-30B-A3B/`).
File size: 18898099456 bytes (17.60 GiB) — matches the HF listing exactly.

Checksum (strict `sha256sum -c` format; the verify runs in the download dir,
where the file lives — the smoke dir intentionally holds no 17.6 GiB copy):

```
e83d1ba0665345735c4c39b1c863eca24d244080999f920a783cc7fb3c47926f  Patriot-Nemotron-Cascade-3-30B-A3B-IQ4_NL.gguf
```

Verification command (passes: `OK`):

```
cd ~/bin/models/Cascade-3-30B-A3B && sha256sum -c <(grep IQ4_NL SHA256SUMS.txt)
```
