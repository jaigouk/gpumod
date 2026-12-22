# pi provider shape (host-local config, sanitised — gpumod-38l2.2)

`~/.pi/agent/models.json` gained ONE provider entry; the existing
`llama-server` and `openrouter` entries and the LAN llama-swap provider entry
are untouched (byte-equal).

```jsonc
"smolswarm-llamaswap": {
  "baseUrl": "http://127.0.0.1:7140/v1",   // loopback llama-swap router
  "api": "openai-completions",
  "apiKey": "none",                        // ruling L1: trusted LAN, no keys
  "compat": { "supportsDeveloperRole": false, "supportsReasoningEffort": false },
  "models": [{
    "id": "smolswarm-9b-q8-4x131072-kv4",   // routes by preset id via llama-swap
    "name": "SmolSwarm-9B (4-agent swarm, opt-in member, gpumod-38l2.2)",
    "input": ["text"],
    "contextWindow": 131072,                 // per-slot ctx (the fixed partition)
    "maxTokens": 32768,
    "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
    "reasoning": false                       // thinking off (PREREG)
  }]
}
```

Shape mirrors the existing LAN llama-swap provider entry (models is a LIST of
model objects with `id`/`contextWindow`/`maxTokens`, `api` names the wire
protocol). The swarm member is reachable only while it is the resident
llama-swap member: the first request to this provider makes the router evict
the preloaded gemma member and start the swarm unit (~60–90 s cold start).
