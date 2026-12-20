"""Declared shared-port allowance for bench presets (gpumod-jbi3, operator ruling).

EXPLICIT and CENTRAL by operator ruling (2026-12-20): the repo-shared presets
are consumed identically on every host that runs gpumod (each host's active
mode bundle drives its llama-swap router; the routed ``code`` alias is the
only client-facing surface in active use), so there is exactly ONE port-sharing
ruling for all of them — no per-host improvisation. Widening
``SHARED_BENCH_PORTS`` is a deliberate, reviewed act; the negative control in
``test_preset_bench_qwen4_vs_qwen38pi.py`` guards it.

Why sharing is safe: bench runs are serialized on one host at a time and the
declared arms are never co-resident; the shared ports (7127/7128/7129) belong
to dormant bench material — no mode bundle routes them.

A collision with any preset NOT declared here — in particular any production
preset — still fails the uniqueness tests.
"""

from __future__ import annotations

#: Ports intentionally shared between declared, mutually-exclusive bench arms
#: (two different bench epics allocated the same ports; measured 2026-12-20:
#: each port below has exactly these sharers under presets/).
SHARED_BENCH_PORTS: dict[int, frozenset[str]] = {
    # 7127 — qwen4 no-think arm (gpumod-q545 era) vs GSQ bench arm (gpumod-6npq era).
    7127: frozenset({"qwen4-35b-a3b-iq4xs-nothink", "qwen4-35b-a3b-gsq-rco-iq3xxs-bench"}),
    # 7128 — qwen38 pi bench twin (gpumod-q545) vs GSQ bench-ram arm.
    7128: frozenset({"qwen38-27b-pi-q4xl-mtp-nb", "qwen4-35b-a3b-gsq-rco-iq3xxs-bench-ram"}),
    # 7129 — qwen38 base preset vs GSQ bench-moe arm.
    7129: frozenset({"qwen38-27b-iq3xxs", "qwen4-35b-a3b-gsq-rco-iq3xxs-bench-moe"}),
}


def assert_no_unallowed_port_collisions(port: int, preset_id: str, taken: dict[str, int]) -> None:
    """Fail unless every OTHER preset already using *port* is a declared twin.

    *taken* maps preset file stem -> port for all preset files except the one
    owning *preset_id*. Any sharer outside ``SHARED_BENCH_PORTS[port]`` — a
    collision on a port with no declared twins, or an undeclared owner/sharer —
    raises with the offending names, so the uniqueness guards keep catching
    real collisions.
    """
    sharers = sorted(other for other, other_port in taken.items() if other_port == port)
    if not sharers:
        return
    allowed = SHARED_BENCH_PORTS.get(port, frozenset())
    if preset_id not in allowed or not all(s in allowed for s in sharers):
        msg = (
            f"port {port} collision: {preset_id!r} vs {sharers!r}; declared"
            f" shared-twin set for port {port}: {sorted(allowed) or 'NONE'}"
        )
        raise AssertionError(msg)
