"""Bench window isolation once llama-swap owns LAN :7140 (gpumod-no7z.2, AC5).

``gpumod mode switch blank`` is no longer isolation by itself: llama-swap restarts a
member on the next LAN request. A GPU window must block llama-swap and both members,
stop llama-swap before blank, and restore it in the trap. Static checks on the script
text; the script itself needs the GPU host.
"""

from __future__ import annotations

import re
from pathlib import Path

_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "benchmarks"
    / "20261212_swift_parallel2"
    / "run_window.sh"
)


def _text() -> str:
    return _SCRIPT.read_text()


def _main_body() -> str:
    text = _text()
    return text[text.index("- pre-window\n") :]


def test_blocks_llama_swap_and_both_members() -> None:
    match = re.search(r"^BLOCKED_UNITS=\((?P<units>[^)]*)\)", _text(), re.MULTILINE)
    assert match is not None
    units = match.group("units").split()
    assert units[0] == '"$LLAMA_SWAP"'
    assert set(units) == {'"$LLAMA_SWAP"', '"$PROD"', '"$PI"'}
    assert "LLAMA_SWAP=gpumod-llama-swap;" in _text()


def test_llama_swap_blocked_and_stopped_before_mode_blank() -> None:
    body = _main_body()
    blank = body.index("gpumod mode switch blank")
    assert body.index("block_units") < body.index("stop_llama_swap") < blank


def test_trap_restores_llama_swap_after_unblocking() -> None:
    text = _text()
    cleanup = text[text.index("cleanup() {") : text.index("trap cleanup EXIT")]
    assert cleanup.index("unblock_units") < cleanup.index("mode switch")
    assert 'systemctl --user start "$LLAMA_SWAP.service"' in cleanup
    assert "LAN_PORT" in cleanup


def test_member_port_is_the_loopback_port() -> None:
    assert re.search(r"^PROD=\S+; PORT=7145;", _text(), re.MULTILINE)
