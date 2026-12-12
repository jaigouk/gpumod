"""Family H2: incremental quoted-record parser (single-file; gpumod-qui4, Design 6).

The model writes a streaming parser: ``feed(chunk)`` returns the records the
chunk completed, ``close()`` flushes a final unterminated record. Difficulty
knob (fixed): one separator, one quote char, one escape style, one record
terminator and one error-recovery rule, all of which interact with arbitrary
chunk boundaries. Variants draw names and the grammar from the injected rng.
"""

from __future__ import annotations

from string import Template
from typing import TYPE_CHECKING

from gpumod.benchmarks.hard.suite_a.family import (
    SINGLE_FILE,
    SUITE_A_VERSION,
    AnswerFormat,
    ParamValue,
    SuiteAItem,
    declared_test_names,
    format_instruction,
)

if TYPE_CHECKING:
    import random

_CLASS_NAMES = (
    "RecordDecoder",
    "FrameReader",
    "RowParser",
    "LineAssembler",
    "FieldScanner",
    "StreamSplitter",
)
_FEED_NAMES = ("feed", "push", "write_chunk", "consume")
_CLOSE_NAMES = ("close", "finish", "flush", "end_stream")
_ERROR_NAMES = (
    "UnterminatedQuoteError",
    "OpenQuoteError",
    "QuoteNotClosedError",
    "DanglingQuoteError",
)
_SEPARATORS = (",", ";", "|", "\t")
_QUOTES = ('"', "'")
_ESCAPES = ("double", "backslash")
_TERMINATORS = ("\n", "\r\n")
_WORDS = (
    "apple",
    "river",
    "stone",
    "cloud",
    "ember",
    "maple",
    "delta",
    "orbit",
    "quill",
    "tiger",
    "lotus",
    "prism",
)
_SEP_NAMES = {",": "comma", ";": "semicolon", "|": "pipe", "\t": "tab"}
_TERM_NAMES = {"\n": "LF", "\r\n": "CRLF"}

_PROMPT = Template(
    """Write a Python module `solution.py` with an incremental (streaming) record parser.

API:

    class $error_name(ValueError): ...

    class $class_name:
        malformed: int          # number of malformed records dropped so far, starts at 0
        def __init__(self) -> None: ...
        def $feed_name(self, chunk: str) -> list[list[str]]: ...
        def $close_name(self) -> list[list[str]]: ...

Grammar (fixed for this task):

- Field separator: $sep_repr ($sep_name). Record terminator: $term_repr ($term_name).
- Quote character: $quote_repr. A field is quoted only when its FIRST character is the quote
  character; inside a quoted field the separator and the terminator are ordinary characters.
  A quote character anywhere else in an unquoted field is an ordinary character.
- Escape inside quoted fields: $escape_text
- Every terminator ends a record. A record is a list of one or more fields: an empty line is the
  record [''], a trailing separator adds a final empty field ('a$sep_plain' -> ['a', '']).
$crlf_note- Error recovery: after a closing quote the next character must be the separator or the
  terminator. Any other character makes the record malformed: the whole record is dropped,
  `malformed` is incremented by 1, and parsing resumes after the next terminator (the skipped
  text is not interpreted, quotes in it have no meaning).

Behaviour:

- `$feed_name(chunk)` appends the chunk and returns every record completed by a terminator, in
  order. Chunks can split the input anywhere: inside a field, between the two characters of an
  escape, or between the two characters of a two-character terminator. The result of a stream
  must not depend on how it was split into chunks.
- `$close_name()` ends the stream: it returns the final record if input remains after the last
  terminator (a malformed final record is dropped and counted instead), else an empty list. If
  the input ends inside a quoted field it raises `$error_name` and returns nothing.

Usage example:

    p = $class_name()
    p.$feed_name($example_chunk)    # -> $example_fed
    p.$close_name()                 # -> [['d']]

$format_instruction
"""
)

_TESTS = Template(
    r"""import random

import pytest

from solution import $class_name, $error_name

SIMPLE = $simple
SIMPLE_EXPECTED = $simple_expected
MESSAGE = $message
EXPECTED = $expected


def _run(chunks):
    p = $class_name()
    out = []
    for chunk in chunks:
        out.extend(p.$feed_name(chunk))
    out.extend(p.$close_name())
    return out, p


def test_one_shot_records():
    out, p = _run([SIMPLE])
    assert out == SIMPLE_EXPECTED
    assert p.malformed == 0


def test_every_two_way_split():
    for k in range(len(MESSAGE) + 1):
        out, _ = _run([MESSAGE[:k], MESSAGE[k:]])
        assert out == EXPECTED, k


def test_random_multi_chunk_splits():
    rng = random.Random($split_seed)
    for _ in range(20):
        n = rng.randint(2, 8)
        cuts = sorted(rng.sample(range(1, len(MESSAGE)), n))
        bounds = [0, *cuts, len(MESSAGE)]
        chunks = [MESSAGE[a:b] for a, b in zip(bounds, bounds[1:])]
        out, _ = _run(chunks)
        assert out == EXPECTED, chunks


def test_separator_inside_quotes():
    out, _ = _run([$sep_text])
    assert out == $sep_expected


def test_escape_split_across_chunks():
    out, _ = _run([$esc_a, $esc_b])
    assert out == $esc_expected


def test_terminator_inside_quotes():
    out, _ = _run([$term_text])
    assert out == $term_expected


def test_malformed_record_dropped_and_counted():
    p = $class_name()
    out = p.$feed_name($bad_text)
    out += p.$close_name()
    assert out == $bad_expected
    assert p.malformed == 1


def test_unterminated_quote_on_close_raises():
    assert issubclass($error_name, ValueError)
    p = $class_name()
    assert p.$feed_name($open_text) == []
    with pytest.raises($error_name):
        p.$close_name()


def test_empty_fields_and_trailing_separator():
    out, _ = _run([$empty_text])
    assert out == $empty_expected
"""
)

_REFERENCE = Template(
    r'''"""Incremental quoted-record parser (H2 reference)."""


class $error_name(ValueError):
    """The input ended inside a quoted field."""


_SEP = $sep
_QUOTE = $quote
_TERM = $terminator
_BACKSLASH = $backslash


class _Incomplete(Exception):
    """More input is needed to decide."""


class _OpenQuote(Exception):
    """Final input ended inside a quoted field."""


def _partial_term(s, i):
    return len(s) - i < len(_TERM) and _TERM.startswith(s[i:])


def _quoted(s, i, final):
    """Parse a quoted field whose opening quote is at s[i]; return (value, next_i)."""
    n = len(s)
    out = []
    i += 1
    while True:
        if i >= n:
            if final:
                raise _OpenQuote
            raise _Incomplete
        c = s[i]
        if _BACKSLASH and c == "\\":
            if i + 1 >= n:
                if final:
                    raise _OpenQuote
                raise _Incomplete
            out.append(s[i + 1])
            i += 2
            continue
        if c == _QUOTE:
            if not _BACKSLASH:
                if i + 1 >= n and not final:
                    raise _Incomplete
                if i + 1 < n and s[i + 1] == _QUOTE:
                    out.append(_QUOTE)
                    i += 2
                    continue
            return "".join(out), i + 1
        out.append(c)
        i += 1


def _record(s, i, final):
    """Parse one record at s[i]; return (fields or None when malformed, next_i)."""
    n = len(s)
    fields = []
    while True:
        if i < n and s[i] == _QUOTE:
            value, i = _quoted(s, i, final)
            fields.append(value)
            if i >= n:
                if final:
                    return fields, i
                raise _Incomplete
            if s[i] == _SEP:
                i += 1
                continue
            if s.startswith(_TERM, i):
                return fields, i + len(_TERM)
            if not final and _partial_term(s, i):
                raise _Incomplete
            j = s.find(_TERM, i)
            if j < 0:
                if final:
                    return None, n
                raise _Incomplete
            return None, j + len(_TERM)
        out = []
        while True:
            if i >= n:
                if final:
                    fields.append("".join(out))
                    return fields, i
                raise _Incomplete
            if s[i] == _SEP:
                fields.append("".join(out))
                i += 1
                break
            if s.startswith(_TERM, i):
                fields.append("".join(out))
                return fields, i + len(_TERM)
            if not final and _partial_term(s, i):
                raise _Incomplete
            out.append(s[i])
            i += 1


class $class_name:
    def __init__(self):
        self.malformed = 0
        self._buf = ""

    def _drain(self, final):
        buf = self._buf
        out = []
        i = 0
        while i < len(buf):
            try:
                rec, i = _record(buf, i, final)
            except _Incomplete:
                break
            if rec is None:
                self.malformed += 1
            else:
                out.append(rec)
        self._buf = buf[i:]
        return out

    def $feed_name(self, chunk):
        self._buf += chunk
        return self._drain(False)

    def $close_name(self):
        try:
            return self._drain(True)
        except _OpenQuote:
            raise $error_name("input ended inside a quoted field") from None
        finally:
            self._buf = ""
'''
)

_STUB = Template(
    '''"""Incremental quoted-record parser (H2 stub)."""


class $error_name(ValueError):
    pass


class $class_name:
    def __init__(self):
        self.malformed = -1

    def $feed_name(self, chunk):
        raise NotImplementedError

    def $close_name(self):
        raise NotImplementedError
'''
)


class _Grammar:
    """Encoder for the variant grammar (used to build hidden-test inputs)."""

    def __init__(self, sep: str, quote: str, escape: str, term: str) -> None:
        self.sep, self.quote, self.escape, self.term = sep, quote, escape, term

    def field(self, value: str) -> str:
        backslash = self.escape == "backslash"
        special = (self.sep, self.quote, "\r", "\n") + (("\\",) if backslash else ())
        if not any(ch in value for ch in special):
            return value
        if backslash:
            body = value.replace("\\", "\\\\").replace(self.quote, "\\" + self.quote)
        else:
            body = value.replace(self.quote, self.quote * 2)
        return self.quote + body + self.quote

    def record(self, fields: list[str]) -> str:
        return self.sep.join(self.field(f) for f in fields)

    def records(self, records: list[list[str]], *, terminated: bool) -> str:
        text = self.term.join(self.record(r) for r in records)
        return text + self.term if terminated else text


def _escape_text(quote: str, escape: str) -> str:
    if escape == "double":
        return (
            f"a doubled quote ({quote * 2!r}) inside a quoted field stands for one quote "
            "character; a single quote character closes the field. Backslash is an ordinary "
            "character."
        )
    return (
        "a backslash makes the next character literal (\\\\ is one backslash, "
        f"\\{quote} is one quote character); an unescaped quote character closes the field."
    )


def _words(rng: random.Random, n: int) -> list[str]:
    return rng.sample(_WORDS, n)


def _test_inputs(g: _Grammar, rng: random.Random) -> dict[str, object]:
    s, q, t = g.sep, g.quote, g.term
    w = _words(rng, 9)
    simple = [w[0:3], w[3:6]]
    message = [
        [w[6], f"{w[7]} {w[8]}", ""],
        [f"x{s}y", w[0]],
        [f"say {q}hi{q}", f"line1{t}line2"],
        ["", ""],
        ["C:\\dir", f"{q}{w[1]}"],
        [w[2]],
    ]
    sep_rec = [[f"k{s}v", w[3]]]
    esc_rec = [[f"a{q}b", w[4]]]
    esc_text = g.records(esc_rec, terminated=True)
    esc_at = esc_text.index("\\" if g.escape == "backslash" else q, 1) + 1
    term_rec = [[f"p{t}q", "r"]]
    return {
        "simple": g.records(simple, terminated=True),
        "simple_expected": simple,
        "message": g.records(message, terminated=False),
        "expected": message,
        "sep_text": g.records(sep_rec, terminated=True),
        "sep_expected": sep_rec,
        "esc_a": esc_text[:esc_at],
        "esc_b": esc_text[esc_at:],
        "esc_expected": esc_rec,
        "term_text": g.records(term_rec, terminated=True),
        "term_expected": term_rec,
        "bad_text": f"{q}ab{q}x{s}c{t}d{s}e{t}",
        "bad_expected": [["d", "e"]],
        "open_text": f"a{s}{q}bc",
        "empty_text": f"a{s}{s}b{s}{t}{s}{t}",
        "empty_expected": [["a", "", "b", ""], ["", ""]],
    }


class H2Parsing:
    """``TaskFamily`` for H2 (single-file answer)."""

    @property
    def family_id(self) -> str:
        return "H2"

    @property
    def answer_format(self) -> AnswerFormat:
        return "single"

    def make_item(self, variant: int, rng: random.Random, *, seed: int) -> SuiteAItem:
        params: dict[str, ParamValue] = {
            "class_name": rng.choice(_CLASS_NAMES),
            "feed_name": rng.choice(_FEED_NAMES),
            "close_name": rng.choice(_CLOSE_NAMES),
            "error_name": rng.choice(_ERROR_NAMES),
            "sep": rng.choice(_SEPARATORS),
            "quote": rng.choice(_QUOTES),
            "escape": rng.choice(_ESCAPES),
            "terminator": rng.choice(_TERMINATORS),
            "split_seed": rng.randrange(2**31),
        }
        sep, quote = str(params["sep"]), str(params["quote"])
        escape, term = str(params["escape"]), str(params["terminator"])
        grammar = _Grammar(sep, quote, escape, term)
        inputs = _test_inputs(grammar, rng)
        test_code = _TESTS.substitute(
            {k: repr(v) for k, v in inputs.items()},
            class_name=params["class_name"],
            error_name=params["error_name"],
            feed_name=params["feed_name"],
            close_name=params["close_name"],
            split_seed=repr(params["split_seed"]),
        )
        example_rec = [["a", f"b{sep}c"]]
        prompt = _PROMPT.substitute(
            class_name=params["class_name"],
            error_name=params["error_name"],
            feed_name=params["feed_name"],
            close_name=params["close_name"],
            sep_repr=repr(sep),
            sep_plain=sep if sep != "\t" else "\\t",
            sep_name=_SEP_NAMES[sep],
            term_repr=repr(term),
            term_name=_TERM_NAMES[term],
            quote_repr=repr(quote),
            escape_text=_escape_text(quote, escape),
            crlf_note=(
                "- A lone '\\r' or a lone '\\n' (not part of '\\r\\n') is an ordinary character.\n"
                if term == "\r\n"
                else ""
            ),
            example_chunk=repr(grammar.records(example_rec, terminated=True) + "d"),
            example_fed=repr(example_rec),
            format_instruction=format_instruction("single", (SINGLE_FILE,)),
        )
        return SuiteAItem(
            family_id=self.family_id,
            variant=variant,
            seed=seed,
            suite_version=SUITE_A_VERSION,
            answer_format="single",
            prompt=prompt,
            test_code=test_code,
            test_names=declared_test_names(test_code),
            allowed_paths=(SINGLE_FILE,),
            params=dict(params),
        )

    def _render(self, template: Template, item: SuiteAItem) -> dict[str, str]:
        p = item.params
        source = template.substitute(
            class_name=p["class_name"],
            error_name=p["error_name"],
            feed_name=p["feed_name"],
            close_name=p["close_name"],
            sep=repr(p["sep"]),
            quote=repr(p["quote"]),
            terminator=repr(p["terminator"]),
            backslash=repr(p["escape"] == "backslash"),
        )
        return {SINGLE_FILE: source}

    def reference_solution(self, item: SuiteAItem) -> dict[str, str]:
        return self._render(_REFERENCE, item)

    def stub_solution(self, item: SuiteAItem) -> dict[str, str]:
        return self._render(_STUB, item)
