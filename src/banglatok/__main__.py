import argparse
import io
import json
import os
import sys
from collections.abc import Iterator, Sequence
from typing import Protocol

from . import DEFAULT_MODEL, Tokenizer, available_models


class _SupportsWrite(Protocol):
    def write(self, s: str, /) -> object: ...


class _ArgumentParser(argparse.ArgumentParser):
    def _print_message(self, message: str, file: _SupportsWrite | None = None) -> None:
        if message:
            (sys.stderr if file is None else file).write(message)


class _VersionAction(argparse.Action):
    def __init__(
        self,
        option_strings: Sequence[str],
        dest: str = argparse.SUPPRESS,
        default: str = argparse.SUPPRESS,
        help: str = "show program's version number and exit",
    ) -> None:
        super().__init__(
            option_strings=option_strings,
            dest=dest,
            default=default,
            nargs=0,
            help=help,
        )

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        from . import __version__

        print(f"{parser.prog} {__version__}")
        parser.exit(0)


def _stdin_lines_by_read() -> Iterator[list[str]]:
    """Yield stdin's lines as they arrive, ending them at \\n, \\r\\n or \\r."""
    read1 = getattr(getattr(sys.stdin, "buffer", None), "read1", None)
    if read1 is None:
        for line in sys.stdin:
            text = line.replace("\r\n", "\n").replace("\r", "\n")
            yield text.removesuffix("\n").split("\n")
        return
    pending = bytearray()
    scanned = 0  # pending holds no line break before this index
    while data := read1(1 << 16):
        pending += data
        # A final "\r" may be the first half of "\r\n", so it waits for more input.
        limit = len(pending) - 1 if pending.endswith(b"\r") else len(pending)
        end = max(pending.rfind(b"\n", scanned, limit), pending.rfind(b"\r", scanned, limit))
        if end < 0:
            scanned = limit
            continue
        ready = bytes(pending[: end + 1])
        del pending[: end + 1]
        scanned = limit - end - 1
        yield [line.decode("utf-8") for line in ready.splitlines()]
    if pending:
        yield [line.decode("utf-8") for line in bytes(pending).splitlines()]


def main(argv: Sequence[str] | None = None) -> int:
    try:
        try:
            return _run(argv)
        finally:
            sys.stdout.flush()
    except BrokenPipeError:
        # Keep the interpreter's final flush from failing on the closed pipe.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 1
    except (OSError, ValueError) as error:
        print(f"banglatok: {error}", file=sys.stderr)
        return 2


def _run(argv: Sequence[str] | None) -> int:
    parser = _ArgumentParser(
        prog="banglatok",
        description="Tokenize Bangla, English and Banglish text. Reads standard input "
        "line by line when no text is given.",
    )
    parser.add_argument("text", nargs="*", help="text to tokenize (joined with spaces)")
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help=f"bundled model name or path to a JSON or .bntok model (default: {DEFAULT_MODEL})",
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--ids", action="store_true", help="print token IDs only")
    output.add_argument("--count", action="store_true", help="print the token count only")
    output.add_argument("--json", action="store_true", help="print JSON with tokens and IDs")
    output.add_argument(
        "--decode",
        action="store_true",
        help="decode whitespace-separated token IDs to text",
    )
    parser.add_argument(
        "--skip-special-tokens",
        action="store_true",
        help="skip control IDs (<pad>, <unk>, <s>, </s>) when used with --decode",
    )
    parser.add_argument("--list-models", action="store_true", help="list bundled models")
    parser.add_argument("--version", action=_VersionAction)
    args = parser.parse_args(argv)
    if args.skip_special_tokens and not args.decode:
        parser.error("--skip-special-tokens requires --decode")
    # Use UTF-8 for pipes and redirects instead of the default Windows code page.
    for stream in (sys.stdin, sys.stdout):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    if args.list_models:
        print("\n".join(available_models()))
        return 0
    if args.model in available_models():
        tokenizer = Tokenizer.from_pretrained(args.model)
    else:
        try:
            tokenizer = Tokenizer(args.model)
        except ValueError as error:
            names = ", ".join(available_models())
            raise ValueError(
                f"cannot load model {args.model!r}: {error} (bundled models: {names})"
            ) from None
    batches = iter([[" ".join(args.text)]]) if args.text else _stdin_lines_by_read()
    with tokenizer:
        for chunk in batches:
            if args.decode:
                try:
                    id_rows = [[int(part) for part in line.split()] for line in chunk]
                    decoded = tokenizer.decode_batch(
                        id_rows, skip_special_tokens=args.skip_special_tokens
                    )
                except ValueError as error:
                    for line in chunk:
                        try:
                            row_ids = [int(part) for part in line.split()]
                            text = tokenizer.decode(
                                row_ids, skip_special_tokens=args.skip_special_tokens
                            )
                        except ValueError as row_error:
                            sys.stdout.flush()
                            print(f"banglatok: cannot decode: {row_error}", file=sys.stderr)
                            return 2
                        print(text)
                    sys.stdout.flush()
                    print(f"banglatok: cannot decode: {error}", file=sys.stderr)
                    return 2
                for text in decoded:
                    print(text)
            elif args.count:
                for count in tokenizer.count_tokens_batch(chunk):
                    print(count)
            else:
                for ids in tokenizer.encode_batch(chunk):
                    if args.ids:
                        print(" ".join(map(str, ids)))
                    elif args.json:
                        tokens = [tokenizer.id_to_token(i) for i in ids]
                        print(json.dumps({"ids": ids, "tokens": tokens}, ensure_ascii=False))
                    else:
                        print(" | ".join(tokenizer.id_to_token(i) for i in ids))
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
