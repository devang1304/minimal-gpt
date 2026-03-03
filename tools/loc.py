"""
Count executable lines of code, excluding comments, docstrings and blanks.

The README claims the model and training pipeline are ~250 lines. That claim needs
to be reproducible rather than asserted, so this measures it with the standard
library only -- no cloc, no pip install, nothing for a reader to take on trust.

Methodology: tokenize each file, drop COMMENT and NL tokens, drop STRING tokens
that stand alone as an expression statement (docstrings), then count the distinct
physical lines that the surviving tokens occupy.

    python tools/loc.py                 # the core: model + training pipeline
    python tools/loc.py gpt.py          # any explicit set of files
"""

import io
import sys
import tokenize

CORE = ['model.py', 'tokenizer.py', 'train.py', 'sample.py',
        'configurator.py', 'data/shakespeare/prepare.py']


def count(path: str) -> int:
    """Return the number of lines in `path` containing executable code."""
    with open(path, 'rb') as f:
        source = f.read()
    lines = set()
    at_stmt_start = True   # a STRING here is a docstring, not a value
    depth = 0
    for tok in tokenize.tokenize(io.BytesIO(source).readline):
        if tok.type in (tokenize.COMMENT, tokenize.NL,
                        tokenize.ENCODING, tokenize.ENDMARKER):
            continue
        if tok.type in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
            at_stmt_start = True
            continue
        if tok.type == tokenize.STRING and at_stmt_start and depth == 0:
            at_stmt_start = False
            continue
        if tok.type == tokenize.OP:
            depth += tok.string in '([{'
            depth -= tok.string in ')]}'
        lines.update(range(tok.start[0], tok.end[0] + 1))
        at_stmt_start = False
    return len(lines)


def main():
    paths = sys.argv[1:] or CORE
    width = max(len(p) for p in paths)
    total = 0
    for path in paths:
        n = count(path)
        total += n
        print(f'{path:<{width}}  {n:>4}')
    print(f'{"":<{width}}  {"----":>4}')
    print(f'{"total":<{width}}  {total:>4}')


if __name__ == '__main__':
    main()
