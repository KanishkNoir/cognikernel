"""Verify that the installed parser extracts symbols for JavaScript and TypeScript."""

import sys

from cognikernel.symbols.extractor import EXTRACTORS, typescript_support_status


def main() -> None:
    ok, detail = typescript_support_status()
    if not ok:
        sys.exit(f"typescript_support_status() is False: {detail}")

    source = "export class Widget extends Base { render(): void {} }"
    for extension in (".ts", ".tsx", ".js", ".jsx"):
        nodes, _ = EXTRACTORS[extension].extract("a" + extension, source, "p", frozenset())
        names = {(node.node_type, node.name) for node in nodes}
        if ("class", "Widget") not in names:
            sys.exit(f"{extension}: expected class Widget, got {names}")
    print("fresh-install extraction OK for .ts/.tsx/.js/.jsx")


if __name__ == "__main__":
    main()
