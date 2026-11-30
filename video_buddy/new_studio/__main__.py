"""``python -m new_studio`` serves the API and UI. ``python -m new_studio mcp`` speaks MCP."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "mcp":
        from new_studio.mcp_server import main as mcp_main

        return mcp_main()
    from new_studio.api import main as serve

    serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
