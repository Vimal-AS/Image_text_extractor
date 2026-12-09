"""Localhost entry point for TamilOCR Batch."""

from __future__ import annotations

from app.config import load_config
from app.server import create_app


def main() -> None:
    cfg = load_config()
    app = create_app(cfg=cfg, start_workers=True)
    app.run(host="127.0.0.1", port=cfg.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
