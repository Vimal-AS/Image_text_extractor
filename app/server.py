"""Flask application factory for TamilOCR Batch."""

from __future__ import annotations

import logging
from typing import Optional

from flask import Flask

from app.config import AppConfig, load_config
from app.db import Database
from app.routes import api_bp
from app.worker import BatchWorkerManager


def create_app(
    cfg: Optional[AppConfig] = None,
    start_workers: bool = True,
) -> Flask:
    cfg = cfg or load_config()
    cfg.ensure_dirs()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    app = Flask(
        __name__,
        template_folder=str(cfg.base_dir / "templates"),
        static_folder=str(cfg.base_dir / "static"),
    )
    app.config["DEBUG"] = False
    # Generous upper request envelope; individual files are strictly validated against cfg.max_file_size_bytes
    app.config["MAX_CONTENT_LENGTH"] = (cfg.max_batch_files + 1) * cfg.max_file_size_bytes

    db = Database(cfg.db_path)
    worker = BatchWorkerManager(cfg, db)
    if start_workers:
        worker.resume_pending()

    app.config["APP_CFG"] = cfg
    app.config["APP_DB"] = db
    app.config["APP_WORKER"] = worker
    app.register_blueprint(api_bp)
    return app
