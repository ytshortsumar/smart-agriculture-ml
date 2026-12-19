"""Main Flask application factory and entry point."""

from flask import Flask
import config
from database.db import init_db, seed_dataset_info
from controllers.page_controller import page_bp
from controllers.crop_controller import crop_bp
from controllers.yield_controller import yield_bp
from controllers.clustering_controller import clustering_bp
from controllers.history_controller import history_bp


def create_app(db_path=None):
    """Create, configure, and return the Flask application instance."""
    app = Flask(__name__)
    app.config["SECRET_KEY"] = config.SECRET_KEY
    app.config["DEBUG"] = config.DEBUG
    app.config["DATABASE_PATH"] = db_path or config.DATABASE_PATH

    # Automatically initialise SQLite tables and dataset metadata
    init_db(db_path)
    seed_dataset_info(db_path)

    # Register page and API blueprints
    app.register_blueprint(page_bp)
    app.register_blueprint(crop_bp)
    app.register_blueprint(yield_bp)
    app.register_blueprint(clustering_bp)
    app.register_blueprint(history_bp)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=config.DEBUG)
