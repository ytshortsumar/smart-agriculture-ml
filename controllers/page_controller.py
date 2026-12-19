"""Page controller serving HTML templates for all 7 application pages."""

from flask import Blueprint, Response, render_template

page_bp = Blueprint("page", __name__)

_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
    'stroke="#244A32" stroke-width="2">'
    '<path d="M12 22V12"/>'
    '<path d="M12 12C12 7 7 4 3 4c0 5 3 8 9 8Z" fill="#557A50"/>'
    '<path d="M12 14c0-5 5-8 9-8 0 5-3 8-9 8Z" fill="#557A50"/>'
    "</svg>"
)


@page_bp.route("/favicon.ico")
def favicon():
    """Serve an inline SVG leaf icon so /favicon.ico never returns 404."""
    return Response(_FAVICON_SVG, mimetype="image/svg+xml")


@page_bp.route("/")
def dashboard():
    """Render the main dashboard page."""
    return render_template("dashboard.html", active_page="dashboard")


@page_bp.route("/crop-recommendation")
def crop_recommendation():
    """Render the crop recommendation page."""
    return render_template("crop_recommendation.html", active_page="crop")


@page_bp.route("/yield-prediction")
def yield_prediction():
    """Render the crop yield prediction page."""
    return render_template("yield_prediction.html", active_page="yield")


@page_bp.route("/crop-clustering")
def crop_clustering():
    """Render the crop clustering page."""
    return render_template("crop_clustering.html", active_page="clustering")


@page_bp.route("/model-comparison")
def model_comparison():
    """Render the model comparison page."""
    return render_template("model_comparison.html", active_page="comparison")


@page_bp.route("/history")
def history():
    """Render the prediction history page."""
    return render_template("history.html", active_page="history")


@page_bp.route("/dataset-info")
def dataset_info():
    """Render the dataset information page."""
    return render_template("dataset_info.html", active_page="dataset")
