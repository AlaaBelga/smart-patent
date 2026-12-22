"""HTTP interface for offline English IPC definition search."""
from flask import Flask, jsonify, request
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge, UnsupportedMediaType

from .batch import InputError, MAX_BODY, classify
from .local_index import LocalIndex


def create_app(index=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BODY
    if index is None:
        index = LocalIndex()

    @app.errorhandler(BadRequest)
    @app.errorhandler(RequestEntityTooLarge)
    @app.errorhandler(UnsupportedMediaType)
    def bad_request(error):
        return jsonify(error=error.description), error.code

    @app.post("/v1/classify")
    def classify_request():
        try:
            payload = request.get_json()
        except (ValueError, RecursionError) as exc:
            raise BadRequest("Invalid JSON") from exc
        if not isinstance(payload, dict) or set(payload) != {"records"}:
            return jsonify(error="expected an object containing records"), 400
        try:
            return jsonify(results=classify(index, payload["records"]))
        except InputError as exc:
            return jsonify(error=str(exc)), 400

    return app
