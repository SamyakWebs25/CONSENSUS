"""
Minimal local backend exposing the CONSENSUS engine over HTTP, and now
also serving the frontend itself — so the whole app opens at
http://127.0.0.1:5000/ instead of a file:// path (a plain double-clicked
HTML file can't reliably talk to a same-machine API in every browser
config, and file:// URLs look unfinished for a demo).

Run:
    pip install -r requirements.txt
    python backend/app.py
Then open http://127.0.0.1:5000/ in a browser.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flask import Flask, request, jsonify
from flask_cors import CORS

from engine.consensus import analyze_responses
from engine.similarity import SimilarityEngine
from engine.relation import RelationEngine

FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))

# static_url_path="" serves every file in frontend/ directly at the root
# (e.g. frontend/style.css -> http://host/style.css), matching the plain
# relative <link>/<script> paths already in index.html — no changes
# needed there.
app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
CORS(app)

# Load the similarity + relation backends once at startup (not on the
# first click) so any slow model download/fallback decision happens
# before the demo starts, and prints clearly instead of looking like a
# stuck UI.
_startup_engine = SimilarityEngine()
_startup_relation = RelationEngine()
print(f"[CONSENSUS] similarity backend: {_startup_engine.backend}")
print(f"[CONSENSUS] relation backend:   {_startup_relation.backend}")


@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    payload = request.get_json(force=True, silent=True) or {}
    responses = payload.get("responses", [])
    weights = payload.get("weights")
    try:
        result = analyze_responses(responses, weights=weights)
        return jsonify({"ok": True, "result": result})
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/latex", methods=["POST"])
def latex():
    from engine.equation import latex_for_text
    payload = request.get_json(force=True, silent=True) or {}
    text = str(payload.get("text", ""))[:5000]
    return jsonify({"ok": True, "equations": latex_for_text(text)})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "similarity_backend": _startup_engine.backend})


if __name__ == "__main__":
    # Render/Railway/etc. assign the port via $PORT and expect 0.0.0.0.
    # Falls back to 127.0.0.1:5000 for local runs, unchanged.
    port = int(os.environ.get("PORT", 5000))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    # Debug mode is OFF by default -- its background reloader/PIN-auth
    # process uses Python's multiprocessing module, which has caused
    # OSError: [WinError 1455] ("paging file too small") on some Windows
    # machines. It also auto-restarts on any file edit, which is a risk
    # mid-demo. Opt in explicitly with CONSENSUS_DEBUG=1 if you actually
    # need it while developing.
    debug = os.environ.get("CONSENSUS_DEBUG") == "1"
    app.run(host=host, port=port, debug=debug)
