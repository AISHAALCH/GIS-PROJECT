"""Safranbolu Land Value Decision Support System — Flask backend.

Run locally:  python app/app.py   (or: gunicorn --chdir app app:app)
"""
import io
import json
import os

import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file, abort

import core
from config import PROCESSED, MODELS, ROOT

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
core.load()


@app.context_processor
def inject_team():
    return {"team": core.team(), "meta": core.STATE["meta"]}


def ok(data):
    return jsonify(data)


def err(msg, code=400):
    return jsonify({"ok": False, "error": str(msg)}), code


# ------------------------------------------------------------------------------------------- pages
@app.route("/")
def index():
    return render_template("map.html", page="map", imar_classes=core.IMAR_CLASSES)


@app.route("/data")
def data_page():
    return render_template("data.html", page="data", imar_classes=core.IMAR_CLASSES,
                           listing_cols=core.LISTING_TEMPLATE_COLS, feature_cols=core.FEATURE_TEMPLATE_COLS,
                           upload_layers=[k for k in core.UPLOAD_LAYER_FILES if k != "dist_main_road"])


@app.route("/model")
def model_page():
    comp = pd.read_csv(MODELS / "model_comparison.csv")
    moran = json.load(open(ROOT / "docs" / "moran.json"))
    shap_imp = pd.read_csv(MODELS / "shap_importance.csv", index_col=0).rename_axis("feature").reset_index().head(15)
    return render_template("model.html", page="model", comp=comp.to_dict(orient="records"), moran=moran,
                           shap=shap_imp.to_dict(orient="records"), history=core.history())


@app.route("/about")
def about_page():
    return render_template("about.html", page="about")


@app.route("/figures/<name>")
def figure(name):
    p = ROOT / "docs" / "figures" / name
    if not p.exists() or p.suffix != ".png":
        abort(404)
    return send_file(p)


# --------------------------------------------------------------------------------------------- api
@app.get("/api/init")
def api_init():
    return ok({"overlays": core.STATE["overlays"], "boundary": core.STATE["boundary"], "meta": core.STATE["meta"],
               "imar_classes": core.IMAR_CLASSES, "fair_band": core.FAIR_BAND})


@app.get("/api/listings")
def api_listings():
    return ok(core.listings())


@app.post("/api/predict")
def api_predict():
    d = request.get_json(force=True)
    try:
        return ok(core.predict_point(float(d["lat"]), float(d["lon"]), core.parcel_from(d)))
    except (ValueError, KeyError) as e:
        return err(e)


@app.post("/api/fair_price")
def api_fair_price():
    d = request.get_json(force=True)
    try:
        asking = float(d["asking_price"])
        if asking <= 0:
            raise ValueError("asking_price must be > 0")
        return ok(core.fair_price(float(d["lat"]), float(d["lon"]), core.parcel_from(d), asking))
    except (ValueError, KeyError) as e:
        return err(e)


@app.post("/api/search")
def api_search():
    d = request.get_json(force=True)
    try:
        return ok(core.search(d.get("budget_max"), d.get("budget_min"), d.get("area_min"), d.get("area_max"),
                              d.get("imar") or None, d.get("top", 20)))
    except ValueError as e:
        return err(e)


@app.post("/api/scenario/facility")
def api_scenario_facility():
    d = request.get_json(force=True)
    try:
        return ok(core.scenario_facility(float(d["lat"]), float(d["lon"]), d["kind"], float(d.get("radius_km", 6)),
                                         core.parcel_from(d)))
    except (ValueError, KeyError) as e:
        return err(e)


@app.post("/api/scenario/parcel")
def api_scenario_parcel():
    d = request.get_json(force=True)
    try:
        return ok(core.scenario_parcel(float(d["lat"]), float(d["lon"]), core.parcel_from(d), d.get("changes", {})))
    except (ValueError, KeyError) as e:
        return err(e)


@app.post("/api/upload/listings")
def api_upload_listings():
    f = request.files.get("file")
    if not f:
        return err("No file uploaded.")
    try:
        return ok(core.upload_listings(f.read(), f.filename))
    except Exception as e:  # noqa: BLE001 - report any parsing problem to the user
        return ok({"ok": False, "errors": [f"Could not read the file: {e}"]})


@app.post("/api/upload/features")
def api_upload_features():
    f = request.files.get("file")
    if not f:
        return err("No file uploaded.")
    try:
        return ok(core.upload_feature_layer(f.read(), f.filename, request.form.get("layer", "")))
    except Exception as e:  # noqa: BLE001
        return ok({"ok": False, "errors": [str(e)]})


@app.post("/api/retrain")
def api_retrain():
    return ok(core.retrain())


@app.get("/api/history")
def api_history():
    return ok(core.history())


# ---------------------------------------------------------------------------------------- downloads
DOWNLOADS = {
    "listing_predictions.csv": PROCESSED / "listing_predictions.csv",
    "predicted_value_30m.tif": PROCESSED / "predicted_value_30m.tif",
    "price_index_30m.tif": PROCESSED / "price_index_30m.tif",
    "value_points.geojson": PROCESSED / "value_points.geojson",
    "model_comparison.csv": MODELS / "model_comparison.csv",
    "model_meta.json": MODELS / "model_meta.json",
}


@app.get("/download/<name>")
def download(name):
    if name == "listing_template.csv":
        t = pd.DataFrame([{"latitude": 41.2500, "longitude": 32.7000, "area_m2": 1200, "fiyat_tl": 2400000,
                           "imar": "Arsa", "emsal": 0.3, "gabari_m": 6.5, "hisseli": 0, "ilan_tarihi": "2026-12-20"}])
        return send_file(io.BytesIO(t.to_csv(index=False).encode()), download_name=name, as_attachment=True)
    if name == "feature_template.csv":
        t = pd.DataFrame([{"latitude": 41.2550, "longitude": 32.6900, "name": "New park"}])
        return send_file(io.BytesIO(t.to_csv(index=False).encode()), download_name=name, as_attachment=True)
    p = DOWNLOADS.get(name)
    if not p or not p.exists():
        abort(404)
    return send_file(p, as_attachment=True, download_name=name)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
