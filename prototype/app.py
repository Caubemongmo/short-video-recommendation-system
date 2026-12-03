# -*- coding: utf-8 -*-
"""Prototype gợi ý video ngắn (Flask).  Chạy:  python app.py --processed ... --catalog ... --mp4 ... """
import argparse, os, sys
from flask import Flask, jsonify, request, send_file, send_from_directory, abort
from recsys_runtime import Store

HERE = os.path.dirname(os.path.abspath(__file__))


def create_app(store):
    app = Flask(__name__, static_folder=os.path.join(HERE, "static"), static_url_path="/static")

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    @app.get("/api/meta")
    def meta():
        return jsonify(store.meta())

    @app.post("/api/session")
    def session():
        b = request.get_json(force=True)
        try:
            if b.get("new"):
                picks = [int(p) for p in (b.get("picks") or [])]          # có thể rỗng: người dùng mới hoàn toàn
                key = store.open_new(picks, b.get("gender") or None, b.get("age_bucket") or None)
            else:
                key = store.open_existing(b["user_id"])
        except KeyError as e:
            return jsonify(error=str(e)), 404
        return jsonify(key=key, profile=store.profile(key))

    @app.get("/api/feed")
    def feed():
        key = request.args.get("user")
        if key not in store.sessions:
            return jsonify(error="Phiên không tồn tại"), 404
        n = int(request.args.get("n", 12)); mode = request.args.get("mode", "model")
        return jsonify(items=store.feed(key, n=n, mode=mode), profile=store.profile(key))

    @app.post("/api/log")
    def log():
        b = request.get_json(force=True)
        key = b.get("user")
        if key not in store.sessions:
            return jsonify(error="Phiên không tồn tại"), 404
        n = store.log(key, b.get("records", []), mode=b.get("mode", "model"), session=b.get("session", ""))
        return jsonify(written=n, profile=store.profile(key), stats=store.stats())

    @app.get("/api/profile")
    def profile():
        key = request.args.get("user")
        if key not in store.sessions:
            return jsonify(error="Phiên không tồn tại"), 404
        return jsonify(store.profile(key))

    @app.get("/api/stats")
    def stats():
        return jsonify(store.stats())

    @app.post("/api/admin/reload")
    def reload_models():
        path = (request.get_json(silent=True) or {}).get("path")
        if not path or not os.path.exists(path):
            return jsonify(error="Không thấy file mô hình"), 404
        return jsonify(ok=True, kind=store.reload_models(path))

    @app.get("/video/<int:raw_id>.mp4")
    def video(raw_id):
        path = os.path.join(store.mp4_dir, f"{raw_id}.mp4")
        if not os.path.exists(path):
            abort(404)
        return send_file(path, mimetype="video/mp4", conditional=True)

    return app


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    base = os.environ.get("DATA_FOLDER", os.path.join("..", "tsinghua_dataset"))
    proc = os.path.join(base, "processed")
    ap.add_argument("--processed", default=proc)
    ap.add_argument("--models", default=os.path.join(proc, "b1", "models.pkl"))
    ap.add_argument("--catalog", default=os.path.join(proc, "prototype_catalog_verified.csv"))
    ap.add_argument("--mp4", default=os.path.join(base, "mp4_sample"))
    ap.add_argument("--logs", default=os.path.join(HERE, "logs"))
    ap.add_argument("--titles-vi", default=os.path.join(proc, "catalog_titles_vi.csv"))
    ap.add_argument("--roots-vi", default=os.path.join(base, "root_category_names_vi_todo.csv"))
    ap.add_argument("--allow-missing-video", action="store_true", help="giữ cả video chưa có file mp4 (hiển thị thẻ không phát được)")
    ap.add_argument("--port", type=int, default=5000)
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    store = Store(a.processed, a.models, a.catalog, a.mp4, a.logs, a.titles_vi, a.roots_vi, require_video=not a.allow_missing_video)
    print(f"Sẵn sàng: {len(store.catalog)} video trong danh mục, {len(store.personas)} nhân vật mẫu, mô hình {store.model_kind}")
    create_app(store).run(host="127.0.0.1", port=a.port, debug=False, threaded=True)
