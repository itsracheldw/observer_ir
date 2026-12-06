"""Start the researcher search app: http://127.0.0.1:8000 (host and port in config app).

    python scripts/run_app.py                 # real data and models (on approved storage only)
    python scripts/run_app.py --port 8001
    python scripts/run_app.py --warm S1,S3,S4   # load these models first, so switching models in the page is instant

It loads the corpus and builds the same passages as the evaluation (a minute or two; S3 embeds every passage the
first time unless run 1's embeddings are in the cache), then serves the page. Stop with Ctrl-C.
"""
import argparse
import sys

import _boot  # noqa: F401

from observer_eval.config import load_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("--warm", default="", help="models to load before serving, e.g. S1,S3,S4 (so switching is instant)")
    a = ap.parse_args()
    cfg = load_config()
    import uvicorn
    from observer_eval.app.server import create_app
    host = a.host or cfg.app.get("host", "127.0.0.1")
    port = a.port or int(cfg.app.get("port", 8000))
    if host not in ("127.0.0.1", "localhost"):
        print(f"note: serving on {host}; only host names in config app.allowed_hosts are answered")
    from observer_eval.app.engine import Engine
    engine = Engine(cfg)
    for m in [x.strip() for x in a.warm.split(",") if x.strip()]:
        import time
        t = time.time()
        try:
            engine.search("chest pain", model=m)
            print(f"warm {m}: ready in {time.time() - t:.1f} s")
        except Exception as e:  # keep serving; the page shows the error for that model
            print(f"warm {m}: FAILED ({type(e).__name__}: {e}); run `make demo-check` for the full error")
    app = create_app(cfg, engine)
    print(f"open http://{'127.0.0.1' if host in ('0.0.0.0', '127.0.0.1') else host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
