"""Local inspection dashboard and JSON inference API."""
import base64
import io
import os
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError
from .evaluate import colorize
from .model import Detector

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 4_000_000


def png(array):
    b = io.BytesIO(); Image.fromarray(array).save(b, format='PNG')
    return base64.b64encode(b.getvalue()).decode('ascii')


def create_app(model_path=None, *, registry_path=None, history_path=None):
    app = FastAPI(title='InspectAI', version='0.1.0')
    path = Path(model_path or os.environ.get('INSPECTAI_MODEL', 'runs/demo/model.npz'))

    @lru_cache(maxsize=1)
    def detector():
        return Detector.load(path)

    @app.get('/health')
    def health():
        return {'model_present': path.is_file()}

    @app.get('/', response_class=HTMLResponse)
    def dashboard():
        return Path(__file__).with_name('dashboard.html').read_text(encoding='utf-8')

    @app.post('/inspect')
    def inspect(file: UploadFile = File(...)):
        data = file.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, 'Image exceeds 8 MiB')
        try:
            with Image.open(io.BytesIO(data)) as original:
                if original.format not in ('JPEG', 'PNG', 'WEBP'):
                    raise HTTPException(415, 'Use JPEG, PNG or WebP')
                if original.width * original.height > MAX_PIXELS:
                    raise HTTPException(413, 'Image exceeds 4 megapixels')
                image = original.convert('RGB')
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise HTTPException(400, 'Invalid image')
        try:
            model = detector()
        except (OSError, ValueError, RuntimeError) as exc:
            raise HTTPException(503, 'Model unavailable; run training first') from exc
        start = perf_counter(); score, heat = model.predict(image)
        latency = (perf_counter()-start)*1000
        color = colorize(heat, model.threshold)
        overlay = np.uint8(.55*np.asarray(image)+.45*color)
        return {'decision': 'REVIEW' if score > model.threshold else 'PASS', 'score': score,
                'threshold': model.threshold, 'inference_ms': latency, 'backend': model.config.backend,
                'heatmap_png': png(color), 'overlay_png': png(overlay)}

    from .station import station_router
    # Tests and explicit legacy instances use a sibling isolated history by default.
    base = path.parent if model_path is not None else Path('runs/station')
    app.include_router(station_router(registry_path or os.environ.get('INSPECTAI_REGISTRY', str(base/'registry.json')),
                                      history_path or os.environ.get('INSPECTAI_HISTORY', str(base/'history.sqlite3'))))
    return app


app = create_app()
