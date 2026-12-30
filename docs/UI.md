# Workbench

The workbench is served from the same FastAPI process; no frontend development
server or external asset service is required. The bundled Three.js scene is
a procedural class illustration, not sensor-derived joint reconstruction.

| View | Evidence |
|---|---|
| Activity lab | Recorded samples, real inference, matched source label, runtime benchmark |
| Signals | Nine aligned UCI inertial channels at 50 Hz |
| Models | Fixed-model test results, artifact size, latency and RSS |
| Evaluation | Confusion matrices, class metrics, subject metrics |
| Feature analysis | Group permutation sensitivity, fitted PCA variance and errors |
| Experiments | Nested folds and development search results |

The interface uses teal instrument surfaces, a refractive selection lens,
light/dark themes, shared navigation and runtime indicators, and short native
CSS and Web Animations API transitions. Lens displacement is progressively
enhanced through a generated SVG map; browsers without support retain the
translucent surface and readable controls. No external UI framework is required.

Contextual help opens on hover, focus or activation. Escape dismisses it.
Signal channels can be toggled independently; clicking a waveform seeks the
shared recorded timeline. Matrix cells expose count and row share, and error
cells use a distinct accent. Model speedup and artifact-size reduction are
calculated from the recorded benchmark, not measured by the frontend.

Playback runs on explicit input and stops when hidden or complete. Model,
runtime and sample changes preserve the activity renderer. If WebGL cannot
initialize or its context is lost, the view switches to a 2D illustration
using the same procedural coordinates. Inference and signal playback remain
available. Resources are disposed when leaving the activity lab. Reduced
motion suppresses nonessential animation and optical displacement; explicit
recorded playback remains available.

No synthetic confidence scores or latency values appear.

## Development

Node.js 22 or newer is recommended for rebuilding the frontend.

```bash
cd frontend
npm ci --ignore-scripts
npm test
npm run build
cd ..
```

The build output is committed so local Python and Docker users do not need Node.
Third-party license notices are included in `motionsense/static` (Three.js MIT;
Swagger UI Apache-2.0 and associated bundle notices).

## Browser validation

```bash
python -m pip install -r requirements-browser.txt
python -m playwright install chromium
python scripts/verify_browser.py
```

The test runs an actual local API server and checks real inference, errors,
retry, selection, playback, six routes, theme, mobile reduced motion, docs,
keyboard, contextual help, channel selection, waveform seeking, WebGL context loss and axe checks when installed. It generates screenshots under
`browser-results/`.
