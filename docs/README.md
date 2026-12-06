# Slides & landing page (GitHub Pages)

This folder is served by GitHub Pages at
https://baluragala.github.io/reinfrocement-learning-for-genai-models-v2/

| File | Purpose |
|------|---------|
| `index.html` | Landing page: deck link, Colab badges for every notebook, repo link |
| `slides.html` | Full reveal.js deck (speaker notes with timing cues) |
| `assets/style.css` | Theme for deck and landing page |
| `.nojekyll` | Tells GitHub Pages to serve files as-is (no Jekyll processing) |

No build step: reveal.js 5.1.0, KaTeX 0.16.11 (via the reveal math plugin) and mermaid 10.9.1 load from jsDelivr.

## View locally

```bash
cd docs
python -m http.server 8000
# open http://localhost:8000/ and http://localhost:8000/slides.html
```

(Use a server rather than opening the file directly so the plugins load reliably.)

## Presenting

- `S` speaker view (notes + timer; cues like `[0:45]` show the target clock time)
- `Esc` / `O` overview, `F` full screen, `?` all shortcuts
- PDF export: open `slides.html?print-pdf` in Chrome and print to PDF

## Enable GitHub Pages

1. Push the repo to GitHub (`main` branch).
2. Repo **Settings → Pages**.
3. **Source: Deploy from a branch**, **Branch: `main`**, folder **`/docs`**, then Save.
4. After about a minute the site is live at the URL above.
