# LLaVA-OneVision project pages

GitHub Pages publishes this directory directly from the main branch. Run `python -m http.server 8000 --bind 127.0.0.1 --directory docs/page` from the repository root to preview the site.

- [LLaVA-OneVision-2.5](index.html)
- [LLaVA-OneVision-2](ov2.html)
- [Projects and contributors](projects/index.html)

The OV2.5 page loads its video ribbon, figures, favicon and CSV from [anxiangsir/asset](https://github.com/anxiangsir/asset/tree/44729f52d147cc392fa4c6b72e580aa2e1bd1342/OneVision/OV2.5). To update them, publish the assets first, then replace the pinned commit in this directory. KaTeX and Three.js load from versioned npm URLs with integrity checks. Previewing the full site requires network access.
