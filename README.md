# RecastEngine site

The public site of SciRecast, served by GitHub Pages from this `gh-pages`
branch at <https://a85tract.github.io/RecastEngine/>. The engine's code lives
on `main`.

No build step. `index.html` is the home page and `getting-started.html` the guide, both
styled by `assets/css/home.css` (after the freeCAM docs), with
`assets/js/roadmap.js` marking the section being read. ELM at Blodgett lives
on DiffELM's own site, <https://a85tract.github.io/diffELM/>. `.nojekyll` tells Pages to serve
the files as they are. To preview:

```bash
python3 -m http.server 8000
```

