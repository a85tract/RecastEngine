# RecastEngine site

The public site of SciRecast, served by GitHub Pages from this `gh-pages`
branch at <https://a85tract.github.io/RecastEngine/>. The engine's code lives
on `main`.

No build step. `index.html` is the home page, styled by `assets/css/home.css`
(after the freeCAM docs); `getting-started.html` and `elm-blodgett.html` use
`assets/css/site.css` and `assets/js/site.js`. `.nojekyll` tells Pages to serve
the files as they are. To preview:

```bash
python3 -m http.server 8000
```

The old address, <https://a85tract.github.io/SciRecast/>, redirects here.
