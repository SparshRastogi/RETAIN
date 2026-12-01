# RETAIN project page

Static site served by GitHub Pages from this branch (`gh-pages`, root).

- `page.html` is the source; `index.html` is generated from it by `./build.sh`, which adds the document header.
- `static/demo.js` and the other `static/demo-*.js` files run the interactive demos. They read the replay data in
  `static/demo/` (memory replays of four Ego4D VQ2D streams, eight example queries and a memory-size sweep).
- `static/videos/` holds the rendered clips (H.264 mp4) and their posters; `static/images/` the paper figures.

The code for the method is on the `main` branch.
