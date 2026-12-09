---
layout: default
title: Demos
permalink: /demos/
---
{% capture page_markdown %}{% include_relative README.md %}{% endcapture %}
{{ page_markdown | markdownify }}

## Open the development notebooks

View each notebook rendered in your browser:

- [Demo 1 — Core MSSP loop](https://nbviewer.org/github/Marchev-Science/pymssp/blob/main/demos/demo_1.ipynb)
- [Demo 2 — Vectorised OLS](https://nbviewer.org/github/Marchev-Science/pymssp/blob/main/demos/demo_2.ipynb)
- [Demo 3 — GPU acceleration and VRAM overflow](https://nbviewer.org/github/Marchev-Science/pymssp/blob/main/demos/demo_3.ipynb)
