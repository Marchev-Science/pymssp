---
layout: default
title: Demos
permalink: /demos/
---
{% capture page_markdown %}{% include_relative README.md %}{% endcapture %}
{{ page_markdown | markdownify }}

## Open the development notebooks

View each notebook rendered in your browser:

- [Demo 1 — Core MSSP loop](demo_1.html)
- [Demo 2 — Vectorised OLS](demo_2.html)
- [Demo 3 — GPU acceleration and VRAM overflow](demo_3.html)
