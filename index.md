---
layout: default
permalink: /
---
{% capture page_markdown %}{% include_relative README.md %}{% endcapture %}
{{ page_markdown | markdownify }}

## View the example notebooks

- [example_bikes.ipynb — Bike-sharing demand regression](https://nbviewer.org/github/Marchev-Science/pymssp/blob/main/example_bikes.ipynb)
- [example_housing.ipynb — California housing prices](https://nbviewer.org/github/Marchev-Science/pymssp/blob/main/example_housing.ipynb)
- [california_housing.ipynb — Minimal housing walkthrough](https://nbviewer.org/github/Marchev-Science/pymssp/blob/main/california_housing.ipynb)
- [test_boosting.ipynb — MSSP boosting experiment](https://nbviewer.org/github/Marchev-Science/pymssp/blob/main/test_boosting.ipynb)
