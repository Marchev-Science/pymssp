---
layout: default
permalink: /
---
{% capture page_markdown %}{% include_relative README.md %}{% endcapture %}
{{ page_markdown | markdownify }}

## View the example notebooks

- [example_bikes.ipynb — Bike-sharing demand regression](example_bikes.ipynb)
- [example_housing.ipynb — California housing prices](example_housing.ipynb)
- [california_housing.ipynb — Minimal housing walkthrough](california_housing.ipynb)
- [test_boosting.ipynb — MSSP boosting experiment](test_boosting.ipynb)
