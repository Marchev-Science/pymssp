---
layout: default
permalink: /
---
{% capture page_markdown %}{% include_relative README.md %}{% endcapture %}
{{ page_markdown | markdownify }}

## Open example notebooks

View the notebooks rendered in your browser:

- [Bike-sharing regression example](https://nbviewer.org/github/Marchev-Science/pymssp/blob/main/example_bikes.ipynb)
- [California housing example](https://nbviewer.org/github/Marchev-Science/pymssp/blob/main/example_housing.ipynb)
- [Minimal California housing walkthrough](https://nbviewer.org/github/Marchev-Science/pymssp/blob/main/california_housing.ipynb)
- [Boosting experiment](https://nbviewer.org/github/Marchev-Science/pymssp/blob/main/test_boosting.ipynb)
