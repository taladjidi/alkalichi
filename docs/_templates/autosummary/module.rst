{{ fullname | escape | underline }}

{# alkalichi re-exports the precision functions and documents them on its own page: one entry each keeps viewcode's links whole #}
.. automodule:: {{ fullname }}
   :members:
{%- if fullname == "alkalichi.precision" %}
   :exclude-members: get_precision, set_precision, using_precision
{%- endif %}

{% if modules %}
.. rubric:: Modules

.. autosummary::
   :toctree:
   :recursive:
{% for item in modules %}
   {{ item }}
{%- endfor %}
{% endif %}
