{{ fullname | escape | underline }}

.. automodule:: {{ fullname }}
   :members:

{% if modules %}
.. rubric:: Modules

.. autosummary::
   :toctree:
   :recursive:
{% for item in modules %}
   {{ item }}
{%- endfor %}
{% endif %}
