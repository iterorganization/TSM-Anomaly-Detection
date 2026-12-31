tsmadkit
========

``tsmadkit`` provides the core abstractions used by anomaly detection algorithms.

Main classes
------------

Every detector is a subclass of ``AnomalyDetection``, and its ``detect()``
method returns an ``AnomalyResult``. Both classes are imported directly from
``tsmadkit``.

.. automodule:: tsmadkit
   :members:
   :imported-members:
   :undoc-members:
   :private-members: _tsm_poz_execute
   :show-inheritance:

Core modules
------------

.. automodule:: tsmadkit.config
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: tsmadkit.signals
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: tsmadkit.data
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: tsmadkit.io
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: tsmadkit.state
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: tsmadkit.preprocessing
   :members:
   :undoc-members:
   :show-inheritance:
