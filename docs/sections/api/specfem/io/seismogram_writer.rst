
.. _io_seismogram_writer:

``specfem::io::seismogram_writer``
==================================

The assembly adapter synchronizes receiver samples, optionally gathers them
to the main rank, and selects the stations each rank writes. It delegates
ASCII and SAC output to the seismogram module.

.. doxygenclass:: specfem::io::seismogram_writer
    :members:
