"""
Beam merging in a multi-element spectrometer
--------------------------------------------

Both scripts use the 3-by-3 Si(444) analyzer from
``06_AnalyzerBent1D`` and pass the list of reflected beams to a single
``Screen.expose(beam=...)`` call.

Use ``--geometry von-hamos``, ``--geometry johann``, or
``--geometry johansson`` to choose the crystal geometry. The default is
von Hamos. When calling ``build_beamline()`` from Python, pass the same choice
as ``geometry='johansson'``, for example.

* ``01_shared_source.py`` shines one broad beam onto all nine crystals. The
  branches share the source's ray indices, and each ray can hit at most one
  crystal. The detector merges the branches by ray index and keeps one output
  ray per source ray.
* ``02_source_per_crystal.py`` uses nine sources at the sample position, each
  aimed at one crystal with a divergence matched to that crystal. The samples
  are independent, so the detector concatenates the nine reflected beams. This
  uses fewer generated rays because each source samples a smaller solid angle.

Run either script to open xrtQook. The ``beam`` input of the Detector's
``expose`` method starts with all nine crystal reflections selected. Use
**Apply** to update the detector image and keep the picker open while trying
different subsets. **OK** applies and closes, and **Cancel** discards changes
made since the last apply.

In the shared-source example, Glow starts with **Good** and **Out** visible.
Each crystal sees every source ray, so enabling **Over** in **Ray Visibility**
also shows rays that pass beyond the crystal without hitting it. Use the
**Rays** and **Footprint** columns to toggle paths and footprints independently.

Pass ``--no-gui`` to trace once and compare the generated, merged, and reflected
ray counts.

Foil wheel
~~~~~~~~~~

Open ``filter_carousel.xml`` in xrtQook to see a single source and six foil
branches merged at the exit screen. On the **Stages** tab, change
``Foil_carousel.position`` in 60-degree steps to put a different foil in the
beam and compare transmission.
"""
