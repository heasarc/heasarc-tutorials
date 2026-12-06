---
authors:
- name: David Turner
  affiliations: ['University of Maryland, Baltimore County', 'HEASARC, NASA Goddard']
  email: djturner@umbc.edu
  orcid: 0000-0001-9658-1396
  website: https://davidt3.github.io/
- name: Antara Basu-Zych
  affiliations: ['University of Maryland, Baltimore County', 'HEASARC, NASA Goddard']
  orcid: 0000-0001-8525-4920
  website: https://science.gsfc.nasa.gov/sci/bio/antara.r.basu-zych/
- name: Tess Jaffe
  affiliations: ['HEASARC, NASA Goddard']
  orcid: 0000-0003-2645-1339
  website: https://science.gsfc.nasa.gov/sci/bio/tess.jaffe
- name: Mike Corcoran
  affiliations: [The Catholic University of America, 'HEASARC, NASA Goddard']
  orcid: 0000-0002-7762-3172
  website: https://science.gsfc.nasa.gov/sci/bio/michael.f.corcoran
date: '2026-12-06'
execution:
  cal-files:
    xmm-ccf: false
    chandra: false
    xspec-models: false
  dependencies: [workshops/cassiopeiaa_evolution_chandra/1-data-acquisition-full-guide.md]
  cache_outputs: [casa_output/CasA-filtered-selected-chandra-observations.csv]
file_format: mystnb
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.17.3
kernelspec:
  display_name: heasoft
  language: python
  name: heasoft
title: Full Guide 2 - Watching a supernova remnant evolve!
---

# Full Guide 2 – Watching a supernova remnant evolve!

## Learning Goals

By the end of this tutorial, you will be able to:

- Make cutout images of Cas A from 20+ years of available Chandra observations.
- Put the images together to create a movie.

## Introduction

This notebook follows the `1-data-acquisition-full-guide` tutorial, which downloaded publicly available Chandra
observations of **Cas A**. The previous tutorial _must be run first or this notebook will not work_.

Throughout this notebook we will rely heavily on the `astropy` module (think of it as the core library for
astronomy/astrophysics in Python) to handle coordinates, tables, FITS files, and image visualization.

### Inputs

- The name of the target source, in this case **Cas A**.
- Chandra images downloaded by the previous full guide.

### Outputs

- Visualizations of individual Chandra images.
- A GIF (shown in the notebook, and saved to disk) of Cas A's X-ray evolution.

### Runtime

As of 6th December 2026, this notebook takes ~2 minutes to run to completion on Fornax using the 'small' server with 8GB RAM/ 2 cores.


## Imports

```{code-cell} python
import os
from pprint import pprint  # Pretty-prints dictionaries and nested objects
from warnings import filterwarnings

import astropy.io.fits as fits
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.nddata import Cutout2D  # Extracts 2D cutouts from images with WCS
from astropy.table import Table
from astropy.time import Time
from astropy.units import Quantity
from astropy.visualization import (  # Tools for scaling/stretching image pixel values
    ImageNormalize,
    LogStretch,
    ManualInterval,
    MinMaxInterval,
)
from astropy.wcs import WCS, FITSFixedWarning
from IPython.display import Image  # Displays saved GIF/image files inline in notebooks
from matplotlib import animation  # Builds frame-by-frame animations/movies
from matplotlib.cm import ScalarMappable  # Maps data values to a standalone colorbar
from matplotlib.patches import Circle  # Draws circular regions on matplotlib plots
from tqdm import tqdm  # Displays progress bars for loops

filterwarnings("ignore", category=FITSFixedWarning)
```

### Configuration

```{code-cell} python
:tags: [hide-input]

# -------------- Set paths and create directories --------------
# Set up the path of the directory into which we previously downloaded Chandra data
if os.path.exists("../../../_data"):
    ROOT_DATA_DIR = os.path.join(os.path.abspath("../../../_data"), "CasA-Chandra", "")
else:
    ROOT_DATA_DIR = "CasA-Chandra/"

# Whatever the data directory is, make sure it is absolute.
ROOT_DATA_DIR = os.path.abspath(ROOT_DATA_DIR)

# This data path constant is pointing to where the individual images (as opposed to
#  whole observations) are stored.
IMS_ROOT_DATA_DIR = os.path.join(ROOT_DATA_DIR, "individual_files")

# And this one is where we stored the few whole observation directories we
#  downloaded as a demonstration
OBS_ROOT_DATA_DIR = os.path.join(ROOT_DATA_DIR, "full_obs_data_dirs")

# Make sure the download directory exists.
if not os.path.exists(IMS_ROOT_DATA_DIR):
    raise FileNotFoundError(
        f"The {IMS_ROOT_DATA_DIR} directory does not exist - you "
        f"must run the notebooks in order."
    )

# Finally set and create the output directory, into which we will
#  save any files we create
ROOT_OUT_PATH = os.path.abspath("casa_output")
# Make sure the download directory exists.
if not os.path.exists(ROOT_OUT_PATH):
    raise FileNotFoundError(
        f"The {ROOT_OUT_PATH} directory does not exist - you "
        f"must run the notebooks in order."
    )
# --------------------------------------------------------------
```

***

## 1. Defining our target name and position

Section 1.1 of the previous workshop notebook -
'{doc}`Full Guide 1 – Identifying and downloading Chandra observations <1-data-acquisition-full-guide>`' - discussed
how we look up Cassiopeia A's coordinate in some detail. Here we use the same method to fetch the coordinate:

```{code-cell} python
SRC_NAME = "Cas A"

SRC_COORD = SkyCoord.from_name(SRC_NAME, frame="icrs")
SRC_COORD
```

```{seealso}
Cassiopeia A's coordinates (seen above in the RA-Dec system) are [111.7376, -2.1345]$^{\circ}$ when written in the _galactic_
coordinate system; the first number is galactic _longitude_ (_l_) which describes how east or west an object is of the
line between the Sun and the center of the Milky Way; the second number is galactic _latitude_, which describes how north
or south an object is from the plane of our galaxy (see the [Galactic coordinate system Wikipedia article](https://en.wikipedia.org/wiki/Galactic_coordinate_system)
for more information).

These galactic coordinates place Cas A in the 'Perseus arm' of our galaxy, at a latitude close to zero, so not
significantly above or below the flat disk of our galaxy.
```

## 2. Loading our observation information table

In '{doc}`Full Guide 1 – Identifying and downloading Chandra observations <1-data-acquisition-full-guide>`', we saved
information about selected Chandra observations to a CSV file, including:
- **obsid** - Unique identifier of the Chandra observation described by the table row.
- **ra/dec** - The right-ascension and declination of the observation's aim point.
- **detector** - Which Chandra instrument was used for the observation.
- **exposure** - How long Chandra was observing.
- **img_file_name** - A column we added in the last notebook, giving the name of the image file we downloaded.

This file is loaded using Astropy's `Table.read(...)` function (we used its `Table.write()` counterpart to create
this file in the last notebook). We pass the file path and tell the `Table.read(...)` function that `obsid` column
entries should be loaded as strings:

```{code-cell} python
obs_table_path = os.path.join(
    ROOT_OUT_PATH, f"{SRC_NAME.replace(' ', '')}-selected-chandra-observations.csv"
)

obs_table = Table.read(obs_table_path, converters={"obsid": str})
obs_table[:5]
```

```{admonition} Extra Task
:class: seealso
You could test what happens if you remove the `converters={"obsid": str}` in the `read(...)` call above - see
if you can spot the difference in the ObsID column. Just make sure to put it back to what it was and re-run
before proceeding with this demonstration!
```

### 2.1 Ordering observations by start time

Since our end goal is to take our Chandra images and make a movie of Cassiopeia A's expansion, we should ensure
that those images are _time ordered_. Using the `Table.sort('time')` method will sort the whole table into
the ascending order of the _time_ column (you could call `Table.sort('time', reverse=True)` if you wanted _descending_
order):

```{code-cell} python
# Sorting an astropy Table is an 'in place' operation, so we don't assign the
#  return to a variable (there is no return)
obs_table.sort("time")
obs_table[:10]
```

```{admonition} Extra Task
:class: seealso
You could test what happens if you sort the table by a column other than _time_. Don't forget to re-sort
by _time_ afterwards though, otherwise your GIF will not be showing the evolution of Cas A correctly!
```

## 3. Loading Chandra FITS images

FITS (or 'Flexible Image Transport System') is a very versatile file format, used almost ubiquitously in the astronomy
community. It can be used to store anything from **images**, to spectra, to tables of catalog information, to
**event lists** (restricted to high-energy missions, and one of the things that makes archival X-ray and Gamma-ray
data so flexible and useful for serendipitous science).

Our goal for this notebook is to examine how Chandra's view of Cas A has changed over ~2-decades worth of
observations - we need to make nice-looking visualizations of the images.

```{seealso}
Many astronomers use a tool called [SAOImage DS9](https://sites.google.com/cfa.harvard.edu/saoimageds9), which has a
graphical user interface (GUI), to quickly look at FITS images outside of a Python environment. In Python, however, we
can perform a lot of analysis that is not possible through DS9.
```

### 3.1 Opening a FITS file in Python using `astropy`

The `astropy` module contains a powerful submodule (`astropy.io.fits`) for interacting with FITS files - "_interacting_",
in this case, covers everything from reading data from the various storage structures that FITS files can contain, to
making completely new files, to modifying existing ones.

To illustrate the use of `astropy.io.fits`, we will load a small number of files from the two full observation
data directories we downloaded as a demonstration in {doc}`Full Guide 1 <1-data-acquisition-full-guide>` of this
workshop.

First, we will scan the full observations directory to list directory names (which should be Chandra ObsIDs) and
dynamically choose the first ObsID in the list for our demonstration:

```{code-cell} python
demo_obs_id = [
    en.name for en in os.scandir(OBS_ROOT_DATA_DIR) if en.is_dir() and len(en.name) == 5
][0]
demo_obs_id
```

Set up a variable containing the full path to the chosen ObsID directory:

```{code-cell} python
demo_dir = os.path.join(OBS_ROOT_DATA_DIR, demo_obs_id)
```

### 3.2 Let's look at an **event list**

The first type of file we will load is called an **event list**.

Event lists are the foundation of observational high-energy astrophysics. They contain information like the time,
position, and energy of *every* photon that makes it to the detector. Therefore, these datasets contain the most
complete information and can be organized and simplified to produce science data products like images, spectra and
lightcurves.

We set up a full path to the events list file, dealing with the dynamic nature of Chandra archive file names (discussed in
the first notebook) by modifying the image file name we already stored in the observation table:

```{code-cell} python
demo_evt_name = obs_table[obs_table["obsid"] == demo_obs_id]["img_file_name"][
    0
].replace("cntr_img2", "evt2")
demo_evt_path = os.path.join(demo_dir, "primary", demo_evt_name)
```

FITS files are made up of several _Header Data Units_ - there are different types of
HDU that store images and tables, and a 'primary' HDU (_always_ an image HDU, though it doesn't have to contain any
image data) which is always the first entry, and contains information about the contents of the rest of the FITS file. We
can see below that our demonstration event list has three different `BinTableHDU`s (they store table data).

Additionally, each HDU in a FITS file is assigned a name:

```{code-cell} python
with fits.open(demo_evt_path) as evto:
    # Add a newline to separate the two prints
    print(evto, "\n")

    # Iterate through the HDUs
    for cur_hdu in evto:
        print(cur_hdu.name)
```

You'll notice we have used a `with` statement - this is a **"context manager"**. In this case it ensures that the
'file handler' set up by `fits.open(...)` to read data from the FITS file is closed when we reach the end of the
code block indented in the `with`.

Leaving file handler connections open means that you can fetch information from the file multiple times without
re-reading it (which takes time) - for example first loading the header that describes a FITS image's properties, then
later reading in the data. If the file handler had closed, you would have to re-open the file using the `fits.open(...)`
call again.

**However**, there are significant caveats to leaving FITS files open (which is why the `with` context manager is considered best practise):
1) If you leave a lot of connections to different files **open** (and it is common to want to read from many 10s of files, sometimes significantly more, during an analysis) then that can negatively impact the performance of your file system (reading and writing all files will get slower).
2) Operating systems impose hard limits on how many files can be 'open' at once (though the number is normally quite large, so unlikely to be a problem for a notebook like this).
3) Every connection will use up some of your RAM (system memory), which is a finite resource, particularly on smaller Fornax server instances.


Returning to our event list FITS file; the time, energy, position, and more, of each detected photon is stored in the
"EVENTS" HDU, so we'll focus on that for our demonstration.

The two most important properties of an `astropy` HDU are `.header` and `.data`; the header typically contains
metadata, like what the FITS file's ObsID is or which telescope was used to make it. All HDUs have a header, and most
will have data associated; the first HDU in a FITS file (a `PrimaryHDU` in Astropy), however, _won't always_ have data
associated.


Let's take a look at a small slice of this `BinTableHDU`'s header (sliced because its over 500 rows long).

Exactly what a header contains depends on the type of HDU it belongs to, the software that created it, and the
mission it was created for (though there is a FITS _standard_ that the structure of each file, header, etc. must follow
to be considered a valid FITS file). In our slice we can see the beginnings of table column definitions that define the
names, data types, and minimum/maximum values of columns in this HDU's data.

At the bottom of the cell, we also demonstrate that the header keys (e.g. XTENSION, BITPIX, etc.) can be used to access
their corresponding values by indexing with them:

```{code-cell} python
with fits.open(demo_evt_path) as evto:
    # Using pprint (pretty print) because it makes the headers easier to read
    pprint(evto["EVENTS"].header[:30])

    # Adding a blank space, for clarity.
    print("\n")

    print(
        "The value assigned to the TTYPE5 header key is:",
        evto["EVENTS"].header["TTYPE5"],
    )
```

```{tip}
The built-in Python function `dir(<put Python object here>)` is a **very** useful way of learning your way around a
new-to-you type of object (a `BinTableHDU` instance, for example), as it will list all of the functions, attributes,
and properties of the object. Try it out!
```

Now, onto the `.data` property. While the _contents_ of a header will change depending on the type of HDU it is a part
of, the _form_ of the header will not. That is not true for the `.data` property, as different types of HDU represent
fundamentally different kinds of data - an events list takes the form of a table, with named columns, potentially with
different data types (strings, integers, floats, etc.); an image, as we'll see very soon, takes the form of an array,
with no named columns or rows, and a uniform, numerical, data type.

Below, we wrap the `.data` property of the `BinTableHDU` in a `Table`, as they are nicer to work with. We also include
a `print` of the `.data` property of the `PrimaryHDU`, to show that in this case there is no data associated:

```{code-cell} python
with fits.open(demo_evt_path) as evto:
    print(evto["PRIMARY"].data, "\n")

    print(evto["EVENTS"].data[:3], "\n")

    evto_table = Table(evto["EVENTS"].data)

evto_table
```

Every entry in this table represents an _event_ recorded by the detector, each of which would represent a separate
high-energy photon (in a perfect world). The reality is a little different, and some of these events will actually
represent high energy particles like cosmic rays, multiple detections of the same photon/particle, or multiple photons
combined into one detection. We have various techniques for cleaning event lists so that the vast majority of
non-photon-events are removed however, and we are then left with a dataset that tells us:
1) The **arrival time** of each individual event; the _time_ column.
2) **Where on the detector each photon landed**; _detx_ and _dety_ columns. For missions that _focus_ the light using X-ray optics (as opposed to just gathering light from a swathe of the sky and lumping it together - non-imaging missions) we can map the detector positions of photons to locations on the sky; the _x_ and _y_ columns give event positions in a coordinate position that can be transformed to RA-Dec coordinates, as the _detx_ and _dety_ coordinate system has been rotated to align with the RA-Dec coordinate system orientation.
3) The **energy of the incident photon**; the _energy_ column in Chandra-ACIS event lists (though in other mission's event lists it is more common to only see the _pha_ or _pi_ columns, which are detector measurements of the 'strength' of each photon's detection signal that map to energy), and have to do the conversion yourself.

With all that information, you can see why X-ray and Gamma-ray observations are so powerful for archival work - by binning
the event list in **2D** using the _x_ and _y_ columns, we can make an **image**! Then, by binning the events in **1D** using
the _time_ and _energy_ columns, we can make **lightcurves** (which show how the brightness of a target changes with time, if
it does at all) and **spectra** (the brightness of a target at different energies, which tells you a lot about the
emission mechanisms in your target) separately. Additionally, using the event position information, we can filter the
event list to only select events from a region around our target, to avoid including irrelevant emission in our
lightcurves and spectra.

The energy and positional information can also be combined to make images only within specific energy bands (filters),
**after the observation has been made**. Most non-photon-counting (e.g. infrared, optical) observations have to decide
which filters to use **before** they make their observations.

Recording all this information about individual X-ray/Gamma-ray photons is possible only because they are _so high-energy_
that an individual incident photon can cause a detectable charge to accumulate in the detector, whereas lower-energy
(longer-wavelength; e.g. infrared, optical) observations have to "integrate" for some amount of time for charge to
accumulate from multiple photon arrivals - they then can't measure the properties of individual photons, and lose the
flexibility of an event list.

All the information we gain from observing our lovely X-ray/Gamma-ray photons does come at a cost though - _because_
they are so high-energy, it is actually very difficult to **focus** these photons, which means X-ray and Gamma-ray
observations cannot attain the high level of spatial (also described as "angular") resolution possible for
longer-wavelength telescopes. The optics in a focusing X-ray telescope look nothing like those of an optical telescope.

### 3.3 The anatomy of a FITS image

Our goal is to use the Chandra FITS images downloaded in {doc}`Full Guide 1<1-data-acquisition-full-guide>` to
make a GIF of Cas A's evolution. Now we'll learn how to use `astropy` to read a FITS _image_ file in, as opposed
to the event list table file we loaded above.

First of all, we set up the `demo_img_path` variable - the path to an image file we previously downloaded:

```{code-cell} python
demo_img_path = os.path.join(
    demo_dir,
    "primary",
    obs_table[obs_table["obsid"] == demo_obs_id]["img_file_name"][0],
)
```

Our image file contains **three** HDUs:
- The first, _primary_, HDU contains the image data array we want to use.
- Then there are **two table HDUs**. This is common for high-energy mission data files, as we sometimes wish to keep information about what events, data, or filtering operations were used to generate an image, alongside it, in the same file.

Both tables contain "good time interval" (GTI) information, which specifies which time periods of
the observation the events used to make the image were extracted from. Sometimes we need to filter out large
chunks of an observation because they were too noisy, or negatively affected in some way - we do that by defining
these GTIs:

```{code-cell} python
with fits.open(demo_img_path) as imgo:
    # Add a newline to separate the two prints
    print(imgo, "\n")

    for cur_hdu in imgo:
        print(cur_hdu.name)
```

```{seealso}
The `fits.open(...)` function has many configurable options that can help to optimize its performance for reading in
large images, remote files, etc. - wading in to all those options is outside the scope of this workshop, but see
[the `astropy.io.fits` documentation](https://docs.astropy.org/en/stable/io/fits/index.html) for more information.
```

#### 3.3.1 Data

The `.data` property of the image's `PrimaryHDU` returns a standard `numpy` array, providing the integer number of
_counts_ (photons) detected in each pixel. Below we show a 2D slice of values around the center of the image (as this
image is 1024x1024 pixels, the center is at [512, 512]):

```{code-cell} python
with fits.open(demo_img_path) as imgo:
    demo_img_arr = imgo["PRIMARY"].data

    print(type(demo_img_arr), "\n")

    print(demo_img_arr.shape, "\n")

    print(demo_img_arr[462:562, 462:562])
```

#### 3.3.2 Header

Now looking at the image's header, we show a 20-long slice of entries (the whole header is much longer). If you
compare this to the event list _table_ header, you'll likely notice some differences - for instance, the first entry of
the events list table header was `XTENSION` (with the value set to "BINTABLE"), whereas that entry is missing entirely
here because this is the _primary_ HDU, which according to the FITS standard can **only** contain image (or N-dimensional
array) data, or no data at all.

The NAXIS1 and NAXIS2 values (describing the dimensions of the data array stored in the HDU) give the shape of the image
data array. Image headers also include information to help identify the telescope, instrument, ObsID, etc. (many _table_
headers also include this information):

```{code-cell} python
with fits.open(demo_img_path) as imgo:
    pprint(imgo["PRIMARY"].header[:20])

    print("\n------------------------------------------------\n")

    print(f"This image's header has {len(imgo["PRIMARY"].header)} entries.")
    print(f"This image's telescope is {imgo["PRIMARY"].header['TELESCOP']}")
    print(f"This image's instrument is {imgo["PRIMARY"].header['INSTRUME']}")
    print(f"This image's ObsID is {imgo["PRIMARY"].header['OBS_ID']}")
    print(f"This image's target is {imgo["PRIMARY"].header['OBJECT']}")
    print(f"This image's observer is {imgo["PRIMARY"].header['OBSERVER']}")
```

#### 3.3.3 World Coordinate System (WCS) - constructed from header

When we examined an [event list in a previous subsection](#32-lets-look-at-an-event-list) we highlighted two sets of
column pairs that provided spatial information in different coordinate systems (_x_/_y_ and _detx_/_dety_). We also
mentioned RA-Dec coordinates a third, which is often the coordinate system we ultimately want to end up in, as it
describes positions on the actual sky.

When it comes to images, we have at least one more to think about - the _image pixel_ coordinate system, which is often
a binned version of the _x_-_y_ system. **We clearly need to be able to convert between all these coordinate systems**.

In astronomy, a "World Coordinate System" (or WCS) describes the mapping between two coordinate systems. They can be
stored in FITS files, and `astropy` provides a nice interface to them.

We won't be diving deep into the fundamentals of WCSes in this workshop, as they are far too complicated, and even
professional astronomers can have trouble with them. Instead, we'll show how WCS information is stored inside the
header of a FITS file (our image, specifically).

A FITS header can (and often does) contain multiple WCSes. Our Chandra images contain:
1. A WCS that can convert between the X-Y (what we saw in the event list, similar to detector coordinates but rotated to be aligned with RA-Dec's definition of north) and image pixels.
2. Another WCS that can convert between _RA-Dec_ and image pixels.

Headers defining both of those WCSes are printed separately below. Focusing particularly on the second block of headers
(for the RA-Dec ↔ image pixel WCS), we can see (for each axis of the coordinate systems):
- **CTYPE\<N\>** - In this case describes the type of projection (mapping) between RA-Dec and the pixel coordinates (which are cartesian) for one of the axes (this is why there are two sets of each of these headers, one for image x pixels and one for image y pixels).
- **CRVAL\<N\>** - Gives us a 'reference' value for the RA or Dec axis of the coordinate system.
- **CRPIX\<N\>** - Tells us the image pixel coordinate that corresponds to the RA-Dec reference value given in the last header.
- **CDELT\<N\>** - Defines the change in RA or Dec (in degrees) that comes from moving one pixel in the x or y image pixel directions.

```{code-cell} python
with fits.open(demo_img_path) as imgo:
    # .header.index(...) finds the integer position of a key so we can slice out
    #  just the two WCS blocks (bounded by MTYPE1, MTYPE2, and CUNIT2 in Chandra
    #  headers)
    xy_wcs_start_ind = imgo["PRIMARY"].header.index("MTYPE1")
    xy_wcs_stop_ind = imgo["PRIMARY"].header.index("MTYPE2")

    pprint(imgo["PRIMARY"].header[xy_wcs_start_ind:xy_wcs_stop_ind])

    print("\n------------------------------------------------\n")

    radec_wcs_stop_ind = imgo["PRIMARY"].header.index("CUNIT2") + 1

    pprint(imgo["PRIMARY"].header[xy_wcs_stop_ind:radec_wcs_stop_ind])

    # Assign the header to a variable so we use it in the next demonstration step
    demo_img_hdr = imgo["PRIMARY"].header
```

You may well be happy to hear that, with `astropy`, we don't have to deal with setting up WCSes directly (for images
at least). Instead, we can use the `WCS` class - feeding it an image header will let it pick out the relevant entries
and automatically construct a WCS (**by default, the WCS that maps between RA-Dec and image pixels**):

```{code-cell} python
demo_wcs = WCS(demo_img_hdr)
print(demo_wcs)
```

We can use that `WCS` object with the `astropy` `SkyCoord` class we've already touched upon (the `SRC_COORD` constant
we set up at the beginning of a notebook is a `SkyCoord` instance) to convert between image pixel coordinates and
RA-Dec (and vice versa):

```{code-cell} python
print(SRC_COORD.to_pixel(demo_wcs), "\n")

print(SkyCoord.from_pixel(600, 600, wcs=demo_wcs))
```

### 3.4 Extracting relevant information from our Chandra image files

Now that we've discussed the contents of a FITS file, we will load images for all the entries in our table of selected
observations (`obs_table`). Relevant information from image headers, and the image data arrays, will be stored in a
Python dictionary `all_loaded_img_info` for easy access later in the notebook.

Alongside the image data, WCS, exposure time, and observation date, we include a `"count_rate": False` entry for each
observation. Later in [Section 4.3](#how-do-we-normalize-the-images-by-their-exposure-time) we will divide the image
arrays by their exposure times to convert them to count-rate, and this boolean flag will stop us from accidentally
dividing by the exposure time more than once if that cell is re-run:

```{code-cell} python
all_loaded_img_info = {}

with tqdm(desc="Loading Chandra images into memory", total=len(obs_table)) as onwards:

    # Iterating through every row in the table of observations
    for cur_obs_row in obs_table:
        cur_obs_id = cur_obs_row["obsid"]

        cur_img_file_name = cur_obs_row["img_file_name"]
        cur_img_full_path = os.path.join(
            IMS_ROOT_DATA_DIR, cur_obs_id, cur_img_file_name
        )

        with fits.open(cur_img_full_path) as cur_imgo:

            cur_wcs = WCS(cur_imgo[0].header)
            cur_exposure = cur_imgo[0].header["EXPOSURE"]
            cur_obs_date = cur_imgo[0].header["DATE-OBS"]

            all_loaded_img_info[cur_obs_id] = {
                "data": cur_imgo[0].data,
                "wcs": cur_wcs,
                "exp": cur_exposure,
                "obs_date": cur_obs_date,
                "count_rate": False,
            }

        onwards.update(1)
```

```{note}
As well as indexing HDUs by their string name (e.g. `cur_imgo["PRIMARY"]`), you can index them with integers — because
the primary HDU is always the first entry in a FITS file, `cur_imgo[0]` is equivalent to `cur_imgo["PRIMARY"]`.
```

## 4. Visualizing the images side-by-side

We can now start looking at the Chandra images for signs of Cas A's evolution!

Eventually we're going to visualize that evolution with an animation, showing the changes over ~2-decades worth of Chandra
observations. Before that, however, we want to look at the images individually.

This section will demonstrate how to display nice-looking X-ray images using `matplotlib` (very commonly used Python
plotting module) and `astropy`. This will include learning about 'stretching' or 'scaling' your data using mathematical
functions to visually highlight certain features.

### 4.1 Visualizing image arrays using matplotlib

Using `matplotlib` (or more specifically `pyplot`, usually imported as `from matplotlib import pyplot as plt`), makes
it very easy to visualize images stored as `numpy` arrays. This involves:
1. Setting up a figure
2. Using the `plt.imshow(...)`function to plot the array.
3. Adding a colorbar with `plt.colorbar(...)`to illustrate how colors correspond to pixel values.
4. Displaying the figure with `plt.show()`

When calling `plt.imshow(...)` we set `origin='lower'` so that our image is shown the right way up - this argument
places the [0, 0] index of the `numpy` array in the _bottom left_ corner of the displayed image, which is how arrays
from FITS images are meant to be displayed.

We choose a color map called 'gnuplot2' (see [this `matplotlib` documentation](https://matplotlib.org/stable/users/explain/colors/colormaps.html#overview)) for an explanation, and full list,
of built-in color maps):

```{code-cell} python
plt.figure(figsize=(6, 4.5))
plt.axis("off")

plt.imshow(demo_img_arr, origin="lower", cmap="gnuplot2")

demo_cbar = plt.colorbar()
demo_cbar.set_label("Count", fontsize=15)

plt.tight_layout()
plt.show()
```

We can see a few features in the image above, but there isn't much contrast, and there are a lot more low-brightness
features to see. Though most of the pixels have relatively low values, some pixels have much higher values:

```{code-cell} python
# Calculate mean value of every pixel that _isn't_ zero
demo_im_mean_cnt = np.mean(demo_img_arr, where=(demo_img_arr != 0)).astype(int)

print(f"The mean pixel value (excluding zeros) is {demo_im_mean_cnt}")
print(f"The maximum pixel value is {np.max(demo_img_arr)}")
```

Those pixels with high values are being assigned the high-contrast colors (pinks, oranges, and yellows in this
colormap). That means that many of the pixels that show the interesting detail and spatial structure of this supernova
remnant are consigned to the low-contrast blues.

This is a common issue when examining X-ray observations of extended sources, and actually has its root in the physics
of some X-ray emission mechanisms (we won't go into that in this workshop). The solution is to change the scaling, or
stretch, of the mapping between pixel values and colors. The easiest way to stretch the image in Python is to use the
`astropy.visualization` submodule ([see this documentation for a more detailed explanation of what `astropy` can do
with respect to image stretching](https://docs.astropy.org/en/stable/visualization/normalization.html)).

Here we define an `astropy` `ImageNormalize` object (which was designed to be compatible with `plt.imshow(...)`'s
`norm=` argument) - once set up it will take an input and normalizes it so that it has a value between **0** and
**1**. Exactly how it does that is defined by how it is configured; i.e. how the lower and upper _input values_ that
map to **0** and **1** are defined, and whether the relationship between input values and **0-1** output values is
linear. We configure it by passing the following:
- `data=demo_img_arr` - The image data array (used by the interval).
- `interval=MinMaxInterval()` - Sets up and passes a `MinMaxInterval()` interval object, which sets the _input_ data interval between which values will be normalized to between **0** and **1**. There are different varieties of interval class (and one can specify the values manually), but this one just looks at the input given to `data=` and finds its minimum and maximum values.
- `stretch=LogStretch()` - Tells the normalizer that the relationship between _input_ values within the **interval**, and output values between **0** and **1** should be logarithmic.

We show the normalized results of two fake count values as a demonstration (**if no stretch were applied the second printed value
would be twice as large as the first**):

```{code-cell} python
demo_norm = ImageNormalize(
    data=demo_img_arr, interval=MinMaxInterval(), stretch=LogStretch()
)

print(demo_norm(300), "\n")
print(demo_norm(600))
```

Now we use much the same plotting commands as before, but this time include the `norm=demo_norm` argument in the call
to `plt.imshow()`. It becomes much easier to see the various X-ray emission features of Cas A. If you look at the
colorbar on this plot, and compare it to the one above, you'll see the difference that our log stretch has made to the
mapping between color and pixel value:

```{code-cell} python
plt.figure(figsize=(6, 4.5))
plt.axis("off")

plt.imshow(demo_img_arr, origin="lower", norm=demo_norm, cmap="gnuplot2")

demo_cbar = plt.colorbar()
demo_cbar.set_label("Count", fontsize=15)

plt.tight_layout()
plt.show()
```

```{admonition} Extra Task
:class: seealso
The `astropy.visualization` submodule includes several other stretch classes
([this documentation](https://docs.astropy.org/en/stable/visualization/ref_api.html#classes)
shows a list of them, amongst other classes) that could be imported and used in place of `LogStretch` - this includes
a `LinearStretch` class that will apply no stretch at all. **As an extension to this notebook**, import one of the
other stretches (e.g. `SqrtStretch`) and use it to normalize an image - how does it look different, and why?
```

### 4.2 How do we align, center, and crop the images?

When dealing with multiple observations of an object, we cannot guarantee that they will all be perfectly aligned - in
fact, it is incredibly unlikely that they will be. As such, we shouldn't just plot all the images as they are, because
any evidence of Cas A's expansion would likely be obscured by the misalignment that comes from the telescope being
oriented or pointed in slightly different directions.

To solve that problem, we're going to choose a single coordinate to center every image on, as well as setting up to cut
out only a section of each image - that way we can zoom-in on the more interesting parts of the observations. To demonstrate,
we'll set the central coordinate of our cutouts to `SRC_COORD` and specify that the side-lengths of the cutout should be
_200 pixels_ (**note that we'll also be able to specify the side-length in _angular units_ - degrees, arcminutes, etc.**):

```{code-cell} python
demo_central_coord = SRC_COORD
demo_img_side_length = 200
```

Below, we use yet another `astropy` function to create the cutouts - `Cutout2D`. It requires both an image data array
and the corresponding WCS (which we discussed in [an earlier section](#world-coordinate-system-wcs-constructed-from-header) of the notebook), so it can automatically
convert between image pixel and RA-Dec coordinate systems.

Some other arguments are also passed to fine tune its behavior:
- `mode='partial'` - This tells the function how to deal with a requested cutout that goes off the edge of actual size of the full image. The 'partial' option means that if _some_ of the requested cutout goes off the edge of the image, `Cutout2D` will make an array of the requested size, and fill any part of it that is off of the original image with the specified `fill_value`.
- `fill_value=0` -  This tells the function to use zero as the fill value in 'partial mode'.

We use our Python dictionary `all_loaded_img_info` to access the data and WCS information for the `demo_obs_id` dataset:

```{code-cell} python
demo_img_data = all_loaded_img_info[demo_obs_id]["data"]
demo_img_wcs = all_loaded_img_info[demo_obs_id]["wcs"]

# Create the cutout
demo_cutout = Cutout2D(
    demo_img_data,
    position=demo_central_coord,
    size=demo_img_side_length,
    wcs=demo_img_wcs,
    mode="partial",
    fill_value=0,
)
```

```{caution}
As with everything in science, a WCS' mapping between pixel and sky coordinates has uncertainties involved. In some
cases, particularly if you need to align different observations with the highest possible precision, those WCS
uncertainties have to be investigated. This is often achieved by choosing a set of small, bright, sources that are
present in both observations and adjusting the WCSes to produce the best alignment.

An 'astrometry correction' isn't necessary for this demonstration, but if you were performing real research on the
expansion of Cas A, you would probably want to do it.
```

The cutout's data array can be accessed using the `.data` property:

```{code-cell} python
demo_cutout.data
```

```{admonition} Extra Task
:class: seealso
**As an extension to this notebook**, you could take what you learned about visualizing X-ray images and try to
make a nice figure out of our demonstration cutout.
```

### 4.3 How do we normalize the images by their exposure time?

All the Chandra images of Cas A have different exposure times - a longer exposure time means the telescope collects
more photons, and the image pixel values are larger than a shorter exposure observation's at the same position. To make
an apples-to-apples comparison between observations we want a measurement of _flux_, in this case the number of photons
that were detected per second.

That way we can compare the same part of Cas A across different observations and see if it actually got brighter or
dimmer, without worrying that the change is just because the images were exposed for different times.

Since the images are in _counts_ we need to divide them by their exposure times. The 'proper' way to turn a counts image
into a rate image is to divide by an exposure map, which accounts for variations across the detector, though here
we'll just divide the counts images by the total exposure time in the FITS header as a simple approximation.

To avoid setting up a new array per observation, and thus using up more memory (RAM) than we have to, we're going to modify
the existing data arrays we stored in `all_loaded_img_info`. To make sure that we don't divide by exposure again
if we accidentally re-run this cell, we put a boolean variable in `all_loaded_img_info` that is False initially, and
set to True when the modification is made:

```{code-cell} python
for cur_obs_id in all_loaded_img_info:
    if not all_loaded_img_info[cur_obs_id]["count_rate"]:
        all_loaded_img_info[cur_obs_id]["data"] = (
            all_loaded_img_info[cur_obs_id]["data"]
            / all_loaded_img_info[cur_obs_id]["exp"]
        )
        all_loaded_img_info[cur_obs_id]["count_rate"] = True
```

As an example of how to access the data, we show the minimum and maximum values of a count-rate data array (using the
ObsID stored in the `demo_obs_id` variable):

```{code-cell} python
# Show the demo ObsID for context
print(demo_obs_id)

# Show the minimum and maximum values of the data array
print(all_loaded_img_info[demo_obs_id]["data"].min())
print(all_loaded_img_info[demo_obs_id]["data"].max())
```

### 4.4 Setting up for the side-by-side comparison figure

We're nearly ready to produce a figure that will compare images from all selected observations - we just
need to set up some variables to configure it. First of all, how large each image's panel will be (`fig_side_size`),
how many columns the comparison figure will have (`fig_num_cols`), the colormap to use (`fig_color_map`), and where
the output image should be saved on disk:

```{code-cell} python
fig_side_size = 4
fig_num_cols = 3

fig_color_map = "gnuplot2"

fig_out_path = os.path.join(
    ROOT_OUT_PATH,
    f"{SRC_NAME.replace(" ", "")}-side-by-side-chandra-image-comparison.png",
)
```

We'll create a 7x7 arcminute cutout centered on SRC_COORD:

```{code-cell} python
fig_central_coord = SRC_COORD
fig_cutout_side_length = Quantity(7, "arcmin")
```

You may recall that when we first discussed image normalization, earlier in the notebook, we used a `MinMaxInterval()`
to define the lower and upper limits on the values that the normalizer should map to the **0** to **1** range.

Setting up the `ImageNormalize` instance for our comparison figure in the same way would be a mistake, as each individual
image is going to have different minimum and maximum values, so the exact same color in each image would **not**
represent the same count-rate! That would make a direct comparison much harder, so we'll set an interval (using
the `ManualInterval` class) that will be _applied to all images uniformly_.

We're going to set the minimum value to zero. The maximum value _could_ just be set to the highest pixel value
(in counts-per-second) found in any of the images, but instead we could take this opportunity to place the upper limit
below the true maximum - that then de-emphasizes the brightest pixels (which are usually from bright, point like
sources), and allows the slightly-less-bright _structure_ of the supernova remnant to be shown in higher contrast
colors - making them more visually obvious.

We find the maximum value of each count-rate array and then calculate the 95th percentile value to use as the upper limit:

```{code-cell} python
# Get a list of the maximum count rate in each of the images in the set
max_rate_vals = [
    cur_im_info["data"].max() for cur_im_info in all_loaded_img_info.values()
]

# Get the 95 percentile values of the maximum rates, and use that as the upper limit
#  for the interval we'll use to normalize the set
img_upper_lim = np.percentile(max_rate_vals, 95)

fig_img_interval = ManualInterval(vmin=0, vmax=img_upper_lim)
```

Once again we want to 'stretch' this image logarithmically:

```{code-cell} python
fig_img_stretch = LogStretch()
```

We combine the _interval_ and _stretch_ objects we just created in an `ImageNormalize` object. Note that this time
we don't have to pass any data argument, as we have already set the lower and upper value limits of the interval - we
can apply this normalizer to any of our count-rate maps.

```{code-cell} python
fig_img_norm = ImageNormalize(interval=fig_img_interval, stretch=fig_img_stretch)
```

### 4.5 Producing the side-by-side comparison figure

Finally, we use `matplotlib` to produce a comparison figure, showing a montage of all the observations.

One thing to note is that we are producing cutouts as we go - meaning we're not storing them in any variables
for later use. This means that we don't use up memory on cutouts that we might not want to use again after this step:

```{code-cell} python
# Calculate the number of rows needed for the subplot grid
num_ims = len(all_loaded_img_info)
fig_num_rows = int(np.ceil(num_ims / fig_num_cols))

# Set up the figure and grid of subplot axes
fig, ax_arr = plt.subplots(
    ncols=fig_num_cols,
    nrows=fig_num_rows,
    figsize=(fig_side_size * fig_num_cols, fig_side_size * fig_num_rows),
)
plt.subplots_adjust(wspace=0.02, hspace=0.02)

ax_ind = 0
# Iterate over every subplot axis in the 2D array
for ax_arr_ind, ax in np.ndenumerate(ax_arr):
    # Hide any leftover subplot panels if the grid has more cells than images
    if ax_ind >= num_ims:
        ax.set_visible(False)
        continue

    ax.axis("off")

    cur_obs_id = list(all_loaded_img_info.keys())[ax_ind]

    # Generate the cutout for the current observation on the fly
    cur_cutout_data_arr = Cutout2D(
        all_loaded_img_info[cur_obs_id]["data"],
        fig_central_coord,
        fig_cutout_side_length,
        all_loaded_img_info[cur_obs_id]["wcs"],
        mode="partial",
        fill_value=0,
    ).data

    # Display the cutout using the shared normalization and colormap
    ax.imshow(
        cur_cutout_data_arr, origin="lower", norm=fig_img_norm, cmap=fig_color_map
    )

    # Overlay the observation date (top-left) and ObsID (bottom-right)
    ax.text(
        0.05,
        0.92,
        all_loaded_img_info[cur_obs_id]["obs_date"],
        transform=ax.transAxes,
        color="white",
        fontsize=14,
        fontweight="bold",
    )

    ax.text(
        0.7,
        0.12,
        cur_obs_id,
        transform=ax.transAxes,
        color="white",
        fontsize=14,
        fontweight="bold",
    )

    ax_ind += 1

# Format and save BEFORE showing (doesn't work the other way around)
plt.savefig(fig_out_path, bbox_inches="tight")
plt.show()
```

## 5. Considering our data

It is **always** a good idea to visually inspect your data before using it for science! It allows us to do basic
validity checks - looking for any obvious problems with the data, either in the form of errors or unsuitability for the
task we want to do.

Thanks to our large side-by-side plot we now have a view of all our observations - we can take this opportunity to
consider if we want to utilize all of it.

### 5.1 Does the side-by-side plot show any observations we should exclude?

It is hard to see the evolution of Cas A's X-ray emission from looking at our comparison figure - it isn't made easier
by the fact that some of these observations were clearly taken in a different mode to the others, as they show a much
thinner strip of Cas A.

While those observations are certainly scientifically useful, they aren't going to help us with our current goal, which
is making an animation of our supernova remnant's evolution. Going forward, we should exclude those observations:

```{code-cell} python
to_exclude_obs_ids = [
    "06690",
    "13783",
    "16946",
    "17639",
    "22426",
    "23248",
    "26655",
    "27099",
    "27100",
]
```

Using the `np.isin(...)` function, which produces a boolean array the same length as the `obs_table['obsid']` input by
checking every element to see if it is contained in the _second_ input, `to_exclude_obs_ids`, and the Python invert
operator `~`, we make a masking array that selects only those rows of the `obs_table` whose ObsID's **aren't** in the
`to_exclude_obs_ids` list:

```{code-cell} python
filt_obs_table = obs_table[~np.isin(obs_table["obsid"], to_exclude_obs_ids)]
```

```{admonition} Extra Task
:class: seealso
While looking through ~30 images and recording the ObsIDs you want to exclude is perfectly feasible, what if you had
to look at _1000_? As an extra task you could **try to come up with a way of using the information in the cutout image
data arrays to find the 'thin strip' images automatically.**
```

### 5.2 Flagging the 'best' (longest exposure) observation made each year

If you think back to {doc}`Full Guide 1<1-data-acquisition-full-guide>`, we made a histogram that showed the distribution of Cas A Chandra observations
per year - that histogram showed that in some years there were multiple valid observations. When we make the movie showing
Cas A's X-ray evolution, however, we might want to restrict ourselves to just **one** observation per year - that way
each 'step' in the animation shows approximately one year's worth of change.

Naturally, if we have to choose one observation in a year when there were multiple, we would like to select the _best_
observation.

A simple proxy for observation quality is the **exposure time** - how long Chandra was looking at the target during a
particular observation. Longer exposure times result in what we call 'deeper' data, meaning that we collect more photons
and become sensitive to lower and lower flux emission. X-ray astronomy is a photon-starved field, we never really seem
to have enough, so _generally speaking_ longer exposure times are better.

Of course, there is more nuance involved than "longest exposure == best observation", but it is a safe enough
assumption to start with.

We're going to modify the `filt_obs_table` table so that it has a new boolean column called _year\_best_ - that column
value will be set to `True` for observations that had the longest exposure time of the year. The first step is to add
the new column, setting every entry to `False`:

```{code-cell} python
filt_obs_table["year_best"] = False
```

Next, we have to be able to tell which year each observation was taken in - once again we use the `Time` class from
`astropy`, passing the whole _time_ column and specifying that the times are currently in the MJD format. We can then
use the `.decimalyear` function included in the `Time` class to retrieve the year, convert it to an integer,
and assign it to a new column in `filt_obs_table`:

```{code-cell} python
dec_year = Time(filt_obs_table["time"], format="mjd").decimalyear.astype(int)
filt_obs_table["year"] = dec_year
```

At this point we need to find the observation with the maximum value in the _exposure_ column for each separate
year represented in the _year_ column. If we wanted to just find the maximum exposure time of **all** the observations,
that would be very straightforward.

Running:

```python
filt_obs_table['exposure'].max()
```
would return the maximum value of the exposure column, and running:

```python
filt_obs_table['exposure'].argmax()
```

would return the index of the row with the highest exposure value (try these commands out if you like).

So, we need some way of splitting up the table of selected exposures into a bunch of sub-tables, one per year. We do
that by "grouping" the table by the values of the _year_ column, using the `.group_by(...)` function of the `Table`
class.

Calling `.group_by(...)` returns _another_ table that, on the surface, looks very similar to `filt_obs_table` (other than
that the order of the rows has changed). However, the new table contains information that defines groups of
rows. At the end of the cell we display a representation of the `groups` property of our new table, which prints the
start and end index of each group of rows in the `filt_obs_table` table:

```{code-cell} python
filt_obs_table = filt_obs_table.group_by("year")
filt_obs_table.groups
```

That `groups` property of our new grouped table - `filt_obs_table` - has a set of useful functions built-in, designed
to make it easy to analyze and interact with the grouped rows.

Here we will use the `aggregate(...)` function, which will apply a passed function (in this case `np.argmax`) to each
of the groups individually - when we aggregate-run `argmax` on the exposure column of each of our groups (again, think
of them as sub-tables) the return will be the index of the highest-exposure observation **within each group/sub-table**.

If only one observation was taken in the year 2002, for instance, then the group for that year will contain **one**
row, so the index of the maximum exposure observation within that group will be **0**. That _doesn't_ tell us where
that particular row is in the overall `filt_obs_table` table, however, which we do need to know because we want to set
its _year\_best_ entry to be `True`!

Thankfully, as we saw in the output of the cell above, we know the indexes at which each group starts in the overall
`filt_obs_table` table, so we can just add those to the indexes returned from the `aggregate(...)` function:

```{code-cell} python
year_best_obs_inds = (
    filt_obs_table["exposure"].groups.aggregate(np.argmax)
    + filt_obs_table.groups.indices[:-1]
)
year_best_obs_inds
```

Then we use those values to index the relevant rows of the `filt_obs_table` table and set the _year\_best_ column values to `True`:

```{code-cell} python
filt_obs_table["year_best"][year_best_obs_inds] = True
```

Now, if we quickly take a look at the first few entries of the subset of the `filt_obs_table` table that has
_year\_best_ set to True, we should see one entry per year:

```{code-cell} python
filt_obs_table[filt_obs_table["year_best"]][:3]
```

## 6. Examining the evolution of Cas A's X-ray emission as a movie

Finally, we reach the part we've been building up to - creating a GIF showing the evolution/expansion of Cas A!

This process involves stitching together visualizations of each separate observation's image, and will bring
build on what you've already learned about how to make a montage of X-ray images that are all identically scaled,
and whose color's map to identical count rate values.

### 6.1 Setting up for the evolution GIF

First, we define the file path where we'll save the completed GIF of Cassiopeia A's X-ray evolution:

```{code-cell} python
gif_out_path = os.path.join(
    ROOT_OUT_PATH, f"{SRC_NAME.replace(" ", "")}-chandra-evolution.gif"
)
```

Now, we set the GIF's 'frames per second' (FPS) - i.e. the number of observations that are shown per second. Increasing
this will make the observations go by faster and the GIF shorter, and vice versa:

```{code-cell} python
gif_fps = 6
```

Finally, we define the radius (in pixels) of a circle that will be overlaid on top of the GIF to help give context
to the expansion of Cas A:

```{code-cell} python
illustrative_circle_pix_radius = 270
```

Extracting the ObsIDs to include in the GIF – we're going to limit ourselves to using the best one from each year, but
you could use _all_ of the filtered ObsIDs if you wanted (`gif_obs_ids = filt_obs_table['obsid']`):

```{code-cell} python
gif_obs_ids = filt_obs_table[filt_obs_table["year_best"]]["obsid"]
```

As we've chosen a subset of the available observations to use to create a 'data product' (in this case an animation
of the expansion of Cas A's X-ray emission), we should keep a record of exactly which data went into that
product. We could add another boolean column to the "CasA-selected-chandra-observations.csv" file we created in the
first notebook (and loaded in earlier in this one), but sometimes it's just easier to make a new file with only those
relevant entries in.

This is a mildly inefficient use of storage space, seeing as it is purely a subset of an existing sample file, but the
file sizes here are so small that, practically speaking, it doesn't matter:

```{code-cell} python
filt_obs_table[filt_obs_table["year_best"]].write(
    obs_table_path.replace("selected", "filtered-selected"),
    format="csv",
    overwrite=True,
)
```

### 6.2 Setting up the frame update function

We're using `matplotlib` to create our animation, and for that to work we need to define a function that will update
the visualization for each 'frame' (i.e. observation). The function below will generate the new cutout for the ObsID, based
on the input coordinate and side-length information, and then update the `img_frame` (which is the return of a
`plt.imshow(...)` call you'll see in the next cell) with the new array.

It also updates the text of the `time_annotation` and `oi_annotation` objects, which are both overlays we add to the
GIF - one to show the observation time and one to show the ObsID. Finally, you'll notice that an object called `circle`
is returned - that is defined in the code in the next cell and doesn't need to be updated, but overplots a circle to
give some visual context to Cas A's expansion:

```{code-cell} python
# Define the update function for the animation loop
def update_frame(frame_obs_id):
    cur_cutout_data_arr = Cutout2D(
        all_loaded_img_info[frame_obs_id]["data"],
        fig_central_coord,
        fig_cutout_side_length,
        all_loaded_img_info[frame_obs_id]["wcs"],
        mode="partial",
        fill_value=0,
    ).data

    # Update the data array of the existing plot object
    img_frame.set_array(cur_cutout_data_arr)

    # Update the text string for the current frame
    time_annotation.set_text(all_loaded_img_info[frame_obs_id]["obs_date"])

    oi_annotation.set_text(frame_obs_id)

    # Return all objects in a list so this updates both layers
    return [img_frame, time_annotation, oi_annotation, circle]
```

### 6.3 Creating and watching our evolution animation!

Finally, we set up a count-rate map visualization (essentially the same as we did in
[Section 4.5](#45-producing-the-side-by-side-comparison-figure)), and overlay observation date, ObsID, and a fixed
circle. The `animation.FuncAnimation(...)` imported from `matplotlib` then takes the list of observations, and iterates
through them, passing each to our `update_frame` in turn.

Note that in order to make the GIF pause slightly at the first and last observations, we duplicate the initial and final
frame several times.

At the end of the cell, after the GIF has been generated and saved to disk, we use `IPython`'s `Image(...)` object to
display the GIF inside the notebook:

```{code-cell} python
fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
ax.axis("off")

# We sub-sample the chosen colormap to just 96 colors, to work within the encoding
#  limitations of .gif files
chosen_cmap = plt.get_cmap(fig_color_map, 96)

# Set up the initial frame
# We use the first image to establish the display object
first_img_obs_id = gif_obs_ids[0]
first_img_cutout = Cutout2D(
    all_loaded_img_info[first_img_obs_id]["data"],
    fig_central_coord,
    fig_cutout_side_length,
    all_loaded_img_info[first_img_obs_id]["wcs"],
    mode="partial",
    fill_value=0,
).data


img_frame = ax.imshow(
    first_img_cutout,
    animated=True,
    norm=fig_img_norm,
    origin="lower",
    cmap=chosen_cmap,
    interpolation="nearest",
)

cbar = fig.colorbar(ScalarMappable(norm=fig_img_norm, cmap=chosen_cmap), ax=ax)
cbar.set_label(r"Count-rate [ct s$^{-1}$]", fontsize=15, rotation=270, labelpad=20)

# CREATE AND ADD THE CIRCLE PATCH LAYER HERE
# Center is calculated based on half your crop size
circle_center = (first_img_cutout.shape[1] / 2, first_img_cutout.shape[0] / 2)

circle = Circle(
    circle_center,
    radius=illustrative_circle_pix_radius,
    edgecolor="white",
    facecolor="none",
    linewidth=1.5,
    linestyle="dashed",
    animated=True,  # Important: Set to True because we are using blitting
)
ax.add_patch(circle)  # Bake the circle into the axis layout

# --- ADD THE INITIAL ANNOTATION LAYER HERE ---
# transform=ax.transAxes places text relative to the
#  box (0,0 is bottom-left, 1,1 is top-right)
# This prevents the text placement from depending on your data pixel coordinates.

time_annotation = ax.text(
    0.05,
    0.92,  # X, Y position (Top-left corner of the frame)
    all_loaded_img_info[first_img_obs_id]["obs_date"],  # Starting text value
    color="white",  # High contrast color
    fontsize=18,
    fontweight="bold",
    animated=True,
    transform=ax.transAxes,
)

oi_annotation = plt.text(
    0.8,
    0.05,
    first_img_obs_id,
    color="white",
    fontsize=18,
    fontweight="bold",
    animated=True,
    transform=ax.transAxes,
)

frame_ois = ([gif_obs_ids[0]] * 5) + list(gif_obs_ids[1:]) + ([gif_obs_ids[-1]] * 5)

# Construct the animation object. The interval is the time between
#  frames (in milliseconds (1000 / fps))
ani = animation.FuncAnimation(
    fig=fig,
    func=update_frame,
    frames=frame_ois,
    interval=int(1000 / gif_fps),
    blit=True,
)

writer = animation.PillowWriter(
    fps=gif_fps, metadata=dict(artist="HEASARC"), bitrate=1000
)
ani.save(gif_out_path, writer=writer)

plt.close(fig)

# Show the GIF
Image(filename=gif_out_path)
```

Some takeaways from our movie:
1. We're seeing a very complex system of hot gas expanding outwards from a central point, perpendicular to our line of sight. This sort of movement, which is happening parallel to the plane of the sky, is called 'proper motion'.
2. What we _aren't_ seeing is the movement of hot gas ejecta directly _towards or away from us_ (line of sight, or radial, motion); we can only see _proper_ motion, and so we can't see the movement of any gas that's been ejected directly towards us, no matter how fast it's going.
3. It is really remarkable to see such a dramatic change over the course of only a few decades; few astrophysical sources change like this on such a human timescale, and fewer still are close enough for us to notice them.

```{admonition} Extra Task
:class: seealso
A circle is overlaid to give context to the expansion - **try adding a different shape, or altering the circle's position and radius, to convince yourself of the movement of a specific feature.**
```

## About this notebook

Author: David J Turner, HEASARC Staff Scientist.

Author: Antara Basu-Zych, HEASARC Archive Scientist.

Author: Tess Jaffe, HEASARC Chief Archive Scientist.

Author: Mike Corcoran, HEASARC Archive Scientist.

Updated On: 2026-12-06

+++

### Additional Resources

**HEASARC Help Desk**: [https://heasarc.gsfc.nasa.gov/cgi-bin/Feedback?selected=heasarc](https://heasarc.gsfc.nasa.gov/cgi-bin/Feedback?selected=heasarc)

### Acknowledgements

We thank the Villanova One Sky Center for Astrophysics, particularly Professor Kelly Hambleton and
Professor Ekta Patel, for their contributions and feedback.

### References
