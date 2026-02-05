# Lagrangian Random-Walk Particle Tracking Algorithm in a 2D+ River Model

This repository implements a **Lagrangian random-walk particle tracking algorithm** based on the method proposed by Lane and Prandle:

> A. Lane and D. Prandle, *Random-walk particle modelling for estimating bathymetric evolution of an estuary*,
> *Estuarine, Coastal and Shelf Science*, vol. 68, pp. 175–187, June 2006.
> [https://doi.org/10.1016/j.ecss.2006.01.016](https://doi.org/10.1016/j.ecss.2006.01.016)

## Overview

The algorithm simulates the **transport, sedimentation, and erosion of particles** in a river flow field under the **shallow-water assumption**. The flow is represented by a **two-dimensional velocity field in the horizontal plane (x–y)**, which must be computed beforehand using a CFD solver and provided as input to the model.

Particle motion in the horizontal directions follows the prescribed velocity field, while particles can additionally **sink and rise in the vertical (z) direction**. The model assumes a **uniform water column height of 1 m** everywhere (from ( z = 0 ) to ( z = 1 )), without spatial variation. For this reason, the approach is referred to as **2D+**: vertical particle dynamics are included, but without a fully three-dimensional flow field.

Despite this simplification, the model allows for a **meaningful estimation of horizontal particle distributions** in riverine environments.


## Sedimentation and Erosion

Following the method of Lane and Prandle, particles **sediment when they come into contact with the riverbed**. Once in the sediment, particles accumulate **erosion potential** over time. When this potential exceeds a threshold, particles erode and are **re-injected into the water column**, where they resume transport by the flow.

## Getting Started

An overview of the **basic and advanced functionality** of the model, including typical workflows and visualization options, is provided in the `example.ipynb` notebook.
