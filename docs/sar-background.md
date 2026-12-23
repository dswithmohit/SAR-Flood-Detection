# SAR background

Synthetic Aperture Radar (SAR) is an active sensor: it transmits its own microwave pulses and measures the echoes, so it works at night and through cloud, rain and smoke. Optical satellites, by contrast, depend on sunlight and clear skies.

## The "synthetic" aperture
Fine resolution from space would normally need an antenna far too large to launch. SAR instead uses the satellite's motion: as it passes a target it sends a rapid series of pulses, and processing the returning echoes together simulates a very long antenna.

## Why it suits flood mapping
- Day and night, all-weather acquisition.
- Smooth open water reflects the signal away from the sensor (specular reflection), so it appears dark and is easy to separate from land.
- Scenes taken weeks apart can be compared pixel by pixel to detect change.

## Polarization
- **VV / HH (co-polarized):** strong contrast for smooth surfaces such as open water, the usual channel for water mapping. This project uses VV.
- **VH / HV (cross-polarized):** dominated by volume scattering, useful for vegetation and forest structure.

## Incidence angle
Backscatter for the same land cover changes with the angle at which the radar hits the ground. When combining scenes from different tracks or orbits, this shifts backscatter values and can bias a fixed threshold.

## Applications
Environmental monitoring, disaster management, maritime surveillance, and infrastructure monitoring.
