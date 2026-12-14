#!/bin/bash

# Download (requires zenodo_get)
zenodo_get -r 24910907 -v 4

# Relocate files with posterior samples to output/ directory
mv rff*.h5 ../output/
