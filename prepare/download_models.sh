#!/bin/bash
# MoMask checkpoints. MDD uses the length estimator inside them to choose a motion length.
# Existing files under ./checkpoints are kept.
set -e
mkdir -p checkpoints/t2m checkpoints/kit

echo "Downloading MoMask models for HumanML3D"
cd checkpoints/t2m
gdown 1vXS7SHJBgWPt59wupQ5UUzhFObrnGkQ0 -O humanml3d_models.zip
unzip -n -q humanml3d_models.zip
rm humanml3d_models.zip

echo "Downloading MoMask models for KIT-ML"
cd ../kit
gdown 1FapdHNkxPouasVM8MWgg1f6sd_4Lua2q -O kit_models.zip
unzip -n -q kit_models.zip
rm kit_models.zip

echo "Done"
