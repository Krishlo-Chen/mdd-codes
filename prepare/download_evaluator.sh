#!/bin/bash
# Evaluation networks for HumanML3D and KIT-ML, needed for training and evaluation.
set -e
mkdir -p checkpoints/t2m checkpoints/kit

echo "Downloading the evaluator for HumanML3D"
cd checkpoints/t2m
gdown 19C_eiEr0kMGlYVJy_yFL6_Dhk3RvmwhM -O humanml3d_evaluator.zip
unzip -n -q humanml3d_evaluator.zip
rm humanml3d_evaluator.zip

echo "Downloading the evaluator for KIT-ML"
cd ../kit
gdown 1TKIZ3TSSZawpilC-7Kw7Ws4sNNuzb49p -O kit_evaluator.zip
unzip -n -q kit_evaluator.zip
rm kit_evaluator.zip

echo "Done"
