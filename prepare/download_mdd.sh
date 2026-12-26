#!/bin/bash
# Pretrained MDD models.
set -e
mkdir -p checkpoints/t2m/kcq checkpoints/t2m/mddt
url=https://github.com/Krishlo-Chen/mdd-codes/releases/download/v1.0
curl -fL "$url/humanml3d_kcq.pt" -o checkpoints/t2m/kcq/best_fid.pt
curl -fL "$url/humanml3d_mddt.pt" -o checkpoints/t2m/mddt/best_fid.pt

echo "Done"
