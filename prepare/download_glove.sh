#!/bin/bash
# GloVe word vectors, used by the evaluation networks.
set -e
gdown 1cmXKUT31pqd7_XpJAiWEo1K81TMYHA5n -O glove.zip
unzip -n -q glove.zip
rm glove.zip

echo "Done"
