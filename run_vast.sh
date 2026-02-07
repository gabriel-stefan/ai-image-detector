#!/bin/bash

export $(grep -v '^#' .env | xargs)

pip install -r requirements.txt
pip install -U "huggingface_hub[cli]"

mkdir -p data/train
mkdir -p data/validation

echo "Downloading Training Data"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='deepfakesMSU/NTIRE-RobustAIGenDetection-train', repo_type='dataset', local_dir='./data/train', local_dir_use_symlinks=False)"

echo "Downloading Validation Data"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='deepfakesMSU/NTIRE-RobustAIGenDetection-val', repo_type='dataset', local_dir='./data/validation', local_dir_use_symlinks=False)"

echo "Processing Training Data"
cd data/train
for z in *.zip; do 
    if [ -f "$z" ]; then
        echo "Unzipping $z..."
        unzip -q -o "$z"  
        rm "$z"
    fi
done
cd ../..  

echo "Processing Validation Data"
cd data/validation
for z in *.zip; do 
    if [ -f "$z" ]; then
        echo "Unzipping $z..."
        unzip -q -o "$z"
        rm "$z"
    fi
done
cd ../..  

find data -name "*.zip" -type f -delete

echo "Setup Complete!"