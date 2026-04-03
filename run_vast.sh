#!/bin/bash

export $(grep -v '^#' .env | xargs)

pip install -r requirements.txt
pip install -U "huggingface_hub[cli]"

mkdir -p data/train
mkdir -p data/hard_validation
mkdir -p data/validation 

echo "Downloading Training Data"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='deepfakesMSU/NTIRE-RobustAIGenDetection-train', repo_type='dataset', local_dir='./data/train', local_dir_use_symlinks=False)"

echo "Downloading val_images_hard.zip..."
python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='deepfakesMSU/NTIRE-RobustAIGenDetection-val', filename='val_images_hard.zip', repo_type='dataset', local_dir='./data/hard_validation', local_dir_use_symlinks=False)"

echo "Downloading val_images.zip (Standard Validation)..."
python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='deepfakesMSU/NTIRE-RobustAIGenDetection-val', filename='val_images.zip', repo_type='dataset', local_dir='./data/validation', local_dir_use_symlinks=False)"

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

echo "Processing Hard Validation Data"
cd data/hard_validation
for z in *.zip; do 
    if [ -f "$z" ]; then
        echo "Unzipping $z..."
        unzip -q -o "$z"
        rm "$z"
    fi
done
cd ../..  

echo "Processing Standard Validation Data"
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