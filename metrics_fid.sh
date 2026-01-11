#!/bin/bash
scenes=("2" "16" "21" "22" "90" "427") # "427" 

for scene in "${scenes[@]}"; do
    python metrics_fid.py --output output/training/${scene}
done



