#!/bin/bash

# Define scene indices
scenes=("2") #

# Common arguments
config_file="configs/default_config.yaml"
output_root="output"
project="training"
pixel_source_load_size="[1280,1920]"
pixel_source_num_cams=1
start_timestep=0
end_timestep=-1

# Loop through each scene and run the command
for scene_idx in "${scenes[@]}"; do
    echo "Running scene $scene_idx..."

    python train_emernerf.py \
        --config_file $config_file \
        --output_root $output_root \
        --project $project \
        --run_name $scene_idx \
        data.scene_idx=$scene_idx \
        data.pixel_source.load_size=$pixel_source_load_size \
        data.pixel_source.num_cams=$pixel_source_num_cams \
        data.start_timestep=$start_timestep \
        data.end_timestep=$end_timestep

    if [ $? -ne 0 ]; then
        echo "Error encountered while running scene $scene_idx. Exiting."
        exit 1
    fi

done

echo "All scenes completed successfully."
