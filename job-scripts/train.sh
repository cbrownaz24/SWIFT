#!/bin/bash
#SBATCH --job-name=iris-unified
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --mail-type=begin,end,fail
#SBATCH --mail-user=cb4835@princeton.edu

# Which world-model backbone to use. Must match a file in config/world_model/.
# Add a new backbone by dropping its package under src/models/world_models/
# and a yaml under config/world_model/, then passing WORLD_MODEL=<name>.
WORLD_MODEL=${WORLD_MODEL:-iris}
GAME=${GAME:-AsterixNoFrameskip-v4}
SEED=${SEED:-0}
IRIS_DIR=${IRIS_DIR:-$HOME/iris/unified}
CONDA_ENV="iris"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate $CONDA_ENV

export HYDRA_FULL_ERROR=1
cd $IRIS_DIR

echo "============================================"
echo "Training: $GAME"
echo "World model: $WORLD_MODEL"
echo "Seed: $SEED"
echo "Dir: $IRIS_DIR"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Start time: $(date)"
echo "============================================"

python src/main.py \
    world_model=$WORLD_MODEL \
    env.train.id=$GAME \
    env.test.id=$GAME \
    common.device=cuda:0 \
    common.seed=$SEED \
    wandb.mode=offline \
    "$@"

echo "Finished at: $(date)"
