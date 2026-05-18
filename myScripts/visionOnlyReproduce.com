#!/bin/bash

#SBATCH -p astro
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=a.lopezpellicer@lancaster.ac.uk


module load cuda/12.0 anaconda3
source activate /mmfs1/storage/users/lopezpel/anaconda3/envs/xClass

python main.py --preset crossvit_finetune --epochs 50