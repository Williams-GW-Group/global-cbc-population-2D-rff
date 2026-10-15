#!/bin/bash

#SBATCH --job-name=rff_1d
#SBATCH --array=1-2
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --partition=gpmoo-a
#SBATCH --gres=gpu:1
#SBATCH --mem=80G

# Print the task id.
args=$(sed -n "${SLURM_ARRAY_TASK_ID}p" params_rff_1D_spins_kappa_beta_noVarCut.txt.rescue)
echo "Task ${SLURM_ARRAY_TASK_ID}: ${args}"

nvidia-smi
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
echo $XLA_PYTHON_CLIENT_MEM_FRACTION

# Add lines here to run your computation on each job
cd /shared/tac7/repositories/spins-redshift-2D-gp/inference_scripts

source /shared/bin/anaconda3/etc/profile.d/conda.sh
conda activate spins-redshift-2D-gp

python run_rff_1D_spins_kappa_beta_noVarCut.py $args
