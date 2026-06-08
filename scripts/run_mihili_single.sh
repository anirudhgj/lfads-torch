#!/bin/bash
#SBATCH --job-name=lfads_mihili
#SBATCH --account=aip-mperich
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=30GB
#SBATCH --time=0-6:00:00
#SBATCH --output=./shell_output/out_%A.output
#SBATCH --error=./shell_output/err_%A.error
#SBATCH --mail-user=anirudhgururaj@gmail.com
#SBATCH --mail-type=ALL

nvidia-smi
module load cuda/12
module load python/3.11

REPO_PATH="/home/anigj/projects/aip-mperich/anigj/lfads-torch"
source $REPO_PATH/.venv/bin/activate

echo "Running job on $SLURM_JOB_NODELIST"
echo "Allocated $SLURM_CPUS_PER_TASK CPU(s) per task"
echo "Allocated GPU(s): $SLURM_JOB_GPUS"

cd $REPO_PATH/expts/

python run_single_mihili.py
