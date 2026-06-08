#!/bin/bash
# scheduling
#SBATCH --job-name=baseline_expts_sep
#SBATCH --account=aip-mperich
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=30GB
# Wall time
#SBATCH --time=0-3:00:00
#SBATCH --output=./shell_output/out_%A.output
#SBATCH --error=./shell_output/err_%A.error
# Emails me when job starts, ends or fails
#SBATCH --mail-user=anirudhgururaj@gmail.com
#SBATCH --mail-type=ALL

nvidia-smi
# Optional: Load required modules
module load cuda/12
module load python/3.11
REPO_PATH="/home/anigj/projects/aip-mperich/anigj/lfads-torch"
source $REPO_PATH/.venv/bin/activate

# Optional: Print resource details
echo "Running job on $SLURM_JOB_NODELIST"
echo "Allocated $SLURM_CPUS_PER_TASK CPU(s) per task"
echo "Allocated GPU(s): $SLURM_JOB_GPUS"

cd $REPO_PATH/expts/


# python process_data.py --data_type syn
python process_data.py --data_type mihili
