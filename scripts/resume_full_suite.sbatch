#!/usr/bin/env bash
#SBATCH --job-name=c723-complete
#SBATCH --account=cml-furongh
#SBATCH --partition=cml-furongh
#SBATCH --qos=cml-high_long
#SBATCH --nodelist=cml38
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=192G
#SBATCH --gres=gpu:b300-sxm:2
#SBATCH --time=1-00:00:00
set -euo pipefail
project=${1:?Project directory}
exec bash "$project/repo/scripts/run_full_suite.sh" "$project"
