#!/bin/bash
# once: python packages the pipeline needs (user install)
module load python/3.12.4
python -m pip install --user --upgrade pandas pyarrow scipy statsmodels
