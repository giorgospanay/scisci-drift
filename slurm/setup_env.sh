#!/bin/bash
# once: python packages the pipeline needs (user install).
# Pinned so the user site stays compatible with tensorflow (numpy<2.0), numba and eido (pandas<3).
module load python/3.12.4
python -m pip install --user "numpy>=1.26,<2.0" "pandas>=2.2,<3.0" "pyarrow>=15,<18" "scipy>=1.11,<1.15" "statsmodels>=0.14"
python - <<'PY'
import numpy, pandas, pyarrow, scipy, statsmodels
print("numpy", numpy.__version__, "| pandas", pandas.__version__, "| pyarrow", pyarrow.__version__,
      "| scipy", scipy.__version__, "| statsmodels", statsmodels.__version__)
pandas.DataFrame({"x": [1]}).to_parquet("/tmp/_pq_test.parquet")
print("parquet OK")
PY
