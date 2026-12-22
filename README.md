### tapfn_time_series for ctf4science

This submodule contains code to evaluate the foundation model TabPFNv2 (https://github.com/PriorLabs/tabpfn-time-series) on ct4science benchmarks. config_KS.yaml is a configuration file to run on all KS_Official tasks and config_Lorenz is the same for Lorenz_Official. 

## Usage
To better manage dependencies, we STRONGLY recommend following installation steps.
1. Create a new environment with `venv` or `conda`.
2. Pip install `uv`:
```bash
pip install uv
```
3. Install the requirements for tabpfn from the root of ctftabpfn, not the root of ctf4science.
```bash
uv pip install -r requirements.txt 
```
4. Install ctf4science. Make sure you are now in the root of ctf4science.
```bash
uv pip install -e .
```

Now, given a config file, one can train and evaluate a model by running
```bash
python run.py <path-to-config>
```
To generate a prediction matrix for new dataset and pair_id, follow the examples in `ks_submit.py` or `lorenz_submit.py`. For instance, running
```bash
python lorenz_submit.py --pair_id 1
```
will generate the prediction matrix for pair_id 1 for the Lorenz_Official data. 

## Buildings dataset

The buildings dataset uses its own code and environment (`tabpfn-time-series` 1.4.0, `tabpfn` 10.5.0, TabPFN v3.5); the scripts and `requirements.txt` above are only for the other datasets.

1. Accept the Prior Labs licence for TabPFN v3.5 (non-commercial) and save your token in `~/.cache/tabpfn/auth_token`.
2. `sbatch setup_env.sh` builds `.venv`.
3. `sbatch gpu_job.sh check_access.py` checks the token and downloads the weights.
4. `sbatch gpu_job.sh run.py config/config_buildings_zs_h96.yaml --split validation --subset` runs a small evaluation.

| File | Purpose |
|---|---|
| `features.py` | TabPFN-TS features without weekday and year, which the dataset does not define |
| `tabpfn_ts.py` | TabPFN-TS model class for `ctf4science/windowed_runner.py`, used by the zero-shot configs |
| `one_step.py` | Few-shot method (`model.name: TabPFN-OneStep`): one cached table per building |
| `shared_fit.py` | Another few-shot method, with lag features; not used by any config |
| `benchmark.py` | Speed and accuracy of variants on Oct-Dec validation rows |
| `gpu_job.sh` | Slurm wrapper for all of these; paths and account are specific to klone |

### Few-shot method

`one_step.py` predicts the next 15-minute step from the last 24 hours, with no processing of the data:

- **Table:** one row per Oct-Dec time step that has 24 hours before it (8,736 rows per building). The columns are the 96 readings of all 5 channels (480) and, for the day-ahead groups, solar radiation (2), outdoor temperature and `u` at the predicted step (4). The answer is the indoor temperature at that step.
- **Fit:** TabPFN reads the table of a building once (`fit_mode="fit_with_cache"`) and reuses the cache for all its forecasts, with exact and noisy weather alike. Keep `predict_buildings: 1`, otherwise the runner switches between buildings and every switch reads a table again.
- **Forecast:** a day-ahead forecast takes 96 steps in order. Each predicted temperature, with the given weather and `u`, becomes the newest reading of the next step's 24 hours.

Results go to `results/buildings/TabPFN-OneStep/`, separate from the zero-shot ones in `results/buildings/TabPFN-TS/`.
The tests need no GPU or weights: `python -m pytest -c /dev/null -p no:cacheprovider test_one_step.py`.

### Settings

Both methods use TabPFN v3.5 with the package default of 8 estimators. Fewer estimators and `v3.5-fast` are faster but clearly less accurate for TabPFN-TS with three months of context, so do not lower them to save time (`benchmark.py` and `compare.py` measure both; `one_step.py` has not been measured).

Inference is local. The code never uses the TabPFN cloud client.

Citation for TabPFNv2:

@misc{hoo2025tablestimetabpfnv2outperforms,
      title={From Tables to Time: How TabPFN-v2 Outperforms Specialized Time Series Forecasting Models}, 
      author={Shi Bin Hoo and Samuel Müller and David Salinas and Frank Hutter},
      year={2025},
      eprint={2501.02945},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2501.02945}, 
}