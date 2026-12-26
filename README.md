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
4. `sbatch gpu_job.sh run.py config/config_buildings_zs_h96.yaml --split validation --subset` evaluates TabPFN-Direct. Use `config/ts/config_buildings_zs_h96.yaml` for TabPFN-TS.

Both variants cover all 12 tasks with the same frozen v3.5 checkpoint and one independent fit per task. The full presets use stride 35. The matching `tuning_config/` and `tuning_config/ts/` presets run a single fixed trial on the representative validation pairs. The parent repository's `scripts/slurm/submit.py` selects Direct as `tabpfn` and the time-series variant as `tabpfn-ts` for `full`, `tune`, and `profile`.

### TabPFN-Direct

`direct.py` builds a row for each forecast lead using the last 24 hours of observed temperature, weather and `u`. The one-step query masks future inputs. The day-ahead query uses the supplied weather and `u` at and through its lead. Each forecast adds the median predicted temperature change to the last measured temperature, with all leads predicted directly in one batch.

- Zero-shot uses up to 3,072 labeled examples from the allowed source-building split, sampled across time, source series, and both input layouts. Few-shot appends up to 1,536 rows from the same target building's allowed Oct–Dec training split. Each row's observed day and label stay within the array the runner supplied.
- Every task fits its own context from its allowed data. The exact and noisy variants use the same context recipe and independent fits. `fit_mode="fit_with_cache"` reuses the active task's context. Keep `predict_buildings: 1` to process a building's windows together with one active cache on the GPU.
- Results go to `results/buildings/TabPFN-Direct/`.

### TabPFN-TS

`tabpfn_ts.py` treats observed indoor temperatures as labels in a regression over timestamps and covariates. The query rows describe the requested timestamps, and the returned medians are temperatures in Kelvin. The one-step query sees lagged observed covariates. The day-ahead query uses the supplied weather and `u`.

- Zero-shot uses the 96 measured rows of the forecast window. Few-shot keeps those rows and adds up to 384 rows sampled across the same building's allowed Oct–Dec archive, strictly before the lookback. This is a single-series context, so pooled source buildings are used by Direct only. The automatic seasonal features are derived from the current measured day.
- The observed labels change from window to window. `predict_batched` batches the separate regression tables, with smaller batches for the longer few-shot context. Results go to `results/buildings/TabPFN-TS/`. Timestamp features use exact daily and annual cycles.

Use a fresh `--run-id` for either variant if the directory contains older combined fits. Those saved predictions can still be rescored. Both variants run locally. Run `python -m pytest -c /dev/null -p no:cacheprovider test_direct.py test_tabpfn_ts.py` for the forecast tests. The model parity tests need CUDA and cached v3.5 weights. GPU runtime for these presets is unmeasured.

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
