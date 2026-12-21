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
| `tabpfn_ts.py` | Model class for `ctf4science/windowed_runner.py` |
| `shared_fit.py` | Faster few-shot alternative with lag features; a different method, not used by default |
| `benchmark.py` | Speed and accuracy of variants on Oct-Dec validation rows |
| `gpu_job.sh` | Slurm wrapper for all of these; paths and account are specific to klone |

Settings: TabPFN v3.5 with the package default of 8 estimators. Fewer estimators and `v3.5-fast` are faster but clearly less accurate in few-shot at horizon 96, so do not lower them to save time (`benchmark.py` and `compare.py` measure both).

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