# Configuration files

`eegnet_experiment_config_original.json` is the archived original M4.2 experiment configuration, and `eegnet_run_summary.json` is its companion run summary. The configuration is incomplete: architecture training details, optimizer settings and early stopping parameters are not fully recorded there.

`experiment_config_reconstructed_with_evidence.json` is a supplement. Each section identifies whether a value is directly present in raw result files, verified from fold/history/checkpoint structures, or taken from the available M4.2 runner-source snapshot. Do not treat source-snapshot-only values as an exact original runtime dump.
