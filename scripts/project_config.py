"""
project_config.py — load config.yaml and resolve paths.

Relative paths in config.yaml are interpreted relative to the repository root
(the folder containing config.yaml). The raw-data folder can be overridden with
the environment variable PPMI_RAW_DIR, and all generated outputs can be redirected
to another folder with MOCA_OUTPUT_DIR (default: the repository root):

    export PPMI_RAW_DIR=/path/to/your/PPMI/downloads
    export MOCA_OUTPUT_DIR=/path/to/outputs        # optional
"""
import os

import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load_config():
    with open(os.path.join(REPO_ROOT, "config.yaml")) as f:
        config = yaml.safe_load(f)
    paths = config["paths"]
    output_root = os.environ.get("MOCA_OUTPUT_DIR", REPO_ROOT)
    for key, value in paths.items():
        if isinstance(value, str) and not os.path.isabs(value):
            base = REPO_ROOT if key == "raw_data_dir" else output_root
            paths[key] = os.path.join(base, value)
    if os.environ.get("PPMI_RAW_DIR"):
        paths["raw_data_dir"] = os.environ["PPMI_RAW_DIR"]
    # Create output folders if they do not exist yet (fresh clone).
    for key in ["interim_dir", "processed_dir", "tables_dir", "predictions_dir", "models_dir",
                "logs_dir", "figures_dir"]:
        if key in paths:
            os.makedirs(paths[key], exist_ok=True)
    return config
