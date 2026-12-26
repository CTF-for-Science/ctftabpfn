import argparse

from ctf4science.windowed_runner import run_profile

from buildings import model_class

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Time predict on a slice of the tuning split (buildings only).")
    parser.add_argument("config", type=str, help="Path to the configuration file.")
    config_path = parser.parse_known_args()[0].config
    run_profile(config_path, model_class(config_path))
