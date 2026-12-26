import argparse

from ctf4science.windowed_runner import run_validation

from buildings import model_class


def main(config_path: str) -> None:
    """Score one trial on the tuning split. The tuner finds results_{batch_id}.yaml next to this file."""
    run_validation(config_path, model_class(config_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, help="Path to the configuration file.")
    main(parser.parse_args().config)
