"""Generate one specfem_config.yaml per reference-frequency variant."""

import os

import numpy as np

CENTER_FREQUENCY = 30.0  # Hz
NUMBER_OF_FREQUENCIES = 9  # 4 below + center + 4 above

REFERENCE_FREQUENCIES = np.logspace(
    np.log10(CENTER_FREQUENCY / 10),
    np.log10(CENTER_FREQUENCY * 10),
    NUMBER_OF_FREQUENCIES,
)
FREQUENCY_TAGS = [f"{index:02d}" for index in range(NUMBER_OF_FREQUENCIES)]


def generate_configs(template_file="specfem_config.yaml.in"):
    """Write OUTPUT_FILES/freq_<tag>/specfem_config.yaml for every frequency."""
    with open(template_file) as file:
        template = file.read()

    for tag, frequency in zip(FREQUENCY_TAGS, REFERENCE_FREQUENCIES):
        run_directory = f"OUTPUT_FILES/freq_{tag}"
        os.makedirs(f"{run_directory}/seismograms", exist_ok=True)
        os.makedirs(f"{run_directory}/display", exist_ok=True)
        config = template.format(reference_frequency=f"{frequency:.6g}", freq_tag=tag)
        config_file = f"{run_directory}/specfem_config.yaml"
        with open(config_file, "w") as file:
            file.write(config)
        print(f"  {config_file}  (f_ref = {frequency:.3g} Hz)")


if __name__ == "__main__":
    generate_configs()
