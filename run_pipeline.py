import subprocess
import sys
from pathlib import Path

# ------------------------------------------

ROOT = Path(__file__).resolve().parent

def main():
    modules = [
        "taiwan_magnet.data.download_fugle",
        "taiwan_magnet.data.build_datasets",
        "taiwan_magnet.data.validate_data",
        "taiwan_magnet.data.select_universe",
        "taiwan_magnet.data.filter_abnormal_data"
    ]

    for module in modules:
        print(f'running {module}', flush=True)

        subprocess.run(
            [sys.executable, '-m', module],
            cwd=ROOT,
            check=True
        )


if __name__ == '__main__':
    main()