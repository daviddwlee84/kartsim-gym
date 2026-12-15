"""Allow ``python -m kartsim_gym.cli`` as well as the console script."""

import sys

from kartsim_gym.cli import main

if __name__ == "__main__":
    sys.exit(main())
