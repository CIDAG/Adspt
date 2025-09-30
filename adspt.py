#! /usr/bin/env python3

# Train ML models and predict PES

# Imports
import time

import modules.console


def main():
    start_time = time.time()
    modules.console.parse_all_args()
    print(f"\nWall time to complete execution: {time.time() - start_time}")


if __name__ == "__main__":
    main()
