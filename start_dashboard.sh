#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
python -m water_network_ai.webapp --open
