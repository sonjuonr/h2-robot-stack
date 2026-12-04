#!/usr/bin/env bash
# isaac/run.sh on the Isaac Sim 6.1.0 image (isaac/docker/Dockerfile.isaac61). Separate Kit caches,
# because shaders compiled by 6.0.1 are not reusable by 6.1.
#   isaac/run61.sh isaac/h2_walk_test.py [args]
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ISAAC_IMAGE="${ISAAC_IMAGE:-parklab-h2twin:isaac6.1.0}"
export ISAAC_CACHE="${ISAAC_CACHE:-$HOME/parklab/isaac61-runtime}"
dt="$(cd -- "$here/../.." && pwd)/digital_twin"   # Sionna scene meshes + stations for isaac/twin/h2_twin.py --room
[[ -d "$dt" ]] && export EXTRA_DOCKER_ARGS="${EXTRA_DOCKER_ARGS:-} -v $dt:$dt:ro"
exec "$here/run.sh" "$@"
