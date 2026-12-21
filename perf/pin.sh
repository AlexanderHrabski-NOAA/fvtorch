#!/bin/bash
# Pin this rank to its own physical core (the first hardware thread of core RANK), then exec.
rank=${OMPI_COMM_WORLD_RANK:-${RANK:-0}}
exec taskset -c $((2 * rank)) "$@"
