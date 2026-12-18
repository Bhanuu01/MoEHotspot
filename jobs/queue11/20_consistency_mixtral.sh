#!/bin/bash
# Which parts of the one-pass forward differ from decoding, and the forward that fixes it: mixtral.
exec bash "${WORK:-/scratch/$USER/moehotspot}/jobs/consistency.sh" mixtral
