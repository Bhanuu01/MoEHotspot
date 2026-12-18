#!/bin/bash
# Which parts of the one-pass forward differ from decoding, and the forward that fixes it: OLMoE.
exec bash "${WORK:-/scratch/$USER/moehotspot}/jobs/consistency.sh" olmoe
