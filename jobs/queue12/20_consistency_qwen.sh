#!/bin/bash
# Which parts of the one-pass forward differ from decoding, and the forward that fixes it: qwen.
exec bash "${WORK:-/scratch/$USER/moehotspot}/jobs/consistency.sh" qwen
