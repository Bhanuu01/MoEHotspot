#!/bin/bash
# Release the worker allocation after the last queued step.
cd /scratch/$USER/moehotspot && touch queue/STOP
