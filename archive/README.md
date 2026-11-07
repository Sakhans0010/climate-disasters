# Original 2025 code

This folder holds the notebooks behind the thesis as submitted in January 2025. They are kept unchanged as a record of the assessed work, and nothing in the current pipeline depends on them.

The data files these notebooks read and wrote are omitted from version control because most of them derive from EM-DAT, whose terms restrict redistribution. The notebooks will therefore not run from a fresh clone.

The current pipeline in `scripts/` regenerates equivalent tables from `data/raw/`. Steps 01 and 02 rebuild the event-level table, and the yearly and country tables follow in step 03. The main [README](../README.md) lists the sources and the state of each step.
