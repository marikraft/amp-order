# End-to-end verification run, 9 Dec 2026

Environment: fresh Linux container, Python 3.13, CPU only, 4 cores.
`pip install torch scikit-learn matplotlib scipy` →
numpy 2.5.3, scipy 1.18.1, scikit-learn 1.10.0, torch 2.15.0+cu132, matplotlib 3.11.2.

Every script was launched from `/tmp` rather than from the repository root,
so a leftover dependence on the working directory would have shown up. None
appeared.

## Run fully, numbers compared against the stored JSON

| What | Command | Time | Result |
|---|---|---|---|
| Data loading and filtering | via `src/data.load` | <1 s | 8,199 sequences, 4,100 AMP / 4,099 non-AMP, 147 dropped |
| Nearest-neighbour similarity | `run_clustering.py nn` | 0 s | median 0.571 AMP / 0.182 non-AMP — `nn_similarity.json` byte-identical |
| Leakage table, 7 settings | `run_clustering.py graph` | 42 s | `leakage_components.json` byte-identical (3/0.40: greedy drop 0.5, components 2.0) |
| Split-rule comparison | `run_clustering.py act1_compare` | 178 s | charge 0.726 · logreg 0.844 · GBM 0.939 · CNN 0.949 — all numbers identical |
| All nine figures | `make_figures.py` | ~40 s | 18 files written (PNG + SVG); also verified the cached `nn_similarity_values.npy` regenerates bit-identically when deleted |
| Final Act 1, 8 seeds | `run_experiments.py final_act1` | 1,546 s | charge 0.7208 · logreg 0.8364 · GBM 0.9365 · CNN baseline 0.9501 · **CNN final 0.9611** — identical per seed |
| Final Act 2, 8 seeds | `run_experiments.py final_act2` | 1,401 s | GBM **0.5000 ± 0.0000** · CNN baseline 0.9139 · **CNN final 0.9307** — identical per seed |
| Merge | `run_experiments.py final_merge` | 0 s | `final_components.json` byte-identical to the stored file |
| Ablation, one shard | `run_experiments.py ablation 21 22` | 581 s | the chosen config, 2 layers + w=7,9,11: val 0.9542 ± 0.0106, all 8 seed AUCs identical to 16 decimals |

`results/ablation.json` was not rewritten and is unchanged.

## Run partially

Only shard 21 of the 22-shard ablation was re-run (the chosen configuration).
The other 21 shards were not: the full table is roughly 3 hours of CPU. The one
shard reproducing to the last decimal makes it likely that the rest would too,
but that is an inference and not something this run measured.

## Import-checked only, never executed

- `run_experiments.py curve` (the learning curve). Its output, `curve.json`, is
  already merged into `ablation.json`, which `make_figures.py` reads and which
  fig8 drew correctly.
- `src/arch.PeptideBiLSTM` — imported, instantiated through `arch.build`, but
  the BiLSTM ablation rows were not re-run.
- `src/data.download` — the four FASTA files were already present, so the
  download path never ran.

## Fixed

1. **`requirements.txt` added** (did not exist). Pinned to the versions this run
   used. The README now says `pip install -r requirements.txt`.
2. **`run_experiments.py` docstring** listed a command `final` that the script
   does not accept. Replaced with the six commands it does accept, which are
   also the ones the README gives.
3. **`run_clustering.py`** wrote a `note` field into `act1_components.json` that
   was one sentence shorter than the sentence in the committed file — someone
   had edited the JSON by hand after the session-4 cleanup, so re-running the
   script silently dropped it. The sentence is now in the script, and a re-run
   reproduces the file exactly.
4. **`docs/08_voice_pass.md` deleted** and its row removed from the README's
   "Further reading" table. No other file referenced it.

## Not fixed, deliberately

`run_experiments.py ablation <shard>` needs *both* arguments: with only the
shard number it silently runs the whole table instead of erroring. This is a
sharp edge rather than a bug, and fixing it would mean changing how arguments
are parsed, which is more than a verification pass should touch.

## Timing, for anyone re-running this

Each final act takes about 25 minutes on four CPU cores, and the chosen
ablation row about 10. Running two CNN jobs at once on four cores is a false
economy: a single seed went from 14 s to 130 s while two jobs overlapped, so
the pair finishes later than it would have in sequence.
