# Figures and tables of the manuscript: generator, input, stored record

Manuscript: the revision under review at *Array*; float numbers below follow that revision. The checks marked RC were executed against the earlier V9 text (Phase 3B final) and were not repeated for the renumbering. Stored records are in `cmpb/data/` (SHA-256 prefixes of 12 hexadecimal characters; full values in `SHA256SUMS.txt`). Scripts are in `cmpb/manuscript_tools/`.

**Status codes**

- **RC (recomputed here)**: the script was executed in the release preparation (CPU, Python 3.13) on the stored record, and the numbers it writes equal the numbers printed in V9. Where a PDF is produced, the PDF bytes differ from the manuscript's file (matplotlib/PDF metadata); only the plotted numbers were compared.
- **GO (generator only)**: a generator for the float exists in this repository, but the stored input is not (or only partly) included, so it was not run.
- **NG (no generator)**: the float is drawn directly in the manuscript source (TikZ / LaTeX tables / hand-written supplement table) or its generator was not located. Its numbers are quoted from the evaluation records named in `CODE_EXPERIMENT_MAPPING.md`.

## 1. Run the recomputation

```bash
cd cmpb/manuscript_tools
mkdir -p ../figsrc ../paper/figures
python make_tables.py                  # -> ../figsrc/mem_main_table.tex, mem_full_table.tex, g5_table.tex
python make_figs.py                    # -> ../paper/figures/fig_runtime.pdf, fig_memory.pdf, fig_numbers.json
python make_fig_frontier_main.py       # -> fig_frontier_main.pdf (+ numbers JSON)
python make_fig_p4_s2.py               # -> fig_frontier_gpu.pdf (+ numbers JSON)
python make_fig_p4_exploratory.py      # -> fig_round_time.pdf
python recompute_drive_cremi2d.py ../data    # 19 checks of the DRIVE / CREMI-2D aggregates against the per-image record
python ../provenance_R23/gen_drive_tables.py ../data/exp_b1_corrected.csv ../figsrc   # DRIVE tables, see note (b)
```

Requirements: `numpy`, `matplotlib` (CPU only).

## 2. Map

| Float | Generator | Stored input (SHA-256 prefix) | Status |
|---|---|---|---|
| Fig. 1–6; Fig. S1 (schematics) | TikZ in the manuscript source (`figsrc/`, not in this repository) | – | NG |
| Fig. 7 (runtime; composite layout not generated here) | `make_figs.py` | `timing_E6_vs_P6.json` `615a81e80c62`, `subject_table.csv` `7236343381a2`, `tierS_time_ratios_from_frozen_cli.csv` `98a9249791d6`, `rows.jsonl` `585dc6d77f4b` | RC |
| Tab. 2 (matched thickness), Fig. 8a–b, S-E.1 and S-L.3 (allocator ratios) | `make_tables.py` → `mem_main_table.tex`, `mem_full_table.tex` | `p2_memory_recompute.json` `b70f73cfdf0c` (derived tables `p2_derived_tables.json` `e477f25c7042`) | RC for the archived component tables and plotted values, not the current composite |
| Eq. (3), Fig. 8c, S-E.1 and S-L.3 (static allocation ledger) | Array allocation sites in the frozen source and the ledger in S-E.1 | 59 recorded live peaks reconciled retrospectively | Manuscript ledger and explanatory layout |
| Fig. 8d, Tab. 2 (IBI-final ablation), S-N and Tab. S20 | Frozen memory probe under `cmpb/evaluation/memory_r8c/` | R8C/R8D worker records are outside this repository. S-N reports paired timing and allocator results | GO |
| Tab. S11 (time per volume) | `make_tables.py` → `g5_table.tex` | `subject_table.csv` | RC (byte-identical `.tex`) |
| Tab. 3, Tab. S3, S7, S8, S10 (DWC scope, whole-grid and seam-layer records, differing cells) | – (values quoted from evaluation records of tiers V and F) | arrays and records not in this repository | NG; see `CODE_EXPERIMENT_MAPPING.md` |
| Tab. 4, Tab. S18, S19 (held-out slice reconstruction: BraTS 1,251; CREMI 9 ROIs) | `cmpb/manuscript_tools/recompute_reconstruction.py` | `cmpb/data/reconstruction/*.jsonl` | RC (21 checks pass on the stored per-unit metrics; the GPU run and pixel-level reconstruction were not repeated) |
| Tab. S12, S15 (Min/Max operator comparison, 77 crops) | – | record E1 (not in this repository) | NG |
| Tab. S1, S6, S16 (proof steps, assumptions, contributions) | – | `cmpb/theorem_tests/results_*.json` and logs (Table S1) | NG (the tests themselves run: `python cmpb/theorem_tests/r0_verify.py checker`) |
| Fig. 10 (DRIVE DWC mechanism) | `make_fig_dwc_mechanism.py` composes panels from `paper/figure_sources/` | `FIG4_DWC_MECHANISM_SUMMARY_FROZEN.json` `ab37cf6aa7b7`; panel sources not in this repository | GO |
| Fig. 11 (qualitative) | `make_fig_qualitative.py` composes a stored figure; panels from `cmpb/evaluation/topology_part_b/qualitative/` | stored arrays/rasters (not in this repository); provenance `qualitative_cpu_fp_provenance.csv` `f33165fdeab3` | GO |
| Tab. S13, S14 (DRIVE) | `cmpb/provenance_R23/gen_drive_tables.py` (core and per-image table); `recompute_drive_cremi2d.py` (aggregates) | `exp_b1_corrected.csv` `b64e4afafac8` | RC: aggregates 19/19; table bodies identical to V9; see (b) |
| Fig. S3 (DRIVE threshold stability) | not located | `exp_b1_corrected.csv` | NG |
| Fig. 4c, §2.4 and S-D (Fig. S2, Algorithm D1) | not located (geometric record) | – | NG |
| Fig. S4 (frontier activity) | `make_fig_frontier_main.py` | `p4_exploratory/s2/*` | RC (numbers JSON identical) |
| Fig. S5 (worklist control flow) | `make_fig_p4_s2.py` | `p4_exploratory/s2/*` | RC (numbers JSON identical) |
| Fig. S6 (round time) | `make_fig_p4_exploratory.py` | `p4_exploratory/` (`_p_B5.npy` `4487bca9637b`, `_t_B5.npy` `49e521a8cae4`, `_p_B8c.npy` `27aaa1dd5b01`, `_t_B8c.npy` `a5b5cc6c9b8c`, `gpu_rounds_*.csv`) | RC (numbers identical) |
| Fig. 9 (paired held-out error) | not located | `cmpb/data/reconstruction/` | NG |
| BraTS χ-flip numbers in the text (335/1,251) | `cmpb/evaluation/topology_part_b/chiflip/` | `brats_chiflip_k16_summary.json` `921202896ac0` (derived summary of the audited full-N run) | GO (summary stored; the run needs BraTS and a GPU) |

## 3. Notes

(a) *What "recomputed" means.* The scripts were run on the stored records in this repository; the printed numbers equal those in V9. This does not re-create the underlying measurements (GPU runs, topology pipelines), which are not repeated.

(b) *DRIVE tables.* The bodies of `drive_core_table.tex` and `drive_perimage_table.tex` generated from `exp_b1_corrected.csv` are identical to the V9 files; only the `\caption` text differs, because the V9 captions were edited by hand after the generator was written (the generator still carries the R2.3 wording). `drive_core_table_S.tex` has the same body as `drive_core_table.tex` (placement option `[H]`); no separate generator was found.

(c) *Derived records.* `brats_chiflip_k16_summary.json` (its `source_sha256_prefix16` field names the three source files) and `qualitative_cpu_fp_provenance.csv` (extracted by `cmpb/provenance/extract_cpu_fp_provenance.py` from the per-case `case_provenance.json` files) were derived from run records outside this repository; machine paths were removed and numbers unchanged.

(d) *Not reproducible from this repository.* The GPU measurements (runtime, memory, whole-grid and seam-layer verification, GPU comparison), the BraTS/DRIVE/CREMI pipelines (need the datasets), the 77-crop operator comparison with Min/Max (record E1), and the qualitative arrays. The held-out slice reconstruction table is re-aggregated from stored per-unit metrics only. Their producing code is included where located, and the code state is documented; the results themselves are not claimed to be reproduced here.

(e) *Array final cross-validation.* In Figure 8a the NVML bars use `dev_abs_MiB_med`. This is sampled absolute GPU memory for the process, including the CUDA context. The device column of the separate S-E.2 experiment reports the change from the pre-run baseline. The matched thickness in Figure 8a is about 9.7 original voxel layers. The published v1.0.2 evaluator, data and producing scripts retain their archived byte content. This clarification does not change the values used to draw the bars.
