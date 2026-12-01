# Astlingen data

Working directory for the Astlingen benchmark files used by the training
scripts, the scenario helpers, and the tutorial notebooks.

- **Committed:** `astlingen_event_catalog.json` (rainfall events 2000–2009) and
  this README.
- **Downloaded on first use, gitignored:** `Astlingen_SWMM.inp`, the rainfall
  files `1Astlingen_Erft1.txt`–`4Astlingen_Erft4.txt`, `EFD_Control.txt`,
  `Readme.txt`, and `astingen.jpg` from the
  [upstream Astlingen repository](https://github.com/open-toolbox/SWMM-Astlingen).

`resolve_astlingen_runtime_input(...)` and `ensure_astlingen_assets(...)` in
`swmm_pilot.scenarios` perform the download, so any training script or notebook
fills this folder. The Astlingen files themselves are not redistributed in this
repository.
