# Use Event Catalogs

An event catalog lists the rainfall events in a long rainfall record, with their
depth, duration, and peak intensity. Selecting training and validation events
from it with a fixed seed makes event splits reproducible and recorded. For a
handful of hand-picked events, [manual events](create_a_scenario.md#3-choose-events)
are simpler.

## Select events from a catalog

```python
from pathlib import Path

from swmm_pilot.scenario_tools import CatalogEventSelection, prepare_catalog_events
from swmm_pilot.scenarios.astlingen import (
    ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
    resolve_astlingen_runtime_input,
)

shared_root = Path(".").resolve()
base_input_file = resolve_astlingen_runtime_input(shared_root=shared_root)

train_events, eval_events, metadata = prepare_catalog_events(
    shared_root=shared_root,
    base_input_file=base_input_file,
    selection=CatalogEventSelection(
        catalog_path=ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,   # relative to shared_root
        years=(2000, 2001),
        min_avg_depth_mm=5.0,
        max_duration_hours=24.0,
        validation_split_fraction=0.1,
        event_split_seed=42,
    ),
)
```

Pass the events to a scenario builder and `metadata` to its `metadata=` argument,
so the selection is recorded in the run manifest.

| `CatalogEventSelection` field | Effect |
| --- | --- |
| `years`, `months` | keep events in these years or months |
| `min_/max_duration_hours`, `min_/max_avg_depth_mm`, `min_/max_peak_intensity_mm_per_hour` | filter by event descriptors |
| `sample_count`, `sampling_mode` | keep only *n* matching events, either `"random"` (seeded) or `"chronological"` |
| `validation_split_fraction` | fraction of the selected events used for validation |
| `test_split_fraction` | fraction held out as a test set (see below) |
| `event_split_seed` | seed for sampling and splitting |
| `simulation_lead_hours`, `simulation_tail_hours` | hours simulated before and after the rain; default from the catalog (6 h and 12 h for Astlingen) |

`prepare_catalog_events` returns two lists, so set only one of
`validation_split_fraction` or `test_split_fraction`. For three-way and
cross-validation splits:

- `prepare_catalog_event_split(...)` returns an object with `train_events`,
  `validation_events`, `test_events`, and `metadata`.
- `prepare_catalog_cross_validation_folds(..., num_folds=5)` returns one object
  per fold, each with `fold_index`, `train_events`, `validation_events`, and
  `metadata`.

Both take the same arguments as `prepare_catalog_events`.

## The Astlingen catalog

`data/tutorial/astlingen/astlingen_event_catalog.json` is committed to the
repository. It covers 2000–2009 with 1,317 events, using a 6 h inter-event dry
period and a 0.5 mm minimum depth. You do not need to regenerate it.

`scripts.event_catalogs.generate_astlingen_event_catalog` rebuilds it. It
**overwrites** that file and defaults to year 2000 only, so pass the full range
and run it after the Astlingen model has been downloaded (for example by one
training run):

```bash
python -m scripts.event_catalogs.generate_astlingen_event_catalog --year-range 2000-2009
```

## Build a catalog for your own network

```python
from pathlib import Path

from swmm_pilot.scenario_tools import EventCatalogBuildSpec, write_event_catalog

write_event_catalog(
    spec=EventCatalogBuildSpec(
        base_input_file=Path("data/my_network/model.inp"),
        output_path=Path("data/my_network/event_catalog.json"),
        rain_gage_ids=("RG1", "RG2"),       # averaged for avg_depth_mm
        catalog_name="my_network",
        event_id_prefix="my_network",
        catalog_year_range=(2010, 2020),
        interevent_dry_hours=6.0,           # dry gap that separates two events
        min_event_avg_depth_mm=0.5,
    )
)
```

The rainfall is read from the time series referenced by the model's rain
gauges. Then set `catalog_path` in `CatalogEventSelection` to the output file,
relative to `shared_root`.
