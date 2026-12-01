# run_swmm.py
from pyswmm import Simulation

inp = "tests/data/swmm_test.inp"  # run from the repository root

with Simulation(inp) as sim:
    # Try to save time-series to the RPT file (SaveOut2rpt=True).
    model = getattr(sim, "_model", None)
    if model is not None and hasattr(model, "swmm_start"):
        try:
            model.swmm_start(True)
            while True:
                t = model.swmm_step()
                if t <= 0:
                    break
            model.swmm_end()
            model.swmm_report()
        except Exception as exc:
            print(f"SaveOut2rpt run failed ({exc}); falling back to normal sim.")
            for _ in sim:
                pass
    else:
        for _ in sim:
            pass

print("Simulation complete")
