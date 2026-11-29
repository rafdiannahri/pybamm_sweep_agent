import traceback
from typing import Literal
from pydantic import BaseModel, Field
import pybamm
import time

ModelName = Literal["SPM", "SPMe", "DFN"]
PARAMETER_SET = "ORegan2022"
SIM_VERSION = 3
MODELS = {
    "SPM": pybamm.lithium_ion.SPM,
    "SPMe": pybamm.lithium_ion.SPMe,
    "DFN": pybamm.lithium_ion.DFN,
}
class RunSpec(BaseModel):
    model: ModelName = Field("SPM", description="SPM (fast), SPMe, or DFN (= P2D, highest fidelity)")
    c_rate: float = Field(ge=0.1, le=3.0, description="Discharge C-rate")
    ambient_temp_C: float = Field(ge=0.0, le=45.0, description="Ambient Temperature in °C")

def _result(status, error_msg=None, capacity=None, end_voltage=None, solve_time=None):
    return {
        "capacity_Ah": capacity,
        "end_voltage_V": end_voltage,
        "solve_time_s": solve_time,
        "status": status,
        "error_msg": error_msg,
    }

def run_simulation(spec: RunSpec) -> dict:
    t0 = time.perf_counter()
    try:
        params = pybamm.ParameterValues(PARAMETER_SET)
        T_K = spec.ambient_temp_C + 273.15
        params.update = {
            "Ambient temperature [K]": T_K,
            "Initial temperature [K]": T_K
        }

        nominal_Ah = params["Nominal cell capacity [A.h]"]
        v_min = params["Lower voltage cut-off [V]"]
        experiment = pybamm.Experiment([
            f"Discharge at {spec.c_rate}C until {v_min} V"
        ])
        sim = pybamm.Simulation(
            MODELS[spec.model](),
            parameter_values = params,
            experiment = experiment
        )

        sol = sim.solve(initial_soc=1.0)



        capacity = float(sol["Discharge capacity [A.h]"].entries[-1])
        end_voltage = float(sol["Voltage [V]"].entries[-1])
    except Exception as e:
        traceback.print_exc()
        return _result("failed",
                       error_msg=f"{type(e).__name__}: {e}"[:300],
                       solve_time=round(time.perf_counter() - t0, 2))

    solve_time = time.perf_counter() - t0

    problems = []
    if capacity <= 0:
        problems.append(f"capacity {capacity} Ah <= 0")
    if capacity > 1.1 * nominal_Ah:
        problems.append(f"capacity {capacity} Ah > 110% of nominal ({nominal_Ah} Ah)")
    if abs(end_voltage - v_min) > 0.05:
        problems.append(f"end voltage {end_voltage} V, cut-off not reached")

    if problems:
        return _result("implausible", error_msg="; ".join(problems),
                       capacity=capacity, end_voltage=end_voltage,
                       solve_time=solve_time)

    return _result("ok", capacity=capacity, end_voltage=end_voltage,
                   solve_time=solve_time)

if __name__ == "__main__":

    print(run_simulation(RunSpec(c_rate=1, ambient_temp_C=25)))
    print(run_simulation(RunSpec(c_rate=3, ambient_temp_C=25)))
    print(run_simulation(RunSpec(c_rate=1, ambient_temp_C=0)))
    # print(run_simulation(RunSpec(c_rate=10, ambient_temp_C=25)))