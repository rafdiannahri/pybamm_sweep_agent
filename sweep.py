import time
from itertools import product
import sys
from sim import RunSpec, run_simulation
from db import init_db, make_hash, get_run, insert_run

FORCE = "--force" in sys.argv

C_RATES = [0.5, 1.0, 2.0]
TEMPS_C = [10.0, 25.0, 40.0]

def main():
    init_db()

    results = []
    n_run, n_cached = 0, 0
    t_start = time.perf_counter()

    for c_rate, temp in product(C_RATES, TEMPS_C):
        spec = RunSpec(c_rate=c_rate, ambient_temp_C=temp)
        run_hash = make_hash(spec)

        hit = get_run(run_hash)
        if hit and hit["status"] == "ok":
            n_cached += 1
            results.append({**hit, "source": "cache"})
            continue

        print(f"  running C={c_rate}, T={temp} °C ...")
        result = run_simulation(spec)
        insert_run(spec, result)
        n_run += 1
        results.append({"c_rate": c_rate, "ambient_temp_C": temp,
                        **result, "source": "new"})

    total = time.perf_counter() - t_start
    print(f"\n{len(results)} planned | {n_run} run | "
          f"{n_cached} from cache | {total:.1f} s total\n")

    print(f"{'C-rate':>6} {'T [°C]':>7} {'Cap [Ah]':>9} {'Status':>12} {'Source':>7}")
    for r in results:
        cap = f"{r['capacity_Ah']:.3f}" if r["capacity_Ah"] is not None else "-"
        print(f"{r['c_rate']:>6} {r['ambient_temp_C']:>7} {cap:>9} "
              f"{r['status']:>12} {r['source']:>7}")


if __name__ == "__main__":
    main()