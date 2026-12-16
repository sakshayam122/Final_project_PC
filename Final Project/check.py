"""Independently recompute the frozen experiment from its raw CSVs."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", nargs="?", default="cpu", choices=("cpu", "gpu"))
mode = parser.parse_args().mode
root = Path("results") / mode

# Independent expected sets from the experiment design, never used to run it.
training = [4, 8, 16, 32, 64, 96, 128, 256, 512, 1024]
small = [6, 12, 24, 40, 48, 56, 72, 80, 112]
design = {
    "matrix": (training, small + [160, 192, 320, 384, 640, 768, 896, 1000, 1152, 1280]),
    "convolution": (training + [2048, 4096], small + [320, 384, 640, 768, 1280, 1536, 2560, 3072, 3584, 4608]),
}
configs = [
    ("serial", 1, ""), ("openmp", 2, ""), ("openmp", 4, ""), ("openmp", 8, ""),
    ("global", "", 8), ("global", "", 16), ("global", "", 32),
    ("shared", "", 8), ("shared", "", 16), ("shared", "", 32), ("openmp", 1, ""),
]
tests = [2, 3, 4, 5, 6, 8, 12, 16, 17, 31, 32, 33, 127, 1003]


def operations(n):
    return 256 if n <= 16 else 64 if n <= 48 else 16 if n <= 128 else 1


def family(i):
    if i == 0:
        return "serial"
    return "OpenMP" if i <= 3 else "CUDA"


def crossover(sides, margins):
    # Require three or more strict wins through the largest sampled size.
    start = len(sides)
    while start and margins[start - 1] > 0:
        start -= 1
    if len(sides) - start < 3:
        return "no sustained CUDA advantage"
    if start == 0:
        return f"CUDA ahead from first sample N={sides[0]} (lower boundary unknown)"
    return f"CUDA ahead from N={sides[start]} through {sides[-1]} (previous N={sides[start-1]})"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read(file, fields):
    records = {}
    with (root / (file + ".csv")).open(newline="") as stream:
        for row in csv.DictReader(stream, strict=True):
            key = tuple(int(row[k]) if k in ("n", "id", "trial") else row[k]
                        for k in fields.split())
            require(key not in records, (file, "duplicate", key))
            require(None not in row and None not in row.values(), (file, row))
            records[key] = row
    return records


def check(row, **values):
    for column, expected in values.items():
        actual = row[column]
        if isinstance(expected, float):
            ok = math.isclose(float(actual), expected, rel_tol=1e-10, abs_tol=1e-13)
        else:
            ok = actual == str(expected)
        require(ok, (column, "expected", expected, row))


def positive(row, column):
    x = float(row[column])
    require(math.isfinite(x) and x > 0, (column, row))
    return x


hardware = (root / "hardware.txt").read_text()
key, = [s.split()[1] for s in hardware.splitlines() if s.startswith("key ")]
require(("CPU only" in hardware) == (mode == "cpu"), "Wrong hardware log")
ids = {problem: set(range(11)) for problem in design}
for line in (root / "exclusions.txt").read_text().splitlines():
    problem, config, reason = line.split(maxsplit=2)
    ids[problem].remove(int(config))

group = "problem phase n id"
trials = read("trials", group + " trial")
summary = read("benchmarks", group)
correct = read("correctness", group)
profiles = read("profiles", "problem n")
evaluation = read("evaluation", "problem n")
overhead = read("overhead", "problem")
costs = read("costs", "problem n baseline")
tables = [trials, summary, correct, profiles, evaluation, overhead, costs]
counts = [len(t) for t in tables]
copies = read("transfers", "problem phase n trial") if mode == "gpu" else {}
tables.append(copies)
comparison = []
notes = []

def verify_trials(problem, train, unseen, active, eligible, gpu_ids):
    times, winners, kernels, transfers = {}, {}, {}, {}
    for phase, sizes in [("test", tests), ("profile", train), ("evaluate", unseen)]:
        for n in sizes:
            times[n] = {}
            for i in active:
                k = (problem, phase, n, i)
                verification = correct.pop(k)
                check(verification, valid=1, first_failure="")
                error = float(verification["max_error"])
                require(math.isfinite(error) and error >= 0, verification)
                if phase == "test":
                    continue
                method, threads, block = configs[i]
                rows = [trials.pop(k + (j,)) for j in range(1, 6)]
                for row in rows:
                    check(row, operations=operations(n))
                result = summary.pop(k)
                for row in rows + [result]:
                    check(row, valid=1, method=method, threads=threads, block=block)
                    if not block:
                        check(row, kernel_ms="")
                values = [positive(r, "ms") for r in rows]
                times[n][i] = ms = median(values)
                speedup = times[n][0] / ms
                check(result, ms=ms, min_ms=min(values), max_ms=max(values),
                      speedup=speedup, efficiency_pct=100 * speedup / threads
                      if method == "openmp" else "")
                if block:
                    kernels[n,i] = median(positive(r, "kernel_ms") for r in rows)
                    check(result, kernel_ms=kernels[n,i])
            if phase != "test":
                winners[n] = min(eligible, key=times[n].get)
                if gpu_ids:
                    batch = [copies.pop((problem,phase,n,j)) for j in range(1,6)]
                    for row in batch:
                        check(row, operations=operations(n))
                    transfers[n] = median(positive(r,"copy_ms") for r in batch)

    return times, winners, kernels, transfers


for problem, (train, unseen) in design.items():
    active = sorted(ids[problem])
    eligible = [i for i in active if i != 10]
    gpu_ids = [i for i in eligible if i >= 4]
    cpu_ids = [i for i in eligible if i < 4]
    require(bool(gpu_ids) == (mode == "gpu"), "No usable GPU or incorrect mode")
    require(0 in active and 10 in active, "Missing serial or single-thread baseline")
    require(not set(train).intersection(unseen), "Training overlap")
    for i in set(active).intersection([1, 2, 3, 10]):
        t = configs[i][1]
        require(f"OpenMP requested {t} actual {t}" in hardware, "Missing team verification")

    times, winners, kernels, transfers = verify_trials(problem, train, unseen, active, eligible, gpu_ids)
    for n in train:
        check(profiles.pop((problem, n)), id=winners[n], ms=times[n][winners[n]], key=key)
    trained = min(eligible, key=lambda i: sum(times[n][i] / times[n][winners[n]] for n in train))
    info = overhead.pop((problem,))
    cuda_id = -1
    if gpu_ids:
        fastest_gpu = {n: min(times[n][i] for i in gpu_ids) for n in train}
        cuda_id = min(gpu_ids, key=lambda i: sum(times[n][i] / fastest_gpu[n] for n in train))
    check(info, fixed_id=trained, cuda_id=cuda_id)
    lookup = positive(info, "lookup_ms")
    positive(info, "load_ms")
    cost = positive(info, "profile_ms")
    require(cost >= sum(sum(times[n].values()) for n in train), "Profile cost too small")
    hits = close = method_hits = 0
    selected_total = best_total = 0
    baselines = [("serial",0), ("omp2",1), ("cuda",cuda_id),
                 ("omp4",2), ("global16",5), ("trained",trained)]
    for n in unseen:
        near = min(train, key=lambda x: (abs(x - n), x))
        selected, best = winners[near], winners[n]
        chosen, fastest = times[n][selected], times[n][best]
        ratio = chosen / fastest
        check(evaluation.pop((problem, n)), nearest=near, selected_id=selected, best_id=best,
              selected_ms=chosen, best_ms=fastest, hit=int(selected == best), ratio=ratio,
              loss_pct=100 * (ratio - 1), distance=abs(n - near) / n,
              extrapolated=int(n < min(train) or n > max(train)))
        hits += selected == best
        method_hits += family(selected) == family(best)
        close += ratio <= 1.05
        selected_total += chosen
        best_total += fastest
        for label, i in baselines:
            if i not in active:
                continue
            savings = times[n][i] - chosen - lookup
            check(costs.pop((problem, n, label)), id=i, fixed_ms=times[n][i],
                  savings_ms=savings, recover=math.ceil(cost / savings) if savings > 0 else "",
                  strict=math.floor(cost / savings) + 1 if savings > 0 else "")

    sides = sorted(train + unseen)
    margins = []
    groups = {"serial": [], "OpenMP": [], "CUDA": [], "tie": []}
    for n in sides:
        cpu = min(cpu_ids, key=times[n].get)
        best = winners[n]
        tied = {family(i) for i in eligible if times[n][i] == times[n][best]}
        label = family(best) if len(tied) == 1 else "tie"
        groups[label].append(n)
        row = [problem, "profile" if n in train else "evaluate", n, label, best, cpu, times[n][cpu]]
        if gpu_ids:
            gpu = min(gpu_ids, key=times[n].get)
            total = times[n][gpu]
            kernel = kernels[n,gpu]
            margins.append(times[n][cpu] - total)
            row += [gpu, total, kernel, total-kernel, transfers[n], margins[-1]]
        else:
            row += [""] * 6
        comparison.append(row)

    count = len(unseen)
    notes.append(f"\n{problem} | all sampled sides by winner")
    for method, ns in groups.items():
        if ns:
            notes.append(f"{method}: " + ", ".join(map(str,ns)))
    if gpu_ids:
        notes.append(crossover(sides, margins))
        smallest = [n for n in sides if n <= 128]
        flipped = []
        for n in smallest:
            gpu = min(gpu_ids, key=times[n].get)
            cpu_ms = min(times[n][i] for i in cpu_ids)
            if kernels[n,gpu] < cpu_ms <= times[n][gpu]:
                flipped.append(n)
        notes.append(f"N <= 128 with a faster kernel but no GPU host-time win: {flipped}")
        notes.append(f"Median copy-only round trip across N <= 128: {median(transfers[n] for n in smallest):.6g} ms")
    else:
        notes.append("CPU only. CUDA crossover and savings unavailable.")
    notes.append(f"Training {cost:.6f} ms, table load {float(info['load_ms']):.6f} ms, lookup {lookup:.8g} ms")
    for title, value in [("Exact ID",hits), ("Method family",method_hits), ("Within 5%",close)]:
        notes.append(f"{title}: {value}/{count} ({value/count:.1%})")
    net = selected_total + count * lookup
    notes.append(f"One call per unseen size: selected {selected_total:.6f} ms, with lookup {net:.6f} ms, fastest {best_total:.6f} ms")
    for label, i in baselines[:3]:
        if i in active:
            total = sum(times[n][i] for n in unseen)
            notes.append(f"{label} ID {i}: {total:.6f} ms, selector savings including lookup {total-net:+.6f} ms ({(total-net)/total:+.2%})")

for table in tables:
    require(not table, ("Unexpected rows", list(table)[:3]))
with (root / "crossover.csv").open("w",newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow("problem phase n winner best_id cpu_id cpu_ms gpu_id gpu_ms kernel_ms non_kernel_ms copy_ms cpu_minus_gpu_ms".split())
    writer.writerows(comparison)
text = "\n".join(notes).strip() + "\n"
(root / "summary.txt").write_text(text)
print(text)
print(f"PASS {mode}: {counts[0]} trials, {counts[1]} summaries, {counts[2]} checks, "
      f"{counts[3]} profiles, {counts[4]} decisions, {counts[5]} overhead rows, "
      f"{counts[6]} baseline comparisons")
