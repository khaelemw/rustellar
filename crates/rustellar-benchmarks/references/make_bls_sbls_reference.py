"""Write Sparse BLS's periodogram for two sparse curves, for rustellar-bls.

Sparse BLS (Panahi & Zucker 2021) is Java, at github.com/aviadpi/SparseBLS.
The repository has no licence, so it is not copied here: this script clones
it at commit 4cb8dcb into a temporary folder, replaces Apache Commons'
`FastMath` with `java.lang.Math` (its only dependency, used for `pow`),
compiles it with `sbls/RunSbls.java` and runs it. Needs git and a JDK
(`javac`, `java`) on the path.

Its defaults: frequencies 0.01 to 2 per day in steps of 1e-4, at least 3
points in transit, the longest box 0.15 P^(1/3) days, magnitudes (larger is
fainter, so the flux is negated). Its power, SR, is the chi-squared fall
over the total weight.

Reads the curves of crates/rustellar-bls/tests/reference/sparse_points.csv
and writes, beside it, every 10th period of each:

    sbls_power.csv  case, period, sr

Run from the repository root:

    python crates/rustellar-benchmarks/references/make_bls_sbls_reference.py
"""

import csv
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REF = ROOT / "crates" / "rustellar-bls" / "tests" / "reference"
HARNESS = Path(__file__).resolve().parent / "sbls" / "RunSbls.java"
COMMIT = "4cb8dcb"
CASES = ["noise_a", "transit_a"]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        subprocess.run(["git", "clone", "-q", "https://github.com/aviadpi/SparseBLS", str(tmp / "sbls")], check=True)
        subprocess.run(["git", "-C", str(tmp / "sbls"), "checkout", "-q", COMMIT], check=True)
        sources = list((tmp / "sbls" / "src").rglob("*.java"))
        for f in sources:
            text = f.read_text(encoding="utf-8")
            text = text.replace("import org.apache.commons.math3.util.FastMath;", "")
            f.write_text(text.replace("FastMath.", "Math."), encoding="utf-8")
        shutil.copy(HARNESS, tmp / "RunSbls.java")
        classes = tmp / "classes"
        subprocess.run(["javac", "-d", str(classes), *map(str, sources), str(tmp / "RunSbls.java")], check=True)

        rows = [r for r in csv.reader(open(REF / "sparse_points.csv")) if r and not r[0].startswith("#")][1:]
        out = []
        for case in CASES:
            curve = tmp / f"{case}.csv"
            with open(curve, "w", newline="\n") as f:
                for c, t, x, e in rows:
                    if c == case:
                        f.write(f"{t},{-float(x)!r},{e}\n")
            power = tmp / f"{case}_sr.csv"
            subprocess.run(["java", "-cp", str(classes), "RunSbls", str(curve), str(power), "1"], check=True)
            lines = open(power).read().splitlines()[1:]
            for k, line in enumerate(lines):
                if k % 10:
                    continue
                f_, sr = line.split(",")
                # SBLS's period: 1/f rounded half-even to 8 places.
                out.append((case, f"{1.0 / float(f_):.8f}", sr))

    with open(REF / "sbls_power.csv", "w", newline="\n") as f:
        f.write(f"# Sparse BLS {COMMIT} (make_bls_sbls_reference.py)\n")
        f.write("case,period,sr\n")
        for r in out:
            f.write(",".join(r) + "\n")
    print(len(out), "rows")


if __name__ == "__main__":
    main()
