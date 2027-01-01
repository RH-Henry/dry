# dry

Fuzzy inference system files (`.fis`) and standalone zero-dependency Python 3 simulator for our SY10 fuzzy drought decision-support prototype.

> **Copyright note:** For copyright reasons (as the original MATLAB script was partly adapted from SY10 lab material), the MATLAB `.m` file has intentionally not been kept in this public repository. The standalone Python 3 reimplementation (`projet_SY10_secheresse.py`) was written from scratch and is designed to behave identically, directly parsing `SF6.fis`–`SF10.fis`.

## Files

Place `projet_SY10_secheresse.py` and all five `.fis` files in the **same working directory** (or pass `--fis-dir`):

| File | Role |
|---|---|
| `projet_SY10_secheresse.py` | Standalone pure-Python 3 simulator (standard library only): directly parses `SF6.fis`–`SF10.fis`, computes 101-level $\alpha$-cut fuzzy arithmetic, runs chained inference, and prints consequences. |
| `SF6.fis` | Mamdani FIS (3 inputs, 27 rules): thermal risk to crops (`temp_ok`, `temp_danger`, `temp_mort`). |
| `SF7.fis` | Mamdani FIS (2 inputs, 9 rules): crop risk weighted by agricultural employment (`faible`, `moyen`, `terrible`). |
| `SF8.fis` | Mamdani FIS (2 inputs, 6 rules): livestock risk (`Faible`, `Moyen`, `Elevée`). |
| `SF9.fis` | Mamdani FIS (3 inputs, 27 rules): overall socio-economic impact (`Faible`, `Moyen`, `Grand`). |
| `SF10.fis` | Mamdani FIS (2 inputs, 12 rules): final water-restriction level (`vigilance`, `alerte`, `renforcee`, `crise`). |

## Prerequisites

- **Python 3.8+** (standard library only — no third-party packages or `pip install` required, and no MATLAB installation needed).

## Usage

### Command Line

```bash
# Run all 5 reference cases (Cases 1 to 5)
python projet_SY10_secheresse.py

# Run a single reference case (1, 2, 3, 4, or 5)
python projet_SY10_secheresse.py --case 4

# Interactive terminal prompts (press Enter to keep defaults from --case, default: Case 3)
python projet_SY10_secheresse.py --interactive
python projet_SY10_secheresse.py --interactive --case 1

# Output results as JSON (machine-readable)
python projet_SY10_secheresse.py --case 5 --json

# Load SF6.fis–SF10.fis from a custom directory
python projet_SY10_secheresse.py --all --fis-dir /path/to/fis/folder
```

### Python Import

You can also call the simulator programmatically from Python:

```python
from projet_SY10_secheresse import CASES, run_case

result = run_case(CASES[4])
print(result["SF10"])
```

## Input Format and Constraints

In interactive mode, fuzzy numbers accept space-, comma-, or semicolon-separated values (with or without square brackets, e.g., `44.5 50.7 57.0` or `[44.5 50.7 57.0]`). When calling `run_case(...)` from Python, pass plain lists of floats.

1. **Water balance (12 parameters)**:
   - `Se`: initial water stock in mm (strictly positive scalar);
   - `METP`: 30-day potential evapotranspiration in mm (`[min, mode, max]`);
   - `Rf`, `Ru`, `Rc`: forest, urban, and cropland runoff rates in % (`[a, b, c]`);
   - `Pu`, `Pa`, `Pc`: urban, agricultural, and cultivated land shares in % (scalars);
   - `P`: 30-day precipitation of the recharge month in mm (scalar);
   - `Ci`: 30-day non-crop water consumption in mm (scalar, automatically expanded to `[0.90*Ci, Ci, 1.10*Ci]`);
   - `Cs`: 30-day exceptional consumption in mm (`[a, b, c, d]`);
   - `Pp10`: 10-day forecast precipitation in mm (`[a, b, c]`, automatically multiplied by `3` to scale to 30 days).
2. **Crop mix (4 parameters)**: `Xpbs`, `Xo`, `Xa`, `Xm` (shares of cultivated area in %).
3. **Fuzzy chain `SF6`–`SF9` (7 parameters)**: `T7j` (°C), `CeauA` (%), `Pind` (%), `Tmmatin` (°C), `Tmmidi` (°C), `Tmsoir` (°C), `Pagr` (%).

**Validity constraints enforced by the user** *(not checked automatically by the script)*:
- `Se > 0` (used as the denominator in `IDK2 = IDK1 / Se`);
- `P`, `METP`, `Ci`, `Cs`, `Pp10` non-negative;
- percentages in `[0, 100]` with `Pc <= Pa`, `Pa + Pu <= 100`, and `Xpbs + Xo + Xa + Xm = 100`;
- non-decreasing vertices for every fuzzy number (`a <= b <= c` or `a <= b <= c <= d`).

## Implementation Details

- **Fuzzy arithmetic via $\alpha$-cuts (`nb_alpha = 101`)** [Zalila 1993-2026], p. 6-4, 6-13 to 6-16: computes `taux_Rg`, `Rg`, `I`, `Sa`, `Ec`, `Pp_eff`, `Cp`, `Ed`, `IDK1`, and `IDK2 = IDK1 / Se` across 101 evenly spaced $\alpha$-levels in `[0, 1]`.
- **Symbolic chaining (`SF6` → `SF9`) via the Generalized Zalila Algorithm** [Zalila 1993-2026], p. 5-25 to 5-30: `min`/`max` inference without intermediate defuzzification. Intermediate consequence vectors (`SF6`, `SF7`, `SF8`, `SF9`) are normalized by their height (`vec / max(vec)`) and fed directly into downstream rule antecedents.
- **Non-singleton matching (`IDK2` → `SF10`)** [Zalila 1993-2026], p. 5-26, 6-4, and 7-20 to 7-21: reconstructs the membership function `mu_IDK2` from the 101 $\alpha$-cuts on `x_grid` (2,000-point uniform grid plus all 202 $\alpha$-cut endpoints), clamps abscissas to `SF10`'s input range (`[-100, 100]`), and computes generalized possibility matching degrees `max(min(mu_IDK2, mu_mf))` against the 4 input classes of `SF10` before combining with normalized `SF9`.

## Outputs

The script prints the fuzzy consequence vector of each block (`SF6` to `SF10`) to the console in the form:

```text
Conséquence SF10 = {(vigilance;...),(alerte;...),(renforcee;...),(crise;...)}
```

No plots are generated automatically; intermediate quantities (`Ec`, `I`, `IDK1`, `IDK2`, `degIDK2`, `SF6`–`SF10`) are returned by `run_case(...)` and can be exported with `--json`.

## References

- **[Zalila 1993-2026]** Z. Zalila, Mathématiques du Flou : Concepts et Applications. Ouvrage de Cours de l’Unité de Valeur SY10. Alliance Sorbonne Université | Université de Technologie de Compiègne, Novembre 2026, v34.7, France, 263 p.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
