#!/usr/bin/env python3
"""Pure-Python simulator for the SY10 fuzzy drought decision-support model.

Faithful, zero-dependency Python 3 port of ``projet_SY10_secheresse.m`` that
directly parses ``SF6.fis`` through ``SF10.fis`` and reproduces:

- Part I (CAF1–CAF5): 101-level alpha-cut fuzzy arithmetic [Zalila 1993-2026].
- Part II (SF6 -> SF9): symbolic chaining without intermediate defuzzification
  via the Generalized Zalila Algorithm [Zalila 1993-2026].
- Part III (SF10): non-singleton membership reconstruction of IDK2 on a
  2,000-point grid plus 202 alpha-cut endpoints, clamped to [-100, 100], and
  generalized possibility matching [Zalila 1993-2026].

Usage examples:
    python projet_SY10_secheresse.py --case 1
    python projet_SY10_secheresse.py --all
    python projet_SY10_secheresse.py --interactive
    python projet_SY10_secheresse.py --case 4 --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Built-in presets (the 5 reference cases from the SY10 report)
# ---------------------------------------------------------------------------
CASES: Dict[int, dict] = {
    1: {
        "name": "Case 1 — Calvados (Bessin), August 2026",
        "Se": 12.0,
        "METP": [44.5, 50.7, 57.0],
        "Rf": [5.0, 10.0, 15.0],
        "Ru": [65.0, 75.0, 85.0],
        "Rc": [15.0, 25.0, 35.0],
        "Pu": 11.6,
        "Pa": 66.2,
        "Pc": 37.9,
        "P": 24.6,
        "Ci": 0.85,
        "Cs": [0.0, 0.05, 0.1, 0.15],
        "Pp10": [2.5, 5.0, 8.0],
        "Xpbs": 34.5,
        "Xo": 11.0,
        "Xa": 32.3,
        "Xm": 22.2,
        "T7j": 20.3,
        "CeauA": 55.0,
        "Pind": 12.4,
        "Tmmatin": 15.3,
        "Tmmidi": 25.2,
        "Tmsoir": 18.0,
        "Pagr": 2.9,
    },
    2: {
        "name": "Case 2 — Finistère (Élorn), April 2024",
        "Se": 85.0,
        "METP": [19.0, 22.0, 26.0],
        "Rf": [8.0, 13.0, 18.0],
        "Ru": [70.0, 80.0, 90.0],
        "Rc": [20.0, 30.0, 40.0],
        "Pu": 13.6,
        "Pa": 55.6,
        "Pc": 35.3,
        "P": 203.8,
        "Ci": 0.85,
        "Cs": [0.0, 0.0, 0.0, 0.0],
        "Pp10": [22.0, 31.0, 40.0],
        "Xpbs": 21.7,
        "Xo": 12.0,
        "Xa": 22.5,
        "Xm": 43.8,
        "T7j": 10.1,
        "CeauA": 70.0,
        "Pind": 13.0,
        "Tmmatin": 6.3,
        "Tmmidi": 13.9,
        "Tmsoir": 9.0,
        "Pagr": 4.2,
    },
    3: {
        "name": "Case 3 — Calvados (Bessin), November 2026",
        "Se": 40.0,
        "METP": [110.0, 121.0, 135.0],
        "Rf": [5.0, 10.0, 15.0],
        "Ru": [65.0, 75.0, 85.0],
        "Rc": [15.0, 25.0, 35.0],
        "Pu": 11.6,
        "Pa": 66.2,
        "Pc": 37.9,
        "P": 36.1,
        "Ci": 0.85,
        "Cs": [0.0, 0.0, 0.0, 0.0],
        "Pp10": [24.0, 33.0, 42.0],
        "Xpbs": 34.5,
        "Xo": 11.0,
        "Xa": 32.3,
        "Xm": 22.2,
        "T7j": 7.8,
        "CeauA": 55.0,
        "Pind": 12.4,
        "Tmmatin": 5.4,
        "Tmmidi": 10.9,
        "Tmsoir": 6.8,
        "Pagr": 2.9,
    },
    4: {
        "name": "Case 4 — Pyrénées-Orientales (Têt), August 2023",
        "Se": 15.0,
        "METP": [121.70, 137.11, 152.53],
        "Rf": [6.0, 11.0, 16.0],
        "Ru": [70.0, 80.0, 90.0],
        "Rc": [18.0, 28.0, 38.0],
        "Pu": 7.29,
        "Pa": 31.83,
        "Pc": 7.73,
        "P": 69.88,
        "Ci": 1.18,
        "Cs": [0.1, 0.2, 0.3, 0.4],
        "Pp10": [9.0, 19.35, 31.6],
        "Xpbs": 2.14,
        "Xo": 0.40,
        "Xa": 97.08,
        "Xm": 0.38,
        "T7j": 24.5,
        "CeauA": 7.83,
        "Pind": 6.4,
        "Tmmatin": 29.7,
        "Tmmidi": 32.0,
        "Tmsoir": 24.0,
        "Pagr": 3.1,
    },
    5: {
        "name": "Case 5 — Doubs (Besançon), July 2026",
        "Se": 15.0,
        "METP": [103.49, 110.36, 117.24],
        "Rf": [5.0, 10.0, 15.0],
        "Ru": [65.0, 75.0, 85.0],
        "Rc": [15.0, 25.0, 35.0],
        "Pu": 7.64,
        "Pa": 42.52,
        "Pc": 5.89,
        "P": 111.50,
        "Ci": 0.66,
        "Cs": [0.2, 0.4, 0.6, 0.8],
        "Pp10": [0.2, 2.71, 7.8],
        "Xpbs": 26.35,
        "Xo": 21.09,
        "Xa": 26.69,
        "Xm": 25.87,
        "T7j": 18.8,
        "CeauA": 89.16,
        "Pind": 18.4,
        "Tmmatin": 19.4,
        "Tmmidi": 23.9,
        "Tmsoir": 12.8,
        "Pagr": 2.6,
    },
}


# ---------------------------------------------------------------------------
# Membership functions & .fis parser
# ---------------------------------------------------------------------------
def trimf(x: float, params: Sequence[float]) -> float:
    a, b, c = params
    if x == b:
        return 1.0
    if x <= a or x >= c:
        return 0.0
    if x < b:
        return (x - a) / (b - a)
    return (c - x) / (c - b)


def trapmf(x: float, params: Sequence[float]) -> float:
    a, b, c, d = params
    if b <= x <= c:
        return 1.0
    if x <= a or x >= d:
        return 0.0
    if x < b:
        return (x - a) / (b - a)
    return (d - x) / (d - c)


def eval_mf(x: float, mf_type: str, params: Sequence[float]) -> float:
    if mf_type == "trimf":
        return trimf(x, params)
    if mf_type == "trapmf":
        return trapmf(x, params)
    raise ValueError(f"Unsupported membership function type: {mf_type}")


def parse_fis(path: Path) -> dict:
    inputs: Dict[int, dict] = {}
    outputs: Dict[int, dict] = {}
    rules: List[Tuple[List[int], int]] = []
    section = None

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1]
                continue
            if section == "Rules":
                left, right = line.split(",")
                ants = [int(v) for v in left.strip().split()]
                csq = int(right.strip().split()[0])
                rules.append((ants, csq))
            elif section and (section.startswith("Input") or section.startswith("Output")):
                target = inputs if section.startswith("Input") else outputs
                idx = int(section.replace("Input", "").replace("Output", ""))
                target.setdefault(idx, {"mfs": {}, "range": None})
                if line.startswith("Range="):
                    target[idx]["range"] = [
                        float(v) for v in line.split("=", 1)[1].strip().strip("[]").split()
                    ]
                elif line.startswith("MF"):
                    mf_num = int(line.split("=", 1)[0][2:])
                    rest = line.split("=", 1)[1]
                    name_part, rest2 = rest.split(":", 1)
                    mf_name = name_part.strip().strip("'")
                    type_part, params_part = rest2.split(",", 1)
                    mf_type = type_part.strip().strip("'")
                    params = [float(v) for v in params_part.strip().strip("[]").split()]
                    target[idx]["mfs"][mf_num] = (mf_name, mf_type, params)

    return {"inputs": inputs, "outputs": outputs, "rules": rules}


def load_all_fis(fis_dir: Path) -> Dict[str, dict]:
    systems = {}
    for name in ("SF6", "SF7", "SF8", "SF9", "SF10"):
        p = fis_dir / f"{name}.fis"
        if not p.is_file():
            raise FileNotFoundError(f"Missing FIS file: {p}")
        systems[name] = parse_fis(p)
    return systems


def eval_fis_zalila(
    fis: dict,
    crisp_vals: Optional[Sequence[float]] = None,
    override_in: Optional[Dict[int, Sequence[float]]] = None,
) -> Tuple[List[str], List[float]]:
    inputs = fis["inputs"]
    outputs = fis["outputs"]
    rules = fis["rules"]

    n_out = len(outputs[1]["mfs"])
    csq = [0.0] * n_out

    for ants, out_idx in rules:
        degs = []
        for in_pos, mf_idx in enumerate(ants, start=1):
            if override_in and in_pos in override_in:
                d = override_in[in_pos][mf_idx - 1]
            else:
                assert crisp_vals is not None
                val = crisp_vals[in_pos - 1]
                _, mf_type, params = inputs[in_pos]["mfs"][mf_idx]
                d = eval_mf(val, mf_type, params)
            degs.append(d)
        fire = min(degs)
        if fire > csq[out_idx - 1]:
            csq[out_idx - 1] = fire

    names = [outputs[1]["mfs"][i][0] for i in range(1, n_out + 1)]
    return names, csq


def normalize(vec: Sequence[float]) -> List[float]:
    m = max(vec)
    if m == 0.0:
        raise ValueError("Cannot normalize consequence vector with height 0.")
    return [x / m for x in vec]


# ---------------------------------------------------------------------------
# Core simulation (exact port of projet_SY10_secheresse.m)
# ---------------------------------------------------------------------------
def run_case(params: dict, fis_dir: Optional[Path] = None) -> dict:
    """Execute CAF1–CAF5 and SF6–SF10 for a single scenario dictionary."""
    base_dir = Path(fis_dir) if fis_dir else Path(__file__).resolve().parent
    fis = load_all_fis(base_dir)

    Se = float(params["Se"])
    METP = [float(v) for v in params["METP"]]
    Rf = [float(v) for v in params["Rf"]]
    Ru = [float(v) for v in params["Ru"]]
    Rc = [float(v) for v in params["Rc"]]
    Pu = float(params["Pu"])
    Pa = float(params["Pa"])
    Pc = float(params["Pc"])
    P = float(params["P"])
    Ci_val = float(params["Ci"])
    Cs = [float(v) for v in params["Cs"]]
    Pp = [float(v) * 3.0 for v in params["Pp10"]]  # scaled from 10 days to 30 days

    Xpbs = float(params["Xpbs"])
    Xo = float(params["Xo"])
    Xa = float(params["Xa"])
    Xm = float(params["Xm"])

    T7j = float(params["T7j"])
    CeauA = float(params["CeauA"])
    Pind = float(params["Pind"])
    Tmmatin = float(params["Tmmatin"])
    Tmmidi = float(params["Tmmidi"])
    Tmsoir = float(params["Tmsoir"])
    Pagr = float(params["Pagr"])

    # Part I — Fuzzy arithmetic via 101 alpha-cuts
    Ci = [Ci_val * 0.90, Ci_val, Ci_val * 1.10]
    nb_alpha = 101
    alphas = [k / (nb_alpha - 1) for k in range(nb_alpha)]

    Pf = 100.0 - Pa - Pu
    taux_Rg = [(Rf[i] * Pf + Ru[i] * Pu + Rc[i] * Pa) / 100.0 for i in range(3)]
    Rg = [(P / 100.0) * taux_Rg[i] for i in range(3)]
    I = [max(0.0, P - METP[2 - i] - Rg[2 - i]) for i in range(3)]
    Sa = [Se + I[i] for i in range(3)]
    Ec = (30.0 / 365.0) * Pc * (1.0 / 10000.0) * (500.0 * Xpbs + 350.0 * Xo + 400.0 * Xa + 600.0 * Xm)

    IDK1: List[Tuple[float, float]] = []
    IDK2: List[Tuple[float, float]] = []
    for a in alphas:
        ci_l = Ci[0] + a * (Ci[1] - Ci[0])
        ci_r = Ci[2] - a * (Ci[2] - Ci[1])
        cs_l = Cs[0] + a * (Cs[1] - Cs[0])
        cs_r = Cs[3] - a * (Cs[3] - Cs[2])
        pp_l = Pp[0] + a * (Pp[1] - Pp[0])
        pp_r = Pp[2] - a * (Pp[2] - Pp[1])
        trg_l = taux_Rg[0] + a * (taux_Rg[1] - taux_Rg[0])
        trg_r = taux_Rg[2] - a * (taux_Rg[2] - taux_Rg[1])

        ppe_l = pp_l * (1.0 - trg_r / 100.0)
        ppe_r = pp_r * (1.0 - trg_l / 100.0)
        cp_l = ci_l + cs_l
        cp_r = ci_r + cs_r
        ed_l = min(0.0, ppe_l - Ec)
        ed_r = min(0.0, ppe_r - Ec)
        sa_l = Sa[0] + a * (Sa[1] - Sa[0])
        sa_r = Sa[2] - a * (Sa[2] - Sa[1])

        idk1_l = sa_l - cp_r + ed_l
        idk1_r = sa_r - cp_l + ed_r
        IDK1.append((idk1_l, idk1_r))
        IDK2.append((idk1_l / Se, idk1_r / Se))

    # Part II — Chained inference SF6 -> SF9
    sf6_names, csq6 = eval_fis_zalila(fis["SF6"], crisp_vals=[Tmmatin, Tmmidi, Tmsoir])
    sf7_names, csq7 = eval_fis_zalila(
        fis["SF7"], crisp_vals=[0.0, Pagr], override_in={1: normalize(csq6)}
    )
    sf8_names, csq8 = eval_fis_zalila(fis["SF8"], crisp_vals=[T7j, CeauA])
    sf9_names, csq9 = eval_fis_zalila(
        fis["SF9"],
        crisp_vals=[0.0, Pind, 0.0],
        override_in={1: normalize(csq8), 3: normalize(csq7)},
    )

    # Part III — Reconstruct mu_IDK2 from alpha-cuts and evaluate SF10
    lo0, hi0 = IDK2[0]
    uniform_grid = [lo0 + (hi0 - lo0) * k / 1999.0 for k in range(2000)]
    endpoints = [v for pair in IDK2 for v in pair]
    x_grid = sorted(set(uniform_grid + endpoints))

    mu_idk2 = [0.0] * len(x_grid)
    for k in range(nb_alpha - 1):
        a_k, a_next = alphas[k], alphas[k + 1]
        l_k, r_k = IDK2[k]
        l_next, r_next = IDK2[k + 1]
        if l_next > l_k:
            inv_dl = (a_next - a_k) / (l_next - l_k)
            for idx, x in enumerate(x_grid):
                if l_k <= x <= l_next:
                    val = a_k + (x - l_k) * inv_dl
                    if val > mu_idk2[idx]:
                        mu_idk2[idx] = val
        if r_k > r_next:
            inv_dr = (a_next - a_k) / (r_k - r_next)
            for idx, x in enumerate(x_grid):
                if r_next <= x <= r_k:
                    val = a_k + (r_k - x) * inv_dr
                    if val > mu_idk2[idx]:
                        mu_idk2[idx] = val

    core_l, core_r = IDK2[-1]
    for idx, x in enumerate(x_grid):
        if core_l <= x <= core_r:
            mu_idk2[idx] = 1.0

    rng_min, rng_max = fis["SF10"]["inputs"][1]["range"]
    x_clamped = [min(max(x, rng_min), rng_max) for x in x_grid]

    in1_mfs = fis["SF10"]["inputs"][1]["mfs"]
    deg_idk2 = []
    for j in range(1, len(in1_mfs) + 1):
        _, mf_type, mf_params = in1_mfs[j]
        best = 0.0
        for x, mu_val in zip(x_clamped, mu_idk2):
            m = min(mu_val, eval_mf(x, mf_type, mf_params))
            if m > best:
                best = m
        deg_idk2.append(best)

    sf10_names, csq10 = eval_fis_zalila(
        fis["SF10"],
        crisp_vals=[0.0, 0.0],
        override_in={1: deg_idk2, 2: normalize(csq9)},
    )

    return {
        "name": params.get("name", "Custom scenario"),
        "Ec": Ec,
        "I": I,
        "IDK1_support": list(IDK1[0]),
        "IDK1_core": list(IDK1[-1]),
        "IDK2_support": list(IDK2[0]),
        "IDK2_core": list(IDK2[-1]),
        "degIDK2": dict(zip([in1_mfs[j][0] for j in range(1, len(in1_mfs) + 1)], deg_idk2)),
        "SF6": dict(zip(sf6_names, csq6)),
        "SF7": dict(zip(sf7_names, csq7)),
        "SF8": dict(zip(sf8_names, csq8)),
        "SF9": dict(zip(sf9_names, csq9)),
        "SF10": dict(zip(sf10_names, csq10)),
    }


# ---------------------------------------------------------------------------
# CLI & interactive mode
# ---------------------------------------------------------------------------
def _fmt_csq(label: str, mapping: Dict[str, float]) -> str:
    inner = ",".join(f"({k};{v:.4f})" for k, v in mapping.items())
    return f"Conséquence {label} = {{{inner}}}"


def print_result(res: dict) -> None:
    print(f"=== {res['name']} ===")
    print(f"Ec = {res['Ec']:.4f} mm | IDK2 support = [{res['IDK2_support'][0]:.4f}, {res['IDK2_support'][1]:.4f}] | core = [{res['IDK2_core'][0]:.4f}, {res['IDK2_core'][1]:.4f}]")
    for blk in ("SF6", "SF7", "SF8", "SF9", "SF10"):
        print(_fmt_csq(blk, res[blk]))
    print()


def _ask_float(prompt: str, default: float) -> float:
    raw = input(f"{prompt} [{default}]: ").strip()
    return default if not raw else float(raw.replace(",", "."))


def _ask_vec(prompt: str, default: Sequence[float], length: int) -> List[float]:
    def_str = " ".join(str(v) for v in default)
    raw = input(f"{prompt} [{def_str}]: ").strip()
    if not raw:
        return list(default)
    cleaned = raw.strip("[]").replace(";", " ").replace(",", " ")
    vals = [float(tok) for tok in cleaned.split()]
    if len(vals) != length:
        raise ValueError(f"Expected {length} numbers, got {len(vals)}.")
    return vals


def prompt_interactive(base_case: int) -> dict:
    d = CASES[base_case]
    print(f"Interactive input (press Enter to keep defaults from Case {base_case}):")
    return {
        "name": f"Interactive scenario (based on Case {base_case})",
        "Se": _ask_float("Se — initial water stock (mm, > 0)", d["Se"]),
        "METP": _ask_vec("METP — 30-day ETP [min mode max] (mm)", d["METP"], 3),
        "Rf": _ask_vec("Rf — forest runoff [a b c] (%)", d["Rf"], 3),
        "Ru": _ask_vec("Ru — urban runoff [a b c] (%)", d["Ru"], 3),
        "Rc": _ask_vec("Rc — cropland runoff [a b c] (%)", d["Rc"], 3),
        "Pu": _ask_float("Pu — urban area (%)", d["Pu"]),
        "Pa": _ask_float("Pa — agricultural area (%)", d["Pa"]),
        "Pc": _ask_float("Pc — cultivated area (%)", d["Pc"]),
        "P": _ask_float("P — 30-day recharge-month precipitation (mm)", d["P"]),
        "Ci": _ask_float("Ci — 30-day non-crop consumption (mm)", d["Ci"]),
        "Cs": _ask_vec("Cs — 30-day exceptional consumption [a b c d] (mm)", d["Cs"], 4),
        "Pp10": _ask_vec("Pp10 — 10-day forecast precipitation [a b c] (mm)", d["Pp10"], 3),
        "Xpbs": _ask_float("Xpbs — wheat/sorghum/potato share (%)", d["Xpbs"]),
        "Xo": _ask_float("Xo — barley share (%)", d["Xo"]),
        "Xa": _ask_float("Xa — other crops share (%)", d["Xa"]),
        "Xm": _ask_float("Xm — maize share (%)", d["Xm"]),
        "T7j": _ask_float("T7j — 7-day mean temperature (°C)", d["T7j"]),
        "CeauA": _ask_float("CeauA — livestock share of farm employment (%)", d["CeauA"]),
        "Pind": _ask_float("Pind — industrial employment share (%)", d["Pind"]),
        "Tmmatin": _ask_float("Tmmatin — tomorrow morning mean temperature (°C)", d["Tmmatin"]),
        "Tmmidi": _ask_float("Tmmidi — tomorrow afternoon mean temperature (°C)", d["Tmmidi"]),
        "Tmsoir": _ask_float("Tmsoir — tomorrow night mean temperature (°C)", d["Tmsoir"]),
        "Pagr": _ask_float("Pagr — agricultural employment share (%)", d["Pagr"]),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pure-Python simulator for projet_SY10_secheresse.m (no MATLAB required)."
    )
    parser.add_argument(
        "--case",
        type=int,
        choices=sorted(CASES.keys()),
        help="Run a single built-in case (1 to 5).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all 5 built-in cases (default when no option is given).",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt for custom parameters in the terminal (uses --case as defaults, or Case 3).",
    )
    parser.add_argument(
        "--fis-dir",
        type=Path,
        default=None,
        help="Directory containing SF6.fis–SF10.fis (default: script directory).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as formatted JSON.",
    )
    args = parser.parse_args(argv)

    results = []
    if args.interactive:
        base_id = args.case if args.case is not None else 3
        custom = prompt_interactive(base_id)
        results.append(run_case(custom, fis_dir=args.fis_dir))
    elif args.case is not None and not args.all:
        results.append(run_case(CASES[args.case], fis_dir=args.fis_dir))
    else:
        for cid in sorted(CASES.keys()):
            results.append(run_case(CASES[cid], fis_dir=args.fis_dir))

    if args.json:
        print(json.dumps(results if len(results) > 1 else results[0], indent=2, ensure_ascii=False))
    else:
        for res in results:
            print_result(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
