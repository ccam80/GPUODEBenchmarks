"""Cubie system definitions, one builder per problem; ensemble_parameters() turns a grid into the array of each problem's swept parameters."""

import numpy as np

import fabbri
from problems import as_problem

# Ring modulator constants (Test Set for IVP Solvers, problem II-3).
RING_CONSTANTS = {
    "C": 1.6e-8,
    "Cp": 1.0e-8,
    "Lh": 4.45,
    "Ls1": 0.002,
    "Ls2": 5.0e-4,
    "Ls3": 5.0e-4,
    "gamma": 40.67286402e-9,
    "R": 25000.0,
    "Rp": 50.0,
    "Rg1": 36.3,
    "Rg2": 17.3,
    "Rg3": 17.3,
    "Ri": 50.0,
    "Rc": 600.0,
    "delta": 17.7493332,
    # Input angular frequencies: 2000*pi and 20000*pi.
    "w1": 6283.185307179586,
    "w2": 62831.85307179586,
}

RING_ORDER = ("U1", "U2", "U3", "U4", "U5", "U6", "U7",
              "I1", "I2", "I3", "I4", "I5", "I6", "I7", "I8")
RING_STATES = {name: 0.0 for name in RING_ORDER}

# Variables torn out of the index-2 form; recorded as observables.
RING_INDEX2_OBSERVABLES = ["U3", "U4", "U6", "I3"]

# Diode voltages and currents, shared by both ring modulator formulations.
RING_AUXILIARIES = """
    Uin1 = Uin1_amplitude * sin(w1 * t)
    Uin2 = 2.0 * sin(w2 * t)
    UD1 = U3 - U5 - U7 - Uin2
    UD2 = -U4 + U6 - U7 - Uin2
    UD3 = U4 + U5 + U7 + Uin2
    UD4 = -U3 - U6 + U7 + Uin2
    qD1 = gamma * (exp(delta * UD1) - 1.0)
    qD2 = gamma * (exp(delta * UD2) - 1.0)
    qD3 = gamma * (exp(delta * UD3) - 1.0)
    qD4 = gamma * (exp(delta * UD4) - 1.0)
"""

# The rows that do not involve Cs.
RING_COMMON = """
    dU1 = (I1 - 0.5 * I3 + 0.5 * I4 + I7 - U1 / R) / C
    dU2 = (I2 - 0.5 * I5 + 0.5 * I6 + I8 - U2 / R) / C
    dU7 = (-U7 / Rp + qD1 + qD2 - qD3 - qD4) / Cp
    dI1 = -U1 / Lh
    dI2 = -U2 / Lh
    dI3 = (0.5 * U1 - U3 - Rg2 * I3) / Ls2
    dI4 = (-0.5 * U1 + U4 - Rg3 * I4) / Ls3
    dI5 = (0.5 * U2 - U5 - Rg2 * I5) / Ls2
    dI6 = (-0.5 * U2 + U6 - Rg3 * I6) / Ls3
    dI7 = (-U1 + Uin1 - (Ri + Rg1) * I7) / Ls1
    dI8 = (-U2 - (Rc + Rg1) * I8) / Ls1
"""


def _lorenz(problem, precision, name):
    import cubie as qb
    system = qb.create_ODE_system(
        """
        dx = sigma * (y - x)
        dy = x * (rho - z) - y
        dz = x * y - beta * z
        """,
        states={"x": 1.0, "y": 0.0, "z": 0.0},
        parameters={"rho": 21.0, "sigma": 10.0, "beta": 8.0 / 3.0},
        name=name,
        precision=precision,
    )
    return system, {"x": 1.0, "y": 0.0, "z": 0.0}


def _lorenz96(problem, precision, name):
    """Cyclic Lorenz 96 sized by the row's states; F drives every row."""
    n = problem["states"]
    lines = []
    for i in range(1, n + 1):
        ip1 = i % n + 1
        im1 = (i - 2) % n + 1
        im2 = (i - 3) % n + 1
        lines.append("dx{0} = (x{1} - x{2}) * x{3} - x{0} + F".format(
            i, ip1, im2, im1))
    # Uniform state 8 with x1 perturbed to 9.
    states = {"x{0}".format(i): 9.0 if i == 1 else 8.0
              for i in range(1, n + 1)}
    import cubie as qb
    system = qb.create_ODE_system(
        "\n".join(lines),
        states=dict(states),
        parameters={"F": 8.0},
        name=name,
        precision=precision,
    )
    return system, dict(states)


# Pleiades initial state (Test Set for IVP Solvers): x, y, x', y' per star.
PLEIADES_X0 = (3.0, 3.0, -1.0, -3.0, 2.0, -2.0, 2.0)
PLEIADES_Y0 = (3.0, -3.0, 2.0, 0.0, 0.0, -4.0, 4.0)
PLEIADES_U0 = (0.0, 0.0, 0.0, 0.0, 0.0, 1.75, -1.5)
PLEIADES_V0 = (0.0, 0.0, 0.0, -1.25, 1.0, 0.0, 0.0)


def _pleiades(problem, precision, name):
    """Seven-body planar gravitation with masses (m1, 2, ..., 7); m1 swept."""
    lines = []
    for i in range(1, 8):
        for j in range(i + 1, 8):
            lines.append("q{0}{1} = (x{0} - x{1})**2 + (y{0} - y{1})**2"
                         .format(i, j))
            lines.append("w{0}{1} = q{0}{1} * sqrt(q{0}{1})".format(i, j))
    for i in range(1, 8):
        lines.append("dx{0} = u{0}".format(i))
        lines.append("dy{0} = v{0}".format(i))
    for i in range(1, 8):
        ax, ay = [], []
        for j in range(1, 8):
            if j == i:
                continue
            pair = "w{0}{1}".format(min(i, j), max(i, j))
            ax.append("m{0} * (x{0} - x{1}) / {2}".format(j, i, pair))
            ay.append("m{0} * (y{0} - y{1}) / {2}".format(j, i, pair))
        lines.append("du{0} = {1}".format(i, " + ".join(ax)))
        lines.append("dv{0} = {1}".format(i, " + ".join(ay)))
    states = {}
    for prefix, values in (("x", PLEIADES_X0), ("y", PLEIADES_Y0),
                           ("u", PLEIADES_U0), ("v", PLEIADES_V0)):
        for i, value in enumerate(values, start=1):
            states["{0}{1}".format(prefix, i)] = value
    import cubie as qb
    system = qb.create_ODE_system(
        "\n".join(lines),
        states=dict(states),
        parameters={"m{0}".format(j): float(j) for j in range(1, 8)},
        name=name,
        precision=precision,
    )
    return system, dict(states)


# Pollution problem rate constants k2..k25 (k1 is swept).
POLLU_CONSTANTS = {
    "k2": 26.6, "k3": 1.23e4, "k4": 8.6e-4, "k5": 8.2e-4, "k6": 1.5e4,
    "k7": 1.3e-4, "k8": 2.4e4, "k9": 1.65e4, "k10": 9.0e3, "k11": 2.2e-2,
    "k12": 1.2e4, "k13": 1.88, "k14": 1.63e4, "k15": 4.8e6, "k16": 3.5e-4,
    "k17": 1.75e-2, "k18": 1.0e8, "k19": 4.44e11, "k20": 1.24e3, "k21": 2.1,
    "k22": 5.78, "k23": 4.74e-2, "k24": 1.78e3, "k25": 3.12,
}

POLLU_STATES = {"y{0}".format(i): 0.0 for i in range(1, 21)}
POLLU_STATES.update(y2=0.2, y4=0.04, y7=0.1, y8=0.3, y9=0.01, y17=0.007)


def _pollu(problem, precision, name):
    """Verwer's air pollution mechanism; the swept photolysis rate is k1."""
    import cubie as qb
    system = qb.create_ODE_system(
        """
        r1 = k1 * y1
        r2 = k2 * y2 * y4
        r3 = k3 * y5 * y2
        r4 = k4 * y7
        r5 = k5 * y7
        r6 = k6 * y7 * y6
        r7 = k7 * y9
        r8 = k8 * y9 * y6
        r9 = k9 * y11 * y2
        r10 = k10 * y11 * y1
        r11 = k11 * y13
        r12 = k12 * y10 * y2
        r13 = k13 * y14
        r14 = k14 * y1 * y6
        r15 = k15 * y3
        r16 = k16 * y4
        r17 = k17 * y4
        r18 = k18 * y16
        r19 = k19 * y16
        r20 = k20 * y17 * y6
        r21 = k21 * y19
        r22 = k22 * y19
        r23 = k23 * y1 * y4
        r24 = k24 * y19 * y1
        r25 = k25 * y20
        dy1 = -r1 - r10 - r14 - r23 - r24 + r2 + r3 + r9 + r11 + r12 + r22 + r25
        dy2 = -r2 - r3 - r9 - r12 + r1 + r21
        dy3 = -r15 + r1 + r17 + r19 + r22
        dy4 = -r2 - r16 - r17 - r23 + r15
        dy5 = -r3 + 2.0 * r4 + r6 + r7 + r13 + r20
        dy6 = -r6 - r8 - r14 - r20 + r3 + 2.0 * r18
        dy7 = -r4 - r5 - r6 + r13
        dy8 = r4 + r5 + r6 + r7
        dy9 = -r7 - r8
        dy10 = -r12 + r7 + r9
        dy11 = -r9 - r10 + r8 + r11
        dy12 = r9
        dy13 = -r11 + r10
        dy14 = -r13 + r12
        dy15 = r14
        dy16 = -r18 - r19 + r16
        dy17 = -r20
        dy18 = r20
        dy19 = -r21 - r22 - r24 + r23 + r25
        dy20 = -r25 + r24
        """,
        states=dict(POLLU_STATES),
        parameters=dict(k1=0.35, **POLLU_CONSTANTS),
        name=name,
        precision=precision,
    )
    return system, dict(POLLU_STATES)


def _ring_modulator(problem, precision, name):
    """Stiff 15-state ODE form; the swept Cs stays above zero."""
    equations = RING_AUXILIARIES + """
    dU3 = (I3 - qD1 + qD4) / Cs
    dU4 = (-I4 + qD2 - qD3) / Cs
    dU5 = (I5 + qD1 - qD3) / Cs
    dU6 = (-I6 - qD2 + qD4) / Cs
""" + RING_COMMON
    import cubie as qb
    system = qb.create_ODE_system(
        equations,
        states=dict(RING_STATES),
        parameters=dict(RING_CONSTANTS, Cs=2.0e-12, Uin1_amplitude=0.5),
        name=name,
        precision=precision,
    )
    return system, dict(RING_STATES)


def _ring_modulator_index2(problem, precision, name):
    """Cs = 0: the four capacitor rows become algebraic, giving index 2."""
    equations = RING_AUXILIARIES + """
    0 = I3 - qD1 + qD4
    0 = -I4 + qD2 - qD3
    0 = I5 + qD1 - qD3
    0 = -I6 - qD2 + qD4
""" + RING_COMMON
    import cubie as qb
    system = qb.create_ODE_system(
        equations,
        states=dict(RING_STATES),
        parameters=dict(RING_CONSTANTS, Uin1_amplitude=0.5),
        observables=list(RING_INDEX2_OBSERVABLES),
        name=name,
        precision=precision,
    )
    # Simplification tears states out, so the grid takes the retained set.
    return system, state_defaults(system)


# NAND gate (Test Set for IVP Solvers): C(y) y' = f(y, t) in natural form.
NAND_STATES = {"y1": 5.0, "y2": 5.0, "y3": -2.5, "y4": -2.5, "y5": 5.0,
               "y6": 3.62385, "y7": 5.0, "y8": -2.5, "y9": -2.5,
               "y10": 3.62385, "y11": 0.0, "y12": 3.62385, "y13": -2.5,
               "y14": -2.5}

NAND_CONSTANTS = {
    "VDD": 5.0, "rgs": 4.0, "rgd": 4.0, "rbs": 10.0, "rbd": 10.0,
    "cgs": 0.6e-4, "cgd": 0.6e-4, "cbd": 2.4e-5, "delta": 0.2e-1,
    "curis": 1.0e-14, "vth": 25.85, "vbb": -2.5, "phib": 0.87,
    "vt0d": -2.43, "cgammad": 0.2, "phid": 1.28, "betad": 5.35e-4,
    "vt0e": 0.2, "cgammae": 0.035, "phie": 1.01, "betaep": 1.748e-3,
    "betaem": 1.748e-4, "period1": 20.0, "period2": 40.0,
}

# Input pulses, junction terms and drain currents, then the network rows.
NAND_EQUATIONS = """
    tp1 = t - period1 * floor(t / period1)
    v1 = Piecewise((0.0, tp1 <= 5.0), (tp1 - 5.0, tp1 <= 10.0), (5.0, tp1 <= 15.0), (20.0 - tp1, True))
    v1d = Piecewise((0.0, tp1 <= 5.0), (1.0, tp1 <= 10.0), (0.0, tp1 <= 15.0), (-1.0, True))
    tp2 = t - period2 * floor(t / period2)
    v2 = Piecewise((0.0, tp2 <= 15.0), (tp2 - 15.0, tp2 <= 20.0), (5.0, tp2 <= 35.0), (40.0 - tp2, True))
    v2d = Piecewise((0.0, tp2 <= 15.0), (1.0, tp2 <= 20.0), (0.0, tp2 <= 35.0), (-1.0, True))
    cb35 = Piecewise((cbd / sqrt(1.0 - (y3 - y5) / phib), y3 - y5 <= 0.0), (cbd * (1.0 + (y3 - y5) / (2.0 * phib)), True))
    cb4 = Piecewise((cbd / sqrt(1.0 - (y4 - VDD) / phib), y4 - VDD <= 0.0), (cbd * (1.0 + (y4 - VDD) / (2.0 * phib)), True))
    cb95 = Piecewise((cbd / sqrt(1.0 - (y9 - y5) / phib), y9 - y5 <= 0.0), (cbd * (1.0 + (y9 - y5) / (2.0 * phib)), True))
    cb810 = Piecewise((cbd / sqrt(1.0 - (y8 - y10) / phib), y8 - y10 <= 0.0), (cbd * (1.0 + (y8 - y10) / (2.0 * phib)), True))
    cb13 = Piecewise((cbd / sqrt(1.0 - y13 / phib), y13 <= 0.0), (cbd * (1.0 + y13 / (2.0 * phib)), True))
    cb1410 = Piecewise((cbd / sqrt(1.0 - (y14 - y10) / phib), y14 - y10 <= 0.0), (cbd * (1.0 + (y14 - y10) / (2.0 * phib)), True))
    ibs35 = Piecewise((-curis * (exp((y3 - y5) / vth) - 1.0), y3 - y5 <= 0.0), (0.0, True))
    ibd4 = Piecewise((-curis * (exp((y4 - VDD) / vth) - 1.0), y4 - VDD <= 0.0), (0.0, True))
    ibs810 = Piecewise((-curis * (exp((y8 - y10) / vth) - 1.0), y8 - y10 <= 0.0), (0.0, True))
    ibd95 = Piecewise((-curis * (exp((y9 - y5) / vth) - 1.0), y9 - y5 <= 0.0), (0.0, True))
    ibs13 = Piecewise((-curis * (exp(y13 / vth) - 1.0), y13 <= 0.0), (0.0, True))
    ibd1410 = Piecewise((-curis * (exp((y14 - y10) / vth) - 1.0), y14 - y10 <= 0.0), (0.0, True))
    vte1p = vt0d + cgammad * (sqrt(phid - (y3 - y5)) - sqrt(phid))
    vte1m = vt0d + cgammad * (sqrt(phid - (y4 - VDD)) - sqrt(phid))
    gds1p = Piecewise((0.0, (y5 - y1) - vte1p <= 0.0), (-betad * ((y5 - y1) - vte1p)**2 * (1.0 + delta * (y2 - y1)), (y5 - y1) - vte1p <= (y2 - y1)), (-betad * (y2 - y1) * (2.0 * ((y5 - y1) - vte1p) - (y2 - y1)) * (1.0 + delta * (y2 - y1)), True))
    gds1m = Piecewise((0.0, (y5 - y2) - vte1m <= 0.0), (betad * ((y5 - y2) - vte1m)**2 * (1.0 - delta * (y2 - y1)), (y5 - y2) - vte1m <= -(y2 - y1)), (-betad * (y2 - y1) * (2.0 * ((y5 - y2) - vte1m) + (y2 - y1)) * (1.0 - delta * (y2 - y1)), True))
    ids1 = Piecewise((gds1p, y2 - y1 > 0.0), (gds1m, y2 - y1 < 0.0), (0.0, True))
    vte2p = vt0e + cgammae * (sqrt(phie - (y8 - y10)) - sqrt(phie))
    vte2m = vt0e + cgammae * (sqrt(phie - (y9 - y5)) - sqrt(phie))
    gds2p = Piecewise((0.0, (v1 - y6) - vte2p <= 0.0), (-betaep * ((v1 - y6) - vte2p)**2 * (1.0 + delta * (y7 - y6)), (v1 - y6) - vte2p <= (y7 - y6)), (-betaep * (y7 - y6) * (2.0 * ((v1 - y6) - vte2p) - (y7 - y6)) * (1.0 + delta * (y7 - y6)), True))
    gds2m = Piecewise((0.0, (v1 - y7) - vte2m <= 0.0), (betaem * ((v1 - y7) - vte2m)**2 * (1.0 - delta * (y7 - y6)), (v1 - y7) - vte2m <= -(y7 - y6)), (-betaem * (y7 - y6) * (2.0 * ((v1 - y7) - vte2m) + (y7 - y6)) * (1.0 - delta * (y7 - y6)), True))
    ids2 = Piecewise((gds2p, y7 - y6 > 0.0), (gds2m, y7 - y6 < 0.0), (0.0, True))
    vte3p = vt0e + cgammae * (sqrt(phie - y13) - sqrt(phie))
    vte3m = vt0e + cgammae * (sqrt(phie - (y14 - y10)) - sqrt(phie))
    gds3p = Piecewise((0.0, (v2 - y11) - vte3p <= 0.0), (-betaep * ((v2 - y11) - vte3p)**2 * (1.0 + delta * (y12 - y11)), (v2 - y11) - vte3p <= (y12 - y11)), (-betaep * (y12 - y11) * (2.0 * ((v2 - y11) - vte3p) - (y12 - y11)) * (1.0 + delta * (y12 - y11)), True))
    gds3m = Piecewise((0.0, (v2 - y12) - vte3m <= 0.0), (betaem * ((v2 - y12) - vte3m)**2 * (1.0 - delta * (y12 - y11)), (v2 - y12) - vte3m <= -(y12 - y11)), (-betaem * (y12 - y11) * (2.0 * ((v2 - y12) - vte3m) + (y12 - y11)) * (1.0 - delta * (y12 - y11)), True))
    ids3 = Piecewise((gds3p, y12 - y11 > 0.0), (gds3m, y12 - y11 < 0.0), (0.0, True))
    cgs * dy1 - cgs * dy5 = -(y1 - y5) / rgs - ids1
    cgd * dy2 - cgd * dy5 = -(y2 - VDD) / rgd + ids1
    cb35 * dy3 - cb35 * dy5 = -(y3 - vbb) / rbs + ibs35
    cb4 * dy4 = -(y4 - vbb) / rbd + ibd4
    -cgs * dy1 - cgd * dy2 - cb35 * dy3 + (cgs + cgd + cb35 + cb95 + c9) * dy5 - cb95 * dy9 = -(y5 - y1) / rgs - ibs35 - (y5 - y7) / rgd - ibd95
    cgs * dy6 = cgs * v1d - (y6 - y10) / rgs - ids2
    cgd * dy7 = cgd * v1d - (y7 - y5) / rgd + ids2
    cb810 * dy8 - cb810 * dy10 = -(y8 - vbb) / rbs + ibs810
    -cb95 * dy5 + cb95 * dy9 = -(y9 - vbb) / rbd + ibd95
    -cb810 * dy8 + (cb810 + cb1410 + c9) * dy10 - cb1410 * dy14 = -(y10 - y6) / rgs - ibs810 - (y10 - y12) / rgd - ibd1410
    cgs * dy11 = cgs * v2d - y11 / rgs - ids3
    cgd * dy12 = cgd * v2d - (y12 - y10) / rgd + ids3
    cb13 * dy13 = -(y13 - vbb) / rbs + ibs13
    -cb1410 * dy10 + cb1410 * dy14 = -(y14 - vbb) / rbd + ibd1410
"""


def _nand_gate(problem, precision, name):
    """Index-0 implicit DE; the swept load capacitance is c9."""
    import cubie as qb
    system = qb.create_ODE_system(
        NAND_EQUATIONS,
        states=dict(NAND_STATES),
        parameters=dict(NAND_CONSTANTS, c9=0.5e-4),
        name=name,
        precision=precision,
    )
    # Simplification introduces derivative states, so merge onto the
    # retained set; the introduced states keep their 0.0 defaults.
    initial = state_defaults(system)
    for key, value in NAND_STATES.items():
        if key in initial:
            initial[key] = value
    return system, initial


def _fabbri_linder(problem, precision, name):
    """The Fabbri-Linder human SAN model from its CellML file (cubie's loader, the GHK singularity rewritten at the membrane voltage) with the cAMP cascade switched on; the grid maps onto the two analogue inputs through fabbri.parameters. The SETTLED_PROBLEMS start from the settled beat."""
    from cubie import load_cellml_model
    system = load_cellml_model(fabbri.MODEL_PATH, precision=precision, name=name,
                               voltage_variable=fabbri.VOLTAGE_RAW)
    system.set_default_parameters({fabbri.ANS_CONSTANT: 1.0})
    if problem["problem"] in fabbri.SETTLED_PROBLEMS:
        system.set_initial_values(dict(zip(fabbri.STATE_ORDER, fabbri.settled_state().tolist())))
    initial = {name: float(value) for name, value in system.initial_values.defaults.items()}
    if sorted(initial) != sorted(fabbri.STATE_ORDER):
        raise SystemExit("the Fabbri-Linder CellML loaded states {0}, not fabbri.STATE_ORDER".format(
            sorted(initial)))
    return system, initial


# The problem's own variables, in the order the golden reference stores them.
_ORDER = {
    "lorenz": ("x", "y", "z"),
    "lorenz96": tuple("x{0}".format(i) for i in range(1, 33)),
    "lorenz96_20": tuple("x{0}".format(i) for i in range(1, 21)),
    "pleiades": tuple("{0}{1}".format(prefix, i)
                      for prefix in ("x", "y", "u", "v")
                      for i in range(1, 8)),
    "pollu": tuple("y{0}".format(i) for i in range(1, 21)),
    "ring_modulator": RING_ORDER,
    "ring_modulator_index2": RING_ORDER,
    "nand_gate": tuple("y{0}".format(i) for i in range(1, 15)),
    "fabbri_linder": fabbri.STATE_ORDER,
    "fabbri_step": fabbri.STATE_ORDER,
    "fabbri_step_final": fabbri.STATE_ORDER,
}

_BUILDERS = {
    "lorenz": _lorenz,
    "lorenz96": _lorenz96,
    "lorenz96_20": _lorenz96,
    "pleiades": _pleiades,
    "pollu": _pollu,
    "ring_modulator": _ring_modulator,
    "ring_modulator_index2": _ring_modulator_index2,
    "nand_gate": _nand_gate,
    "fabbri_linder": _fabbri_linder,
    "fabbri_step": _fabbri_linder,
    "fabbri_step_final": _fabbri_linder,
}


def build_system(problem, precision=np.float32, name_suffix=""):
    """Return ``(system, initial_values)`` for a problem row or name.

    ``name_suffix`` separates one caller's generated-code cache from
    another's for the same equations. The system sweeps the problem's
    swept_parameters and compiles every other parameter in at its
    default, so every Solver on it, and every compile before the first
    grid, builds the kernel the solves run."""
    row = as_problem(problem)
    key = row["problem"]
    if key not in _BUILDERS:
        raise SystemExit("no cubie definition for problem '{0}'".format(key))
    name = row["display"].replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
    system, initial = _BUILDERS[key](row, precision, name + name_suffix)
    sweep(system, swept_parameters(row))
    return system, initial


def sweep(system, names):
    """Read `names` from the parameters array, in that order, and compile every other parameter in at its default.

    Raise ValueError if cubie lays the swept parameters out in another order,
    because ensemble_parameters fills the array's rows in the order of `names`.
    """
    system.set_swept_parameters(tuple(names))
    if tuple(system.swept_parameters) != tuple(names):
        raise ValueError("cubie sweeps {0} in the order {1}".format(tuple(names), tuple(system.swept_parameters)))


def variable_order(problem):
    """The problem's own variables, in golden-reference order; a resized lorenz96 row lists its own state count."""
    row = as_problem(problem)
    if row["problem"] in ("lorenz96", "lorenz96_20"):
        return tuple("x{0}".format(i) for i in range(1, row["states"] + 1))
    return _ORDER[row["problem"]]


def output_types(system):
    """Output types needed to recover every variable of the problem."""
    if getattr(system.sizes, "observables", 0):
        return ["state", "observables"]
    return ["state"]


def state_defaults(system):
    """Zero initial values for the states the system actually integrates."""
    return {name: 0.0 for name in system.states.names}


def final_states(system, solution, problem):
    """Final values of the problem's variables, in golden-reference order; torn variables come from the observables."""
    order = variable_order(problem)
    state_names = list(system.states.names)
    finals = np.asarray(solution.state[-1, :, :]).T
    if len(state_names) == len(order) and list(state_names) == list(order):
        return finals
    observable_names, observables = [], None
    columns = []
    for name in order:
        if name in state_names:
            columns.append(finals[:, state_names.index(name)])
            continue
        if observables is None:
            observable_names = list(system.observables.names)
            observables = np.asarray(solution.observables[-1, :, :]).T
        if name in observable_names:
            columns.append(observables[:, observable_names.index(name)])
        else:
            raise SystemExit(
                "variable '{0}' is neither a state nor an observable".format(name))
    return np.stack(columns, axis=1)


def trace_states(system, solution, problem):
    """Every saved state of the problem's variables after the initial one, as (runs, samples, variables) in reference order."""
    order = variable_order(problem)
    state_names = list(system.states.names)
    saved = np.asarray(solution.state)[1:]
    if len(state_names) == len(order) and list(state_names) == list(order):
        return np.ascontiguousarray(saved.transpose(2, 0, 1))
    columns = []
    observable_names, observables = [], None
    for name in order:
        if name in state_names:
            columns.append(saved[:, state_names.index(name), :])
            continue
        if observables is None:
            observable_names = list(system.observables.names)
            observables = np.asarray(solution.observables)[1:]
        if name not in observable_names:
            raise SystemExit("variable '{0}' is neither a state nor an observable".format(name))
        columns.append(observables[:, observable_names.index(name), :])
    return np.ascontiguousarray(np.stack(columns, axis=-1).transpose(1, 0, 2))


def swept_parameters(problem):
    """The names of the parameters a grid sweeps, in the row order of ensemble_parameters."""
    row = as_problem(problem)
    if row["problem"] in fabbri.PROBLEMS:
        return (fabbri.ACH_PARAMETER, fabbri.ISO_PARAMETER)
    return (row["sweep_parameter"],)


def ensemble_parameters(problem, values, precision=np.float32):
    """The (swept parameter, trajectory) array of a grid, rows in swept_parameters order: the swept scalar itself, or for the Fabbri-Linder model the two cascade inputs its lattice index names."""
    row = as_problem(problem)
    if row["problem"] in fabbri.PROBLEMS:
        by_name = fabbri.parameters(values, precision)
        return np.stack([by_name[name] for name in swept_parameters(row)])
    return np.asarray(values, dtype=precision)[np.newaxis, :]
