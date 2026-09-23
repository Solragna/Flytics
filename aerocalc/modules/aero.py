"""Aerodynamics: atmosphere, airspeeds, airfoil and wing theory, boundary layers."""

from __future__ import annotations

import math

import numpy as np

from .. import compressible as cf
from .. import plotting as P
from ..core import CalculationError, Result, choice, integer, num, toggle
from ..numeric import linspace, logspace, solve
from ..physics import (A0_SL, GAMMA_AIR, P0_SL, R_AIR, RHO_SL, T0_SL,
                       atmosphere, layer_parameters, pressure_altitude, sutherland)

CATEGORY = "Aerodynamics"

FT = 0.3048
KT = 0.514444444


def _alt_fields(default_m=0.0, section="Flight condition"):
    return [
        num("altitude", "Altitude", default_m, minimum=-5000, maximum=86000,
            section=section),
        choice("alt_unit", "Altitude unit", [("m", "metres"), ("ft", "feet")], "m",
               section=section),
        num("dT", "Temperature offset from ISA", 0.0, "K", minimum=-60, maximum=60,
            section=section),
    ]


def _altitude_m(inp):
    z = inp["altitude"] * (FT if inp["alt_unit"] == "ft" else 1.0)
    if z < -5000 or z > 86000:
        raise CalculationError(
            "Altitude must be between -5000 m and 86 000 m (-16 404 ft to 282 152 ft).")
    return z


# ---------------------------------------------------------------------------
# 1. Standard atmosphere
# ---------------------------------------------------------------------------


def _standard_atmosphere(inp):
    if inp["mode"] == "pressure":
        z = pressure_altitude(inp["pressure"])
    else:
        z = _altitude_m(inp)
    a = atmosphere(z, dT=inp["dT"])

    r = Result()
    r.group("Altitude")
    r.headline("Geometric altitude", z, "m", symbol="z")
    r.out("Geometric altitude", z / FT, "ft")
    r.out("Geopotential altitude", a["h"], "m", symbol="H")
    r.out("Layer", _layer_name(a["h"]))
    r.out("Local gravity", a["g"], "m/s\u00b2", symbol="g")

    r.group("Properties", "U.S. Standard Atmosphere 1976"
            + (f", ISA{inp['dT']:+g} K" if inp["dT"] else ""))
    r.headline("Temperature", a["T"], "K", symbol="T")
    r.out("Temperature", a["T"] - 273.15, "\u00b0C")
    r.headline("Pressure", a["p"], "Pa", symbol="p")
    r.out("Pressure", a["p"] / 100.0, "hPa")
    r.headline("Density", a["rho"], "kg/m\u00b3", symbol="\u03c1")
    r.out("Speed of sound", a["a"], "m/s", symbol="a")
    r.out("Speed of sound", a["a"] / KT, "kt")
    r.out("Dynamic viscosity", a["mu"], "Pa\u00b7s", symbol="\u03bc")
    r.out("Kinematic viscosity", a["nu"], "m\u00b2/s", symbol="\u03bd")

    r.group("Ratios to sea level")
    r.out("Temperature ratio", a["theta"], symbol="\u03b8 = T/T\u2080")
    r.out("Pressure ratio", a["delta"], symbol="\u03b4 = p/p\u2080")
    r.out("Density ratio", a["sigma"], symbol="\u03c3 = \u03c1/\u03c1\u2080")
    r.out("\u221a\u03c3", math.sqrt(a["sigma"]),
          note="EAS = TAS \u00d7 \u221a\u03c3")

    if inp["with_speed"]:
        V = inp["V"] * (KT if inp["v_unit"] == "kt" else 1.0)
        r.group("Derived flow quantities", f"at V = {V:.4g} m/s")
        r.out("Mach number", V / a["a"], symbol="M")
        r.out("Dynamic pressure", 0.5 * a["rho"] * V * V, "Pa", symbol="q")
        r.out("Equivalent airspeed", V * math.sqrt(a["sigma"]), "m/s", symbol="EAS")
        if inp["L_ref"] > 0:
            r.out("Reynolds number per metre", a["rho"] * V / a["mu"], "1/m")
            r.out("Reynolds number", a["rho"] * V * inp["L_ref"] / a["mu"],
                  symbol="Re", note=f"L = {inp['L_ref']:g} m")

    # Educational Step-by-Step Breakdown for Engineering Students
    h0_layer, lam_layer, t0_layer, pb_layer = layer_parameters(a["h"])

    r.step(
        title="Geopotential Altitude Conversion",
        formula=r"H = \frac{r_E \cdot z}{r_E + z}",
        substitution=rf"H = \frac{{6\,356\,766\text{{ m}} \cdot {z:.2f}\text{{ m}}}}{{6\,356\,766\text{{ m}} + {z:.2f}\text{{ m}}}} = \frac{{{6356766 * z:.3e}}}{{{6356766 + z:.2f}}}",
        result=rf"H = {a['h']:.2f}\text{{ m}} \quad ({a['h']/FT:.1f}\text{{ ft}})",
        explanation="Where r_E = 6,356,766 m is Earth's effective radius in USSA-1976. Geopotential altitude accounts for the inverse-square gravitational drop with altitude z, allowing the hydrostatic equation to use a constant nominal gravity g_0 = 9.80665 m/s²."
    )

    layer_desc = _layer_name(a["h"])
    if lam_layer == 0.0:
        t_formula = r"T_{\text{std}} = T_b \quad (\text{isothermal layer})"
        t_sub = rf"T_b = {t0_layer:.2f}\text{{ K}} \quad (\text{{at base }} H_b = {h0_layer:.0f}\text{{ m}})"
    else:
        t_formula = r"T_{\text{std}} = T_b + L_b \cdot (H - H_b)"
        dH = a["h"] - h0_layer
        t_sub = (rf"T_{{\text{{std}}}} = {t0_layer:.2f}\text{{ K}} + ({lam_layer:+.4f}\text{{ K/m}}) \cdot ({a['h']:.2f}\text{{ m}} - {h0_layer:.0f}\text{{ m}})"
                 rf" = {t0_layer:.2f} + ({lam_layer * dH:+.2f})")
    if inp["dT"]:
        t_formula += r", \quad T = T_{\text{std}} + \Delta T_{\text{ISA}}"
        t_sub += rf", \quad T = {a['T_std']:.2f} + ({inp['dT']:+g}\text{{ K}})"

    r.step(
        title=f"Atmospheric Temperature in {layer_desc}",
        formula=t_formula,
        substitution=t_sub,
        result=rf"T = {a['T']:.2f}\text{{ K}} \quad ({a['T'] - 273.15:.2f}^\circ\text{{C}})",
        explanation=f"Evaluated in the {layer_desc} where base altitude H_b = {h0_layer:g} m, base temperature T_b = {t0_layer:g} K, and lapse rate L_b = {lam_layer*1000:+.2f} K/km."
    )

    if lam_layer == 0.0:
        p_formula = r"p = p_b \cdot \exp\left(-\frac{g_0 \cdot (H - H_b)}{R_{\text{air}} \cdot T_b}\right)"
        dH = a["h"] - h0_layer
        p_arg = -9.80665 * dH / (287.05287 * t0_layer)
        p_sub = (rf"p = {pb_layer:.2f}\text{{ Pa}} \cdot \exp\left(-\frac{{9.80665\text{{ m/s}}^2 \cdot {dH:.2f}\text{{ m}}}}{{287.05287\text{{ J/(kg}}\cdot\text{{K)}} \cdot {t0_layer:.2f}\text{{ K}}}}\right)"
                 rf" = {pb_layer:.2f} \cdot \exp({p_arg:.5f}) = {pb_layer:.2f} \cdot {math.exp(p_arg):.6f}")
    else:
        exp_n = -9.80665 / (287.05287 * lam_layer)
        p_formula = r"p = p_b \cdot \left(\frac{T_{\text{std}}}{T_b}\right)^{-\frac{g_0}{R_{\text{air}} \cdot L_b}}"
        t_rat = a["T_std"] / t0_layer
        p_sub = (rf"p = {pb_layer:.2f}\text{{ Pa}} \cdot \left(\frac{{{a['T_std']:.2f}\text{{ K}}}}{{{t0_layer:.2f}\text{{ K}}}}\right)^{{-\frac{{9.80665}}{{287.05287 \cdot ({lam_layer:+.4f})}}}}"
                 rf" = {pb_layer:.2f} \cdot ({t_rat:.5f})^{{{exp_n:.5f}}} = {pb_layer:.2f} \cdot {t_rat**exp_n:.6f}")

    r.step(
        title="Barometric Pressure Integration",
        formula=p_formula,
        substitution=p_sub,
        result=rf"p = {a['p']:.2f}\text{{ Pa}} \quad ({a['p']/100:.2f}\text{{ hPa}}, \ \delta = p/p_0 = {a['delta']:.5f})",
        explanation=f"Derived by integrating hydrostatic equilibrium dp = -rho * g_0 * dh with ideal gas equation p = rho * R * T. Base layer pressure p_b = {pb_layer:.2f} Pa (sea level p_0 = 101,325 Pa)."
    )

    r.step(
        title="Air Density (Ideal Gas Law)",
        formula=r"\rho = \frac{p}{R_{\text{air}} \cdot T}",
        substitution=rf"\rho = \frac{{{a['p']:.2f}\text{{ Pa}}}}{{287.05287\text{{ J/(kg}}\cdot\text{{K)}} \cdot {a['T']:.2f}\text{{ K}}}} = \frac{{{a['p']:.2f}}}{{{287.05287 * a['T']:.2f}}}",
        result=rf"\rho = {a['rho']:.4f}\text{{ kg/m}}^3 \quad (\sigma = \rho/\rho_0 = {a['sigma']:.5f}, \ \rho_0 = 1.2250\text{{ kg/m}}^3)",
        explanation="Relates the state variables for dry atmospheric air behaving as an ideal gas with gas constant R_air = 287.05287 J/(kg*K)."
    )

    r.step(
        title="Speed of Sound",
        formula=r"a = \sqrt{\gamma \cdot R_{\text{air}} \cdot T}",
        substitution=rf"a = \sqrt{{1.4 \cdot 287.05287\text{{ J/(kg}}\cdot\text{{K)}} \cdot {a['T']:.2f}\text{{ K}}}} = \sqrt{{401.874 \cdot {a['T']:.2f}}} = \sqrt{{{401.874 * a['T']:.2f}}}",
        result=rf"a = {a['a']:.2f}\text{{ m/s}} \quad ({a['a']/KT:.2f}\text{{ kt}}, \ {a['a']*3.6:.2f}\text{{ km/h}})",
        explanation="Speed of small acoustic pressure waves in a calorically perfect gas with gamma = 1.4; depends solely on absolute temperature T."
    )

    r.step(
        title="Dynamic Viscosity (Sutherland's Law)",
        formula=r"\mu = \mu_0 \cdot \left(\frac{T}{T_0}\right)^{3/2} \cdot \left(\frac{T_0 + S}{T + S}\right)",
        substitution=(rf"\mu = 1.7894\times 10^{{-5}}\text{{ Pa}}\cdot\text{{s}} \cdot \left(\frac{{{a['T']:.2f}}}{{288.15}}\right)^{{1.5}} \cdot \left(\frac{{288.15 + 110.4}}{{{a['T']:.2f} + 110.4}}\right)"
                     rf" = 1.7894\times 10^{{-5}} \cdot {(a['T']/288.15)**1.5:.5f} \cdot {398.55/(a['T'] + 110.4):.5f}"),
        result=rf"\mu = {a['mu']:.4e}\text{{ Pa}}\cdot\text{{s}} \quad (\text{{Kinematic }} \nu = \mu/\rho = {a['nu']:.4e}\text{{ m}}^2\text{{/s}})",
        explanation="Sutherland's kinetic theory formula where mu_0 = 1.7894×10⁻⁵ Pa*s at T_0 = 288.15 K, and effective Sutherland temperature S = 110.4 K."
    )

    if inp["with_speed"]:
        r.step(
            title="Dynamic Pressure & Flight Mach Number",
            formula=r"q = \frac{1}{2}\rho V^2, \quad M = \frac{V}{a}, \quad V_{\text{EAS}} = V \cdot \sqrt{\sigma}",
            substitution=(rf"q = 0.5 \cdot {a['rho']:.4f}\text{{ kg/m}}^3 \cdot ({V:.2f}\text{{ m/s}})^2 = 0.5 \cdot {a['rho']:.4f} \cdot {V**2:.2f},"
                         rf" \quad M = \frac{{{V:.2f}}}{{{a['a']:.2f}}} = {V/a['a']:.4f}"),
            result=rf"q = {0.5 * a['rho'] * V * V:.2f}\text{{ Pa}}, \quad M = {V / a['a']:.4f}, \quad V_{{\text{{EAS}}}} = {V * math.sqrt(a['sigma']):.2f}\text{{ m/s}}",
            explanation="Dynamic pressure q is the kinetic energy of fluid flow per unit volume, governing vehicle aerodynamic loads, lift, and drag."
        )

    zs = linspace(0.0, 86000.0, 400)
    props = [atmosphere(zz) for zz in zs]
    km = [zz / 1000.0 for zz in zs]
    r.plot(**P.stack([
        {"series": [{"x": [q["T"] for q in props], "y": km}],
         "xlabel": "T  [K]", "ylabel": "Geometric altitude  [km]",
         "title": "Temperature", "points": [{"x": a["T"], "y": z / 1000.0}]},
        {"series": [{"x": [q["p"] for q in props], "y": km, "color": P.SERIES[1]}],
         "xlabel": "p  [Pa]", "title": "Pressure", "xlog": True,
         "points": [{"x": a["p"], "y": z / 1000.0}]},
        {"series": [{"x": [q["rho"] for q in props], "y": km, "color": P.SERIES[2]}],
         "xlabel": "\u03c1  [kg/m\u00b3]", "title": "Density", "xlog": True,
         "points": [{"x": a["rho"], "y": z / 1000.0}]},
        {"series": [{"x": [q["a"] for q in props], "y": km, "color": P.SERIES[3]}],
         "xlabel": "a  [m/s]", "title": "Speed of sound",
         "points": [{"x": a["a"], "y": z / 1000.0}]},
    ], title="Standard atmosphere profiles", sharey=True,
        caption="Red markers show your altitude. The kinks are the layer boundaries "
                "at 11, 20, 32, 47, 51 and 71 km geopotential."))
    return r


def _layer_name(h):
    if h < 11000:
        return "Troposphere (lapse \u22126.5 K/km)"
    if h < 20000:
        return "Tropopause (isothermal)"
    if h < 32000:
        return "Lower stratosphere (lapse +1.0 K/km)"
    if h < 47000:
        return "Upper stratosphere (lapse +2.8 K/km)"
    if h < 51000:
        return "Stratopause (isothermal)"
    if h < 71000:
        return "Lower mesosphere (lapse \u22122.8 K/km)"
    return "Upper mesosphere (lapse \u22122.0 K/km)"


# ---------------------------------------------------------------------------
# 2. Airspeed conversions
# ---------------------------------------------------------------------------


def _qc_from_mach(M, p):
    """Impact pressure qc = p0_total - p_static, subsonic or supersonic."""
    if M <= 1.0:
        return p * (cf.p0_ratio(M, GAMMA_AIR) - 1.0)
    return p * (cf.rayleigh_pitot(M, GAMMA_AIR) - 1.0)


def _mach_from_qc(qc, p):
    if qc <= 0:
        return 0.0
    ratio = qc / p + 1.0
    if ratio <= cf.p0_ratio(1.0, GAMMA_AIR):
        return cf.mach_from_p0_ratio(ratio, GAMMA_AIR)
    return cf.mach_from_pitot(ratio, GAMMA_AIR)


def _airspeed(inp):
    z = _altitude_m(inp)
    atm = atmosphere(z, dT=inp["dT"])
    p, rho, a, sigma = atm["p"], atm["rho"], atm["a"], atm["sigma"]
    unit = KT if inp["v_unit"] == "kt" else 1.0
    known, value = inp["known"], inp["value"]

    if known == "mach":
        M = value
        V = M * a
    elif known == "tas":
        V = value * unit
        M = V / a
    elif known == "eas":
        V = value * unit / math.sqrt(sigma)
        M = V / a
    else:  # cas
        Vc = value * unit
        qc = _qc_from_mach(Vc / A0_SL, P0_SL)
        M = _mach_from_qc(qc, p)
        V = M * a

    qc = _qc_from_mach(M, p)
    Mc = _mach_from_qc(qc, P0_SL)
    CAS = Mc * A0_SL
    EAS = V * math.sqrt(sigma)
    q_true = 0.5 * rho * V * V
    q_inc = 0.5 * RHO_SL * EAS * EAS

    r = Result()
    r.group("Airspeeds", f"at {z:.0f} m ({z / FT:.0f} ft)"
            + (f", ISA{inp['dT']:+g} K" if inp["dT"] else ""))
    r.headline("Mach number", M, symbol="M")
    r.headline("True airspeed", V, "m/s", symbol="TAS")
    r.out("True airspeed", V / KT, "kt")
    r.out("True airspeed", V * 3.6, "km/h")
    r.headline("Calibrated airspeed", CAS, "m/s", symbol="CAS")
    r.out("Calibrated airspeed", CAS / KT, "kt")
    r.out("Equivalent airspeed", EAS, "m/s", symbol="EAS")
    r.out("Equivalent airspeed", EAS / KT, "kt")

    r.group("Pressures")
    r.out("Impact pressure", qc, "Pa", symbol="q_c",
          note="what the pitot-static system senses")
    r.out("Dynamic pressure", q_true, "Pa", symbol="q = \u00bd\u03c1V\u00b2")
    r.out("Incompressible q from EAS", q_inc, "Pa",
          note="equals q by definition of EAS")
    r.out("Total pressure", p + qc, "Pa", symbol="p\u2080")
    r.out("Static pressure", p, "Pa", symbol="p")
    r.out("Compressibility correction", CAS - EAS, "m/s", symbol="\u0394V_c",
          note="CAS \u2212 EAS; grows with altitude and Mach number")

    r.group("Atmosphere")
    r.out("Density", rho, "kg/m\u00b3", symbol="\u03c1")
    r.out("Density ratio", sigma, symbol="\u03c3")
    r.out("Speed of sound", a, "m/s", symbol="a")
    r.out("Temperature", atm["T"], "K", symbol="T")
    r.out("Total air temperature", atm["T"] * cf.t0_ratio(M, GAMMA_AIR), "K",
          symbol="TAT", note="ram rise at recovery factor 1.0")

    # Educational Step-by-Step Breakdown for Engineering Students
    r.step(
        title="Ambient Atmospheric State at Flight Altitude",
        formula=r"p = p(z), \quad \rho = \rho(z), \quad a = \sqrt{\gamma R_{\text{air}} T}, \quad \sigma = \frac{\rho}{\rho_0}",
        substitution=(rf"z = {z:.1f}\text{{ m}}, \quad p = {p:.1f}\text{{ Pa}}, \quad \rho = {rho:.4f}\text{{ kg/m}}^3,"
                     rf" \quad a = {a:.2f}\text{{ m/s}}, \quad \sigma = \frac{{{rho:.4f}}}{{1.2250}} = {sigma:.5f}"),
        result=rf"\sigma = {sigma:.5f}, \quad \sqrt{{\sigma}} = {math.sqrt(sigma):.5f}, \quad a = {a:.2f}\text{{ m/s}} \quad ({a/KT:.1f}\text{{ kt}})",
        explanation="Standard sea-level air has p_0 = 101,325 Pa, rho_0 = 1.2250 kg/m³, a_0 = 340.294 m/s. All airspeed conversions stem from these local ambient values."
    )

    if known == "cas":
        Mc_val = CAS / A0_SL
        r.step(
            title="Step 1: Impact Pressure (qc) from Calibrated Airspeed",
            formula=r"M_{\text{CAS}} = \frac{V_{\text{CAS}}}{a_0}, \quad q_c = p_0 \cdot \left[\left(1 + \frac{\gamma-1}{2} M_{\text{CAS}}^2\right)^{\frac{\gamma}{\gamma-1}} - 1\right]",
            substitution=(rf"M_{{\text{{CAS}}}} = \frac{{{CAS:.2f}\text{{ m/s}}}}{{340.294\text{{ m/s}}}} = {Mc_val:.4f}, \quad "
                         rf"q_c = 101\,325\text{{ Pa}} \cdot \left[\left(1 + 0.2 \cdot ({Mc_val:.4f})^2\right)^{{3.5}} - 1\right]"
                         rf" = 101\,325 \cdot [({1 + 0.2*Mc_val**2:.5f})^{{3.5}} - 1]"),
            result=rf"q_c = {qc:.2f}\text{{ Pa}} \quad ({qc/100:.2f}\text{{ hPa}})",
            explanation="The airspeed indicator measures impact pressure q_c = p_0 - p. It is calibrated mechanically to read CAS by assuming sea-level standard conditions."
        )
        p_ratio = qc / p + 1.0
        r.step(
            title="Step 2: Flight Mach Number (M) from Sensed qc and Altitude Pressure",
            formula=r"\frac{p_0}{p} = 1 + \frac{q_c}{p}, \quad M = \sqrt{\frac{2}{\gamma-1}\left[\left(\frac{p_0}{p}\right)^{\frac{\gamma-1}{\gamma}} - 1\right]}",
            substitution=(rf"\frac{{p_0}}{{p}} = 1 + \frac{{{qc:.2f}\text{{ Pa}}}}{{{p:.1f}\text{{ Pa}}}} = {p_ratio:.5f}, \quad "
                         rf"M = \sqrt{{5 \cdot \left[({p_ratio:.5f})^{{2/7}} - 1\right]}} = \sqrt{{5 \cdot [{p_ratio**(2/7):.5f} - 1]}}"),
            result=rf"M = {M:.4f}",
            explanation="At altitude, the lower static pressure p means the same impact pressure q_c corresponds to a higher flight Mach number than at sea level."
        )
    elif known == "tas":
        r.step(
            title="Step 1: Flight Mach Number (M) from True Airspeed",
            formula=r"M = \frac{V_{\text{TAS}}}{a}",
            substitution=rf"M = \frac{{{V:.2f}\text{{ m/s}}}}{{{a:.2f}\text{{ m/s}}}}",
            result=rf"M = {M:.4f}",
            explanation="True airspeed is the physical speed through the air. The ratio to local speed of sound a gives the actual Mach number."
        )
    elif known == "eas":
        r.step(
            title="Step 1: True Airspeed (TAS) from Equivalent Airspeed",
            formula=r"V_{\text{TAS}} = \frac{V_{\text{EAS}}}{\sqrt{\sigma}}",
            substitution=rf"V_{{\text{{TAS}}}} = \frac{{{EAS:.2f}\text{{ m/s}}}}{{\sqrt{{{sigma:.5f}}}}} = \frac{{{EAS:.2f}}}{{{math.sqrt(sigma):.5f}}}",
            result=rf"V_{{\text{{TAS}}}} = {V:.2f}\text{{ m/s}} \quad ({V/KT:.2f}\text{{ kt}})",
            explanation="Equivalent airspeed EAS matches sea-level dynamic pressure. Dividing by sqrt(sigma) restores true velocity through thin air."
        )
    else:  # mach
        r.step(
            title="Step 1: True Airspeed (TAS) from Mach Number",
            formula=r"V_{\text{TAS}} = M \cdot a",
            substitution=rf"V_{{\text{{TAS}}}} = {M:.4f} \cdot {a:.2f}\text{{ m/s}}",
            result=rf"V_{{\text{{TAS}}}} = {V:.2f}\text{{ m/s}} \quad ({V/KT:.2f}\text{{ kt}})",
            explanation="Calculates absolute vehicle velocity through the ambient air using the local speed of sound."
        )

    r.step(
        title="True Airspeed (TAS) & Equivalent Airspeed (EAS)",
        formula=r"V_{\text{TAS}} = M \cdot a, \quad V_{\text{EAS}} = V_{\text{TAS}} \cdot \sqrt{\sigma}",
        substitution=(rf"V_{{\text{{TAS}}}} = {M:.4f} \cdot {a:.2f}\text{{ m/s}} = {V:.2f}\text{{ m/s}}, \quad "
                     rf"V_{{\text{{EAS}}}} = {V:.2f}\text{{ m/s}} \cdot \sqrt{{{sigma:.5f}}} = {V:.2f} \cdot {math.sqrt(sigma):.5f}"),
        result=rf"V_{{\text{{TAS}}}} = {V:.2f}\text{{ m/s}} \ ({V/KT:.2f}\text{{ kt}}), \quad V_{{\text{{EAS}}}} = {EAS:.2f}\text{{ m/s}} \ ({EAS/KT:.2f}\text{{ kt}})",
        explanation="EAS directly drives aerodynamic lift and stall margin because q = 1/2 * rho_0 * EAS² = 1/2 * rho * TAS²."
    )

    r.step(
        title="Compressibility Correction & Dynamic Pressure",
        formula=r"\Delta V_c = V_{\text{CAS}} - V_{\text{EAS}}, \quad q = \frac{1}{2}\rho V_{\text{TAS}}^2 = \frac{1}{2}\rho_0 V_{\text{EAS}}^2",
        substitution=(rf"\Delta V_c = {CAS:.2f}\text{{ m/s}} - {EAS:.2f}\text{{ m/s}} = {CAS - EAS:.2f}\text{{ m/s}} \ ({(CAS-EAS)/KT:.2f}\text{{ kt}}), \quad "
                     rf"q = 0.5 \cdot 1.2250\text{{ kg/m}}^3 \cdot ({EAS:.2f}\text{{ m/s}})^2"),
        result=rf"q = {q_true:.2f}\text{{ Pa}}, \quad \Delta V_c = {CAS - EAS:.2f}\text{{ m/s}} \ ({(CAS-EAS)/KT:.2f}\text{{ kt}})",
        explanation="The difference between CAS and EAS represents the compressibility error in pitot instrumentation. It grows rapidly at high altitudes and high speeds."
    )

    zs = linspace(0, 15000, 200)
    tas_line, eas_line = [], []
    for zz in zs:
        aa = atmosphere(zz, dT=inp["dT"])
        qc_z = _qc_from_mach(CAS / A0_SL, P0_SL)
        m_z = _mach_from_qc(qc_z, aa["p"])
        tas_line.append(m_z * aa["a"] / KT)
        eas_line.append(m_z * aa["a"] * math.sqrt(aa["sigma"]) / KT)
    r.plot(**P.chart(
        [{"x": tas_line, "y": [zz / 1000 for zz in zs], "label": "TAS"},
         {"x": eas_line, "y": [zz / 1000 for zz in zs], "label": "EAS"},
         {"x": [CAS / KT] * len(zs), "y": [zz / 1000 for zz in zs],
          "label": "CAS (held constant)", "style": "--", "color": P.MUTED}],
        xlabel="Airspeed  [kt]", ylabel="Altitude  [km]",
        title="Climbing at constant CAS",
        points=[{"x": V / KT, "y": z / 1000, "label": "your condition"}],
        caption="At constant calibrated airspeed, true airspeed rises with "
                "altitude while dynamic pressure falls."))
    return r


# ---------------------------------------------------------------------------
# 3. Reynolds number and similarity
# ---------------------------------------------------------------------------


def _similarity(inp):
    if inp["source"] == "atmosphere":
        z = _altitude_m(inp)
        atm = atmosphere(z, dT=inp["dT"])
        rho, mu, T, a = atm["rho"], atm["mu"], atm["T"], atm["a"]
        label = f"ISA at {z:.0f} m"
    else:
        T, p = inp["T"], inp["p"]
        rho = p / (R_AIR * T)
        mu = sutherland(T)
        a = math.sqrt(GAMMA_AIR * R_AIR * T)
        label = f"custom: p = {p:g} Pa, T = {T:g} K"

    V, L = inp["V"], inp["L"]
    Re = rho * V * L / mu
    M = V / a

    r = Result()
    r.group("Flow condition", label)
    r.headline("Reynolds number", Re, symbol="Re")
    r.headline("Mach number", M, symbol="M")
    r.out("Reynolds number per metre", rho * V / mu, "1/m")
    r.out("Density", rho, "kg/m\u00b3", symbol="\u03c1")
    r.out("Dynamic viscosity", mu, "Pa\u00b7s", symbol="\u03bc")
    r.out("Kinematic viscosity", mu / rho, "m\u00b2/s", symbol="\u03bd")
    r.out("Dynamic pressure", 0.5 * rho * V * V, "Pa", symbol="q")
    r.out("Knudsen number", 1.26 * math.sqrt(GAMMA_AIR) * M / Re, symbol="Kn",
          note="continuum flow requires Kn \u226a 0.01")

    r.group("Regime")
    r.out("Flow speed regime", _speed_regime(M))
    r.out("Boundary layer state (flat plate)",
          "laminar" if Re < 5e5 else ("transitional" if Re < 3e6 else "turbulent"),
          note="transition near Re \u2248 5\u00d710\u2075 on a smooth flat plate")

    if inp["scale"]:
        Lm = inp["L_model"]
        if Lm <= 0:
            raise CalculationError("The model length must be positive.")
        scale = Lm / L
        r.group("Model testing", f"Geometric scale {scale:.4g}")
        r.out("Velocity for Reynolds matching in the same air", V / scale, "m/s",
              note="often impractically fast \u2014 this is why tunnels pressurise or cool")
        r.out("Pressure for Re matching at the same V and T", rho / scale * R_AIR * T, "Pa")
        r.out("Velocity for Mach matching", V, "m/s",
              note="Mach scaling is independent of model size")

    # Educational Step-by-Step Breakdown for Engineering Students
    r.step(
        title="Reynolds Number Definition & Evaluation",
        formula=r"\text{Re} = \frac{\rho \cdot V \cdot L}{\mu} = \frac{V \cdot L}{\nu}",
        substitution=rf"\text{{Re}} = \frac{{{rho:.4f}\text{{ kg/m}}^3 \cdot {V:.2f}\text{{ m/s}} \cdot {L:.3f}\text{{ m}}}}{{{mu:.4e}\text{{ Pa}}\cdot\text{{s}}}}",
        result=rf"\text{{Re}} = {Re:.4e}\quad (\text{{Unit Re}} = {rho*V/mu:.4e}\text{{ m}}^{{-1}})",
        explanation="Dimensionless ratio of inertial forces to viscous forces. When Re < 5×10⁵, flow on a smooth surface remains laminar; higher Re promotes boundary-layer transition to turbulent flow."
    )
    r.step(
        title="Mach Number & Incompressibility Threshold",
        formula=r"M = \frac{V}{a} = \frac{V}{\sqrt{\gamma R T}}",
        substitution=rf"M = \frac{{{V:.2f}\text{{ m/s}}}}{{{a:.2f}\text{{ m/s}}}}",
        result=rf"M = {M:.4f}\quad \text{{({_speed_regime(M)})}}",
        explanation="Flow compressibility effects become noticeable around M > 0.3 (where density variations exceed 5%). At high subsonic speeds, shock formation begins near the critical Mach number."
    )
    r.step(
        title="Knudsen Number (Continuum Hypothesis Check)",
        formula=r"\text{Kn} = \frac{\lambda}{L} \approx 1.26 \sqrt{\gamma} \frac{M}{\text{Re}}",
        substitution=rf"\text{{Kn}} \approx 1.26 \cdot \sqrt{{1.4}} \cdot \frac{{{M:.4f}}}{{{Re:.4e}}}",
        result=rf"\text{{Kn}} = {1.26 * math.sqrt(GAMMA_AIR) * M / Re:.4e}",
        explanation="For Kn << 0.01, the molecular mean free path lambda is negligible relative to vehicle scale L, confirming the validity of the Navier-Stokes continuum equations."
    )
    if inp["scale"]:
        r.step(
            title="Dynamic Similarity Scaling Condition",
            formula=r"\text{Re}_m = \text{Re}_{\text{full}} \implies V_m = V \cdot \left(\frac{L}{L_m}\right) \cdot \left(\frac{\rho}{\rho_m}\right) \cdot \left(\frac{\mu_m}{\mu}\right)",
            substitution=rf"V_m = {V:.2f}\text{{ m/s}} \cdot \left(\frac{1}{{{scale:.4f}}}\right)",
            result=rf"V_m = {V/scale:.2f}\text{{ m/s}} \quad (\text{{Scale }} 1:{1/scale:.2f})",
            explanation="To replicate the full-scale boundary layer on a scaled sub-model in identical air, velocity must increase inversely with scale. In practice, wind tunnels often pressurize to increase density rho instead."
        )

    res = logspace(1e2, 1e8, 300)
    r.plot(**P.chart(
        [{"x": res, "y": [_sphere_cd(x) for x in res], "label": "sphere"},
         {"x": res, "y": [_cylinder_cd(x) for x in res], "label": "circular cylinder"},
         {"x": res, "y": [1.328 / math.sqrt(x) if x < 5e5 else 0.074 / x ** 0.2 for x in res],
          "label": "flat plate C_f", "style": "--"}],
        xlabel="Reynolds number  Re", ylabel="Drag coefficient  C_D",
        xlog=True, ylog=True, title="Drag coefficient against Reynolds number",
        vlines=[{"value": Re, "label": "your Re", "color": "#B3242B"}],
        caption="The sudden drop near Re \u2248 3\u00d710\u2075 is the drag crisis, where the "
                "boundary layer turns turbulent and separation moves aft."))
    return r


def _speed_regime(M):
    if M < 0.3:
        return "incompressible (M < 0.3)"
    if M < 0.8:
        return "subsonic"
    if M < 1.2:
        return "transonic"
    if M < 5:
        return "supersonic"
    return "hypersonic (M > 5)"


def _sphere_cd(Re):
    """Standard sphere drag curve (Morrison correlation)."""
    return (24 / Re + 2.6 * (Re / 5.0) / (1 + (Re / 5.0) ** 1.52)
            + 0.411 * (Re / 263000) ** -7.94 / (1 + (Re / 263000) ** -8.00)
            + 0.25 * (Re / 1e6) / (1 + (Re / 1e6)))


def _cylinder_cd(Re):
    """Engineering fit to the circular-cylinder drag curve."""
    if Re < 1:
        return 8 * math.pi / (Re * (2 - math.log(Re))) if Re > 0.01 else 100.0
    if Re < 2e5:
        return 1.0 + 10.0 * Re ** (-2.0 / 3.0)
    if Re < 5e5:
        return 0.35
    return 0.7


# ---------------------------------------------------------------------------
# 4. NACA 4-digit airfoil, thin airfoil theory
# ---------------------------------------------------------------------------


def _naca4_geometry(code, n=200):
    m = int(code[0]) / 100.0
    p = int(code[1]) / 10.0
    t = int(code[2:4]) / 100.0
    beta = linspace(0.0, math.pi, n)
    x = [(1 - math.cos(b)) / 2 for b in beta]

    def camber(xc):
        if p == 0 or m == 0:
            return 0.0, 0.0
        if xc < p:
            return m / p ** 2 * (2 * p * xc - xc ** 2), 2 * m / p ** 2 * (p - xc)
        return (m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * xc - xc ** 2),
                2 * m / (1 - p) ** 2 * (p - xc))

    yt = [5 * t * (0.2969 * math.sqrt(max(xc, 0)) - 0.1260 * xc - 0.3516 * xc ** 2
                   + 0.2843 * xc ** 3 - 0.1015 * xc ** 4) for xc in x]
    yc, dyc = zip(*[camber(xc) for xc in x])
    theta = [math.atan(d) for d in dyc]
    xu = [x[i] - yt[i] * math.sin(theta[i]) for i in range(n)]
    yu = [yc[i] + yt[i] * math.cos(theta[i]) for i in range(n)]
    xl = [x[i] + yt[i] * math.sin(theta[i]) for i in range(n)]
    yl = [yc[i] - yt[i] * math.cos(theta[i]) for i in range(n)]
    return {"m": m, "p": p, "t": t, "x": x, "yc": list(yc), "dyc": list(dyc),
            "xu": xu, "yu": yu, "xl": xl, "yl": yl, "yt": yt}


def _thin_airfoil(inp):
    n = int(inp["code"])
    if not 0 <= n <= 9999:
        raise CalculationError(
            "Enter a four-digit NACA designation, for example 2412 or 0012.")
    code = str(n).zfill(4)
    if int(code[2:4]) == 0:
        raise CalculationError(
            "The last two digits are the thickness in per cent chord and must "
            "not be zero. Try 2412 or 0012.")
    geo = _naca4_geometry(code)
    m, p = geo["m"], geo["p"]

    # Fourier coefficients of the camber slope
    N = 4000
    th = np.linspace(1e-9, math.pi - 1e-9, N)
    xc = (1 - np.cos(th)) / 2

    def slope(xv):
        if m == 0 or p == 0:
            return np.zeros_like(xv)
        out = np.where(xv < p,
                       2 * m / p ** 2 * (p - xv),
                       2 * m / (1 - p) ** 2 * (p - xv))
        return out

    dz = slope(xc)
    A1 = 2 / math.pi * np.trapezoid(dz * np.cos(th), th)
    A2 = 2 / math.pi * np.trapezoid(dz * np.cos(2 * th), th)

    alpha_L0 = -(1 / math.pi) * float(np.trapezoid(dz * (np.cos(th) - 1), th))
    cm_c4 = math.pi / 4 * (A2 - A1)

    alpha = math.radians(inp["alpha"])
    cl = 2 * math.pi * (alpha - alpha_L0)
    cm_le = -(cl / 4 + math.pi / 4 * (A1 - A2))
    x_cp = 0.25 - cm_c4 / cl if abs(cl) > 1e-9 else float("nan")

    r = Result()
    r.group("Airfoil", f"NACA {code}")
    r.out("Maximum camber", m * 100, "% chord")
    r.out("Position of maximum camber", p * 100, "% chord")
    r.out("Maximum thickness", geo["t"] * 100, "% chord")

    r.group("Thin airfoil theory")
    r.headline("Lift coefficient", cl, symbol="c_l")
    r.out("Angle of attack", inp["alpha"], "\u00b0", symbol="\u03b1")
    r.out("Zero-lift angle of attack", math.degrees(alpha_L0), "\u00b0",
          symbol="\u03b1_L0")
    r.out("Lift-curve slope", 2 * math.pi, "per rad", symbol="a\u2080",
          note=f"= {2 * math.pi * math.pi / 180:.5f} per degree")
    r.out("Moment about quarter chord", cm_c4, symbol="c_m,c/4",
          note="independent of \u03b1 \u2014 the quarter chord is the aerodynamic centre")
    r.out("Moment about leading edge", cm_le, symbol="c_m,LE")
    r.out("Centre of pressure", x_cp, "x/c", symbol="x_cp")
    r.out("Fourier coefficient A\u2081", A1)
    r.out("Fourier coefficient A\u2082", A2)

    r.step(
        title="Thin Airfoil Lift-Curve Slope",
        formula=r"a_0 = \frac{dc_l}{d\alpha} = 2\pi",
        substitution=r"a_0 = 2\pi \approx 6.28319\text{ rad}^{-1} = 0.10966\text{ deg}^{-1}",
        result=f"{2 * math.pi:.5f} rad⁻¹",
        explanation="Classical thin airfoil theory shows that all 2D thin airfoils in incompressible, inviscid flow have a theoretical lift slope of exactly 2π per radian."
    )
    r.step(
        title="Zero-Lift Angle of Attack",
        formula=r"\alpha_{L0} = -\frac{1}{\pi} \int_0^\pi \frac{dz}{dx} (\cos\theta - 1) \, d\theta",
        substitution=rf"\alpha_{{L0}} = -\frac{{1}}{{\pi}} \int_0^\pi \frac{{dz}}{{dx}}(\cos\theta - 1) \, d\theta \approx {math.degrees(alpha_L0):.3f}^\circ",
        result=f"{math.degrees(alpha_L0):.3f}°",
        explanation="Evaluated by integrating the camber line slope dz/dx across the chord using Glauert's coordinate transformation x/c = (1 - cos θ)/2. For symmetric airfoils (m=0), α_L0 is exactly 0°."
    )
    r.step(
        title="Section Lift Coefficient",
        formula=r"c_l = a_0 (\alpha - \alpha_{L0}) = 2\pi (\alpha - \alpha_{L0})",
        substitution=rf"c_l = 2\pi \left({inp['alpha']}^\circ - ({math.degrees(alpha_L0):.3f}^\circ)\right) \times \frac{{\pi}}{{180}} = 2\pi \times {alpha - alpha_L0:.5f}",
        result=f"{cl:.4f}",
        explanation="The net section lift coefficient depends linearly on the effective angle of attack measured relative to the zero-lift datum."
    )
    r.step(
        title="Quarter-Chord Pitching Moment & Aerodynamic Center",
        formula=r"c_{m,c/4} = \frac{\pi}{4}(A_2 - A_1), \quad x_{cp} = \frac{c}{4} - \frac{c_{m,c/4}}{c_l}",
        substitution=rf"c_{{m,c/4}} = \frac{{\pi}}{{4}}({A2:.5f} - {A1:.5f}) = {cm_c4:.5f}, \quad x_{{cp}} = 0.25 - \frac{{{cm_c4:.5f}}}{{{cl:.4f}}}",
        result=f"c_{{m,c/4}} = {cm_c4:.4f}, \ x_{{cp}} = {x_cp:.4f} c" if not math.isnan(x_cp) else f"c_{{m,c/4}} = {cm_c4:.4f}",
        explanation="In thin airfoil theory, the quarter chord (x = 0.25 c) is the aerodynamic center because cm,c/4 is invariant with angle of attack. The center of pressure moves with cl."
    )

    if inp["with_compressibility"] and inp["M"] > 0:
        M = inp["M"]
        if M >= 1:
            raise CalculationError(
                "The Prandtl-Glauert correction applies only to subsonic flow (M < 1).")
        beta_pg = math.sqrt(1 - M * M)
        r.group("Compressibility", f"M = {M:g}")
        r.out("Prandtl-Glauert factor", 1 / beta_pg, symbol="1/\u03b2")
        r.out("Compressible lift coefficient", cl / beta_pg, symbol="c_l,comp")
        r.out("Compressible lift-curve slope", 2 * math.pi / beta_pg, "per rad")
        r.step(
            title="Prandtl-Glauert Compressibility Correction",
            formula=r"\beta = \sqrt{1 - M^2}, \quad c_{l,\text{comp}} = \frac{c_l}{\beta}",
            substitution=rf"\beta = \sqrt{{1 - {M}^2}} = {beta_pg:.4f}, \quad c_{{l,\text{comp}}} = \frac{{{cl:.4f}}}{{{beta_pg:.4f}}}",
            result=f"{cl / beta_pg:.4f}",
            explanation="The linearized subsonic potential equation shows that fluid compressibility steepens the pressure gradients by the factor 1/√(1 - M²)."
        )

    fig, ax = P.new_axes(figsize=(7.4, 2.8))
    ax.plot(geo["xu"], geo["yu"], color=P.INK, lw=2.0)
    ax.plot(geo["xl"], geo["yl"], color=P.INK, lw=2.0)
    ax.plot(geo["x"], geo["yc"], color="#B3242B", lw=1.4, ls="--", label="camber line")
    ax.plot([0, 1], [0, 0], color=P.MUTED, lw=0.8, ls=":")
    ax.plot([0.25], [0], marker="o", ms=5, color="#0E7C6B")
    ax.annotate("c/4", (0.25, 0), xytext=(4, 6), textcoords="offset points",
                fontsize=8.5, color="#0E7C6B")
    ax.set_aspect("equal")
    P.style_axes(ax, xlabel="x/c", ylabel="y/c", title=f"NACA {code} section",
                 legend=True)
    r.plot(P.render(fig), f"NACA {code} geometry",
           "Generated from the standard four-digit thickness and camber definitions.")

    alphas = linspace(-10, 15, 100)
    r.plot(**P.chart(
        [{"x": alphas, "y": [2 * math.pi * (math.radians(al) - alpha_L0) for al in alphas],
          "label": "thin airfoil theory"},
         {"x": alphas, "y": [0.9 * 2 * math.pi * (math.radians(al) - alpha_L0) for al in alphas],
          "label": "typical viscous (0.9 a\u2080)", "style": "--", "color": P.MUTED}],
        xlabel="Angle of attack  \u03b1  [\u00b0]", ylabel="Lift coefficient  c_l",
        title="Lift curve",
        points=[{"x": inp["alpha"], "y": cl, "label": "your condition"}],
        hlines=[{"value": 0.0}],
        caption="Thin airfoil theory ignores thickness and viscosity, so it "
                "overpredicts the slope slightly and gives no stall."))
    return r


# ---------------------------------------------------------------------------
# 5. Finite wing / lifting line
# ---------------------------------------------------------------------------


def _lifting_line(inp):
    AR, taper = inp["AR"], inp["taper"]
    alpha = math.radians(inp["alpha"])
    aL0 = math.radians(inp["alpha_L0"])
    twist = math.radians(inp["twist"])
    a0 = inp["a0"]
    N = 40

    if not 0 < taper <= 1:
        raise CalculationError("The taper ratio must be greater than 0 and at most 1.")

    theta = np.array([(i + 1) * math.pi / (2 * N + 1) for i in range(N)])
    y = np.cos(theta)                     # y/(b/2)
    # Chord distribution normalised so that S = b^2/AR
    c_root = 2.0 / (AR * (1 + taper))     # c_root/b for a straight tapered wing
    chord = c_root * (1 - (1 - taper) * np.abs(y))
    alpha_local = alpha + twist * np.abs(y) - aL0

    n_odd = np.array([2 * i + 1 for i in range(N)])
    A = np.zeros((N, N))
    for i in range(N):
        # Glauert's mu = a0*c/(8*s) with s the semi-span; chord is c/b here
        mu = a0 * chord[i] / 4.0
        for j, n in enumerate(n_odd):
            A[i, j] = math.sin(n * theta[i]) * (math.sin(theta[i]) + n * mu)
    rhs = np.array([a0 * chord[i] / 4.0 * alpha_local[i] * math.sin(theta[i])
                    for i in range(N)])
    coeffs = np.linalg.solve(A, rhs)

    A1 = coeffs[0]
    CL = math.pi * AR * A1
    delta = float(sum(n * (coeffs[j] / A1) ** 2 for j, n in enumerate(n_odd) if j > 0)) \
        if abs(A1) > 1e-12 else 0.0
    e = 1.0 / (1.0 + delta)
    CDi = CL ** 2 / (math.pi * AR * e)

    # Spanwise distribution
    th_fine = np.linspace(1e-6, math.pi - 1e-6, 300)
    yy = np.cos(th_fine)
    gamma = np.zeros_like(th_fine)
    for j, n in enumerate(n_odd):
        gamma += coeffs[j] * np.sin(n * th_fine)
    chord_fine = c_root * (1 - (1 - taper) * np.abs(yy))
    cl_local = 4.0 * gamma / chord_fine
    alpha_i = np.zeros_like(th_fine)
    for j, n in enumerate(n_odd):
        alpha_i += n * coeffs[j] * np.sin(n * th_fine) / np.sin(th_fine)

    CL_alpha = a0 / (1 + a0 / (math.pi * AR) * (1 + delta))

    r = Result()
    r.group("Wing", f"AR = {AR:g}, taper \u03bb = {taper:g}")
    r.headline("Lift coefficient", CL, symbol="C_L")
    r.headline("Induced drag coefficient", CDi, symbol="C_Di")
    r.out("Span efficiency factor", e, symbol="e",
          note="1.0 for an elliptic distribution")
    r.out("Induced drag factor", delta, symbol="\u03b4")
    r.out("Lift-curve slope", CL_alpha, "per rad", symbol="dC_L/d\u03b1",
          note=f"= {CL_alpha * math.pi / 180:.5f} per degree")
    r.out("Section lift-curve slope used", a0, "per rad", symbol="a\u2080")
    r.out("Fourier coefficient A\u2081", A1)

    r.group("Induced flow")
    r.out("Induced angle at the root", math.degrees(float(alpha_i[len(th_fine) // 2])),
          "\u00b0", symbol="\u03b1_i")
    r.out("Mean induced angle", math.degrees(CL / (math.pi * AR) * (1 + delta)), "\u00b0")
    r.out("Effective angle at the root",
          math.degrees(alpha - aL0 - CL / (math.pi * AR) * (1 + delta)), "\u00b0")
    r.out("Lift-to-induced-drag ratio", CL / CDi if CDi else float("inf"),
          symbol="C_L/C_Di")

    r.step(
        title="Prandtl Lifting-Line Lift Coefficient",
        formula=r"C_L = \pi \cdot AR \cdot A_1",
        substitution=rf"C_L = \pi \times {AR:g} \times {A1:.6f}",
        result=f"{CL:.4f}",
        explanation="In Prandtl lifting-line theory, total wing lift is governed exclusively by the first Fourier coefficient A₁ of the circulation distribution."
    )
    r.step(
        title="Span Efficiency Factor & Induced Drag",
        formula=r"\delta = \sum_{n=3,5,\dots} n \left(\frac{A_n}{A_1}\right)^2, \quad e = \frac{1}{1 + \delta}, \quad C_{Di} = \frac{C_L^2}{\pi \cdot AR \cdot e}",
        substitution=rf"\delta = {delta:.5f}, \quad e = \frac{{1}}{{1 + {delta:.5f}}} = {e:.4f}, \quad C_{{Di}} = \frac{{{CL:.4f}^2}}{{\pi \times {AR:g} \times {e:.4f}}}",
        result=f"e = {e:.4f}, \ C_{{Di}} = {CDi:.5f}",
        explanation="Induced drag is minimized (e = 1, δ = 0) when the circulation distribution is strictly elliptic. Deviations due to wing taper or twist increase induced drag."
    )
    r.step(
        title="3D Wing Lift-Curve Slope",
        formula=r"C_{L\alpha} = \frac{a_0}{1 + \frac{a_0}{\pi \cdot AR}(1 + \delta)}",
        substitution=rf"C_{{L\alpha}} = \frac{{{a0:g}}}{{1 + \frac{{{a0:g}}}{{\pi \times {AR:g}}}(1 + {delta:.4f})}} = {CL_alpha:.5f}\text{{ rad}}^{{-1}}",
        result=f"{CL_alpha:.4f} rad⁻¹ ({CL_alpha * math.pi / 180:.4f} deg⁻¹)",
        explanation="Downwash induced along the span reduces the effective angle of attack seen by every section, reducing the 3D wing lift slope below the 2D airfoil slope a0."
    )

    if inp["dimensional"]:
        b, rho, V = inp["b"], inp["rho"], inp["V"]
        S = b * b / AR
        q = 0.5 * rho * V * V
        r.group("Dimensional", f"b = {b:g} m, V = {V:g} m/s")
        r.out("Wing area", S, "m\u00b2", symbol="S")
        r.out("Mean chord", S / b, "m", symbol="c\u0304")
        r.out("Root chord", 2 * S / (b * (1 + taper)), "m", symbol="c_r")
        r.out("Tip chord", 2 * S * taper / (b * (1 + taper)), "m", symbol="c_t")
        r.out("Dynamic pressure", q, "Pa", symbol="q")
        r.out("Lift", CL * q * S, "N", symbol="L")
        r.out("Induced drag", CDi * q * S, "N", symbol="D_i")

    ell = [math.sqrt(max(0.0, 1 - v ** 2)) for v in yy]
    ell_scale = float(np.max(gamma)) if np.max(gamma) > 0 else 1.0
    r.plot(**P.chart(
        [{"x": list(yy), "y": list(gamma / ell_scale), "label": "computed circulation"},
         {"x": list(yy), "y": ell, "label": "elliptic (reference)", "style": "--",
          "color": P.MUTED}],
        xlabel="Spanwise station  y/(b/2)", ylabel="\u0393 / \u0393\u2098\u2090\u2093",
        title="Spanwise circulation distribution", xlim=(-1, 1),
        caption=f"Solved from the monoplane equation with {N} odd Fourier terms. "
                f"The closer to elliptic, the closer e is to 1 (here e = {e:.4f})."))

    r.plot(**P.chart(
        [{"x": list(yy), "y": list(cl_local), "label": "local c_l"},
         {"x": list(yy), "y": [CL] * len(yy), "label": "wing C_L", "style": "--",
          "color": P.MUTED}],
        xlabel="Spanwise station  y/(b/2)", ylabel="Local lift coefficient  c_l",
        title="Section lift coefficient across the span", xlim=(-1, 1),
        caption="A highly tapered wing loads its tips harder relative to the root, "
                "which is what drives tip stall."))
    return r


# ---------------------------------------------------------------------------
# 6. Drag polar
# ---------------------------------------------------------------------------


def _drag_polar(inp):
    CD0, AR, e = inp["CD0"], inp["AR"], inp["e"]
    k = 1.0 / (math.pi * AR * e)
    CL_md = math.sqrt(CD0 / k)
    LD_max = 1.0 / (2 * math.sqrt(CD0 * k))
    CL = inp["CL"]
    CD = CD0 + k * CL ** 2

    r = Result()
    r.group("Polar", f"C_D = {CD0:g} + {k:.6g}\u00b7C_L\u00b2")
    r.headline("Drag coefficient at your C_L", CD, symbol="C_D")
    r.out("Lift-to-drag ratio", CL / CD if CD else float("inf"), symbol="L/D")
    r.out("Induced drag factor", k, symbol="k = 1/(\u03c0\u00b7AR\u00b7e)")
    r.out("Induced drag coefficient", k * CL ** 2, symbol="C_Di")
    r.out("Share of drag that is induced", 100 * k * CL ** 2 / CD, "%")

    r.group("Optimum points")
    r.headline("Maximum lift-to-drag ratio", LD_max, symbol="(L/D)\u2098\u2090\u2093")
    r.out("C_L for maximum L/D", CL_md, symbol="C_L,md",
          note="minimum drag: induced drag equals parasite drag")
    r.out("C_D at maximum L/D", 2 * CD0)
    r.out("C_L for maximum C_L^(3/2)/C_D", math.sqrt(3 * CD0 / k),
          note="minimum power required \u2014 best endurance for a propeller aircraft")
    r.out("Maximum C_L^(3/2)/C_D",
          (3 * CD0 / k) ** 0.75 / (4 * CD0), symbol="(C_L^1.5/C_D)\u2098\u2090\u2093")
    r.out("C_L for maximum C_L^(1/2)/C_D", math.sqrt(CD0 / (3 * k)),
          note="best range for a propeller aircraft at constant altitude")

    if inp["dimensional"]:
        W, S, rho = inp["W"], inp["S"], inp["rho"]
        V_md = math.sqrt(2 * W / (rho * S * CL_md))
        r.group("Speeds", f"W = {W:g} N, S = {S:g} m\u00b2")
        r.out("Wing loading", W / S, "N/m\u00b2", symbol="W/S")
        r.out("Speed for maximum L/D", V_md, "m/s", symbol="V_md")
        r.out("Minimum drag", W / LD_max, "N", symbol="D_min")
        r.out("Speed for minimum power", V_md / 3 ** 0.25, "m/s", symbol="V_mp")

    r.step(
        title="Induced Drag Factor (k)",
        formula=r"k = \frac{1}{\pi \cdot AR \cdot e}",
        substitution=rf"k = \frac{{1}}{{\pi \times {AR:g} \times {e:g}}} = \frac{{1}}{{{math.pi * AR * e:.4f}}}",
        result=f"{k:.6f}",
        explanation="The induced drag factor represents the drag penalty due to downwash produced by the wingtip trailing vortex system."
    )
    r.step(
        title="Induced & Total Drag Coefficients",
        formula=r"C_{Di} = k C_L^2, \quad C_D = C_{D0} + C_{Di}",
        substitution=rf"C_{{Di}} = {k:.6f} \times ({CL:g})^2 = {k * CL ** 2:.5f}, \quad C_D = {CD0:g} + {k * CL ** 2:.5f}",
        result=f"C_{{Di}} = {k * CL ** 2:.5f}, \ C_D = {CD:.5f}",
        explanation=f"At C_L = {CL:g}, induced drag accounts for {100 * k * CL ** 2 / CD:.1f}% of the total aerodynamic drag, with parasite drag C_D0 accounting for the remainder."
    )
    r.step(
        title="Lift-to-Drag Ratio (L/D)",
        formula=r"\frac{L}{D} = \frac{C_L}{C_D}",
        substitution=rf"\frac{{L}}{{D}} = \frac{{{CL:g}}}{{{CD:.5f}}}",
        result=f"{CL / CD:.2f}",
        explanation="Aerodynamic efficiency is quantified by L/D, which directly dictates cruise range and gliding angle (glide slope = 1 / (L/D))."
    )
    r.step(
        title="Maximum Lift-to-Drag Condition (Minimum Drag)",
        formula=r"C_{L,md} = \sqrt{\frac{C_{D0}}{k}}, \quad (L/D)_{\max} = \frac{1}{2\sqrt{C_{D0} \cdot k}}",
        substitution=rf"C_{{L,md}} = \sqrt{{\frac{{{CD0:g}}}{{{k:.6f}}}}} = {CL_md:.4f}, \quad (L/D)_{{\max}} = \frac{{1}}{{2\sqrt{{{CD0:g} \times {k:.6f}}}}}",
        result=f"C_{{L,md}} = {CL_md:.4f}, \ (L/D)_{{\max}} = {LD_max:.2f}",
        explanation="Maximum aerodynamic efficiency occurs when induced drag equals parasite drag (CDi = CD0), giving CD = 2·CD0."
    )
    if inp["dimensional"]:
        r.step(
            title="Minimum Drag Airspeed",
            formula=r"V_{md} = \sqrt{\frac{2 W}{\rho S C_{L,md}}}",
            substitution=rf"V_{{md}} = \sqrt{{\frac{{2 \times {W:g}}}{{{rho:g} \times {S:g} \times {CL_md:.4f}}}}}",
            result=f"{V_md:.2f} m/s",
            explanation=f"Airspeed for minimum total drag in steady level flight at weight W = {W:g} N and density ρ = {rho:g} kg/m³."
        )

    cls = linspace(0.0, max(2.0, CL * 1.3), 300)
    r.plot(**P.chart(
        [{"x": [CD0 + k * c ** 2 for c in cls], "y": cls, "label": "drag polar"},
         {"x": [CD0 for _ in cls], "y": cls, "label": "parasite only", "style": ":",
          "color": P.MUTED}],
        xlabel="Drag coefficient  C_D", ylabel="Lift coefficient  C_L",
        title="Drag polar",
        points=[{"x": CD, "y": CL, "label": "your point"},
                {"x": 2 * CD0, "y": CL_md, "label": "max L/D", "color": "#0E7C6B"}],
        caption="The tangent from the origin touches the polar at maximum L/D."))
    r.plot(**P.chart(
        [{"x": cls, "y": [c / (CD0 + k * c ** 2) for c in cls], "label": "L/D"},
         {"x": cls, "y": [c ** 1.5 / (CD0 + k * c ** 2) for c in cls],
          "label": "C_L^1.5/C_D", "color": P.SERIES[1]}],
        xlabel="Lift coefficient  C_L", ylabel="Efficiency parameter",
        title="Range and endurance parameters",
        points=[{"x": CL, "y": CL / CD}],
        caption="Different missions optimise different parameters, so the best "
                "cruise C_L is not the same for a jet and a propeller aircraft."))
    return r


# ---------------------------------------------------------------------------
# 7. Flat plate boundary layer
# ---------------------------------------------------------------------------


def _boundary_layer(inp):
    rho, mu, V, L = inp["rho"], inp["mu"], inp["V"], inp["L"]
    Re_L = rho * V * L / mu
    Re_tr = inp["Re_tr"]

    lam = Re_L < Re_tr
    r = Result()
    r.group("Plate", f"L = {L:g} m, V = {V:g} m/s")
    r.headline("Reynolds number at the trailing edge", Re_L, symbol="Re_L")
    r.out("State at the trailing edge", "laminar" if lam else "turbulent")
    if not lam:
        r.out("Transition location", Re_tr * mu / (rho * V), "m", symbol="x_tr")

    r.group("Laminar (Blasius) at x = L")
    d_lam = 5.0 * L / math.sqrt(Re_L)
    r.out("Boundary layer thickness", d_lam, "m", symbol="\u03b4",
          note="\u03b4/x = 5.0/\u221aRe_x")
    r.out("Displacement thickness", 1.7208 * L / math.sqrt(Re_L), "m", symbol="\u03b4*")
    r.out("Momentum thickness", 0.664 * L / math.sqrt(Re_L), "m", symbol="\u03b8")
    r.out("Shape factor", 2.59, symbol="H")
    r.out("Local skin friction coefficient", 0.664 / math.sqrt(Re_L), symbol="c_f")
    r.out("Average skin friction coefficient", 1.328 / math.sqrt(Re_L), symbol="C_F")

    r.group("Turbulent (1/7 power law) at x = L")
    d_turb = 0.37 * L / Re_L ** 0.2
    r.out("Boundary layer thickness", d_turb, "m", symbol="\u03b4",
          note="\u03b4/x = 0.37/Re_x^0.2")
    r.out("Displacement thickness", d_turb / 8.0, "m", symbol="\u03b4*")
    r.out("Momentum thickness", 7.0 * d_turb / 72.0, "m", symbol="\u03b8")
    r.out("Shape factor", 1.29, symbol="H")
    r.out("Local skin friction coefficient", 0.0592 / Re_L ** 0.2, symbol="c_f")
    r.out("Average skin friction coefficient", 0.074 / Re_L ** 0.2, symbol="C_F")

    CF = 1.328 / math.sqrt(Re_L) if lam else 0.074 / Re_L ** 0.2
    q = 0.5 * rho * V * V
    r.group("Drag", "One side of the plate, per metre of span")
    r.out("Average skin friction coefficient used", CF, symbol="C_F")
    r.out("Skin friction drag", CF * q * L, "N/m", symbol="D_f")
    r.out("Wall shear stress at x = L",
          (0.664 / math.sqrt(Re_L) if lam else 0.0592 / Re_L ** 0.2) * q, "Pa",
          symbol="\u03c4_w")

    r.step(
        title="Trailing Edge Reynolds Number",
        formula=r"Re_L = \frac{\rho V L}{\mu}",
        substitution=rf"Re_L = \frac{{{rho:g} \times {V:g} \times {L:g}}}{{{mu:g}}}",
        result=f"{Re_L:.3e}",
        explanation=f"Determines the flow regime at the trailing edge. Transition threshold is Re_tr = {Re_tr:g}; flow is {'laminar' if lam else 'turbulent'}."
    )
    if lam:
        r.step(
            title="Blasius Laminar Boundary Layer Thickness",
            formula=r"\delta(L) = \frac{5.0 L}{\sqrt{Re_L}}, \quad \delta^*(L) = \frac{1.72 L}{\sqrt{Re_L}}, \quad \theta(L) = \frac{0.664 L}{\sqrt{Re_L}}",
            substitution=rf"\delta = \frac{{5.0 \times {L:g}}}{{\sqrt{{{Re_L:.3e}}}}} = {d_lam:.4e}\text{{ m}}",
            result=f"δ = {d_lam * 1000:.2f} mm",
            explanation="Exact similarity solution of the Prandtl boundary layer equations for a laminar flat plate (Blasius 1908)."
        )
        r.step(
            title="Laminar Skin Friction Drag",
            formula=r"C_F = \frac{1.328}{\sqrt{Re_L}}, \quad D_f = C_F \left(\frac{1}{2}\rho V^2\right) L",
            substitution=rf"C_F = \frac{{1.328}}{{\sqrt{{{Re_L:.3e}}}}} = {CF:.5f}, \quad D_f = {CF:.5f} \times ({q:.1f}\text{{ Pa}}) \times {L:g}\text{{ m}}",
            result=f"{CF * q * L:.2f} N/m",
            explanation="Integrated total shear stress per unit span on one side of the plate."
        )
    else:
        r.step(
            title="Turbulent Boundary Layer (1/7 Power Law)",
            formula=r"\delta(L) = \frac{0.37 L}{Re_L^{0.2}}, \quad \delta^* = \frac{\delta}{8}, \quad \theta = \frac{7\delta}{72}",
            substitution=rf"\delta = \frac{{0.37 \times {L:g}}}{{({Re_L:.3e})^{{0.2}}}} = {d_turb:.4e}\text{{ m}}",
            result=f"δ = {d_turb * 1000:.2f} mm",
            explanation="Prandtl 1/7th power-law velocity profile approximation for high Reynolds number turbulent boundary layers."
        )
        r.step(
            title="Turbulent Skin Friction Drag",
            formula=r"C_F = \frac{0.074}{Re_L^{0.2}}, \quad D_f = C_F \left(\frac{1}{2}\rho V^2\right) L",
            substitution=rf"C_F = \frac{{0.074}}{{({Re_L:.3e})^{{0.2}}}} = {CF:.5f}, \quad D_f = {CF:.5f} \times ({q:.1f}\text{{ Pa}}) \times {L:g}\text{{ m}}",
            result=f"{CF * q * L:.2f} N/m",
            explanation="Turbulent skin friction is significantly higher than laminar due to momentum exchange by turbulent eddies near the wall."
        )

    xs = linspace(L * 0.005, L, 300)
    r.plot(**P.chart(
        [{"x": xs, "y": [5.0 * x / math.sqrt(rho * V * x / mu) * 1000 for x in xs],
          "label": "laminar (Blasius)"},
         {"x": xs, "y": [0.37 * x / (rho * V * x / mu) ** 0.2 * 1000 for x in xs],
          "label": "turbulent (1/7 power)", "color": P.SERIES[1]}],
        xlabel="Distance from leading edge  x  [m]",
        ylabel="Boundary layer thickness  \u03b4  [mm]",
        title="Boundary layer growth",
        vlines=[{"value": Re_tr * mu / (rho * V), "label": "transition",
                 "color": "#B3242B"}] if not lam else None,
        caption="A turbulent layer is thicker and produces several times the "
                "skin friction, but resists separation far better."))

    eta = linspace(0, 8, 200)
    blasius = [_blasius_u(e) for e in eta]
    r.plot(**P.chart(
        [{"x": blasius, "y": eta, "label": "Blasius (laminar)"},
         {"x": [min(1.0, (e / 5.0) ** (1 / 7)) for e in eta], "y": eta,
          "label": "1/7 power law (turbulent)", "color": P.SERIES[1]}],
        xlabel="u / U\u221e", ylabel="\u03b7 = y\u221a(U\u221e/\u03bdx)",
        title="Velocity profiles", ylim=(0, 8),
        caption="The turbulent profile is much fuller near the wall, which is why "
                "its wall shear \u2014 and therefore drag \u2014 is higher."))
    return r


_BLASIUS_TABLE = [
    (0.0, 0.0), (0.4, 0.13277), (0.8, 0.26471), (1.2, 0.39378), (1.6, 0.51676),
    (2.0, 0.62977), (2.4, 0.72899), (2.8, 0.81152), (3.2, 0.87609), (3.6, 0.92333),
    (4.0, 0.95552), (4.4, 0.97587), (4.8, 0.98779), (5.2, 0.99425), (5.6, 0.99748),
    (6.0, 0.99898), (6.4, 0.99961), (7.0, 0.99992), (8.0, 1.0),
]


def _blasius_u(eta):
    if eta >= 8:
        return 1.0
    for i in range(len(_BLASIUS_TABLE) - 1):
        e0, u0 = _BLASIUS_TABLE[i]
        e1, u1 = _BLASIUS_TABLE[i + 1]
        if e0 <= eta <= e1:
            return u0 + (u1 - u0) * (eta - e0) / (e1 - e0)
    return 1.0


# ---------------------------------------------------------------------------
# 8. Compressibility corrections and critical Mach number
# ---------------------------------------------------------------------------


def _compressibility(inp):
    cp0, M = inp["cp0"], inp["M"]
    g = GAMMA_AIR
    if M <= 0 or M >= 1:
        raise CalculationError("These corrections apply to subsonic flow, 0 < M < 1.")
    beta = math.sqrt(1 - M * M)

    pg = cp0 / beta
    kt = cp0 / (beta + (M * M / (1 + beta)) * cp0 / 2)
    lt = cp0 / (beta + M * M * (1 + (g - 1) / 2 * M * M) / (2 * beta) * cp0)

    r = Result()
    r.group("Corrected pressure coefficient", f"C_p0 = {cp0:g} at M = {M:g}")
    r.headline("Prandtl-Glauert", pg, symbol="C_p,PG")
    r.out("Karman-Tsien", kt, symbol="C_p,KT",
          note="usually the most accurate of the three")
    r.out("Laitone", lt, symbol="C_p,L")
    r.out("Prandtl-Glauert factor", 1 / beta, symbol="1/\u03b2")
    r.out("Compressible lift-curve slope", 2 * math.pi / beta, "per rad")

    cp_crit = _cp_critical(M, g)
    r.out("Critical pressure coefficient at this M", cp_crit, symbol="C_p,cr",
          note="the C_p at which the local flow first reaches M = 1")

    if inp["find_mcrit"]:
        try:
            Mcr = solve(lambda m: cp0 / math.sqrt(1 - m * m) - _cp_critical(m, g),
                        0.05, 0.999, what="critical Mach number")
            r.group("Critical Mach number")
            r.headline("Critical Mach number", Mcr, symbol="M_cr")
            r.out("Corrected C_p at M_cr", cp0 / math.sqrt(1 - Mcr ** 2))
            r.out("Drag-divergence Mach number (Korn estimate)", Mcr + 0.08, symbol="M_dd",
                  note="rule of thumb: M_dd \u2248 M_cr + 0.06 to 0.10")
        except CalculationError:
            r.note("No critical Mach number exists for this C_p0 below M = 1 — "
                   "the peak suction is too weak ever to reach sonic conditions.")

    ms = linspace(0.05, 0.95, 300)
    r.plot(**P.chart(
        [{"x": ms, "y": [cp0 / math.sqrt(1 - m * m) for m in ms],
          "label": "Prandtl-Glauert"},
         {"x": ms, "y": [cp0 / (math.sqrt(1 - m * m) + (m * m / (1 + math.sqrt(1 - m * m))) * cp0 / 2)
                         for m in ms], "label": "Karman-Tsien"},
         {"x": ms, "y": [_cp_critical(m, g) for m in ms], "label": "C_p,cr",
          "color": "#B3242B", "style": "--"}],
        xlabel="Free-stream Mach number  M\u221e", ylabel="Pressure coefficient  C_p",
        title="Critical Mach number construction", ylim=(min(-3, cp0 * 3), 0.2),
        points=[{"x": M, "y": pg, "label": "your condition"}],
        caption="Where the corrected C_p curve crosses the C_p,cr curve, the flow "
                "first goes sonic somewhere on the surface \u2014 that intersection is M_cr."))
    return r


def _cp_critical(M, g):
    return 2 / (g * M * M) * (((2 + (g - 1) * M * M) / (g + 1)) ** (g / (g - 1)) - 1)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

CALCULATORS = [
    {
        "id": "standard-atmosphere",
        "name": "Standard atmosphere",
        "category": CATEGORY,
        "summary": "Full U.S. Standard Atmosphere 1976 properties from sea level to 86 km.",
        "description": "Implements all seven layers of the 1976 model, not just the "
                       "troposphere, with an optional ISA temperature offset.",
        "tags": ["ISA", "atmosphere", "density", "altitude", "1976"],
        "inputs": [
            choice("mode", "Specify by", [("altitude", "Altitude"),
                                          ("pressure", "Pressure")], "altitude",
                   section="Flight condition"),
            num("altitude", "Altitude", 11000.0, minimum=-5000, maximum=282000,
                section="Flight condition", show_if={"key": "mode", "in": ["altitude"]}),
            choice("alt_unit", "Altitude unit", [("m", "metres"), ("ft", "feet")], "m",
                   section="Flight condition", show_if={"key": "mode", "in": ["altitude"]}),
            num("pressure", "Pressure", 22632.0, "Pa", minimum=0.3,
                section="Flight condition", show_if={"key": "mode", "in": ["pressure"]}),
            num("dT", "Temperature offset from ISA", 0.0, "K", minimum=-60, maximum=60,
                section="Flight condition"),
            toggle("with_speed", "Add flow quantities for a given speed", False,
                   section="Optional speed"),
            num("V", "Speed", 250.0, section="Optional speed",
                show_if={"key": "with_speed", "in": [True]}),
            choice("v_unit", "Speed unit", [("m/s", "m/s"), ("kt", "knots")], "m/s",
                   section="Optional speed", show_if={"key": "with_speed", "in": [True]}),
            num("L_ref", "Reference length for Reynolds number", 1.0, "m", minimum=0.0,
                section="Optional speed", show_if={"key": "with_speed", "in": [True]}),
        ],
        "compute": _standard_atmosphere,
        "references": ["U.S. Standard Atmosphere, 1976 (NOAA/NASA/USAF)"],
    },
    {
        "id": "airspeed-conversion",
        "name": "Airspeed conversions",
        "category": CATEGORY,
        "summary": "Convert between TAS, EAS, CAS and Mach with the compressible relations.",
        "description": "Uses the full compressible pitot relations, including the Rayleigh "
                       "supersonic form, rather than the incompressible √σ shortcut.",
        "tags": ["TAS", "EAS", "CAS", "Mach", "pitot", "impact pressure"],
        "inputs": [
            choice("known", "Known speed", [("mach", "Mach number"),
                                            ("tas", "True airspeed"),
                                            ("eas", "Equivalent airspeed"),
                                            ("cas", "Calibrated airspeed")], "tas",
                   section="Speed"),
            num("value", "Value", 250.0, minimum=0.0, section="Speed"),
            choice("v_unit", "Unit", [("m/s", "m/s"), ("kt", "knots")], "m/s",
                   section="Speed", show_if={"key": "known",
                                             "in": ["tas", "eas", "cas"]}),
        ] + _alt_fields(8000.0),
        "compute": _airspeed,
    },
    {
        "id": "reynolds-similarity",
        "name": "Reynolds number and similarity",
        "category": CATEGORY,
        "summary": "Reynolds, Mach and Knudsen numbers, plus wind-tunnel scaling.",
        "tags": ["Reynolds", "similarity", "scaling", "wind tunnel", "Knudsen"],
        "inputs": [
            choice("source", "Flow properties from",
                   [("atmosphere", "Standard atmosphere"), ("custom", "Custom p and T")],
                   "atmosphere", section="Conditions"),
            num("altitude", "Altitude", 0.0, minimum=-5000, maximum=86000,
                section="Conditions", show_if={"key": "source", "in": ["atmosphere"]}),
            choice("alt_unit", "Altitude unit", [("m", "metres"), ("ft", "feet")], "m",
                   section="Conditions", show_if={"key": "source", "in": ["atmosphere"]}),
            num("dT", "Temperature offset from ISA", 0.0, "K", minimum=-60, maximum=60,
                section="Conditions", show_if={"key": "source", "in": ["atmosphere"]}),
            num("p", "Static pressure", 101325.0, "Pa", minimum=1e-6,
                section="Conditions", show_if={"key": "source", "in": ["custom"]}),
            num("T", "Static temperature", 288.15, "K", minimum=1.0,
                section="Conditions", show_if={"key": "source", "in": ["custom"]}),
            num("V", "Velocity", 50.0, "m/s", minimum=0.0, section="Geometry"),
            num("L", "Reference length", 1.0, "m", minimum=1e-12, section="Geometry"),
            toggle("scale", "Compare with a scale model", False, section="Model"),
            num("L_model", "Model reference length", 0.2, "m", minimum=1e-12,
                section="Model", show_if={"key": "scale", "in": [True]}),
        ],
        "compute": _similarity,
    },
    {
        "id": "thin-airfoil",
        "name": "NACA 4-digit airfoil (thin airfoil theory)",
        "category": CATEGORY,
        "summary": "Section geometry, zero-lift angle, lift and moment coefficients.",
        "description": "Builds the four-digit section from its definition and integrates "
                       "the camber slope numerically for the exact thin-airfoil results.",
        "tags": ["NACA", "airfoil", "camber", "thin airfoil", "aerodynamic centre"],
        "inputs": [
            integer("code", "NACA designation", 2412, minimum=1, maximum=9999,
                    section="Section", help="Four digits, e.g. 2412, 0012, 4415."),
            num("alpha", "Angle of attack \u03b1", 5.0, "\u00b0", minimum=-30, maximum=30,
                section="Condition"),
            toggle("with_compressibility", "Apply a Prandtl-Glauert correction", False,
                   section="Condition"),
            num("M", "Mach number", 0.5, minimum=0.0, maximum=0.99, section="Condition",
                show_if={"key": "with_compressibility", "in": [True]}),
        ],
        "compute": _thin_airfoil,
    },
    {
        "id": "lifting-line",
        "name": "Finite wing (Prandtl lifting line)",
        "category": CATEGORY,
        "summary": "Solves the monoplane equation for lift, induced drag and span efficiency.",
        "description": "A real lifting-line solution with 40 odd Fourier terms — not the "
                       "elliptic approximation — so taper and twist change the answer.",
        "tags": ["lifting line", "induced drag", "Oswald", "span efficiency", "taper"],
        "inputs": [
            num("AR", "Aspect ratio", 8.0, minimum=0.5, maximum=50, section="Planform"),
            num("taper", "Taper ratio \u03bb = c_t/c_r", 0.6, minimum=0.01, maximum=1.0,
                section="Planform"),
            num("twist", "Geometric washout at the tip", 0.0, "\u00b0",
                minimum=-15, maximum=15, section="Planform",
                help="Negative reduces tip incidence."),
            num("alpha", "Root angle of attack \u03b1", 5.0, "\u00b0", minimum=-20, maximum=25,
                section="Condition"),
            num("alpha_L0", "Section zero-lift angle \u03b1_L0", -2.0, "\u00b0",
                minimum=-15, maximum=10, section="Condition"),
            num("a0", "Section lift-curve slope a\u2080", 6.283185, "per rad",
                minimum=1.0, maximum=8.0, section="Condition"),
            toggle("dimensional", "Compute forces", False, section="Dimensional"),
            num("b", "Span", 10.0, "m", minimum=1e-6, section="Dimensional",
                show_if={"key": "dimensional", "in": [True]}),
            num("V", "Airspeed", 50.0, "m/s", minimum=0.0, section="Dimensional",
                show_if={"key": "dimensional", "in": [True]}),
            num("rho", "Density", 1.225, "kg/m\u00b3", minimum=1e-9,
                section="Dimensional", show_if={"key": "dimensional", "in": [True]}),
        ],
        "compute": _lifting_line,
    },
    {
        "id": "drag-polar",
        "name": "Drag polar and L/D",
        "category": CATEGORY,
        "summary": "Parabolic polar, maximum L/D, and the best range and endurance points.",
        "tags": ["drag polar", "L/D", "Oswald", "range", "endurance"],
        "inputs": [
            num("CD0", "Zero-lift drag coefficient C_D0", 0.02, minimum=1e-6,
                section="Polar"),
            num("AR", "Aspect ratio", 8.0, minimum=0.5, maximum=50, section="Polar"),
            num("e", "Oswald efficiency factor", 0.8, minimum=0.1, maximum=1.0,
                section="Polar"),
            num("CL", "Operating lift coefficient C_L", 0.5, minimum=0.0, maximum=4.0,
                section="Operating point"),
            toggle("dimensional", "Compute speeds and forces", False, section="Aircraft"),
            num("W", "Weight", 50000.0, "N", minimum=1.0, section="Aircraft",
                show_if={"key": "dimensional", "in": [True]}),
            num("S", "Wing area", 30.0, "m\u00b2", minimum=1e-6, section="Aircraft",
                show_if={"key": "dimensional", "in": [True]}),
            num("rho", "Density", 1.225, "kg/m\u00b3", minimum=1e-9, section="Aircraft",
                show_if={"key": "dimensional", "in": [True]}),
        ],
        "compute": _drag_polar,
    },
    {
        "id": "boundary-layer",
        "name": "Flat plate boundary layer",
        "category": CATEGORY,
        "summary": "Blasius and turbulent thicknesses, skin friction and profiles.",
        "tags": ["boundary layer", "Blasius", "skin friction", "transition", "displacement"],
        "inputs": [
            num("rho", "Density", 1.225, "kg/m\u00b3", minimum=1e-9, section="Fluid"),
            num("mu", "Dynamic viscosity", 1.7894e-5, "Pa\u00b7s", minimum=1e-12,
                section="Fluid"),
            num("V", "Free-stream velocity", 30.0, "m/s", minimum=1e-9, section="Flow"),
            num("L", "Plate length", 1.0, "m", minimum=1e-9, section="Flow"),
            num("Re_tr", "Transition Reynolds number", 500000.0, minimum=1000.0,
                section="Flow"),
        ],
        "compute": _boundary_layer,
    },
    {
        "id": "compressibility-correction",
        "name": "Compressibility corrections and M_crit",
        "category": CATEGORY,
        "summary": "Prandtl-Glauert, Kármán-Tsien and Laitone rules, plus critical Mach number.",
        "tags": ["Prandtl-Glauert", "Karman-Tsien", "critical Mach", "drag divergence"],
        "inputs": [
            num("cp0", "Incompressible peak pressure coefficient C_p0", -0.6,
                maximum=0.0, section="Section"),
            num("M", "Free-stream Mach number", 0.6, minimum=0.01, maximum=0.99,
                section="Condition"),
            toggle("find_mcrit", "Solve for the critical Mach number", True,
                   section="Condition"),
        ],
        "compute": _compressibility,
    },
]
