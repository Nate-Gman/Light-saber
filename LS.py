#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 LS.py -- LIGHTSABER ENGINEERING DIGITAL TWIN (grounded, real-science build)
================================================================================

A standalone, single-file, interactive 3D model + real physics study of the
BUILDABLE "lightsaber" design identified in Projectgoal.md: not the fictional
indefinite solid-light blade (which the physics rules out -- see --feasibility),
but the grounded 2025-2030 prototype -- a fiber/diode-laser-driven ionized
plasma channel, enhanced by a real room-temperature exciton-polariton photonic
crystal microcavity, powered by a Li-ion energy bank in the hilt. A
chemical photon engine occupies the engine bay: a combustion-heated blackbody
emitter drives an explicitly FRONTIER tagged pumped-gain/conversion stage
(a passive blackbody cannot usefully feed a narrow high-finesse cavity), the
coherent output charges a folded delay-line cavity, and a fast photonic
shutter cavity-dumps it -- the same real mechanism as a Q-switched laser. The
optional minuscule p-B11 fusion reactor is retained only as an ASSUMED
supplemental-power what-if, never as a buildable baseline component.

Every mechanical part is built AT TRUE SCALE (millimetres, SI units) from the
DIMS/PHYS spec below -- nothing is shrunk to a token "1/45 scale" miniature.
Where a real part is genuinely sub-millimetre (the WS2/CsPbBr3 microplate, the
photonic-crystal air-hole lattice, the DBR mirror stack), true-scale geometry
would be invisible on screen, so a dedicated MICROCAVITY SHOWCASE view builds
the SAME structure at a fixed, displayed zoom factor (2000x: 1 mm on screen =
500 nm real) -- high enough resolution to resolve individual lattice holes,
with the zoom factor always printed on screen so nothing is misrepresented.

Physics is real and computed live, not hard-coded flavor text: photon energy,
Gaussian-beam focal intensity vs. air-breakdown threshold, blackbody radiative
loss from the glowing channel, multi-layer (graphene / aerogel / Ti-HfC)
conduction thermal drop, supercapacitor runtime, BEC critical density for the
(aspirational, NOT built) polariton "solid beam", and real cavity-QED buildup
math (finesse, photon lifetime, cavity-dump peak power) for the external
chemical photon pod. Every number the model produces is followed to its
honest conclusion, including the ones that show a subsystem is NOT feasible
at this size/power -- that is the point of building this as a real
engineering tool rather than a prop description.

Dependencies: numpy, pygame (interactive viewer). matplotlib is imported
lazily only by --report (legacy static charts) so the viewer stays light.

--------------------------------------------------------------------------------
RUN
--------------------------------------------------------------------------------
    python3 LS.py                  # interactive 3D viewer (default)
    python3 LS.py --selftest       # headless build + physics + render sanity
    python3 LS.py --stress         # deterministic 75k-check physics invariant sweep
    python3 LS.py --feasibility    # full honest physics/feasibility report
    python3 LS.py --buffer         # PhC buffer->stop->bind->piston: the exact shape that
                                   #   stops light, holds it, and is pushed out by more light
    python3 LS.py --cut [TEMP_K]   # material cut-test table (real ablation math)
    python3 LS.py --engineer       # failure->workaround scorecard for a REAL plasma-arc saber
    python3 LS.py --blaster        # 'PEWDIEPIE' p-B11 photon-bolt pistol: budget + damage + walls
    python3 LS.py --system         # 'solve every barrier' system: workarounds + honesty tags + optimiser
    python3 LS.py --hilt-classes   # the 13-class weight ladder (0.4..2.8 lb caps), re-verified live
    python3 LS.py --hilt-class N   # interactive viewer with weight class N (1..13) as the hilt
    python3 LS.py --lifetime       # fuel regeneration + service-life report (closed reactant loop)
    python3 LS.py --glove          # the thermal glove: materials, pattern, seams, fabrication
    python3 LS.py --fabrication    # every hilt component: spec, dimensions, tolerances,
                                   #   assembly procedure + the buildable/frontier boundary
    python3 LS.py --report         # legacy matplotlib static charts
    python3 LS.py --export-obj     # write OBJ+MTL of the hilt (+ all 13 class hilts) to ./export/
    python3 LS.py --export-blueprint  # write the 3-sheet SVG blueprint set to ./export/
                                   #   (hilt side elevation + sections, blaster, glove)
    python3 LS.py --regression     # write the golden metric snapshot (export/regression_baseline.json)
    python3 LS.py --regression-check  # diff live metrics vs the baseline (exit 1 on drift)

--------------------------------------------------------------------------------
CONTROLS
--------------------------------------------------------------------------------
  1..7 .............. HILT / ENGINE BAY / PhC BUFFER (stop-light) / BINDING CUTAWAY /
                      CUT TEST / MICROCAVITY / BLASTER
  TAB / Shift-TAB ... cycle hilt MODELS: flagship + all 13 weight classes
                      (or the < MODEL / MODEL > buttons; the wide MODEL button
                      shows the loaded class and jumps to the hilt view)
  PGUP / PGDN ....... cycle the 7 engineering views (or < VIEW / VIEW >)
                      every keyboard action has a matching on-screen control:
                      VIEW/MODEL cyclers, FIRE BOLT, ZOOM +/-, ZERO page, QUIT
  mouse drag L ...... orbit          mouse drag R/M ..... pan
  wheel / +/- ....... zoom (around cursor)                R ... reset view
  E ................. toggle exploded view                X ... section cut
  L ................. toggle part labels                  P ... BLUEPRINT schematic overlay
  , / . ............. cycle CUT-TEST material             SPACE/B ... ignite/extinguish blade
  UP/DOWN ........... blade length 0.5-1.0 m               LEFT/RIGHT blade dia
  [ / ] ............. plasma temperature 5000-10000 K
  F ................. arm the internal Chem Photon Engine (pulsed seed flash)
  I ................. info overlay (what this is / is not) M ... math overlay (all proofs)
  Z ................. "how close to zero" derivation: how nearly stationary the
                      held light gets, and the floor where the question dissolves
  O ................. export OBJ                           ESC/Q ... quit

  Everything is also on the mouse-operable CONTROL PANEL (left): scene buttons,
  view toggles, blueprint, ignite/arm, material cycler, and blade sliders.
================================================================================
"""

import os
import sys
import math
import random
import argparse
import warnings

# Keep physics/numerical warnings visible (they are diagnostics, not noise);
# silence only third-party deprecation chatter around the optional viewer libs.
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=PendingDeprecationWarning)
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np  # hard dependency

try:  # optional accelerator; LS.py falls back to its own Thomas solver
    from scipy.sparse import diags as _sp_diags
    from scipy.sparse.linalg import factorized as _sp_factorized
except Exception:  # pragma: no cover - depends on the user's environment
    _sp_diags = None
    _sp_factorized = None

try:
    import pygame
except Exception:  # pragma: no cover - only if pygame missing
    pygame = None

# CODATA constants kept local so numpy + pygame remain the only runtime
# dependencies of the physics model / viewer; scipy stays a lazy --report import.
h = 6.62607015e-34                 # Planck constant, J s
hbar = 1.0545718176461565e-34      # reduced Planck constant, J s
c = 299792458.0                    # speed of light, m/s
KB = 1.380649e-23                  # Boltzmann constant, J/K
SIGMA_SB = 5.6703744191844314e-08  # Stefan-Boltzmann constant, W/(m^2 K^4)
ECHARGE = 1.602176634e-19          # elementary charge, C
MU0 = 1.25663706127e-06            # vacuum permeability, N/A^2


# =============================================================================
# SECTION 1 -- ENGINEERING SPECIFICATION (to scale, millimetres / SI)
# =============================================================================
#
# All geometry is TRUE SCALE. Two deliberate, documented exceptions:
#  1. The hand-held HILT (grip/head/pommel) is sized for a realistic handheld
#     prop (~320 mm long, ~32-34 mm diameter) per the "grounded" spec in
#     Projectgoal.md, NOT the aspirational "20 cm diameter" figure from the
#     internal-laser section (that figure describes a lab bench package, not
#     something a hand can close around -- see FUSION POD below for where
#     that mass/volume really goes).
#  2. The photonic-crystal microcavity chip is genuinely ~80 micrometres and
#     is built BOTH at true scale (in the hilt, where it is a few pixels) and
#     at a fixed, on-screen-labelled 2000x zoom in the MICROCAVITY SHOWCASE.

MM = 0.001   # millimetres -> metres
UM = 1e-6    # micrometres -> metres
NM = 1e-9    # nanometres  -> metres

SHOWCASE_ZOOM = 2000.0   # microcavity showcase: 1 mm on screen == 500 nm real

DIMS = {
    # --- Hand-held hilt shell: CFRP-PEEK40 hybrid composite ----------------
    # UPDATED by the hybridization sweep (hilt_hybrid_sim.py -- 28,800
    # candidate material stacks pulled live from the Insulatrix /
    # CeramicCement / RTP2.0 databases, every part priced at true scale).
    # The old 3.5 mm Ti-6Al-4V/HfC shell (rho 4500) weighed ~1.06 kg in bare
    # metal alone; the winning hybrid is a 2.0 mm CFRP-PEEK40 braided tube
    # (PEEK + 40% T700 carbon, rho 1430 -- 3.1x lighter, 400 MPa working
    # strength, T_max 533 K comfortably above its ~350 K cold-face duty).
    # Mass result: 1.30 kg = 2.87 lb total hilt, under the 3.0 lb spec, with
    # the grip skin at ~302 K (bare-hand safe, see hilt_mass_budget()).
    # 60 mm is still thicker than a typical one-hand tool grip (~30-40 mm) --
    # an honest ergonomic trade-off for a hilt that must also carry a
    # chemical engine's insulation, closer to a large baton grip than a pen.
    "grip_len_mm":        180.0,
    "grip_od_mm":          60.0,
    "grip_wall_mm":         2.0,
    "head_len_mm":         65.0,   # front housing: lens+PhC+laser+heatsink
    "head_od_mm":          64.0,
    "pommel_len_mm":       50.0,   # rear housing: electronics+supercap+button
    "pommel_od_mm":        60.0,

    # --- Emitter head internals (positions are Z from the very front tip) -
    "aperture_od_mm":      20.0,   # beam output window
    "aperture_z_mm":        2.0,
    "lens_d_mm":           10.0,   # collimating lens, f=5mm per spec
    "lens_thick_mm":        3.0,
    "lens_z_mm":             8.0,
    "phc_chip_w_mm":        2.0,   # PhC microcavity carrier chip (true scale)
    "phc_chip_d_mm":        2.0,
    "phc_chip_t_mm":        0.5,
    "phc_z_mm":             14.0,
    "laser_pkg_mm":        10.0,   # TO-3 / butterfly package footprint
    "laser_pkg_h_mm":       5.0,
    "laser_z_mm":           24.0,
    "tec_t_mm":              1.5,  # integrated thermoelectric cooler
    "heatsink_w_mm":       20.0,   # aluminium fin heatsink
    "heatsink_h_mm":       20.0,
    "heatsink_fins":          8,
    "heatsink_z_mm":         34.0,

    # --- Thermal management: the HYBRIDIZED layered stack, in -> out -------
    # GRIP stack (the winning "G1-flex" architecture from the sweep):
    # (1) polyimide aerogel primary liner -- flexible, TP-compatible
    #     (RTP2.0 "polyimide_aerogel": k 0.016, rho 130, survives flexing
    #     that would crack a fragile silica monolith -- the right choice
    #     for a hand-held grip that takes knocks).
    # (2) MLI reflective radiation barrier -- real spacecraft/cryogenic
    #     technique, modeled with the actual N-shield attenuation formula
    #     (see mli_effective_emissivity()), rendered as one representative
    #     band rather than 30 separate meshes.
    # (3) carbon aerogel outer layer -- IR-opaque, the lowest-k material in
    #     the whole database (k 0.014, rho 100); also the lightest.
    # (4) CFRP-PEEK40 structural shell (grip_wall_mm, see above).
    # (5) ceramic/silicone grip-pad texture (ergonomic surface, negligible
    #     thermal resistance -- not part of the conduction stack).
    # BAY stack (the winning "B1-gradient" architecture -- Insulatrix
    # gradient-spray order: refractory hot-face -> aerogel -> MLI -> carbon
    # aerogel cold-face; each layer sees less dT than the last):
    # (a) alumina_foam hot-face liner (T_max 1973 K -- the only layer that
    #     sees the ~975 K burn-end interior temperature),
    # (b) ceramic_fiber transition (T_max 1673 K, face reaches ~696 K),
    # (c) silica aerogel (face ~417 K vs its 923 K max -- protected by the
    #     refractory pair in front of it, exactly the synergy mechanism),
    # (d) MLI pack + (e) carbon aerogel cold-face + (f) CFRP shell.
    # The HfC crucible stays: it is the ONLY candidate whose melting point
    # (4173 K) clears the 3800 K combustor with real margin -- the sweep
    # correctly failed every ZrC (3700 K) and SiC (~3100 K) variant.
    "hfc_crucible_t_mm":     6.0,   # HfC liner/thermal-sink thickness around the combustor
    "graphene_layer_t_mm":   0.3,
    "aerogel_t_mm":          5.0,   # primary POLYIMIDE aerogel liner (G1-flex)
    "mli_layers":             30,   # foil-pair count (real N-shield formula)
    "mli_band_t_mm":         2.0,   # rendered thickness of the foil pack
    "outer_aerogel_t_mm":    4.0,   # CARBON aerogel outer layer (IR-opaque)
    "bay_alumina_foam_t_mm": 2.0,   # B1-gradient bay stack: hot-face liner
    "bay_ceramic_fiber_t_mm": 3.0,  #   refractory transition layer
    "bay_aerogel_t_mm":      5.0,   #   silica aerogel (protected mid-layer)
    "bay_mli_t_mm":          2.0,   #   MLI radiation barrier
    "bay_carbon_gel_t_mm":   2.0,   #   carbon aerogel cold-face layer
    "grip_pad_rings":           6,  # raised ceramic/silicone ergonomic rings
    "grip_pad_t_mm":         1.5,

    # --- Engine-bay heat rejection: heat pipes + hilt-mounted radiator -----
    "heat_pipe_d_mm":        3.0,
    "heat_pipe_count":         4,
    "radiator_fins":           16,   # wraps the engine bay exterior (doubled)
    "radiator_fin_len_mm":   20.0,   # radial fin protrusion (extended)

    # --- HEAT-DIRECTOR CONE: coned top that vectors heat up/forward --------
    # A reflective frustum shroud standing off the emitter face. It does two
    # real jobs, both computed in heat_cone_report(): (a) its polished inner
    # cone intercepts the backward + sideways fraction of the blade base's
    # radiant output and re-vectors it FORWARD along the blade axis, and (b)
    # its chimney geometry uses the buoyant stack effect to duct the plume of
    # hot air rising off the head/bay exterior out the front, away from the
    # hand. Base vents feed the chimney; 4 standoff struts hold it clear of
    # the head face so air can enter. HONEST MATERIAL NOTE: at the blade
    # base's flux levels a polymer wall would not survive even the 3% the
    # liner absorbs, so the cone is AlN ceramic -- it is allowed to run hot;
    # it is a heat component, not a hand surface.
    "cone_len_mm":           45.0,  # axial length of the director cone
    "cone_base_od_mm":       38.0,  # small base around the aperture (blade + 4 mm annulus)
    "cone_tip_od_mm":        68.0,  # flared forward reflector: ray-marched to throw heat forward
    "cone_wall_mm":           1.5,  # AlN ceramic frustum wall
    "cone_gap_mm":            3.0,  # standoff gap from the emitter face
    "cone_vents":             12,   # intake vents around the base ring
    "cone_vent_d_mm":         6.0,
    "cone_struts":             4,   # radial standoff struts
    "cone_strut_w_mm":        2.0,
    "cone_liner_t_mm":       0.05,  # aluminized inner liner thickness

    # --- THERMAL GLOVE: 4-ply fabric glove, real NFPA-1971 layup -----------
    # The glove is a WORN protective garment (rendered pulled over the grip,
    # which is where the hand actually is). Four plies, inside -> out:
    #   Nomex knit liner, PTFE moisture barrier, aerogel-felt insulating
    #   batt, aluminized PBI/para-aramid outer shell. Ratings computed in
    #   thermal_glove_report() -- TPP-style and ASTM F1060 contact.
    "glove_liner_t_mm":      0.8,   # Nomex/aramid knit comfort liner
    "glove_barrier_t_mm":    0.15,  # PTFE moisture barrier membrane
    "glove_aerogel_t_mm":    2.0,   # aerogel-felt insulating batt
    "glove_shell_t_mm":      0.4,   # aluminized PBI/para-aramid outer shell
    "glove_cuff_len_mm":    45.0,   # gauntlet cuff past the wrist

    # --- Rear grip / pommel internals --------------------------------------
    "electronics_l_mm":     18.0, "electronics_w_mm": 10.0, "electronics_t_mm": 2.0,
    "electronics_z_mm":     120.0,   # moved clear of the resized power pack
    "supercap_d_mm":         33.0, "supercap_len_mm": 96.0, "supercap_z_mm": 187.0,
    "button_d_mm":            8.0, "button_z_mm": 365.0,

    # --- Blade / plasma channel (external, formed on ignition) -------------
    "blade_len_m":            0.8,   # adjustable 0.5-1.0 m
    "blade_d_mm":            30.0,   # adjustable 20-50 mm
    "confine_rings":            4,   # magnetic confinement coil rings at base
    "confine_ring_gap_mm":    6.0,
    "confine_tube_d_mm":      3.0,

    # --- Internal Chemical Photon Engine (replaces the Orbitron fusion pod --
    # entirely: no nuclear component. Lives INSIDE the hilt, in a dedicated
    # engine bay between the grip and pommel -- not an external attachment.
    # A combustion-heated blackbody emitter continuously pumps a folded
    # high-finesse delay-line cavity with an inline slow-light photonic-
    # crystal segment; a fast photonic-crystal shutter cavity-dumps the
    # accumulated energy in a directional burst. Correct SI air-breakdown
    # units show that even the optimistic focal flash is sub-millimetre-scale, not enough
    # to re-ionize the full blade aperture.
    # Fitting a genuine engine (not just a token part) required lengthening
    # the hilt beyond the minimal 20-30 cm prop spec -- an honest SWaP
    # consequence, reported rather than hidden.) --------------------------
    "engine_bay_len_mm":     95.0,   # new hilt section housing the engine
    "engine_bay_od_mm":      70.0,   # bulged from the 60 mm grip for insulation + buffer volume
    "combustor_d_mm":        16.0,   # combustion / blackbody-emitter chamber
    "combustor_len_mm":      22.0,
    "cavity_coil_od_mm":     30.0,   # folded delay-line cavity envelope
    "cavity_turns":             5,
    "cavity_pitch_mm":        8.0,
    "cavity_tube_d_mm":       3.5,   # delay-line waveguide tube diameter
    "shutter_d_mm":          30.0,   # photonic-crystal shutter disc
    "shutter_grid":             8,   # NxN shutter-element grid shown
    "cartridges":               2,   # reactant micro-cartridges
    "cartridge_d_mm":        17.0,   # minimum-volume dense Al + liquid-O2-class charge packaging
    "cartridge_len_mm":      45.0,
    "cartridge_mass_g":      12.0,   # metal-powder/oxidizer charge per cartridge

    # --- Microcavity showcase (true sub-mm optics, shown at fixed zoom) ---
    "micro_plate_um":        80.0,   # WS2 / CsPbBr3 microplate, 80x80 um
    "micro_lattice_nm":     600.0,   # photonic-crystal lattice constant
    "micro_hole_nm":        300.0,   # PhC air-hole diameter
    "micro_dbr_pairs":          8,   # distributed Bragg reflector pairs
    "micro_dbr_layer_nm":   120.0,   # quarter-wave layer thickness (approx)
    "micro_patch_holes":       18,   # rendered lattice patch (NxN, see showcase)

    # --- PHOTONIC-CRYSTAL BUFFER: the EXACT SHAPE that stops the light ------
    # This is the geometry behind the "buffer -> slow -> stop -> bind -> push"
    # chain (SECTION 4b-1). It is a W1 line-defect waveguide in a suspended
    # slab, whose lattice constant is CHIRPED along z so that the local band
    # edge sweeps down onto the operating frequency: the light decelerates
    # continuously and reaches v_g -> 0 at a definite plane (the STOP LINE).
    # The taper LENGTH is not guessed -- optimize_phc_taper() derives it from
    # the two real limits that fight each other (adiabatic following vs.
    # disorder backscattering), and the value below is that computed optimum,
    # asserted against the solver in --selftest.
    "buf_slab_t_nm":         180.0,   # SOI/Si3N4 slab thickness (compact: thinner membrane)
    "buf_couple_len_um":       2.5,   # input mode taper (compact: shorter adiabatic coupling)
    "buf_uniform_len_um":      3.0,   # uniform "fast buffer" section, n_g ~ 5 (compact)
    "buf_mirror_len_um":       4.0,   # band-edge mirror BEYOND the stop line (the forward wall)
    "buf_gate_len_um":         2.0,   # EO release gate: defect channel (compact: faster switching)
    "buf_store_len_um":       60.0,   # EIT-doped storage cell (compact: 60um still gives OD~100)
    "buf_rows":                  3,   # hole rows drawn each side of the line defect
    "buf_render_periods":       36,   # taper periods DRAWN (of ~557 real -- see showcase note)
    "buf_eit_core_d_nm":     320.0,   # doped storage core (compact: tighter mode confinement)

    # --- Photon-bolt pistol geometry (the "Lumina Blaster", to scale) -------
    "bl_body_len_mm":      240.0,   # receiver/body length (a large pistol)
    "bl_body_od_mm":        44.0,
    "bl_barrel_len_mm":    100.0,   # reflective barrel (front)
    "bl_barrel_od_mm":      30.0,
    "bl_muzzle_od_mm":      34.0,   # adaptive-optics muzzle ring
    "bl_crystal_len_mm":    38.0,   # photonic-crystal densifier
    "bl_crystal_od_mm":     26.0,
    "bl_chamber_len_mm":    56.0,   # p-B11 DPF fusion chamber
    "bl_chamber_od_mm":     32.0,
    "bl_mag_len_mm":        70.0,   # fuel-pellet magazine (in the grip)
    "bl_grip_len_mm":      110.0,
    "bl_grip_od_mm":        30.0,
    "bl_grip_angle_deg":    105.0,  # grip rake
    "bl_bolt_disc_mm":      50.8,   # 2-inch photon-bolt disc
    "bl_bolt_cone_mm":      40.0,   # cone-nose length
}

PHYS = {
    "wavelength_nm":           800.0,   # AlGaAs diode, near-IR
    "laser_power_w":            10.0,   # CW max optical output
    "laser_power_formation_w":   5.4,
    "laser_power_sustain_w":     8.2,
    "laser_eta_wallplug":        0.50,  # electrical -> optical
    "beam_waist_um":             50.0,  # focused spot at the microcavity
    "m_eff_kg":                 9.1e-35,  # polariton effective mass (aspirational)
    "n_target_m3":              5.0e21,  # aspirational "solid beam" target density
    "T_beam_target_K":          1640.0,  # aspirational target temperature
    "plasma_temp_K":            7500.0,  # effective radiating glow-envelope temperature (distinct from 8000 K arc-core scaling input)
    "T_amb_K":                   300.0,
    "emissivity":                 0.80,  # legacy fallback
    "combustor_emissivity":       0.80,  # hot emitter/crucible surface scenario
    "blade_emissivity_upper":     0.80,  # conservative upper envelope; a thin arc is not a true blackbody
    "energy_bank_wh":             60.0,  # the Li-ion energy bank the 3-lb hilt can carry
                                          # (231 g @ 260 Wh/kg); not a supercapacitor
    "supercap_energy_wh":     60.0,  # legacy alias for energy_bank_wh in the photonic hilt
    "chem_chamber_temp_k":     3800.0,  # combustion/refractory emitter temp (real: >3000-5000K range)
    "chem_heat_of_combustion_j_kg": 16.4e6,  # per kg stoichiometric Al+O2 MIX (31 MJ/kg Al x 52.9 wt% Al)
    "chem_blackbody_rad_eff":     0.25,  # chemical energy -> total blackbody radiation (optimistic furnace coupling)
    "chem_pump_to_coherent_eff":  0.02,  # broadband pump -> coherent 800 nm laser photons (optimistic pumped-gain coupling)
    "cavity_mirror_R":         0.99999,  # supermirror reflectivity (real: cavity ring-down-class)
    "shutter_open_s":             1e-9,  # fast PhC/MEMS shutter opening time (optimistic, ns-class)
    "cavity_charge_lifetimes":    1.0,   # charge to 63% per dump: enough peak margin, above flicker fusion
    "slow_light_factor":          50.0,  # real PhC slow-light group-index enhancement (lit. range 10-100x)
    "plasma_recomb_time_s":       5e-6,  # order-of-magnitude weakly-ionized-air recombination time
    "human_flicker_fusion_hz":    50.0,  # approximate lower-end flicker-fusion threshold; varies with luminance/person
    "duty_cycle_rate_hz":        120.0,  # design margin above flicker fusion rather than operating at the threshold
    "k_graphene_w_mk":          3000.0,
    "k_aerogel_w_mk":            0.020,   # (legacy silica aerogel figure)
    "k_ti_hfc_w_mk":              15.0,   # (legacy -- cut-test material entry)
    "pack_wh_per_kg":            260.0,   # Li-ion NMC pack-level specific energy
    "pack_wh_per_l":             700.0,   # aggressive but real pack-level volumetric energy
    "hilt_mass_target_kg":       1.361,   # the 3.0 lb hilt spec, hard ceiling
    "grip_skin_limit_k":         318.0,   # 45 C -- safe indefinite bare-hand
                                          # contact (ISO 13732-1 composites)
    # --- HYBRIDIZED hilt materials (hybridization sweep winner, true data) -
    "k_shell_w_mk":               1.2,    # CFRP-PEEK40 through-thickness
    "rho_shell_kg_m3":         1430.0,    # PEEK + 40% T700 carbon braid
    "shell_sigma_working_mpa":  400.0,    # hoop-braid working strength
    "shell_t_max_k":            533.0,    # PEEK continuous-service limit
    "shell_name":      "CFRP-PEEK40",
    "k_polyimide_aerogel_w_mk":   0.016,  # flexible TP-compatible aerogel
    "rho_polyimide_aerogel":    130.0,
    "k_carbon_aerogel_w_mk":      0.014,  # IR-opaque, lowest-k in the db
    "rho_carbon_aerogel":       100.0,
    "rho_silica_aerogel":       150.0,
    "k_alumina_foam_w_mk":        0.055,  # Al2O3-SiO2-ZrO2 sol-gel foam
    "rho_alumina_foam":         200.0,
    "k_ceramic_fiber_w_mk":       0.05,   # aluminosilicate fiber blanket
    "rho_ceramic_fiber":        128.0,
    "rho_mli_kg_m3":             90.0,    # foil+spacer assembled density
    "rho_hfc_kg_m3":          12700.0,
    "cp_hfc_j_kgk":            400.0,    # order-of-magnitude high-temperature HfC heat capacity
    "cp_shell_j_kgk":          1000.0,   # PEEK/CF composite order-of-magnitude heat capacity
    "rho_graphene_kg_m3":       2100.0,
    "k_cone_w_mk":             160.0,    # AlN (polycrystalline Al-nitride)
    "rho_cone_kg_m3":         3260.0,    #   heat-director cone wall
    "cp_cone_j_kgk":           800.0,
    "cone_t_max_k":           2200.0,
    "cone_liner_eps":           0.03,    # polished-aluminium liner reflectivity
    "driver_overhead_w":           1.5,  # constant-current driver + control electronics
    # --- MINUSCULE FUSION REACTOR (p-B11, waste-carried, in hilt base) -----
    "fusion_reactor_power_w":     2000.0, # 2 kW thermal from micro p-B11 reactor (meaningful supplement)
    "fusion_reactor_eta":         0.45,   # direct energy conversion (alpha -> electric, 45% advanced)
    "fusion_reactor_mass_kg":     0.18,   # 180g reactor (minuscule, fightable)
    "fusion_reactor_volume_cm3":  12.0,   # ~12 cm^3 (fits in the pommel base)
    "fusion_neutron_fraction":    0.0,    # aneutronic: essentially zero neutrons
    "fusion_active_cooling_w":   700.0,   # ASSUMED what-if only: fusion-powered Peltier arrays
    "regen_dock_power_w":       1000.0,   # external bench/dock power for molten-salt reactant regeneration
    # --- ENHANCED BINDING (stronger by every means) ------------------------
    "kerr_enhanced_n2_m2_per_w":  3e-8,   # speculative effective Kerr coefficient; cryogenic/resonant only
    "rydberg_blockade_density_m3": 1e20,  # Rydberg blockade enhances photon-photon binding
    "magnetic_assist_t":          2.0,    # axial magnetic field (Tesla) for extra confinement
    "oam_confinement_factor":     9.0,    # HYPOTHETICAL envelope multiplier; OAM is not demonstrated confinement
    "phc_confinement_factor":     100.0,  # HYPOTHETICAL envelope multiplier, not demonstrated photon binding
    "oam_topological_charge":     3,      # l=3 optical-vortex phase design (not a solid corkscrew)
    "oam_pitch_ratio":            1.0,    # spiral pitch = 1x blade diameter
    "hilt_spiral_arms":           3,      # glass spiral arms in the hilt housing
    "hilt_spiral_glass_n":        1.52,   # borosilicate glass index for the spiral housing
    # --- THERMAL GLOVE (4-ply fabric glove, NFPA-1971-style layup) ---------
    "gauntlet_thickness_mm":      3.35,   # total fabric stack (rendered wrap)
    "gauntlet_k_w_mk":            0.012,  # effective k of the 4-ply stack
    "gauntlet_emissivity":        0.05,   # aluminized PBI outer shell
    "glove_outer_degrade_k":      823.0,  # conservative PBI/aluminized-face degradation onset
    "gauntlet_active_cooling_w":   0.0,   # baseline off: a 50 W TEC's hot side cannot be rejected by a thin glove
    "gauntlet_active_cooling_optional_w": 50.0,  # what-if TEC cold-side load used for rejection audit
    "glove_liner_gsm":            0.120,  # kg/m2 Nomex/aramid knit liner
    "glove_barrier_gsm":          0.045,  # kg/m2 PTFE moisture barrier
    "glove_aerogel_gsm":          0.220,  # kg/m2 aerogel-felt batt
    "glove_shell_gsm":            0.180,  # kg/m2 aluminized PBI/para-aramid
    "glove_liner_k_w_mk":         0.040,  # Nomex knit (trapped air)
    "glove_barrier_k_w_mk":       0.25,   # PTFE membrane (negligible R)
    "glove_aerogel_k_w_mk":       0.015,  # aerogel-felt (Aspen-class)
    "glove_shell_k_w_mk":         0.045,  # PBI/para-aramid woven shell

    # --- Layered thermal-isolation stack (HfC crucible / MLI / heat pipes) -
    "k_hfc_w_mk":                 20.0,  # HfC/ZrC, real ballpark
    "hfc_melting_k":            4200.0,  # ~3950 C, real HfC melting point
    "eps_mli_shield":            0.03,   # aluminized-foil emissivity (real)
    "eps_surface":                0.9,   # generic non-shield surface emissivity
    "heat_pipe_capture_frac":    0.92,   # geometric interception goal, NOT guaranteed transport capacity
    "heat_pipe_capacity_each_w": 250.0,  # optimistic 3 mm short alkali-metal pipe, scaled from literature
    "buffer_mass_kg":            0.25,   # machined alumina-ceramic buffer; carbon
                                          # foam could not physically fit the bay
    "buffer_cp_j_kgk":          880.0,   # alumina ceramic specific heat (room/high-temp ballpark)
    "buffer_density_kg_m3":    3970.0,   # dense alumina: high volumetric heat capacity
    "buffer_material":     "alumina ceramic",
    "buffer_delta_t_max_k":     600.0,   # refractory buffer inside the HfC-
                                          # lined bay tolerates 300->900 K
                                          # (was 300 K conservative)
    "radiator_h_conv_w_m2k":     10.0,   # natural-convection coefficient, still air
    "radiator_emissivity":       0.85,
    "radiator_temp_k":          400.0,   # assumed fin temperature during a burst

    # --- PHOTON-BINDING PHYSICS: the real effects that could make slowed -----
    # light cohere into a mass with stiffness. All optimistic-but-real values;
    # the point is to compute the honest consequences, not to assert success.
    # (1) Slow light gives photons an EFFECTIVE MASS: m = (hbar*omega/c^2)*n_g,
    #     n_g = group index = slow_light_factor above. Real: slow-light
    #     enhancement of the polariton/photon mass.
    # (2) A nonlinear MEDIUM makes photons interact (they don't in vacuum):
    #     Kerr chi^3 (n = n0 + n2*I) OR Rydberg-EIT blockade (the strongest
    #     real photon-photon interaction -- bound photon "molecules" were
    #     demonstrated, Firstenberg et al. Nature 2013). This sets the
    #     interaction blueshift mu = g*n (the polariton chemical potential).
    # (3) mu + m give the fluid's speed of sound, healing length, and BULK
    #     modulus (its resistance to being SQUEEZED -- the "hold").
    # (4) THE CATCH: a superfluid resists compression but has ZERO static
    #     SHEAR modulus -- it cannot resist a sideways sword-block unless it
    #     has crystalline/supersolid order (real, but only demonstrated at um
    #     scale, cryogenic). And it only binds at all where k_B*T < mu.
    "interaction_blueshift_mev":  3.0,   # optimistic max polariton interaction blueshift (real: ~meV scale)
    "kerr_n2_m2_per_w":         1.0e-10, # engineered Rydberg-EIT giant-Kerr n2 (real media reach 1e-8..1e-12)
    "medium_n0":                  1.4,   # linear index of the host nonlinear medium
    "rydberg_c6_si":            3.2e-57, # van der Waals C6 [J*m^6], calibrated to ~13 um blockade (n~100)
    "rydberg_eit_bandwidth_hz": 1.0e6,   # EIT transparency bandwidth (sets blockade radius)
    "supersolid_shear_fraction":  0.1,   # optimistic shear/bulk modulus ratio IF crystalline order forms
    "lateral_load_n":           445.0,   # 100 lbf sideways sword-block (from Projectgoal spec)
    "binding_target_temp_k":     30.0,   # temperature a real bound-photon fluid would need (cryogenic)
    # -- mechanical-response ("holding resistance") parameters --
    "swing_tip_speed_m_s":       25.0,   # realistic sword-tip speed during a strike/parry
    "strike_duration_s":          0.02,  # contact time of a strike (~20 ms)
    "compression_strain":         0.10,  # 10% squeeze, for the compressive spring-force calc

    # --- THE BUFFER -> STOP -> BIND -> PISTON CHAIN (SECTION 4b-1) ----------
    # The specific mechanism the design brief asks for: a photonic crystal
    # whose SHAPE buffers light, decelerates it, brings it to a STOP at a
    # definite plane, BINDS it there so it cannot run off, and then lets it
    # out only when more light arrives behind it and pushes it. Every stage
    # below is a real, published effect and every parameter is a measured
    # or demonstrated value -- the code computes the honest consequences.
    #
    # (1) BUFFER/DECELERATE -- W1 photonic-crystal line-defect waveguide.
    #     Near the k = pi/a band edge the dispersion is quadratic, so
    #     v_g ~ sqrt(w_edge - w) and n_g ~ 1/sqrt(detuning). Chirping the
    #     lattice constant a(z) sweeps the local band edge down onto the
    #     operating frequency -> continuous deceleration along z.
    "phc_u_edge":                 0.27,   # W1 band-edge normalised frequency a/lambda (real Si W1)
    "phc_n_slab":                 2.75,   # effective slab index of the guided mode
    "phc_ng_coeff":               0.354,  # n_g = coeff/sqrt(delta); calibrated so n_g=5 at 0.5% detuning
    "phc_ng_in":                  5.0,    # group index at the taper entrance (the "fast buffer" end)
    "phc_hole_r_over_a":          0.29,   # air-hole radius / lattice constant (real W1 value)
    # (2) THE TWO REAL LIMITS that decide how slow you can actually go:
    #     disorder backscattering grows as n_g^2 (Hughes et al. PRL 2005) and
    #     the chirp must stay ADIABATIC or the taper simply reflects.
    "phc_loss_db_cm_ref":         8.0,    # measured Si W1 propagation loss ...
    "phc_loss_ng_ref":           30.0,    # ... at n_g = 30 (real)
    "phc_taper_loss_budget_db":   3.0,    # loss the packet is allowed to spend crossing the taper
    "phc_gap_ratio":              0.20,   # band-gap width / midgap frequency (real Si PhC ~0.2)
    # (3) STOP -- EIT dark-state storage. This, not the crystal, is what
    #     actually reaches v_g = 0: the excitation becomes a pure atomic spin
    #     wave with no propagating photon component, so it CANNOT run off.
    #     Real: light stopped and retrieved after a full MINUTE in Pr:Y2SiO5
    #     (Heinze, Hubrich & Halfmann, PRL 111, 033601 (2013)).
    "eit_optical_depth":        100.0,    # resonant optical depth of the storage medium
    "eit_gamma_hz":               5.0e6,  # excited-state linewidth (Hz)
    "eit_control_rabi_hz":        1.0e6,  # control-field Rabi frequency while the gate crawls
    "eit_dopant_density_m3":      9.4e24, # 0.05 at.% Pr in Y2SiO5 -> stored-excitation density ceiling
    "eit_write_efficiency":       0.50,   # input/output memory efficiency (not a density capacity factor)
    "eit_max_spin_excitation_frac": 0.01, # optimistic linear spin-wave excitation fraction (collective-memory ceiling)
    "eit_storage_demo_s":        60.0,    # DEMONSTRATED stopped-light storage time (Heinze 2013)
    "eit_storage_design_s":       1.0e-3, # storage window assumed for the piston budget
    # (4) DIRECTED FLOW -- the alternative one-way element, for comparison.
    "faraday_deg_per_cm":      4500.0,    # Bi:YIG specific Faraday rotation (real)
    # (5) PISTON -- the demonstration flux, chosen so the front creeps at a
    #     human-visible speed (the design's own 10 W pump is also computed).
    "piston_demo_front_m_s":      1.0,    # "walking pace" front speed used for the flux back-calc

    # --- DRIVING THE VELOCITY TO ZERO (SECTION 4b-2) -----------------------
    # "As close to 0 as possible." Getting there means honouring three real
    # limits the first pass left out, and finding the floor where the question
    # stops being meaningful:
    #  (a) SLOW light is bounded by the EIT DELAY-BANDWIDTH PRODUCT, = sqrt(OD)
    #      (Fleischhauer, Imamoglu & Marangos, Rev. Mod. Phys. 77, 633 (2005)).
    #      A pulse can only be delayed by sqrt(OD) of its own length, so the
    #      minimum group velocity is v = L * dw_signal / sqrt(OD): to go slower
    #      you need a NARROWER signal, i.e. a longer pulse, i.e. a longer-lived
    #      memory. Slowness is bought with coherence time, not with laser power.
    #  (b) STOPPED light is v_g = 0 only if the control field is exactly off.
    #      It never is: a real switch has finite EXTINCTION. Since v_g scales
    #      with control INTENSITY, the residual velocity is just the on-state
    #      velocity divided by the extinction ratio. This is the honest answer
    #      to "how close to zero", and it is an engineering number, not a fiat.
    #  (c) The FLOOR: the excitation lives on host ions whose own positions are
    #      only defined to their zero-point spread (~picometres). Once the
    #      residual drift falls below that, "more stationary" has no meaning.
    "eit_od_max":              1000.0,   # best demonstrated ensemble optical depth (Hsiao 2018, cold Rb)
    "eit_spin_t2_s":          21600.0,   # 6 h nuclear-spin coherence in Eu:Y2SiO5 (Zhong 2015) -- the ceiling
    "eit_control_extinction_db": 100.0,  # two cascaded AOMs, real (60 dB each, ~100 dB usable)
    "piston_channel_margin":     2.0,   # keep each parallel PhC/EIT channel below half saturation
    "host_ion_mass_amu":         88.9,   # yttrium, the Y2SiO5 host cation
    "host_debye_temp_k":        400.0,   # host Debye temperature -> zero-point displacement
    "phc_loss_db_cm_best":        1.0,   # best-reported low-loss PhC W1 propagation loss
    "phc_loss_budget_max_db":    10.0,   # most of the packet we would ever spend on the taper

    # --- BEAM STABILIZATION + CLOSING THE EXIT GAP (SECTION 4b-3) ----------
    # Two things the first two passes left as words rather than numbers:
    #  (a) "beam stabilization binding" -- what actually stops the emitted
    #      column from simply diffracting apart. The real mechanism is the
    #      balance between diffraction and the nonlinear self-focusing the
    #      binding medium provides: above the critical power P_cr the beam
    #      self-traps and propagates without spreading. This is standard
    #      nonlinear optics and it is what makes a "beam" a beam.
    #  (b) the EXIT GAP -- the model's last big non-zero number. Once the
    #      column leaves the crystal it is ordinary light at c. The honest way
    #      to shrink that gap is to make the blade channel ITSELF a slow-light
    #      medium: seed it with a dilute alkali vapour and run EIT in the open
    #      column. The densities turn out to be undemanding; the wall that
    #      remains is thermal, and it is computed rather than asserted.
    "air_n2_m2_per_w":         3.0e-23,  # Kerr coefficient of air (real, sets filamentation)
    "filament_clamp_i_w_m2":     5.0e17, # intensity clamp inside an air filament (real, ~5e13 W/cm^2)
    "filament_diameter_um":      100.0,  # self-guided filament core diameter (real)
    "beam_waist_free_um":        100.0,  # waist used for the free-column diffraction check
    "seed_species_amu":           87.0,  # Rb-87, the seeded slow-light species
    "seed_blade_od":             100.0,  # optical depth wanted along the blade
    "seed_blade_pulse_s":          1.0,  # signal pulse length in the seeded column
    "seed_vapour_temp_k":        400.0,  # a WARM (not hot) seeded vapour -- the honest best case
    "seed_collision_sigma_m2":   1e-18,  # order-of-magnitude neutral-neutral kinetic cross-section

    # --- MATERIAL-CUTTING PHYSICS (see MATERIALS below) --------------------
    "cut_view_factor":            1.0,   # geometric coupling of plasma flux into the kerf
    "cut_conduction_kerf_frac":   0.5,   # sideways conduction path length as a fraction of kerf width

    # --- ENGINEERING-AROUND: the current-carrying magnetic plasma-arc blade -
    # Instead of the (impossible) rigid "solid light", achieve the FUNCTIONS
    # -- a fixed-length blade that glows, cuts, and CLASHES with another blade
    # -- with real physics: a current-carrying plasma arc that (a) self-
    # confines by the Z-pinch (Bennett equilibrium), and (b) pushes on a
    # second energised blade by the Ampere force between parallel currents.
    "arc_blade_dia_mm":          8.0,    # arc channel diameter (thinner than the 30 mm show blade)
    "arc_plasma_density_m3":     1.0e22, # dense arc plasma number density
    "arc_plasma_temp_k":         8000.0, # arc-core scaling temperature; distinct from 7500 K effective radiating envelope
    "arc_field_gradient_v_m":    1200.0, # high-current free-burning air-arc voltage gradient
    "clash_force_target_n":      50.0,   # a firm, felt blade-to-blade clash
    "clash_contact_len_m":       0.20,   # length of blade overlap during a clash
    "clash_gap_m":               0.006,  # separation of the two current channels at contact

    # -- self-contained hybrid power system (supercap burst + battery idle) --
    # Finishes the "self-contained" hurdle: supercaps deliver the MW clash
    # BURSTS (they can dump kJ in ms), a high-density battery sustains the idle
    # glow. Runtime is an ignite-for-a-fight spec (energy density, not a wall).
    "arc_pulse_buffer_s":        0.02,   # ms-scale window the supercap must buffer (pulsed arc / clash impulse)
    "supercap_wh_per_kg":         8.0,   # real supercapacitor gravimetric energy
    "idle_current_frac":         0.50,   # idle fraction; clamped up to ~1.12x Bennett (confinement floor)
    "hilt_pack_kwh":             2.5,    # heavy but HANDHELD in-hilt battery+supercap pack
    "hilt_pack_mass_kg":         10.0,
    "backpack_energy_wh":       12000.0, # optional 12 kWh backpack for extended runtime

    # -- weapon lethality (this is a WEAPON, by design -- not a safe toy) -----
    "lethal_electrocution_j":    10.0,   # ~10 J across the heart can stop it; the blade holds kJ
    "flesh_cut_ref_mm_s":         0.0,   # filled at runtime from the cut model (instant amputation)

    # -- REAL "solid light" (photonic Mott insulator, Simon group 2019) -------
    # The genuine solid-light physics the request keeps asking for: photons in
    # a coupled-cavity lattice can freeze into a CRYSTALLINE Mott-insulator
    # state (real, demonstrated) -- which is the only "solid light" with the
    # crystalline order that gives static shear. The walls are temperature and
    # scale, computed honestly below (it is a chip at ~10 mK, not a blade).
    "mott_U_over_J":              8.0,   # interaction/tunnelling ratio for the Mott (solid) phase (real ~ >3.4)
    "mott_interaction_uev":       5.0,   # on-site photon-photon interaction U (circuit-QED scale)
    "mott_demo_temp_mk":         10.0,   # demonstrated operating temperature (~10 mK dilution fridge)
    "mott_site_spacing_um":     100.0,   # cavity-lattice site spacing (mm-scale cavities -> ~0.1 mm)

    # --- THIRD DEVICE: p-B11 fusion PHOTON-BOLT PISTOL (Projectgoal2.md) -----
    # A handheld directed-energy sidearm: an aneutronic p+B11 micro-pulse floods
    # a chamber with X-rays/light that a photonic crystal down-converts,
    # densifies (slow-light soliton) and vectors out as a 2x .50-BMG-energy
    # "photon bolt". The energy budget is real & self-consistent; the honest
    # walls (handheld p-B11 ignition, X->vis conversion, "solid bullet") are
    # computed in SECTION 4e.
    "pb11_energy_mev":            8.7,   # p + 11B -> 3 alpha + 8.7 MeV (real, aneutronic)
    "fifty_bmg_energy_j":     18000.0,   # muzzle energy of a .50 BMG round (upper practical)
    "blaster_shots_target":       2.0,   # "2x .50 BMG combined" -> 36 kJ delivered
    "blaster_conv_eff":          0.40,   # assumed photonic crystal X-ray->visible + collection efficiency scenario
    "blaster_pulse_s":         0.17e-9,  # delivered pulse duration
    "blaster_aperture_mm":      50.8,    # 2-inch exit aperture (sets diffraction divergence)
    "blaster_wavelength_nm":   500.0,    # visible down-converted pulse used consistently in OAM/diffraction
    "blaster_focal_spot_mm":     3.0,    # assumed focal spot scenario (not optimized here)
    "blaster_range_m":          30.0,    # engagement range for the divergence check
    "blaster_mass_kg":           1.0,    # pistol form factor
    "ablation_threshold_j_cm2":  5.0,    # ~metal laser-ablation threshold (real, few J/cm^2)
    "blaster_fusion_power_w":    1500.0,   # 1.5 kW thermal (smaller than the saber's 2kW)
    "blaster_fusion_eta":        0.45,
    "blaster_fusion_mass_kg":    0.12,     # 120g (smaller than the saber's 180g)
    "blaster_fusion_vol_cm3":    8.0,
    "blaster_fusion_active_cooling_w": 500.0,  # active cooling in the receiver
    "blaster_gauntlet_t_mm":     3.0,      # gauntlet wrap on the pistol grip
    "blaster_gauntlet_k_w_mk":   0.008,    # nano-porous aerogel fabric
    "blaster_gauntlet_peltier_w": 30.0,    # Peltier cooling (fusion-powered)
    "blaster_kerr_factor":       300.0,    # bolt binding: engineered Kerr
    "blaster_phc_factor":        100.0,    # bolt binding: PhC band-edge
    "blaster_oam_charge":        3,        # l=3 corkscrew photon bolt
    "blaster_oam_pitch_mm":      12.5,     # bolt helix pitch
    "blaster_oam_twist_rev_m":   80.0,     # spiral-PhC twist rate
    "blaster_mag_assist_t":      1.5,      # axial field in the bolt column
    # --- blaster durability upgrades (the hilt's improvements applied) ------
    "blaster_fire_cadence_s":    2.0,    # sustained-fire cadence (s per shot)
    "blaster_wall_frac":         0.02,   # shot energy deposited in chamber wall
    "blaster_pellet_pitch_mm":   5.0,    # p-B11 pellet stack pitch in the magazine
    "blaster_dpf_shots_rated":   5.0e4,  # DPF electrode life (shots to re-face)
    "blaster_ins_wall_mm":       2.0,    # receiver sleeve shell gauge

    # --- optimisation targets (the "upgrade") ------------------------------
    "target_solid_pct":        100.0,    # legacy tactile-pressure reference target; not physical solidity
    "min_runtime_s":             5.0,     # runtime-arithmetic constraint in the scaling study

    # --- FULL-SYSTEM "solve every barrier" model (assume massive parallel R&D)
    # Each workaround is modelled with real physics that computes what it would
    # TAKE; every item is tagged REAL / FRONTIER / ASSUMED so nothing is faked.
    "avg_ion_mass_amu":         14.5,    # air (N/O) mean ion mass -> Alfven speed
    "feedback_bandwidth_hz":     1.0e9,  # active MHD stabilisation control rate (GHz-class, FRONTIER)
    "stab_control_channels":      64,    # coil/electrode segments along the blade
    "chem_to_arc_eff":           0.30,   # chemical energy -> sustained arc power
    "hilt_fuel_kg":              1.5,    # metal fuel a large hilt can carry
    "backpack_fuel_kg":         12.0,    # backpack fuel load
    "dense_photon_target_m3":    1.0e22, # maximised photon density target (Barrier 1)
    "sheath_forward_frac":       0.70,   # dielectric sheath re-vectors this fraction of radiation forward
    "system_search_iters":     20000,    # parameter-space search (stand-in for the 10M-agent loop)
}

# --- device call-signs (the blade and the gun) ---------------------------
BLADE_NAME = "THE TRU TRU"    # the lightsaber blade
GUN_NAME   = "PEWDIEPIE"      # the photon-bolt pistol


# =============================================================================
# SECTION 1b -- MATERIALS (real thermophysical properties, SI units)
# =============================================================================
# Every value is a real, looked-up property (density, specific heat, melt &
# vaporization/decomposition temperatures, latent heats of fusion &
# vaporization, thermal conductivity, and optical reflectivity in the near-IR).
# The cutting model in SECTION 4c does an honest energy balance at the ablation
# front with these -- no material "just cuts because lightsaber".
#   rho   kg/m^3     cp   J/kg-K     T_melt/T_vap  K
#   L_f   J/kg (fusion)  L_v  J/kg (vaporization/decomposition)
#   k     W/m-K       R    near-IR reflectivity (0-1)
MATERIALS = {
    "flesh (soft tissue)": dict(rho=1050.0, cp=3600.0, t_melt=333.0, t_vap=373.0,
                                l_f=3.3e5, l_v=2.26e6, k=0.5, refl=0.05, note="water-dominated; cauterizes"),
    "oak wood":            dict(rho=750.0, cp=1700.0, t_melt=550.0, t_vap=700.0,
                                l_f=0.0, l_v=1.2e7, k=0.17, refl=0.30, note="pyrolysis/char, effective L_v"),
    "aluminium 6061":      dict(rho=2700.0, cp=900.0, t_melt=933.0, t_vap=2792.0,
                                l_f=3.97e5, l_v=1.05e7, k=237.0, refl=0.90, note="high k + high reflectivity fight the cut"),
    "titanium Ti-6Al-4V":  dict(rho=4430.0, cp=560.0, t_melt=1933.0, t_vap=3560.0,
                                l_f=3.65e5, l_v=8.8e6, k=6.7, refl=0.50, note="low k: cuts cleaner than Al"),
    "mild steel":          dict(rho=7850.0, cp=490.0, t_melt=1811.0, t_vap=3134.0,
                                l_f=2.70e5, l_v=6.1e6, k=50.0, refl=0.60, note="the classic blast-door stand-in"),
    "concrete":            dict(rho=2400.0, cp=880.0, t_melt=1773.0, t_vap=3000.0,
                                l_f=5.0e4, l_v=2.0e6, k=1.4, refl=0.70, note="spalls/decomposes; low k, cheap to ablate"),
    "tungsten":            dict(rho=19300.0, cp=134.0, t_melt=3695.0, t_vap=5828.0,
                                l_f=2.85e5, l_v=4.35e6, k=173.0, refl=0.50, note="very high T_vap; slow going"),
    "diamond":             dict(rho=3510.0, cp=509.0, t_melt=4000.0, t_vap=4100.0,
                                l_f=1.0e7, l_v=6.0e7, k=2200.0, refl=0.17, note="huge k conducts heat away: near-uncuttable"),
    "durasteel (analog)":  dict(rho=8200.0, cp=450.0, t_melt=3300.0, t_vap=5200.0,
                                l_f=3.0e5, l_v=8.0e6, k=25.0, refl=0.55, note="FICTIONAL stand-in: refractory steel-carbide"),
}
MATERIAL_KEYS = list(MATERIALS.keys())


# =============================================================================
# SECTION 2 -- COLORS & THEME
# =============================================================================

BG_TOP        = (12, 16, 22)
BG_BOT        = (3, 5, 8)
C_TI_HFC      = (150, 152, 158)     # titanium/HfC composite shell
C_TI_HFC_DK   = (95, 97, 104)
C_APERTURE    = (60, 200, 255)
C_LENS        = (150, 220, 255)
C_PHC_CHIP    = (180, 90, 220)      # photonic-crystal microcavity carrier
C_LASER_PKG   = (210, 190, 60)      # gold TO-can package
C_TEC         = (90, 130, 200)
C_HEATSINK    = (200, 205, 212)
C_GRAPHENE    = (40, 42, 46)        # near-black, very high k
C_AEROGEL     = (210, 230, 235)     # translucent-looking pale blue
C_ELECTRONICS = (60, 150, 90)
C_SUPERCAP    = (80, 100, 210)
C_BUTTON      = (220, 60, 55)
C_CONFINE     = (120, 170, 255)
C_POD_SHELL   = (120, 100, 95)
C_CHAMBER     = (230, 140, 40)
C_STANDOFF    = (235, 235, 240)
C_RADIATOR    = (170, 80, 60)
C_UMBILICAL   = (40, 40, 44)
C_BUF_SLAB    = (120, 150, 190)     # PhC buffer: suspended slab
C_BUF_UNIFORM = (90, 200, 235)      # stage 1: uniform fast buffer (n_g ~ 5)
C_BUF_TAPER   = (255, 170, 70)      # stage 2: the CHIRPED decelerator
C_BUF_STOPLN  = (255, 70, 70)       # stage 3: the stop line (v_g -> 0 plane)
C_BUF_MIRROR  = (200, 205, 215)     # stage 3: band-edge mirror (the forward wall)
C_BUF_STORE   = (245, 235, 180)     # stage 4: EIT storage core (the hold)
C_BUF_CONTROL = (150, 110, 235)     # stage 4: EIT control beam
C_BUF_GATE    = (90, 220, 130)      # stage 5: EO release gate
C_BUF_PACKET  = (255, 245, 200)     # the held photon column itself
C_DBR_A       = (60, 90, 170)
C_DBR_B       = (180, 200, 230)
C_MICROPLATE  = (220, 120, 200)
C_HOLE        = (10, 10, 12)
C_HFC         = (200, 175, 140)     # HfC/ZrC crucible ceramic
C_MLI         = (225, 225, 210)     # aluminized-foil MLI pack, pale metallic
C_OUTER_GEL   = (190, 215, 222)     # outer aerogel foam (distinct from primary)
C_HEATPIPE    = (140, 205, 190)     # graphene/diamond heat pipe
C_GRIP_PAD    = (45, 48, 52)        # ceramic/silicone ergonomic grip texture
C_SHEATH      = (120, 180, 255)     # outer ionized-air plasma sheath
C_SLOWZONE    = (150, 110, 235)     # EIT/photonic-crystal slow-light region
C_BOUNDCORE   = (245, 235, 180)     # bound-photon condensate core
C_EITCELL     = (90, 160, 150)      # Rydberg-EIT vapour cell
C_FIELDLINE   = (110, 200, 255)     # confinement field lines
C_LATTICE     = (255, 180, 90)      # supersolid density-peak nodes (warm, stands out)
C_BL_BODY     = (60, 63, 70)        # blaster receiver (matte black)
C_BL_BARREL   = (90, 94, 104)       # reflective barrel
C_BL_CHAMBER  = (235, 150, 50)      # p-B11 fusion chamber (glowing)
C_BL_CRYSTAL  = (90, 200, 255)      # photonic-crystal densifier (glowing blue)
C_BL_MUZZLE   = (150, 155, 165)     # adaptive-optics muzzle ring
C_BL_GRIP     = (45, 47, 52)        # grip
C_BL_BOLT     = (180, 220, 255)     # blue-white photon bolt
C_WORKPIECE   = (110, 114, 122)     # cut-test material block (recolored per material)
C_KERF        = (255, 120, 40)      # glowing cut kerf

MATERIAL_COLORS = {
    "flesh (soft tissue)": (200, 130, 120),
    "oak wood":            (150, 110, 65),
    "aluminium 6061":      (190, 195, 205),
    "titanium Ti-6Al-4V":  (140, 145, 155),
    "mild steel":          (120, 124, 132),
    "concrete":            (165, 160, 150),
    "tungsten":            (95, 100, 110),
    "diamond":             (185, 220, 235),
    "durasteel (analog)":  (100, 110, 128),
}

C_TEXT        = (224, 230, 238)
C_TEXT_DIM    = (150, 160, 175)
C_ACCENT      = (90, 200, 255)
C_GOOD        = (90, 220, 130)
C_WARN        = (255, 200, 60)
C_BAD         = (255, 90, 90)
C_PANEL       = (16, 20, 28)
C_PANEL_HI    = (28, 36, 50)
# --- visual-polish palette (graphics only; no physics uses these) -----------
C_PANEL_EDGE  = (48, 62, 86)        # brighter panel border for crisp edges
C_ACCENT_DIM  = (40, 90, 120)       # muted accent for inactive stripes / keycaps
C_KEYCAP      = (34, 42, 58)        # control-bar keycap chip fill
C_KEYCAP_EDGE = (70, 92, 124)       # keycap chip border
C_HOVER       = (54, 78, 108)       # button hover fill (between PANEL_HI and ACCENT)
C_GRID_FAINT  = (60, 78, 104)       # faint background grid line
C_VIGNETTE    = (0, 0, 0)           # radial darkening at screen corners
# --- scene accent colours: each scene tints its line-panel accent stripe -----
SCENE_ACCENT = {
    "hilt":     (90, 200, 255),   # cyan-blue (the blade)
    "engine":   (255, 160, 80),   # warm orange (combustion)
    "buffer":   (120, 220, 180),  # teal (photonic crystal)
    "binding":  (180, 140, 255),  # violet (quantum binding)
    "cut":      (255, 100, 80),   # hot red (ablation)
    "showcase": (100, 220, 240),  # light cyan (microcavity)
    "blaster":  (140, 180, 255),  # blue-white (photon bolt)
}


def blackbody_rgb(temp_k):
    """Approximate visible-light RGB for a blackbody at temp_k Kelvin (Tanner
    Helland's widely-used fit to Mitchell Charity's blackbody data). Used to
    color the plasma channel realistically instead of an arbitrary 'movie'
    color -- a real ~7500 K channel actually looks pale blue-white, not a
    saturated cartoon hue."""
    t = max(1000.0, min(40000.0, temp_k)) / 100.0
    if t <= 66.0:
        r = 255.0
        g = 99.47 * math.log(t) - 161.12 if t > 0 else 0.0
    else:
        r = 329.70 * ((t - 60.0) ** -0.1332)
        g = 288.12 * ((t - 60.0) ** -0.0755)
    if t >= 66.0:
        b = 255.0
    elif t <= 19.0:
        b = 0.0
    else:
        b = 138.52 * math.log(t - 10.0) - 305.04
    return (int(clamp(r, 0, 255)), int(clamp(g, 0, 255)), int(clamp(b, 0, 255)))


# =============================================================================
# SECTION 3 -- MINI 3D ENGINE (software renderer, painter's algorithm)
# =============================================================================

def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else (hi if x > hi else x)


def rot_x(a):
    cq, sq = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, cq, -sq], [0, sq, cq]], dtype=float)


def rot_y(a):
    cq, sq = math.cos(a), math.sin(a)
    return np.array([[cq, 0, sq], [0, 1, 0], [-sq, 0, cq]], dtype=float)


def rot_z(a):
    cq, sq = math.cos(a), math.sin(a)
    return np.array([[cq, -sq, 0], [sq, cq, 0], [0, 0, 1]], dtype=float)


def _mix(c1, c2, t):
    return (int(c1[0] + (c2[0] - c1[0]) * t),
            int(c1[1] + (c2[1] - c1[1]) * t),
            int(c1[2] + (c2[2] - c1[2]) * t))


class Mesh:
    """A bag of vertices + polygon faces with a base color. Coordinates are in
    METRES, the device axis along +Z (tip at -Z/front, pommel at +Z/rear).
    `group` selects which spin/animation angle drives this mesh (unused for a
    mostly-static prop, kept for the confinement-ring subtle rotation)."""

    def __init__(self, verts, faces, color, name="", group="static",
                 pivot=(0.0, 0.0, 0.0), spin=0.0, alpha=255):
        self.verts = np.asarray(verts, dtype=float)
        self.faces = faces
        self.color = color
        self.name = name
        self.group = group
        self.pivot = np.asarray(pivot, dtype=float)
        self.spin = spin
        self.alpha = alpha
        self._prep = False          # lazily-built render caches (see _prepare)
        self._wv_static = None      # cached verts+pivot for non-spinning meshes

    def _prepare(self):
        """One-time per-mesh render caches.

        * ``_prep_f`` -- face index arrays grouped by arity (tri/quad), so the
          render loop stops paying a fromiter/asarray pass every frame.
        * ``_prep_other`` -- faces with unusual arity (none in practice), kept
          on the scalar fallback path so nothing is silently dropped.
        * ``_cullable`` -- watertight-manifold test: every edge shared by
          exactly two oppositely-directed half-edges. For a closed oriented
          mesh the FIRST surface hit along any view ray is always
          front-facing, so backfaces can never be visible -- culled faces are
          guaranteed to be overdrawn by nearer frontfaces in the painter's
          pass. Open sheets/lattices fail the test and keep two-sided
          rendering (their "backfaces" ARE visible through gaps).
        """
        faces = self.faces
        arity = np.fromiter((len(f) for f in faces), dtype=np.int32,
                            count=len(faces))
        self._prep_f = []
        for k in (3, 4):
            sel = np.nonzero(arity == k)[0]
            self._prep_f.append(
                np.asarray([faces[i] for i in sel], dtype=np.int64)
                if sel.size else None)
        other = np.nonzero((arity != 3) & (arity != 4))[0]
        self._prep_other = [faces[i] for i in other] if other.size else []
        edges = {}
        for f in faces:
            n = len(f)
            for i in range(n):
                a, b = f[i], f[(i + 1) % n]
                if a == b:
                    continue
                edges.setdefault((a, b) if a < b else (b, a), []).append((a, b))
        self._cullable = bool(edges) and all(
            len(v) == 2 and v[0] != v[1] for v in edges.values())
        self._prep = True

    def world_verts(self, angle=0.0):
        if not self.spin:
            # static mesh: verts + pivot is invariant -- compute once (this is
            # the per-frame hot path; returning the cached array is safe
            # because render() never mutates it)
            if self._wv_static is None:
                self._wv_static = np.asarray(self.verts, dtype=float) + self.pivot
            return self._wv_static
        return np.asarray(self.verts, dtype=float) @ rot_z(angle * self.spin).T + self.pivot


# ---- primitive builders (all local axis = Z unless noted) ------------------

def _solid_cylinder(r, z0, z1, seg=28):
    seg = max(6, int(seg))
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    ring0 = np.column_stack((r * ca, r * sa, np.full(seg, z0)))
    ring1 = np.column_stack((r * ca, r * sa, np.full(seg, z1)))
    verts = np.vstack((ring0, ring1, ((0.0, 0.0, z0), (0.0, 0.0, z1)))).tolist()
    c0, c1 = 2 * seg, 2 * seg + 1
    faces = []
    for i in range(seg):
        a, b = i, (i + 1) % seg
        faces.append((a, b, seg + b, seg + a))
        faces.append((c0, b, a))
        faces.append((c1, seg + a, seg + b))
    return verts, faces


def _annulus(r_out, r_in, z0, z1, seg=32):
    """Hollow tube closed at both axial ends (outer wall, inner wall, 2 caps)."""
    seg = max(6, int(seg))
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    rings = []
    for z in (z0, z1):
        rings.append(np.column_stack((r_out * ca, r_out * sa, np.full(seg, z))))
        rings.append(np.column_stack((r_in * ca, r_in * sa, np.full(seg, z))))
    verts = np.vstack(rings).tolist()
    faces = []

    def oo(layer, i): return layer * (2 * seg) + (i % seg)
    def ii(layer, i): return layer * (2 * seg) + seg + (i % seg)

    for i in range(seg):
        faces.append((oo(0, i), oo(0, i + 1), oo(1, i + 1), oo(1, i)))
        faces.append((ii(0, i), ii(1, i), ii(1, i + 1), ii(0, i + 1)))
        faces.append((oo(0, i), ii(0, i), ii(0, i + 1), oo(0, i + 1)))
        faces.append((oo(1, i), oo(1, i + 1), ii(1, i + 1), ii(1, i)))
    return verts, faces


def _box(cx, cy, cz, sx, sy, sz):
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    v = [(cx - hx, cy - hy, cz - hz), (cx + hx, cy - hy, cz - hz),
         (cx + hx, cy + hy, cz - hz), (cx - hx, cy + hy, cz - hz),
         (cx - hx, cy - hy, cz + hz), (cx + hx, cy - hy, cz + hz),
         (cx + hx, cy + hy, cz + hz), (cx - hx, cy + hy, cz + hz)]
    f = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
         (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    return v, f


def _sphere(r, seg=12):
    seg = max(6, int(seg))
    rings = max(4, seg // 2)
    verts = []
    for i in range(rings + 1):
        phi = math.pi * i / rings
        y = r * math.cos(phi)
        rr = r * math.sin(phi)
        for j in range(seg):
            th = 2 * math.pi * j / seg
            verts.append((rr * math.cos(th), y, rr * math.sin(th)))
    faces = []
    for i in range(rings):
        for j in range(seg):
            a = i * seg + j
            b = i * seg + (j + 1) % seg
            c = (i + 1) * seg + (j + 1) % seg
            d = (i + 1) * seg + j
            faces.append((a, b, c, d))
    return verts, faces


def _cone(r0, r1, z0, z1, seg=24):
    seg = max(6, int(seg))
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    ring0 = np.column_stack((r0 * ca, r0 * sa, np.full(seg, z0)))
    ring1 = np.column_stack((r1 * ca, r1 * sa, np.full(seg, z1)))
    verts = np.vstack((ring0, ring1, ((0.0, 0.0, z0), (0.0, 0.0, z1)))).tolist()
    c0, c1 = 2 * seg, 2 * seg + 1
    faces = []
    for i in range(seg):
        a, b = i, (i + 1) % seg
        faces.append((a, b, seg + b, seg + a))
        faces.append((c0, b, a))
        faces.append((c1, seg + a, seg + b))
    return verts, faces


def _torus(r_major, r_tube, seg_major=28, seg_tube=10, a0=0.0, a1=2 * np.pi):
    """Torus (or partial torus arc a0..a1) with its main ring in the local X-Y
    plane, tube axis following the ring -- used for the blade's electromagnetic
    confinement rings."""
    seg_major = max(6, int(seg_major)); seg_tube = max(4, int(seg_tube))
    closed = abs((a1 - a0) - 2 * np.pi) < 1e-6
    n_major = seg_major if closed else seg_major + 1
    verts, faces = [], []
    majors = np.linspace(a0, a1, n_major, endpoint=not closed)
    for A in majors:
        cA, sA = math.cos(A), math.sin(A)
        for j in range(seg_tube):
            B = 2 * np.pi * j / seg_tube
            rr = r_major + r_tube * math.cos(B)
            zz = r_tube * math.sin(B)
            verts.append((rr * cA, rr * sA, zz))
    for i in range(n_major - (1 if not closed else 0)):
        i2 = (i + 1) % n_major
        for j in range(seg_tube):
            j2 = (j + 1) % seg_tube
            a = i * seg_tube + j
            b = i2 * seg_tube + j
            cq = i2 * seg_tube + j2
            d = i * seg_tube + j2
            faces.append((a, b, cq, d))
    return verts, faces


def _combine(chunks):
    """Merge (verts, faces) chunks that already share ONE color into a single
    (verts, faces) pair with re-based face indices."""
    verts, faces = [], []
    for v, f in chunks:
        base = len(verts)
        verts.extend(v)
        faces.extend([tuple(i + base for i in face) for face in f])
    return verts, faces


def _translate(vf, off):
    v, f = vf
    ox, oy, oz = off
    return [(x + ox, y + oy, z + oz) for x, y, z in v], f


class Part:
    """A named, spec'd logical component made of one or more meshes. Carries an
    assembly `order` (front-to-back build sequence) and an `explode` direction
    used when the exploded view is active, plus a `specs` list of real
    engineering figures shown when the part is hovered/selected."""

    def __init__(self, key, name, meshes, specs, order, explode):
        self.key = key
        self.name = name
        self.meshes = meshes
        self.specs = specs
        self.order = order
        self.explode = np.asarray(explode, dtype=float)


# =============================================================================
# SECTION 4 -- PHYSICS (real equations, computed live, honest conclusions)
# =============================================================================

def photon_energy_j(wavelength_m):
    """E = hc/lambda."""
    return h * c / wavelength_m


def critical_density_bec(temp_k, m_eff_kg):
    """3D Bose-Einstein-condensation critical density via the thermal de Broglie
    wavelength: n_c = 2.612 / lambda_dB^3, lambda_dB = h / sqrt(2*pi*m*k_B*T).
    This is the ASPIRATIONAL "solid beam" polariton-condensate metric -- the
    built prototype below does not attempt this; it is reported for honesty
    against the original request."""
    if temp_k <= 0:
        return float("inf")
    lam_db = h / math.sqrt(2 * math.pi * m_eff_kg * KB * temp_k)
    return 2.612 / lam_db ** 3


def polariton_feasibility_ratio(n_target_m3, temp_k, m_eff_kg):
    n_c = critical_density_bec(temp_k, m_eff_kg)
    return n_target_m3 / n_c, n_c


def laser_electrical_draw_w(optical_power_w, eta_wallplug):
    return optical_power_w / eta_wallplug


def gaussian_focus_intensity(power_w, waist_m):
    """Area-averaged intensity of a focused CW Gaussian beam, W/m^2. Peak
    on-axis intensity of a true Gaussian is 2x this average."""
    area = math.pi * waist_m ** 2
    avg = power_w / area
    return avg, 2.0 * avg


def column_intensity(power_w, diameter_m):
    """Intensity if the SAME optical power were spread uniformly across a
    column of the given diameter (used to test whether the diode can sustain
    ionization over the full blade cross-section, not just at its focused
    spot)."""
    r = diameter_m / 2.0
    return power_w / (math.pi * r ** 2)


def air_breakdown_band_w_m2(pulse_s=1e-9):
    """Approximate atmospheric-air laser-breakdown band in SI units.

    Literature thresholds are usually tabulated as ~1e10-1e11 W/cm^2 for
    nanosecond near-IR pulses, with shorter pulses higher (often scaling
    roughly as inverse square-root pulse duration). Converted correctly,
    that is ~1e14-1e15 W/m^2 at 1 ns -- not 1e9-1e11 W/m^2. The exact value
    depends strongly on wavelength, focal volume, seed electrons, humidity,
    pressure and pulse shape, so this is a band rather than a false precise
    threshold."""
    if not math.isfinite(pulse_s):
        raise ValueError("pulse_s must be finite; the inverse-sqrt scaling is a pulsed-regime model, not CW")
    pulse_s = max(float(pulse_s), 1e-15)
    scale = math.sqrt(1e-9 / pulse_s)
    return 1e10 * 1e4 * scale, 1e11 * 1e4 * scale


def breakdown_margin(intensity_w_m2, threshold_lo=None, threshold_hi=None,
                     pulse_s=1e-9):
    """How far intensity is from the air-optical-breakdown band.
    Returns (below_threshold: bool, ratio_to_lo)."""
    lo, hi = air_breakdown_band_w_m2(pulse_s)
    threshold_lo = lo if threshold_lo is None else threshold_lo
    threshold_hi = hi if threshold_hi is None else threshold_hi
    if threshold_hi < threshold_lo:
        raise ValueError("breakdown threshold band is inverted")
    return intensity_w_m2 < threshold_lo, intensity_w_m2 / threshold_lo


def blackbody_radiative_power(temp_k, area_m2, emissivity, t_amb_k=300.0):
    """Stefan-Boltzmann radiated power: P = eps * sigma * A * (T^4 - Tamb^4).
    T^4 is evaluated as (T^2)^2 with multiplication so absurdly large finite
    inputs saturate to inf (the correct mathematical limit) instead of raising
    OverflowError."""
    t2 = temp_k * temp_k
    ta2 = t_amb_k * t_amb_k
    return emissivity * SIGMA_SB * area_m2 * (t2 * t2 - ta2 * ta2)


def planck_spectral_exitance_w_m2_m(temp_k, wavelength_m):
    """Blackbody spectral exitance per unit wavelength, W/(m^2 m):
    M_lambda = 2 pi h c^2 / lambda^5 / (exp(hc/lambda kT)-1)."""
    if temp_k <= 0 or wavelength_m <= 0:
        return 0.0
    if not (math.isfinite(temp_k) and math.isfinite(wavelength_m)):
        raise ValueError("Planck exitance requires finite positive temperature and wavelength")
    denom = wavelength_m * KB * temp_k
    if denom == 0.0:
        return 0.0   # float64 underflow: x is effectively infinite, no emission
    x = h * c / denom
    if x > 700.0:
        return 0.0
    return (2.0 * math.pi * h * c ** 2 / wavelength_m ** 5) / math.expm1(x)


def blackbody_band_fraction(temp_k, wavelength_m, bandwidth_m):
    """Approximate fraction of total blackbody exitance in a narrow wavelength
    band around wavelength_m (first-order Planck-bin estimate)."""
    if bandwidth_m <= 0:
        return 0.0
    t2 = temp_k * temp_k
    total = SIGMA_SB * t2 * t2
    if total <= 0:
        return 0.0
    if not math.isfinite(total):
        return 0.0   # T -> infinity limit: any fixed band holds a vanishing fraction
    return planck_spectral_exitance_w_m2_m(temp_k, wavelength_m) * bandwidth_m / total


def cavity_linewidth_hz(round_trip_length_m, reflectivity):
    """Cold-cavity power linewidth ~ FSR/finesse for a high-finesse cavity."""
    if round_trip_length_m <= 0:
        return float("inf")
    fsr = c / round_trip_length_m
    return fsr / cavity_finesse(reflectivity)


def cavity_direct_blackbody_fraction(temp_k, wavelength_m, round_trip_length_m, reflectivity):
    """Spectral fraction of blackbody output inside one cold-cavity linewidth.
    This is only an upper bound on direct coupling: spatial-mode overlap,
    polarization, angular etendue and frequency stability reduce it further.
    Even this generous spectral ceiling is tiny, which is why a blackbody
    cannot usefully feed a passive high-finesse cavity without gain/conversion."""
    dnu = cavity_linewidth_hz(round_trip_length_m, reflectivity)
    dlambda = wavelength_m ** 2 * dnu / c
    return blackbody_band_fraction(temp_k, wavelength_m, dlambda)


def cylinder_surface_area(length_m, diameter_m):
    r = diameter_m / 2.0
    return 2 * math.pi * r * length_m + 2 * math.pi * r ** 2


def multilayer_conduction_drop_k(power_w, layers):
    """Steady-state temperature drop across N plane layers in series:
    layers = [(thickness_m, k_W_per_mK, area_m2), ...]; R_i = t/(k*A);
    dT = P * sum(R_i). Used for the graphene-spreader + aerogel-liner +
    Ti/HfC-shell stack between the hot emitter head and the grip surface."""
    r_total = 0.0
    for thickness_m, k_wmk, area_m2 in layers:
        r_total += thickness_m / (k_wmk * area_m2)
    return power_w * r_total, r_total


def supercap_runtime_hours(energy_wh, power_w):
    if power_w <= 0:
        return float("inf")
    return energy_wh / power_w


def chem_emitter_optical_power_w(temp_k, area_m2, emissivity):
    """Real Stefan-Boltzmann blackbody output of the combustion-heated
    refractory emitter -- reuses the same physics as the plasma-blade
    radiative loss calc, just as a SOURCE here instead of a loss."""
    return blackbody_radiative_power(temp_k, area_m2, emissivity, PHYS["T_amb_K"])


def chem_overall_photon_efficiency():
    """Overall chemical-energy -> coherent-cavity-photon efficiency: total
    blackbody-radiation coupling multiplied by the pumped-gain conversion."""
    return PHYS["chem_blackbody_rad_eff"] * PHYS["chem_pump_to_coherent_eff"]


def chem_fuel_flow_kg_s(p_optical_w, eta_photon, heat_of_combustion_j_kg):
    """Reactant mass flow needed to sustain a given optical output power at a
    given chemical->photon conversion efficiency and fuel energy density.
    Zero or negative conversion efficiency means no finite fuel flow can
    sustain the output: the correct limit is infinite."""
    denom = eta_photon * heat_of_combustion_j_kg
    if denom <= 0:
        return float("inf")
    return p_optical_w / denom


def reactant_runtime_s(total_reactant_kg, fuel_flow_kg_s):
    if fuel_flow_kg_s <= 0:
        return float("inf")
    return total_reactant_kg / fuel_flow_kg_s


def cavity_finesse(reflectivity):
    """Fabry-Perot finesse F = pi*sqrt(R)/(1-R) -- standard cavity-QED result,
    the same math behind LIGO's arm cavities and cavity-dumped lasers."""
    r = reflectivity
    if not math.isfinite(r) or r < 0.0 or r > 1.0:
        raise ValueError(f"reflectivity must lie in [0, 1], got {reflectivity!r}")
    if r == 1.0:
        return float("inf")
    return math.pi * math.sqrt(r) / (1.0 - r)


def helix_path_length_m(coil_diameter_m, turns, pitch_m):
    """Arc length of a helix: turns * sqrt((pi*D)^2 + pitch^2) per turn."""
    per_turn = math.sqrt((math.pi * coil_diameter_m) ** 2 + pitch_m ** 2)
    return per_turn * turns


def cavity_photon_lifetime_s(round_trip_length_m, reflectivity):
    """Photon storage time in a lossy ring cavity: tau = -L/(c ln R).
    R = 1 is a lossless cavity (infinite lifetime); R outside (0, 1] is
    unphysical."""
    if not math.isfinite(reflectivity) or reflectivity <= 0.0 or reflectivity > 1.0:
        raise ValueError(f"reflectivity must lie in (0, 1], got {reflectivity!r}")
    if reflectivity == 1.0:
        return float("inf")
    return -round_trip_length_m / (c * math.log(reflectivity))


def slow_light_lifetime_s(tau_intrinsic_s, slow_light_factor,
                          slow_length_m=None, round_trip_length_m=None):
    """Effective photon lifetime with an inline slow-light PhC segment.

    A group-index enhancement applies only over the physical length of the
    slow-light waveguide. Multiplying the entire cavity lifetime by n_g would
    incorrectly pretend that the whole 0.47 m folded cavity is slow-light
    material. If the segment/round-trip lengths are supplied, the correct
    first-order effective delay multiplier is
    1 + (n_g - 1) * L_slow/L_round. The two-argument form is retained for
    callers that explicitly mean a uniformly slow-light cavity."""
    if slow_length_m is not None and round_trip_length_m is not None and round_trip_length_m > 0:
        fill = max(0.0, min(1.0, slow_length_m / round_trip_length_m))
        return tau_intrinsic_s * (1.0 + (slow_light_factor - 1.0) * fill)
    return tau_intrinsic_s * slow_light_factor


def slow_light_effective_factor(slow_light_factor, slow_length_m, round_trip_length_m):
    """Length-weighted cavity-delay multiplier for an inline slow-light segment."""
    if round_trip_length_m <= 0:
        return 1.0
    fill = max(0.0, min(1.0, slow_length_m / round_trip_length_m))
    return 1.0 + (slow_light_factor - 1.0) * fill


def cavity_dump_energy_j(p_in_w, tau_eff_s):
    """Energy extractable from ONE charge/dump cycle: while the shutter stays
    closed, the cavity accumulates roughly its own input power over its own
    storage time (a standard RC-charging relation, E = P_in * tau -- NOT
    P_in * finesse * tau, which would double-count the buildup factor and
    silently violate energy conservation; the finesse describes intracavity
    circulating power in a CONTINUOUSLY LEAKY cavity, a different regime from
    a closed-shutter charge-and-dump cycle)."""
    return p_in_w * tau_eff_s


def cavity_dump_peak_power_w(stored_energy_j, shutter_open_s):
    """Peak power if the shutter dumps the stored energy in shutter_open_s --
    the same mechanism (and the same huge peak-power payoff) as a Q-switched
    or cavity-dumped laser: same total energy, released over a far shorter
    time, so peak power spikes without creating energy from nothing."""
    if shutter_open_s <= 0:
        return float("inf")
    return stored_energy_j / shutter_open_s


def charge_time_s(tau_eff_s, n_lifetimes=3.0):
    """Time spent charging before each dump. The default three lifetimes is
    the usual ~95%-full convention, but the engine report chooses the shorter
    PHYS['cavity_charge_lifetimes'] duty point because the eye notices
    sub-flicker-fusion pulsing; even this shorter charge does not close the
    full-column air-breakdown deficit."""
    return n_lifetimes * tau_eff_s


def cavity_charge_fill_fraction(charge_s, tau_eff_s):
    """Exponential charge fraction 1-exp(-t/tau) reached before the dump."""
    if tau_eff_s <= 0:
        return 0.0
    return 1.0 - math.exp(-max(0.0, charge_s) / tau_eff_s)


def repetition_rate_hz(charge_time_s_value):
    if charge_time_s_value <= 0:
        return float("inf")
    return 1.0 / charge_time_s_value


def flicker_appears_continuous(rep_rate_hz, fusion_hz=50.0):
    """Whether a human eye would see the pulsed re-ignition as a steady glow
    (rep rate at/above the real flicker-fusion threshold) or as a strobe."""
    return rep_rate_hz >= fusion_hz


def engine_waste_heat_w(p_optical_w, eta_photon):
    """Only eta_photon of the chemical energy INPUT becomes useful photons;
    the rest is waste heat that the heat pipes/radiator/buffer must manage.
    p_input = p_optical / eta_photon (definition of the conversion
    efficiency); waste = p_input - p_optical."""
    p_input = p_optical_w / eta_photon
    return p_input - p_optical_w, p_input


def mli_effective_emissivity(n_shields, eps_shield, eps_hot=0.9, eps_cold=0.9):
    """Standard N-radiation-shield attenuation formula (real: this is exactly
    how spacecraft/cryostat multi-layer insulation is sized): stacking N
    low-emissivity foils between two surfaces divides the radiative heat
    transfer coefficient by roughly (N+1) for equal emissivities."""
    inv_eps_eff = (1.0 / eps_hot + 1.0 / eps_cold - 1.0) + n_shields * (2.0 / eps_shield - 1.0)
    return 1.0 / inv_eps_eff


def linearized_radiative_resistance_k_per_w(eps_eff, area_m2, t_avg_k):
    """Linearize radiative heat transfer around an average temperature so an
    MLI gap can be folded into the same series-resistance network as the
    conduction layers: R = 1/(4 eps_eff sigma A T_avg^3), the standard small-
    signal radiative-resistance approximation used in thermal network models."""
    return 1.0 / (4.0 * eps_eff * SIGMA_SB * area_m2 * t_avg_k ** 3)


def radiator_dissipation_w(area_m2, t_radiator_k, t_amb_k, emissivity, h_conv):
    """Combined radiative + natural-convective dissipation -- the two real
    heat-rejection paths available to a passive hilt-mounted fin array (no
    forced airflow, no space-facing radiator)."""
    rad = blackbody_radiative_power(t_radiator_k, area_m2, emissivity, t_amb_k)
    conv = h_conv * area_m2 * (t_radiator_k - t_amb_k)
    return rad + conv


def thermal_buffer_capacity_j(mass_kg, specific_heat_j_kgk, delta_t_max_k):
    """Sensible-heat storage capacity of a thermal buffer mass: Q = m c dT."""
    return mass_kg * specific_heat_j_kgk * delta_t_max_k


def thermally_limited_runtime_s(buffer_capacity_j, net_heat_w):
    """How long the buffer can absorb heat faster than the radiator sheds it
    before hitting its safe temperature-rise limit -- often the REAL limit
    on a burst-mode chemical engine, not the fuel supply."""
    if net_heat_w <= 0:
        return float("inf")
    return buffer_capacity_j / net_heat_w


def blade_power_budget(length_m, diameter_m, temp_k, emissivity):
    """The core honesty check on the 'grounded' blade: the continuous power
    needed to replace radiative loss if the glowing channel radiates like the
    assumed-emissivity blackbody surface. A thin real arc is optically thinner
    and radiates less; this is a conservative upper bound, not a precise arc
    radiation transport solve."""
    area = cylinder_surface_area(length_m, diameter_m)
    p_rad = blackbody_radiative_power(temp_k, area, emissivity, PHYS["T_amb_K"])
    return p_rad, area


def laser_power_budget():
    """Real electrical draw of the built laser system (both operating points),
    plus driver/control overhead."""
    p_opt_form = PHYS["laser_power_formation_w"]
    p_opt_sus = PHYS["laser_power_sustain_w"]
    eta = PHYS["laser_eta_wallplug"]
    e_form = laser_electrical_draw_w(p_opt_form, eta) + PHYS["driver_overhead_w"]
    e_sus = laser_electrical_draw_w(p_opt_sus, eta) + PHYS["driver_overhead_w"]
    return e_form, e_sus


# =============================================================================
# SECTION 4b -- PHOTON-BINDING PHYSICS (what makes slowed light cohere)
# =============================================================================
# The heart of the "solid light" question, done with real physics. Photons in
# vacuum are massless and non-interacting; to bind them into a mass with
# stiffness you need, in sequence: (1) an effective MASS (slow light in a
# medium/cavity), (2) an effective INTERACTION (a nonlinear medium: Kerr chi^3
# or -- the strongest real one -- the Rydberg-EIT blockade that produced
# actual bound photon pairs in the lab), (3) high enough DENSITY that the
# interaction energy exceeds the thermal energy so a quantum fluid forms.
# The fluid then has a BULK modulus (resists compression: the "hold") but,
# crucially, ZERO static SHEAR modulus unless it also has crystalline
# (supersolid) order -- which is why you cannot parry with it. Every function
# below returns a real, checkable number; the conclusions are followed honestly.

def slow_light_group_velocity(n_group):
    """v_g = c / n_g. A photonic-crystal / EIT slow-light segment with group
    index n_g slows the light and (below) proportionally raises its effective
    mass. Real: group indices of 10-100+ are routine, ~10^6-10^7 in atomic EIT.
    Negative group indices occur in anomalous dispersion; n_g = 0 is the
    infinite-velocity limit."""
    if n_group == 0.0:
        return float("inf")
    return c / n_group


def effective_photon_mass_kg(wavelength_m, n_group):
    """Heuristic inertial scale sometimes used in back-of-envelope slow-light
    estimates, (E_photon/c^2) * n_g. This is NOT the polariton effective mass:
    the physical effective mass is set by the curvature of the specific
    dispersion relation, and slow group velocity by itself does not imply a
    proportionally heavier particle. The binding report therefore treats this
    only as a comparison heuristic and uses the explicitly tagged aspirational
    PHYS['m_eff_kg'] for its Bose-fluid estimates."""
    e_ph = photon_energy_j(wavelength_m)
    return (e_ph / c ** 2) * n_group


def kerr_index_shift(n2_m2_per_w, intensity_w_m2):
    """Kerr effect: n = n0 + n2*I. The nonlinear index shift dn = n2*I is the
    simplest real photon-photon interaction (photons see each other through the
    medium). For light to behave 'solid' you want dn approaching order-unity of
    n0. Returns dn."""
    return n2_m2_per_w * intensity_w_m2


def kerr_intensity_for_unity(n2_m2_per_w, n0):
    """Intensity needed for a Kerr shift dn = n0 (a huge, 'solid-like'
    nonlinearity): I = n0 / n2. Compared elsewhere against what's available."""
    return n0 / n2_m2_per_w


def rydberg_blockade_radius_m(c6_si, eit_bandwidth_hz):
    """Rydberg-EIT blockade radius r_b = (C6 / (hbar * Gamma_EIT))^(1/6): inside
    r_b a single Rydberg excitation blocks a second, giving photons an enormous
    effective interaction (this is the mechanism behind laboratory bound photon
    pairs, Firstenberg et al. 2013). Real, but only in ultracold (~uK) atomic
    gases at the single/few-photon level -- not macroscopic, not warm."""
    gamma = 2 * math.pi * eit_bandwidth_hz
    return (c6_si / (hbar * gamma)) ** (1.0 / 6.0)


def interaction_chemical_potential_j(blueshift_mev):
    """The interaction energy per particle (polariton chemical potential
    mu = g*n), taken from the directly-measured interaction blueshift. Real
    polariton condensates show blueshifts up to ~meV before the condensate is
    destroyed; that ceiling is exactly why the 'stiffness' below is so limited."""
    return blueshift_mev * 1e-3 * ECHARGE


def fluid_speed_of_sound(mu_j, m_kg):
    """Bogoliubov speed of sound in an interacting Bose fluid: c_s = sqrt(mu/m).
    Density perturbations (a 'push') propagate at c_s -- how fast the blade
    could respond to a load."""
    if m_kg <= 0:
        return 0.0
    return math.sqrt(max(0.0, mu_j) / m_kg)


def healing_length_m(mu_j, m_kg):
    """Healing length xi = hbar / sqrt(2*m*mu): the shortest length over which
    the fluid can resist a density change -- effectively the sharpness of the
    blade's edge/skin. Larger xi = mushier edge."""
    denom = 2.0 * m_kg * max(mu_j, 1e-60)
    return hbar / math.sqrt(denom)


def fluid_bulk_modulus_pa(mu_j, n_m3):
    """Compressive stiffness of the photon fluid. For a contact interaction
    mu = g*n, the pressure is P = 1/2 g n^2 and the bulk modulus B = n dP/dn =
    g n^2 = mu * n. This is the REAL 'hold' -- the fluid's resistance to being
    squeezed. Returned in pascals, to be compared against real solids."""
    return mu_j * n_m3


def binding_temperature_ceiling_k(mu_j):
    """A quantum fluid (and any binding/ordering) survives only while the
    thermal energy is below the interaction energy: k_B*T < mu. This returns
    T_max = mu / k_B -- above it, thermal agitation unbinds everything. It is
    typically CRYOGENIC, which is the single hardest fact for a hot glowing
    blade."""
    return mu_j / KB


def lateral_load_shear_stress_pa(force_n, blade_diameter_m):
    """A sideways sword-block of `force_n` newtons applied across the blade's
    circular cross-section produces a shear stress tau = F / A. A real solid
    resists this with its shear modulus; a superfluid resists it with NOTHING
    (zero static shear)."""
    area = math.pi * (blade_diameter_m / 2.0) ** 2
    return force_n / area if area > 0 else float("inf")


def supersolid_shear_modulus_pa(bulk_modulus_pa, shear_fraction):
    """Even IF the photon fluid acquired crystalline (supersolid) order -- the
    ONLY way to get a nonzero static shear modulus -- that modulus is a small
    fraction of the bulk modulus. A plain superfluid's static shear modulus is
    exactly zero (it flows), so it cannot statically resist a block at all."""
    return bulk_modulus_pa * shear_fraction


# ---- mechanical response / "holding resistance" (real superfluid dynamics) --

def landau_critical_velocity(c_s_m_s):
    """Landau criterion: a Bose superfluid flows WITHOUT dissipation for any
    object moving slower than the critical velocity v_c (for a weakly-
    interacting BEC v_c = c_s, the speed of sound). Below v_c an intruder feels
    ZERO drag (it slips through frictionlessly -- so the 'blade' cannot grip a
    slow object); above v_c it sheds excitations and feels drag. This is the
    real, deepest statement of a superfluid's (lack of) holding resistance."""
    return c_s_m_s


def healing_time_s(mu_j):
    """The fluid's intrinsic response time tau = hbar / mu (equivalently
    xi / c_s): how fast a density perturbation heals. It sets whether the
    medium can behave elastically (solid) or just flows (liquid) on a given
    timescale."""
    return hbar / max(mu_j, 1e-60)


def deborah_number(response_time_s, observation_time_s):
    """De = tau_response / tau_observation. De >> 1 -> the material has no time
    to flow and responds ELASTICALLY (solid-like); De << 1 -> it flows out of
    the way (liquid-like). A sword strike lasts ~10-100 ms; the photon fluid's
    healing time is ~sub-picosecond, so De ~ 1e-11 -> it behaves as a fluid on
    any human timescale: it cannot hit or be hit, it just parts."""
    if observation_time_s <= 0:
        return float("inf")
    return response_time_s / observation_time_s


def compression_restoring_pressure_pa(bulk_modulus_pa, strain):
    """Compressing the fluid by a volumetric strain eps produces a restoring
    (spring) pressure dP = B*eps -- the tactile 'squeeze' resistance. Turned
    into a force over the blade cross-section it is the closest thing to a felt
    'hold'."""
    return bulk_modulus_pa * strain


def rydberg_pair_binding_energy_j(eit_bandwidth_hz):
    """At the blockade radius r_b the pair interaction equals hbar*Gamma_EIT by
    definition of r_b, so the two-photon bound-state binding energy is of order
    hbar*Gamma_EIT -- the real energy scale of laboratory bound photon pairs."""
    return hbar * 2 * math.pi * eit_bandwidth_hz


def supersolid_lattice_period_m(healing_length_m_value):
    """A supersolid spontaneously modulates its density with a period set by the
    roton/interaction scale, ~ a few healing lengths. This is the crystalline
    order that alone could carry static shear -- real polariton supersolids show
    ~micron periods, cryogenic and 1-2D only."""
    return 2.0 * math.pi * healing_length_m_value


# =============================================================================
# SECTION 4b-1 -- THE BUFFER -> STOP -> BIND -> PISTON CHAIN
#                 (the exact shape of the photonic crystal, and exactly how it
#                  holds light stationary and then pushes it out as a beam)
# =============================================================================
#
# This section answers, with real equations and real published numbers, the
# specific mechanism the brief asks for:
#
#   "the exact shape of the photonic crystal buffering, directed into the
#    binding effect that holds the light at a slowed speed, stationary, after
#    stopping at the end of the photonic crystal -- where it is then pushed out
#    only by more light, because the binding will not let it run off"
#
# It is a five-stage chain. Each stage is a separate real effect; the design
# is the way they are put in series:
#
#   STAGE 1  BUFFER      uniform W1 photonic-crystal line-defect waveguide.
#                        A row of holes is left out of a triangular air-hole
#                        lattice in a thin slab; the missing row is the guide.
#                        Operating well below the band edge -> n_g ~ 5, a fast,
#                        low-loss reservoir that accepts the pump.
#
#   STAGE 2  DECELERATE  the SHAPE: the lattice constant a(z) is CHIRPED. The
#                        holes are drawn very slightly further apart along z,
#                        which lowers the local band-edge frequency
#                        w_edge(z) = 2 pi c u_edge / a(z) toward the operating
#                        frequency w0. Near a quadratic band edge
#                        v_g ~ sqrt(w_edge - w0), so n_g ~ 1/sqrt(delta) and
#                        the light decelerates CONTINUOUSLY along z. This is
#                        the real "trapped-rainbow"/chirped-PhC geometry
#                        (Tsakmakidis, Boardman & Hess, Nature 450, 397 (2007);
#                        Baba, Nature Photonics 2, 465 (2008)).
#
#   STAGE 3  STOP LINE   where delta(z) -> 0 the mode ceases to exist: beyond
#                        that plane the lattice is a band-gap MIRROR at w0.
#                        That mirror is the forward wall -- it is why the
#                        packet cannot simply run off out of the crystal.
#                        The crystal alone does NOT reach v_g = 0 (see the two
#                        hard limits below); it reaches the disorder/adiabatic
#                        ceiling, ~n_g = 167, i.e. 0.6% of c.
#
#   STAGE 4  BIND/HOLD   an EIT (electromagnetically-induced-transparency)
#                        doped core straddling the stop line takes it the rest
#                        of the way. The dark-state polariton is a coherent
#                        mixture of photon and atomic spin wave with
#                        v_g = c cos^2(theta); ramping the control field down
#                        rotates theta -> 90 deg, the excitation becomes a PURE
#                        SPIN WAVE, and v_g is exactly zero. It cannot run off
#                        because in that state there is no propagating photon
#                        component at all. This is demonstrated physics: light
#                        stopped and retrieved after one full minute in
#                        Pr:Y2SiO5 (Heinze 2013).
#
#   STAGE 5  PISTON      the store is filled from behind. Photon number is
#                        conserved, so the boundary between the stopped column
#                        and the still-moving light advances at
#                        v_front = Phi_in / (n_packed * A) -- the column is
#                        pushed out ONLY by more light arriving, exactly as
#                        described. It is held (not leaking) while the
#                        accumulated interaction energy mu = g*n stays below
#                        the band-edge barrier; the gate then vents it forward.
#
# Everything below computes the honest consequences, including the three that
# do not go the design's way: the crystal cannot reach v_g = 0 on its own, the
# store is picojoule-scale, and the moment the packet leaves the medium it is
# ordinary light again travelling at c.

def phc_bandedge_lattice_m(wavelength_m=None, u_edge=None):
    """The lattice constant at which the W1 band edge sits exactly on the
    operating wavelength: a_stop = u_edge * lambda0 (u = a/lambda is the
    standard normalised frequency of photonic-crystal band structure). This
    is the STOP LINE of the chirped taper -- the plane where v_g -> 0."""
    wavelength_m = PHYS["wavelength_nm"] * NM if wavelength_m is None else wavelength_m
    u_edge = PHYS["phc_u_edge"] if u_edge is None else u_edge
    return u_edge * wavelength_m


def phc_bandedge_detuning(a_m, wavelength_m=None, u_edge=None):
    """Fractional detuning of the operating frequency below the LOCAL band
    edge:  delta(z) = (w_edge - w0)/w0 = u_edge*lambda0/a(z) - 1.
    delta > 0 -> a guided mode exists; delta = 0 -> the stop line;
    delta < 0 -> no mode at all (the band-gap mirror)."""
    wavelength_m = PHYS["wavelength_nm"] * NM if wavelength_m is None else wavelength_m
    u_edge = PHYS["phc_u_edge"] if u_edge is None else u_edge
    return u_edge * wavelength_m / a_m - 1.0


def phc_group_index(delta, coeff=None):
    """Quadratic band edge: w = w_e - alpha (k-k_e)^2  ->  v_g ~ sqrt(w_e-w),
    so n_g = coeff / sqrt(delta). The coefficient is calibrated to measured
    silicon W1 dispersion (n_g = 5 at delta = 0.5%)."""
    coeff = PHYS["phc_ng_coeff"] if coeff is None else coeff
    if delta <= 0.0:
        return float("inf")
    return coeff / math.sqrt(delta)


def phc_detuning_for_group_index(n_g, coeff=None):
    """Inverse of phc_group_index: how far below the band edge you must sit to
    get a required group index."""
    coeff = PHYS["phc_ng_coeff"] if coeff is None else coeff
    return (coeff / n_g) ** 2


def phc_lattice_for_group_index(n_g, wavelength_m=None, u_edge=None, coeff=None):
    """The lattice constant a that puts the band edge the right distance above
    w0 to yield n_g. This is what the chirp profile is built from."""
    a_stop = phc_bandedge_lattice_m(wavelength_m, u_edge)
    return a_stop / (1.0 + phc_detuning_for_group_index(n_g, coeff))


def phc_backscatter_loss_db_m(n_g, ref_db_cm=None, ref_ng=None):
    """Disorder-induced backscattering in a slow-light waveguide grows as the
    SQUARE of the group index (Hughes, Ramunno, Young & Sipe, PRL 94, 033903
    (2005)) -- each photon spends n_g times longer in the structure and each
    scattering event is n_g times stronger. alpha(n_g) = alpha_ref (n_g/n_ref)^2.
    This is the effect that stops any real photonic crystal from truly
    stopping light, and the model reports it rather than wishing it away."""
    ref_db_cm = PHYS["phc_loss_db_cm_ref"] if ref_db_cm is None else ref_db_cm
    ref_ng = PHYS["phc_loss_ng_ref"] if ref_ng is None else ref_ng
    return ref_db_cm * 100.0 * (n_g / ref_ng) ** 2


def phc_disorder_limited_group_index(taper_len_m, budget_db=None,
                                     ref_db_cm=None, ref_ng=None):
    """Largest n_g a taper of this length can reach while spending no more than
    `budget_db` of the packet on backscatter:  alpha(n_g)*L = budget."""
    budget_db = PHYS["phc_taper_loss_budget_db"] if budget_db is None else budget_db
    ref_db_cm = PHYS["phc_loss_db_cm_ref"] if ref_db_cm is None else ref_db_cm
    ref_ng = PHYS["phc_loss_ng_ref"] if ref_ng is None else ref_ng
    return ref_ng * math.sqrt(budget_db / (ref_db_cm * 100.0 * taper_len_m))


def phc_taper_adiabaticity(a_m, n_g, ddelta_dz):
    """Adiabaticity number of the chirp: the fractional change of the group
    index over ONE lattice period.

        A = a * |dn_g/dz| / n_g ,   with n_g = coeff/sqrt(delta)
          = a * n_g^2 * |ddelta/dz| / (2 coeff^2)

    A << 1 -> the mode follows the taper smoothly and slows down.
    A >~ 1 -> the taper is a step, and it REFLECTS instead of decelerating.
    This is the second hard limit on how slow a real chirp can go."""
    coeff = PHYS["phc_ng_coeff"]
    return a_m * n_g ** 2 * abs(ddelta_dz) / (2.0 * coeff ** 2)


def phc_adiabatic_limited_group_index(taper_len_m, n_g_in=None):
    """Largest n_g reachable ADIABATICALLY in a taper of this length. The chirp
    rate is set by the taper's own endpoints, so this is solved
    self-consistently (a few fixed-point iterations converge immediately)."""
    n_g_in = PHYS["phc_ng_in"] if n_g_in is None else n_g_in
    a_stop = phc_bandedge_lattice_m()
    a_in = phc_lattice_for_group_index(n_g_in)
    n_g = 50.0
    for _ in range(24):    # contraction is strong; this converges to ~1e-12
        a_out = phc_lattice_for_group_index(n_g)
        da_dz = abs(a_out - a_in) / taper_len_m
        ddelta_dz = (a_stop / a_stop ** 2) * da_dz   # |ddelta/da| = u*lam/a^2 = 1/a_stop at the edge
        n_g = math.sqrt(2.0 * PHYS["phc_ng_coeff"] ** 2 / (a_stop * ddelta_dz))
    return n_g


_TAPER_CACHE = {}


def optimize_phc_taper(n_g_in=None, budget_db=None, ref_db_cm=None):
    """DERIVE the taper's exact length and its achievable minimum group
    velocity, instead of guessing them.

    Two real limits pull in opposite directions:
      * a LONGER taper chirps more gently -> better adiabaticity  (n_g ~ sqrt(L))
      * a LONGER taper spends more path at high n_g -> more disorder
        backscattering                                            (n_g ~ 1/sqrt(L))

    The best taper is the one where they bind simultaneously. That crossing is
    the design point -- and it is the honest answer to 'how slow can the shape
    actually make the light go'.

    Memoised on the spec values it depends on: the scene HUD and the geometry
    builder both call this every frame, and the answer only moves if PHYS does."""
    n_g_in = PHYS["phc_ng_in"] if n_g_in is None else n_g_in
    budget_db = PHYS["phc_taper_loss_budget_db"] if budget_db is None else budget_db
    ref_db_cm = PHYS["phc_loss_db_cm_ref"] if ref_db_cm is None else ref_db_cm
    key = (n_g_in, budget_db, ref_db_cm, PHYS["phc_ng_coeff"], PHYS["phc_u_edge"],
           PHYS["wavelength_nm"], PHYS["phc_loss_ng_ref"])
    if key in _TAPER_CACHE:
        return dict(_TAPER_CACHE[key])

    def dis(L):
        return phc_disorder_limited_group_index(L, budget_db, ref_db_cm)

    lo, hi = 1e-6, 2e-3
    for _ in range(60):    # geometric bisection over a 3-decade bracket
        mid = math.sqrt(lo * hi)
        if phc_adiabatic_limited_group_index(mid, n_g_in) < dis(mid):
            lo = mid
        else:
            hi = mid
    L = math.sqrt(lo * hi)
    out = dict(taper_len_m=L,
               n_g_max=phc_adiabatic_limited_group_index(L, n_g_in),
               n_g_adiabatic=phc_adiabatic_limited_group_index(L, n_g_in),
               n_g_disorder=dis(L))
    _TAPER_CACHE[key] = dict(out)
    return out


def phc_taper_profile(n_points=40, n_g_in=None, taper_len_m=None):
    """The EXACT SHAPE, sampled: for each station along the chirp, the lattice
    constant, the hole radius, the detuning from the local band edge, the
    group index and the local group velocity. This is the table the geometry
    builder draws and the HUD prints -- the model's geometry and its physics
    come from the same function, so they cannot disagree."""
    n_g_in = PHYS["phc_ng_in"] if n_g_in is None else n_g_in
    opt = optimize_phc_taper(n_g_in)
    L = opt["taper_len_m"] if taper_len_m is None else taper_len_m
    a_in = phc_lattice_for_group_index(n_g_in)
    a_out = phc_lattice_for_group_index(opt["n_g_max"])
    rows = []
    for i in range(n_points):
        f = i / max(1, n_points - 1)
        a = a_in + (a_out - a_in) * f          # LINEAR chirp -- the shape
        delta = phc_bandedge_detuning(a)
        n_g = phc_group_index(delta)
        rows.append(dict(z_frac=f, z_m=f * L, a_m=a, r_m=a * PHYS["phc_hole_r_over_a"],
                         delta=delta, n_g=n_g, v_g_m_s=c / n_g))
    return rows, opt


def phc_bandgap_barrier_j(gap_ratio=None, wavelength_m=None):
    """Height of the wall that keeps the stopped column from running off
    forward. Past the stop line there is no guided mode: the packet faces the
    photonic BAND GAP, an energy barrier of order half the gap width,
    dE = hbar * w0 * (gap/midgap) / 2. Real Si photonic crystals have
    gap/midgap ~ 0.2, so this barrier is ~0.15 eV -- enormous compared with
    any photon-photon interaction energy the fluid can build up."""
    gap_ratio = PHYS["phc_gap_ratio"] if gap_ratio is None else gap_ratio
    wavelength_m = PHYS["wavelength_nm"] * NM if wavelength_m is None else wavelength_m
    omega0 = 2.0 * math.pi * c / wavelength_m
    return hbar * omega0 * gap_ratio / 2.0


def waveguide_mode_area_m2(wavelength_m=None, n_slab=None):
    """Diffraction-limited effective area of the W1 guided mode,
    A ~ (lambda/n)^2 / 2 -- ~0.04 um^2 here, matching measured photonic-wire
    mode areas. Every density in this section is per THIS area, not per blade
    cross-section: that distinction is what keeps the numbers honest."""
    wavelength_m = PHYS["wavelength_nm"] * NM if wavelength_m is None else wavelength_m
    n_slab = PHYS["phc_n_slab"] if n_slab is None else n_slab
    return (wavelength_m / n_slab) ** 2 / 2.0


def eit_group_velocity_m_s(store_len_m, optical_depth=None, gamma_hz=None, rabi_hz=None):
    """Dark-state-polariton group velocity in the EIT storage cell. The
    standard EIT delay is  tau = OD * Gamma / Omega_c^2  (angular units), so
    v_g = L/tau. With the control field on but weak this is metres per second
    -- Hau et al. measured 17 m/s in a sodium condensate (Nature 397, 594
    (1999)). Ramping Omega_c -> 0 sends v_g -> 0 EXACTLY: the excitation is
    then a pure atomic spin wave with no propagating photon component."""
    optical_depth = PHYS["eit_optical_depth"] if optical_depth is None else optical_depth
    gamma = 2.0 * math.pi * (PHYS["eit_gamma_hz"] if gamma_hz is None else gamma_hz)
    rabi = 2.0 * math.pi * (PHYS["eit_control_rabi_hz"] if rabi_hz is None else rabi_hz)
    tau = optical_depth * gamma / rabi ** 2
    return store_len_m / tau, tau


def dark_state_mixing_angle_deg(v_g_m_s):
    """v_g = c cos^2(theta) defines the dark-state polariton's mixing angle:
    cos^2(theta) is the photonic fraction, sin^2(theta) the atomic spin-wave
    fraction. theta -> 90 deg is 'the light is now entirely matter, and it is
    not going anywhere' -- the literal form of 'the binding will not let it
    run off'."""
    cos2 = max(0.0, min(1.0, v_g_m_s / c))
    return math.degrees(math.acos(math.sqrt(cos2))), cos2


def stored_photon_density_m3(dopant_density_m3=None, max_excitation_fraction=None):
    """Optimistic collective-memory density ceiling.

    Write/read efficiency is a coupling efficiency, not a storage-density
    multiplier. In a collective EIT memory each stored photon is a spin-wave
    excitation shared by many ions; the Holstein-Primakoff/linear-memory
    picture requires the excited fraction of dopants to remain small. The
    default 1% fraction is an optimistic upper envelope, not a demonstrated
    dense memory operating point."""
    dopant_density_m3 = PHYS["eit_dopant_density_m3"] if dopant_density_m3 is None else dopant_density_m3
    frac = (PHYS["eit_max_spin_excitation_frac"]
            if max_excitation_fraction is None else max_excitation_fraction)
    return dopant_density_m3 * frac


def containment_density_ceiling_m3(barrier_j, mu_j, n_ref_m3):
    """How much light the binding can hold before it spills over the band-edge
    wall. The interaction energy per photon is mu = g*n with g = mu_ref/n_ref,
    so the column stays contained while g*n < dE_barrier, i.e. up to
    n_spill = dE_barrier * n_ref / mu_ref. Below this the packet is HELD; above
    it, it vents forward -- which is exactly the release condition."""
    g = mu_j / n_ref_m3
    return barrier_j / g if g > 0 else float("inf")


def piston_front_velocity_m_s(photon_flux_per_s, n_packed_m3, area_m2):
    """THE PISTON EQUATION -- 'it is only pushed out by more light'.

    The stopped column has group velocity zero: it does not move on its own.
    Photon number is conserved, so every photon that arrives behind it must go
    somewhere, and the only place is the far side of the boundary. The
    stopped/moving interface therefore advances at

        v_front = Phi_in / (n_packed * A)

    -- set purely by the supply rate, not by c. Cut the supply and the front
    stops dead. That is the mechanism the brief describes, written as one
    conservation law."""
    denom = n_packed_m3 * area_m2
    return photon_flux_per_s / denom if denom > 0 else float("inf")


def piston_flux_for_front_speed(v_front_m_s, n_packed_m3, area_m2):
    """Inverse piston equation: the optical power you must supply to make the
    column creep forward at a chosen speed."""
    return v_front_m_s * n_packed_m3 * area_m2


def photon_gas_pressure_pa(n_m3, wavelength_m=None):
    """Isotropic radiation-pressure equivalent of a photon population, P = u/3.
    This is only an energy-density reference. A stored dark-state polariton or
    spin wave is not a simple isotropic photon gas, and even a real photon gas
    has no static shear strength; this number must never be equated with being
    solid or able to parry."""
    wavelength_m = PHYS["wavelength_nm"] * NM if wavelength_m is None else wavelength_m
    return n_m3 * photon_energy_j(wavelength_m) / 3.0


def plasma_group_index(n_e_m3, wavelength_m=None):
    """What happens the instant the packet leaves the medium. In the blade's
    ionised air the group index is n_g = 1/sqrt(1 - w_p^2/w^2). For any
    realistic arc density this is 1 + a few parts per million: the emitted
    light is ordinary light, moving at c. The hold does not survive the exit,
    and the model says so with a number."""
    wavelength_m = PHYS["wavelength_nm"] * NM if wavelength_m is None else wavelength_m
    omega = 2.0 * math.pi * c / wavelength_m
    eps0 = 8.8541878128e-12
    m_e = 9.1093837015e-31
    omega_p = math.sqrt(n_e_m3 * ECHARGE ** 2 / (eps0 * m_e))
    x = (omega_p / omega) ** 2
    return 1.0 / math.sqrt(1.0 - x) if x < 1.0 else float("inf")


def faraday_isolator_length_m(deg_per_cm=None, target_deg=45.0):
    """Length of magneto-optic garnet needed for a true one-way element
    (45 deg of Faraday rotation between crossed polarisers). Reported as the
    ALTERNATIVE directional element -- the built design uses the band-edge
    mirror plus a switched gate instead, which is shorter and needs no magnet."""
    deg_per_cm = PHYS["faraday_deg_per_cm"] if deg_per_cm is None else deg_per_cm
    return target_deg / deg_per_cm * 0.01


def photon_buffer_report(pump_power_w=None):
    """Run the whole buffer -> stop -> bind -> piston chain once, for the
    console report (--buffer), the M overlay, the BUFFER scene HUD and the
    geometry builder. Single source of truth for every number in that scene."""
    wl = PHYS["wavelength_nm"] * NM
    e_ph = photon_energy_j(wl)
    pump_power_w = PHYS["laser_power_w"] if pump_power_w is None else pump_power_w

    # --- stage 1-2: the shape ------------------------------------------------
    rows, opt = phc_taper_profile()
    a_stop = phc_bandedge_lattice_m()
    a_in, a_out = rows[0]["a_m"], rows[-1]["a_m"]
    n_periods = opt["taper_len_m"] / a_stop
    chirp_per_period_m = abs(a_out - a_in) / n_periods
    n_g_max = opt["n_g_max"]
    v_g_taper = c / n_g_max
    compression = n_g_max / PHYS["phc_ng_in"]          # spatial squeeze through the taper
    taper_loss_db = phc_backscatter_loss_db_m(n_g_max) * opt["taper_len_m"]
    ddelta_dz = abs(phc_bandedge_detuning(a_out) - phc_bandedge_detuning(a_in)) / opt["taper_len_m"]
    adiab = phc_taper_adiabaticity(a_stop, n_g_max, ddelta_dz)

    # --- stage 3-4: the stop line and the hold -------------------------------
    store_len = DIMS["buf_store_len_um"] * UM
    area = waveguide_mode_area_m2()
    v_g_eit, eit_delay_s = eit_group_velocity_m_s(store_len)
    theta_on_deg, cos2_on = dark_state_mixing_angle_deg(v_g_eit)
    theta_off_deg, _ = dark_state_mixing_angle_deg(0.0)
    barrier_j = phc_bandgap_barrier_j()
    mu = interaction_chemical_potential_j(PHYS["interaction_blueshift_mev"])
    n_store_cap = stored_photon_density_m3()
    n_spill = containment_density_ceiling_m3(barrier_j, mu, PHYS["n_target_m3"])
    n_held = min(n_store_cap, n_spill)                 # whichever wall is hit first
    held_by = "band-edge barrier" if n_spill < n_store_cap else "dopant density"
    barrier_over_mu = barrier_j / mu
    p_gas = photon_gas_pressure_pa(n_held)
    solid_pct_buffer = solid_pct(p_gas)

    n_stored_photons = n_held * area * store_len
    e_stored_j = n_stored_photons * e_ph

    # --- stage 5: the piston --------------------------------------------------
    flux_pump = pump_power_w / e_ph
    v_front_pump = piston_front_velocity_m_s(flux_pump, n_held, area)
    fill_time_pump = store_len / v_front_pump if v_front_pump > 0 else float("inf")
    v_demo = PHYS["piston_demo_front_m_s"]
    flux_demo = piston_flux_for_front_speed(v_demo, n_held, area)
    power_demo_w = flux_demo * e_ph
    # can the store keep up with the design pump, or must it be cycled?
    cycle_rate_hz = flux_pump / n_stored_photons if n_stored_photons > 0 else float("inf")
    # SATURATION: the piston only exists while the front creeps slower than c.
    # v_front = Phi/(n A) > c means the supply outruns the store's capacity to
    # absorb it -- nothing is held, the light blows straight through. That sets
    # a hard ceiling on how hard ONE buffer channel may be pumped.
    p_max_w = piston_flux_for_front_speed(c, n_held, area) * e_ph
    saturated = v_front_pump > c
    channels_needed = max(1.0, pump_power_w / p_max_w)

    # --- the exit: what survives leaving the medium ---------------------------
    n_g_exit = plasma_group_index(PHYS["arc_plasma_density_m3"])
    exit_speed_frac_c = 1.0 / n_g_exit
    blade_area = math.pi * (DIMS["blade_d_mm"] * MM / 2.0) ** 2
    area_ratio = blade_area / area
    # to hold a full blade at the same density you would need this flux
    flux_blade = piston_flux_for_front_speed(v_demo, n_held, blade_area)
    power_blade_w = flux_blade * e_ph

    return dict(
        # shape
        a_stop_nm=a_stop / NM, a_in_nm=a_in / NM, a_out_nm=a_out / NM,
        chirp_total_nm=abs(a_out - a_in) / NM,
        chirp_per_period_pm=chirp_per_period_m * 1e12,
        taper_len_um=opt["taper_len_m"] * 1e6, taper_len_m=opt["taper_len_m"],
        taper_periods=n_periods,
        hole_d_in_nm=2.0 * rows[0]["r_m"] / NM, hole_d_out_nm=2.0 * rows[-1]["r_m"] / NM,
        n_g_in=PHYS["phc_ng_in"], n_g_max=n_g_max,
        n_g_adiabatic=opt["n_g_adiabatic"], n_g_disorder=opt["n_g_disorder"],
        limits_agree=abs(opt["n_g_adiabatic"] - opt["n_g_disorder"]) / n_g_max < 1e-3,
        v_g_taper_m_s=v_g_taper, v_g_taper_frac_c=v_g_taper / c,
        compression=compression, taper_loss_db=taper_loss_db, adiabaticity=adiab,
        taper_model_scope=("conservative first-order local adiabatic/disorder screen; "
                           "not a full coupled-mode inverse taper design"),
        disorder_loss_is_upper_bound=True,
        disorder_scaling_extrapolated=True,
        crystal_alone_stops=(n_g_max > 1e6),
        # stop + hold
        store_len_um=store_len * 1e6, mode_area_m2=area, mode_area_um2=area * 1e12,
        v_g_eit_m_s=v_g_eit, eit_delay_s=eit_delay_s,
        n_g_eit=c / v_g_eit if v_g_eit > 0 else float("inf"),
        theta_on_deg=theta_on_deg, photon_fraction_on=cos2_on, theta_off_deg=theta_off_deg,
        storage_demo_s=PHYS["eit_storage_demo_s"], storage_design_s=PHYS["eit_storage_design_s"],
        barrier_j=barrier_j, barrier_ev=barrier_j / ECHARGE,
        mu_j=mu, barrier_over_mu=barrier_over_mu, contained=(barrier_over_mu > 1.0),
        n_store_cap_m3=n_store_cap, n_spill_m3=n_spill, n_held_m3=n_held, held_by=held_by,
        spin_excitation_fraction_limit=PHYS["eit_max_spin_excitation_frac"],
        effective_spin_excitation_fraction=(n_held / PHYS["eit_dopant_density_m3"]),
        storage_density_is_optimistic_upper_envelope=True,
        memory_write_efficiency=PHYS["eit_write_efficiency"],
        in_solid_band=(1e20 <= n_held <= 1e25),  # legacy key; density band only
        density_in_target_band=(1e20 <= n_held <= 1e25),
        density_band_does_not_imply_solid=True,
        gas_pressure_pa=p_gas, solid_pct_buffer=solid_pct_buffer,  # legacy reference-scale keys
        radiation_pressure_equivalent_pa=p_gas,
        solid_pct_reference=solid_pct_buffer,
        pressure_is_not_shear_strength=True,
        solidness_metric_physical=False,
        static_shear_strength_pa=0.0,
        n_stored_photons=n_stored_photons, e_stored_j=e_stored_j,
        # piston
        pump_power_w=pump_power_w, flux_pump_per_s=flux_pump,
        v_front_pump_m_s=v_front_pump, v_front_pump_frac_c=v_front_pump / c,
        fill_time_pump_s=fill_time_pump, cycle_rate_hz=cycle_rate_hz,
        v_demo_m_s=v_demo, power_demo_w=power_demo_w,
        piston_is_flux_limited=(v_front_pump < c),
        piston_max_pump_w=p_max_w, saturated=saturated,
        channels_needed=channels_needed,
        # exit / honest walls
        n_g_exit=n_g_exit, n_g_exit_minus_1=n_g_exit - 1.0,
        exit_speed_frac_c=exit_speed_frac_c,
        blade_area_m2=blade_area, area_ratio=area_ratio,
        power_blade_w=power_blade_w,
        faraday_len_um=faraday_isolator_length_m() * 1e6,
        gate_len_um=DIMS["buf_gate_len_um"],
        mirror_reflectivity_db=phc_mirror_reflectivity_db(),
        mirror_periods=DIMS["buf_mirror_len_um"] * UM / a_stop,
    )


# =============================================================================
# SECTION 4b-2 -- DRIVING THE VELOCITY TO ZERO
#                 ("hold it stationary" -- how close to 0 can it actually get?)
# =============================================================================
#
# Section 4b-1 gets the light from c down to metres per second and then asserts
# that switching the control field off makes v_g zero. That assertion is where
# the honesty runs out, so this section replaces it with a derivation and finds
# the real floor. Three limits the first pass did not enforce:
#
#   1. SLOW light cannot be made arbitrarily slow by turning the control field
#      down, because the EIT transparency window narrows with it. The product
#      of group delay and transparency bandwidth is fixed at sqrt(OD) -- a
#      pulse can only be delayed by sqrt(OD) of its own duration. So
#          v_g,min = L * dw_signal / sqrt(OD)
#      and the ONLY ways to go slower are a narrower signal (a longer pulse,
#      which needs a longer-lived memory) or a deeper medium. Slowness is
#      bought with coherence time, never with laser power.
#
#   2. STOPPED light is exactly zero only for an exactly-zero control field.
#      Real switches have finite extinction, and v_g scales with control
#      INTENSITY, so the residual velocity is simply the on-state velocity
#      divided by the extinction ratio. That is the honest "how close to zero":
#      an engineering number traceable to a component spec.
#
#   3. Host-ion zero-point vibration is only a reference scale, not a floor on
#      the collective spin wave's position. The real floor is set by switch
#      leakage, decoherence, material imperfections and thermal motion -- harder
#      limits that this optimistic composite model does not claim to overcome.

def eit_transparency_bandwidth_hz(rabi_hz=None, gamma_hz=None, optical_depth=None):
    """Width of the EIT transparency window, dw = Omega_c^2 / (Gamma sqrt(OD))
    (Fleischhauer, Imamoglu & Marangos, Rev. Mod. Phys. 77, 633 (2005)).
    Turning the control field down to slow the light also NARROWS this window
    -- that trade is the whole reason slow light has a floor."""
    rabi = 2.0 * math.pi * (PHYS["eit_control_rabi_hz"] if rabi_hz is None else rabi_hz)
    gamma = 2.0 * math.pi * (PHYS["eit_gamma_hz"] if gamma_hz is None else gamma_hz)
    od = PHYS["eit_optical_depth"] if optical_depth is None else optical_depth
    return rabi ** 2 / (gamma * math.sqrt(od)) / (2.0 * math.pi)


def eit_delay_bandwidth_product(optical_depth=None):
    """tau_delay * dw_transparency = sqrt(OD) in angular-frequency units -- the
    control-field dependence cancels. This is THE limit on slow light: a pulse can be held
    back by sqrt(OD) of its own length and no further, however weak the control
    beam. Everything about 'how slow' reduces to this one number."""
    od = PHYS["eit_optical_depth"] if optical_depth is None else optical_depth
    return math.sqrt(od)


def eit_min_group_velocity_m_s(store_len_m, signal_bandwidth_hz, optical_depth=None):
    """The slowest a PROPAGATING dark-state polariton can go while its pulse
    still fits through the transparency window:

        v_g,min = L * (2 pi * f_signal) / sqrt(OD)

    Here f_signal is in Hz and 2 pi f_signal is the angular spectral width used
    by the EIT delay-bandwidth product. Note what this says: halve the signal
    bandwidth and you halve the velocity.
    A pulse can be no longer than the medium can remember, so the coherence
    time -- not the laser -- sets how slow light can be made to crawl."""
    od = PHYS["eit_optical_depth"] if optical_depth is None else optical_depth
    return store_len_m * (2.0 * math.pi * signal_bandwidth_hz) / math.sqrt(od)


def eit_min_control_rabi_hz(signal_bandwidth_hz, gamma_hz=None, optical_depth=None):
    """Weakest control field that still passes a signal of this bandwidth:
    Omega_min = sqrt(dw_signal * Gamma * sqrt(OD)). Turn it below this and the
    pulse is simply absorbed rather than slowed."""
    gamma = 2.0 * math.pi * (PHYS["eit_gamma_hz"] if gamma_hz is None else gamma_hz)
    od = PHYS["eit_optical_depth"] if optical_depth is None else optical_depth
    dw = 2.0 * math.pi * signal_bandwidth_hz
    return math.sqrt(dw * gamma * math.sqrt(od)) / (2.0 * math.pi)


def residual_group_velocity_m_s(v_on_m_s, extinction_db=None):
    """THE 'how close to zero' NUMBER. In storage the control field is switched
    off, but only to within a real switch's extinction ratio. Since
    v_g = c cos^2(theta) ~ Omega_c^2, and Omega_c^2 is proportional to control
    INTENSITY, an extinction of X dB divides the velocity by 10^(X/10).

    So the stored column is not exactly stationary -- it is stationary to a
    figure set by a component datasheet, which is a far more useful statement
    than 'zero'."""
    extinction_db = PHYS["eit_control_extinction_db"] if extinction_db is None else extinction_db
    return v_on_m_s / (10.0 ** (extinction_db / 10.0))


def zero_point_displacement_m(mass_amu=None, debye_temp_k=None):
    """RMS zero-point displacement scale of a host lattice ion,
    u = sqrt(hbar / (2 m w_D)) with w_D = k_B Theta_D / hbar.

    This is only a reference vibrational scale. It is NOT a fundamental floor
    on the position of a collective dark-state spin wave: that position is a
    coherence of many ions, not the mechanical position of one ion. Comparing
    residual drift with u is illustrative; it must not be used to declare
    stationary light 'below the resolution of the concept'."""
    mass_amu = PHYS["host_ion_mass_amu"] if mass_amu is None else mass_amu
    debye_temp_k = PHYS["host_debye_temp_k"] if debye_temp_k is None else debye_temp_k
    m = mass_amu * 1.66053906892e-27
    omega_d = KB * debye_temp_k / hbar
    return math.sqrt(hbar / (2.0 * m * omega_d))


def piston_quantum_floor_m_s(hold_time_s, n_packed_m3, area_m2):
    """Reference piston rate for one photon arriving per hold time. This is a
    discreteness reference, not a quantum-mechanical floor: sub-single-photon
    average rates remain meaningful statistically, while individual arrivals
    are quantum events."""
    return piston_front_velocity_m_s(1.0 / hold_time_s, n_packed_m3, area_m2)


def phc_best_case_group_index():
    """How slow the CRYSTAL stage could get with best-reported fabrication.
    Worth computing because the answer is 'barely better': the optimum scales
    only as (budget / loss)^(1/4), so an 8x loss improvement and a 3.3x looser
    budget together buy about 2.3x. The crystal cannot approach zero, and this
    quantifies exactly how firmly it cannot."""
    return optimize_phc_taper(budget_db=PHYS["phc_loss_budget_max_db"],
                              ref_db_cm=PHYS["phc_loss_db_cm_best"])


def zero_velocity_report():
    """The full 'as close to zero as possible' ladder: every stage, its floor,
    what sets that floor, and where the chain stops being able to improve.
    Feeds --buffer, the BUFFER scene HUD and the M overlay."""
    buf = photon_buffer_report()
    store_len = DIMS["buf_store_len_um"] * UM

    # --- stage 1: the crystal, at nominal and at best-reported fabrication ---
    best = phc_best_case_group_index()
    v_crystal = buf["v_g_taper_m_s"]
    v_crystal_best = c / best["n_g_max"]

    # --- stage 2: slow light, bounded by the delay-bandwidth product --------
    od_nom = PHYS["eit_optical_depth"]
    od_max = PHYS["eit_od_max"]
    dbp_nom = eit_delay_bandwidth_product(od_nom)
    dbp_max = eit_delay_bandwidth_product(od_max)
    v_eit_nominal = buf["v_g_eit_m_s"]

    # is the nominal design point even legal? its pulse must fit the window.
    bw_nominal = eit_transparency_bandwidth_hz()
    # slowest legal crawl: longest pulse the memory can hold, deepest medium
    t_hold_demo = PHYS["eit_storage_demo_s"]      # demonstrated LIGHT storage
    t_hold_max = PHYS["eit_spin_t2_s"]            # demonstrated SPIN coherence ceiling
    v_slow_demo = eit_min_group_velocity_m_s(store_len, 1.0 / t_hold_demo, od_max)
    v_slow_best = eit_min_group_velocity_m_s(store_len, 1.0 / t_hold_max, od_max)
    rabi_min_hz = eit_min_control_rabi_hz(1.0 / t_hold_max, optical_depth=od_max)
    # self-consistency: the packet compresses to L/sqrt(OD) inside the medium
    packet_len_m = store_len / dbp_max

    # --- stage 3: storage, bounded by control-field extinction --------------
    ext_db = PHYS["eit_control_extinction_db"]
    v_res_demo = residual_group_velocity_m_s(v_slow_demo, ext_db)
    v_res_best = residual_group_velocity_m_s(v_slow_best, ext_db)
    drift_demo = v_res_demo * t_hold_demo
    drift_best = v_res_best * t_hold_max
    # An invariant worth noticing: the drift over the WHOLE hold is
    #   d = v_res * t = [L (2 pi / t) / sqrt(OD)] / X * t = 2 pi L / (sqrt(OD) X)
    # -- the hold time cancels, because crawling slower requires a
    # proportionally longer pulse. Holding for six hours is therefore no worse
    # than holding for one second: to make the column MORE stationary you
    # shorten the store, deepen the medium, or buy a better switch. Duration is
    # free. (Computed independently here as a cross-check on the ladder above.)
    drift_invariant = (2.0 * math.pi * store_len / dbp_max) / (10.0 ** (ext_db / 10.0))

    # --- the floor: below the host ions' own zero-point spread --------------
    u_zp = zero_point_displacement_m()
    below_zp_reference = drift_best < u_zp
    zp_reference_ratio = u_zp / drift_best if drift_best > 0 else float("inf")
    stationary_to_store = drift_best < 1e-6 * store_len

    # --- the piston at its one-photon-per-hold reference rate ------------------------
    v_piston_floor = piston_quantum_floor_m_s(t_hold_max, buf["n_held_m3"], buf["mode_area_m2"])
    piston_advance_m = v_piston_floor * t_hold_max

    return dict(
        # crystal
        store_len_m=store_len, store_len_um=store_len * 1e6,
        v_crystal_m_s=v_crystal, v_crystal_frac_c=v_crystal / c,
        n_g_crystal=buf["n_g_max"],
        v_crystal_best_m_s=v_crystal_best, n_g_crystal_best=best["n_g_max"],
        crystal_best_gain=best["n_g_max"] / buf["n_g_max"],
        taper_len_best_um=best["taper_len_m"] * 1e6,
        # slow light
        od_nominal=od_nom, od_max=od_max, dbp_nominal=dbp_nom, dbp_max=dbp_max,
        v_eit_nominal_m_s=v_eit_nominal, eit_window_nominal_hz=bw_nominal,
        v_slow_demo_m_s=v_slow_demo, v_slow_best_m_s=v_slow_best,
        v_slow_best_nm_s=v_slow_best * 1e9,
        rabi_min_hz=rabi_min_hz, packet_len_um=packet_len_m * 1e6,
        hold_demo_s=t_hold_demo, hold_max_s=t_hold_max,
        # storage residual
        extinction_db=ext_db,
        v_res_demo_m_s=v_res_demo, v_res_best_m_s=v_res_best,
        drift_demo_m=drift_demo, drift_best_m=drift_best,
        drift_best_fm=drift_best * 1e15,
        drift_invariant_m=drift_invariant,
        drift_is_hold_independent=(abs(drift_invariant - drift_best) / drift_best < 1e-9),
        orders_below_c=math.log10(c / v_res_best) if v_res_best > 0 else float("inf"),
        # the floor
        zero_point_m=u_zp, zero_point_pm=u_zp * 1e12,  # legacy reference-scale keys
        host_zero_point_reference_m=u_zp,
        below_zero_point_floor=below_zp_reference,  # legacy alias; illustrative reference only
        below_host_zero_point_reference=below_zp_reference,
        floor_margin=zp_reference_ratio,  # legacy alias; illustrative reference only
        host_zero_point_ratio=zp_reference_ratio,
        stationary_to_store_length=stationary_to_store,
        # piston
        v_piston_floor_m_s=v_piston_floor, piston_advance_pm=piston_advance_m * 1e12,
        piston_floor_is_reference_not_quantum_limit=True,
        # verdicts
        crystal_can_stop=False,
        storage_is_stationary=stationary_to_store,
        storage_stationary_conditional=stationary_to_store,
        storage_stationary_demonstrated=False,
        zero_point_is_not_position_floor=True,
        eit_material_composite=True,
        eit_materials_note=("OD_max from cold Rb (Hsiao 2018), T2 from Eu:Y2SiO5 "
                            "(Zhong 2015), dopant density from Pr:Y2SiO5 -- best of "
                            "each, not one system"),
        duty_switching_ns=PHYS.get("shutter_open_s", 1e-9) * 1e9,
        duty_switching_note=("EO gate opens/closes in ~1 ns -- far below the 20 ms "
                             "flicker period, so the eye never sees the switch"),
    )


# =============================================================================
# SECTION 4b-3 -- BEAM STABILIZATION, AND CLOSING THE EXIT GAP
#                 (what makes the emitted column a BEAM, and how much of the
#                  "it is just light again once it leaves" wall can be removed)
# =============================================================================
#
# Two loose ends from Sections 4b-1/4b-2, both named in the design brief and
# both left as prose rather than numbers until now:
#
#   (a) "BEAM STABILIZATION BINDING". A column of light does not stay a column
#       on its own -- diffraction spreads it, and fast. The real mechanism that
#       holds a beam together is the balance between that spreading and the
#       nonlinear self-focusing the binding medium supplies. Above the critical
#       power P_cr = 3.77 lambda^2 / (8 pi n0 n2) the two cancel exactly and the
#       beam self-traps: it propagates without spreading. This is standard
#       nonlinear optics, and it is the difference between "a beam" and "a
#       diverging glow".
#
#   (b) THE EXIT GAP -- the largest number left in the model. Everything the
#       buffer achieves is undone the moment the column leaves the crystal,
#       because in air the group index is 1 + 3e-6. The honest way to shrink
#       that is not to argue with it but to make the blade channel itself a
#       slow-light medium: seed the column with a dilute alkali vapour and run
#       EIT in the open. The required densities turn out to be undemanding.
#       The wall that survives is thermal, and it is computed below rather
#       than asserted -- it is also the reason the slow blade and the hot
#       cutting blade cannot be the same object.

def self_focusing_critical_power_w(n0=None, n2=None, wavelength_m=None):
    """P_cr = 3.77 lambda^2 / (8 pi n0 n2) -- the power at which nonlinear
    self-focusing exactly cancels diffraction and the beam becomes
    self-trapped. THIS is 'the binding stabilizes the beam', quantified.

    Sanity anchor: evaluated for air this returns ~3 GW at 800 nm, which is the
    measured femtosecond-filamentation threshold -- so the formula is calibrated
    against a known experimental number, not just asserted."""
    n0 = PHYS["medium_n0"] if n0 is None else n0
    n2 = PHYS["kerr_n2_m2_per_w"] if n2 is None else n2
    wavelength_m = PHYS["wavelength_nm"] * NM if wavelength_m is None else wavelength_m
    return 3.77 * wavelength_m ** 2 / (8.0 * math.pi * n0 * n2)


def rayleigh_range_m(waist_m, n0=1.0, wavelength_m=None):
    """z_R = pi w0^2 n0 / lambda: the distance over which an UNBOUND beam
    doubles its area. This is what the binding has to beat -- and for a
    blade-thin column it is embarrassingly short."""
    wavelength_m = PHYS["wavelength_nm"] * NM if wavelength_m is None else wavelength_m
    return math.pi * waist_m ** 2 * n0 / wavelength_m


def beam_self_trapping_ratio(power_w, n0=None, n2=None, wavelength_m=None):
    """P / P_cr. Above 1 the beam self-traps and holds its own shape; below it,
    it diffracts apart no matter how dense it was when it left."""
    return power_w / self_focusing_critical_power_w(n0, n2, wavelength_m)


def filament_power_w(clamp_i_w_m2=None, diameter_m=None):
    """Power carried by a self-guided air filament at its clamped intensity.
    Femtosecond filaments are the real, demonstrated case of a free-standing,
    self-stabilized column of light in open air -- they self-guide for hundreds
    of metres, far past their Rayleigh range. Whatever else is aspirational,
    THIS part of 'a beam that holds itself together' genuinely exists."""
    clamp = PHYS["filament_clamp_i_w_m2"] if clamp_i_w_m2 is None else clamp_i_w_m2
    d = (PHYS["filament_diameter_um"] * UM) if diameter_m is None else diameter_m
    return clamp * math.pi * (d / 2.0) ** 2


def resonant_cross_section_m2(wavelength_m=None):
    """sigma = 3 lambda^2 / (2 pi), the resonant absorption cross-section of a
    two-level atom -- what sets how much vapour an optical depth costs."""
    wavelength_m = PHYS["wavelength_nm"] * NM if wavelength_m is None else wavelength_m
    return 3.0 * wavelength_m ** 2 / (2.0 * math.pi)


def seed_density_for_od_m3(optical_depth, length_m, wavelength_m=None):
    """Vapour density needed to give a seeded blade column a chosen optical
    depth: n = OD / (sigma L). The answer is the pleasant surprise of this
    section -- a metre of blade needs a very DILUTE vapour."""
    return optical_depth / (resonant_cross_section_m2(wavelength_m) * length_m)


def doppler_width_hz(temp_k, mass_amu, wavelength_m=None):
    """Doppler FWHM of an atomic line, dv = sqrt(8 kT ln2 / (m lambda^2)).
    This is the thermal wall on the seeded blade: EIT needs the transparency
    window to survive, and the window is destroyed once thermal motion smears
    the line far past it. Comparing this to the EIT window is what decides
    whether a slow-light blade and a hot cutting blade can be the same object.
    (They cannot, and this function is why.)"""
    wavelength_m = PHYS["wavelength_nm"] * NM if wavelength_m is None else wavelength_m
    m = mass_amu * 1.66053906892e-27
    return math.sqrt(8.0 * KB * temp_k * math.log(2.0) / (m * wavelength_m ** 2))


def beam_stabilization_report(blade_len_m=None, blade_d_mm=None):
    """Beam stabilization + how much of the exit gap can actually be closed,
    and the honest residual. Feeds --buffer, the BUFFER HUD and the M overlay."""
    blade_len_m = DIMS["blade_len_m"] if blade_len_m is None else blade_len_m
    blade_d_mm = DIMS["blade_d_mm"] if blade_d_mm is None else blade_d_mm

    # --- (a) BEAM STABILIZATION -------------------------------------------
    waist = PHYS["beam_waist_free_um"] * UM
    z_r = rayleigh_range_m(waist, 1.0)
    spread_ratio = blade_len_m / z_r          # how badly it diffracts over a blade
    p_cr_medium = self_focusing_critical_power_w(PHYS["medium_n0"], PHYS["kerr_n2_m2_per_w"])
    p_cr_air = self_focusing_critical_power_w(1.0, PHYS["air_n2_m2_per_w"])
    p_fil = filament_power_w()
    fil_ratio = p_fil / p_cr_air
    # the design's own pump against the binding medium's threshold
    trapped_in_medium = beam_self_trapping_ratio(PHYS["laser_power_w"],
                                                 PHYS["medium_n0"], PHYS["kerr_n2_m2_per_w"])

    # --- (b) CLOSING THE EXIT GAP: seed the open column --------------------
    od = PHYS["seed_blade_od"]
    n_seed = seed_density_for_od_m3(od, blade_len_m)
    # a reference: alkali vapour density at a modest oven temperature is ~1e17
    seed_is_dilute = n_seed < 1e17
    pulse_s = PHYS["seed_blade_pulse_s"]
    v_seeded = eit_min_group_velocity_m_s(blade_len_m, 1.0 / pulse_s, od)
    n_g_seeded = c / v_seeded if v_seeded > 0 else float("inf")
    # against the unseeded plasma column this model already computes
    n_g_plasma = plasma_group_index(PHYS["arc_plasma_density_m3"])
    gap_closed = (n_g_seeded - 1.0) / (n_g_plasma - 1.0)

    # --- the residual wall: it is THERMAL ----------------------------------
    eit_window_hz = eit_transparency_bandwidth_hz(optical_depth=od)
    dopp_warm = doppler_width_hz(PHYS["seed_vapour_temp_k"], PHYS["seed_species_amu"])
    dopp_plasma = doppler_width_hz(PHYS["plasma_temp_K"], PHYS["seed_species_amu"])
    warm_ratio = dopp_warm / eit_window_hz
    plasma_ratio = dopp_plasma / eit_window_hz
    # Doppler-free (co-propagating, velocity-selective) EIT recovers the warm
    # case; nothing recovers the 7500 K case.
    warm_recoverable = warm_ratio < 1e5
    coexists_with_cutting_blade = plasma_ratio < 1.0

    return dict(
        # stabilization
        waist_um=waist * 1e6, rayleigh_m=z_r, spread_ratio=spread_ratio,
        diffracts_without_binding=(spread_ratio > 1.0),
        p_cr_medium_w=p_cr_medium, p_cr_air_w=p_cr_air,
        p_cr_air_gw=p_cr_air / 1e9,
        trapped_in_medium=trapped_in_medium,
        kerr_dn_at_waist=kerr_index_shift(
            PHYS["kerr_n2_m2_per_w"],
            2.0 * PHYS["laser_power_w"] / (math.pi * waist ** 2)),
        beam_is_stabilized=(trapped_in_medium >= 1.0),  # conditional, inside the nonlinear medium only
        beam_is_stabilized_in_medium=(trapped_in_medium >= 1.0),
        continuous_self_trapping_ratio_air=(PHYS["laser_power_w"] / p_cr_air if p_cr_air > 0 else 0.0),
        beam_is_stabilized_open_air=False,
        filament_is_peak_power_regime=True,
        continuous_filament_supported=False,
        filament_power_w=p_fil, filament_power_gw=p_fil / 1e9,
        filament_ratio=fil_ratio, filament_real=(fil_ratio >= 1.0),
        filament_dia_um=PHYS["filament_diameter_um"],
        # exit gap
        blade_len_m=blade_len_m, seed_od=od, seed_density_m3=n_seed,
        seed_is_dilute=seed_is_dilute,
        seed_pulse_s=pulse_s, v_seeded_m_s=v_seeded, n_g_seeded=n_g_seeded,
        seeded_frac_c=v_seeded / c,
        n_g_plasma=n_g_plasma, gap_closed_factor=gap_closed,
        orders_gap_closed=math.log10(gap_closed) if gap_closed > 0 else 0.0,
        # residual thermal wall
        eit_window_hz=eit_window_hz,
        doppler_warm_hz=dopp_warm, doppler_plasma_hz=dopp_plasma,
        warm_ratio=warm_ratio, plasma_ratio=plasma_ratio,
        warm_recoverable=warm_recoverable,
        coexists_with_cutting_blade=coexists_with_cutting_blade,
    )


# =============================================================================
# SECTION 4b-4 -- THE LAST WALL, AND WHETHER IT IS ACTUALLY A WALL
#                 (hold-or-cut: two escape routes, both computed)
# =============================================================================
#
# Section 4b-3 ended on "the residual is a temperature: hold the beam or cut
# with it, but not both." That is a strong claim, and a strong claim deserves a
# search for the way around it rather than a full stop. There are exactly two
# ways to put a cold coherent medium and a hot cutting plasma in the same
# device: separate them in TIME, or separate them in SPACE. Both are computed
# here, and they do not come out the same way.
#
#   ROUTE A -- TIME. Hold cold, then pulse the cutting plasma, fast enough that
#     the eye fuses it into a continuous blade. The model already has the
#     machinery (flicker fusion, cavity-dump rep rate). The cost is NOT the
#     pulsing: it comes from Section 4b-2's own delay-bandwidth result. Slow
#     light needs a long pulse, and chopping the blade at 50 Hz caps the pulse
#     at 20 ms, which caps how slow the light can be made to go. That is a real,
#     quantified penalty. The larger uncertainty is the undemonstrated open-column
#     cold-vapour/plasma sequencing, so any positive result is frontier arithmetic.
#
#   ROUTE B -- SPACE. A cold slow-light core inside a hot cutting sheath (the
#     geometry the BINDING scene already draws). This one genuinely fails, and
#     not for the reason one would guess: a dilute vapour is optically thin
#     off-resonance, so radiation is not what kills it. Convective mixing is,
#     and it does so in well under a microsecond.

def thermal_speed_m_s(temp_k, mass_amu):
    """RMS thermal speed sqrt(3kT/m) -- how fast a hot column takes itself
    apart, and how fast hot and cold gas mix if you try to keep them adjacent."""
    return math.sqrt(3.0 * KB * temp_k / (mass_amu * 1.66053906892e-27))


def convective_mixing_time_s(gap_m, temp_k, mass_amu):
    """Time for hot sheath gas to cross a gap and destroy a cold core beside it.
    This, not radiation, is what rules out the concentric geometry."""
    return gap_m / thermal_speed_m_s(temp_k, mass_amu)


def column_refill_mass_kg(length_m, diameter_m, density_m3, mass_amu):
    """Mass of seed vapour needed to fill the blade column once. Relevant
    because a time-multiplexed blade blows its own column apart every cycle and
    must re-seed -- so the question is whether that resupply is affordable."""
    volume = math.pi * (diameter_m / 2.0) ** 2 * length_m
    return volume * density_m3 * mass_amu * 1.66053906892e-27


def duty_cycle_blade_report(blade_len_m=None, blade_d_mm=None):
    """Can one object both hold slowed light AND cut? Route A (time) and
    Route B (space), each carried to a number."""
    blade_len_m = DIMS["blade_len_m"] if blade_len_m is None else blade_len_m
    blade_d_mm = DIMS["blade_d_mm"] if blade_d_mm is None else blade_d_mm
    od = PHYS["seed_blade_od"]
    amu = PHYS["seed_species_amu"]

    # --- ROUTE A: separate them in TIME -----------------------------------
    fusion_hz = PHYS.get("duty_cycle_rate_hz", 2.0 * PHYS["human_flicker_fusion_hz"])
    fusion_threshold_hz = PHYS["human_flicker_fusion_hz"]
    period_s = 1.0 / fusion_hz
    continuous_to_eye = flicker_appears_continuous(fusion_hz, fusion_threshold_hz)
    # uninterrupted (Section 4b-3) vs. capped by the duty cycle
    v_free = eit_min_group_velocity_m_s(blade_len_m, 1.0 / PHYS["seed_blade_pulse_s"], od)
    v_duty = eit_min_group_velocity_m_s(blade_len_m, 1.0 / period_s, od)
    penalty = v_duty / v_free if v_free > 0 else float("inf")
    still_slow = c / v_duty if v_duty > 0 else float("inf")
    # The hot phase blows the column apart. Reusing those same heated atoms is
    # hopeless: at the dilute optical-depth density their kinetic mean free path
    # is kilometres, so collisional rethermalisation takes seconds. The only
    # arithmetic escape is a distributed injector that replaces them with an
    # already-cold vapour after the plasma phase. Model that stricter bottleneck
    # explicitly: neutral recombination plus ballistic refill of the column
    # radius at the warm-vapour thermal speed. This is an idealized in-principle
    # check, not a demonstrated open-column sequencer.
    v_th_hot = thermal_speed_m_s(PHYS["plasma_temp_K"], amu)
    v_th_warm = thermal_speed_m_s(PHYS["seed_vapour_temp_k"], amu)
    blowout_m = v_th_hot * period_s
    n_seed = seed_density_for_od_m3(od, blade_len_m)
    refill_kg = column_refill_mass_kg(blade_len_m, blade_d_mm * MM, n_seed, amu)
    refill_kg_s = refill_kg * fusion_hz
    refill_ug_hr = refill_kg_s * 3600.0 * 1e9      # kg/s -> micrograms per hour
    resupply_negligible = refill_kg_s < 1e-9
    sigma_coll = PHYS["seed_collision_sigma_m2"]
    collision_mfp_m = (1.0 / (n_seed * sigma_coll)) if n_seed > 0 and sigma_coll > 0 else float("inf")
    collisions_to_thermalize = 5.0                 # order-of-magnitude equipartition requirement
    thermalization_time_s = (collisions_to_thermalize * collision_mfp_m / v_th_hot
                             if v_th_hot > 0 else float("inf"))
    collisional_recovery_possible = thermalization_time_s < 0.1 * period_s
    blade_radius_m = blade_d_mm * MM / 2.0
    refill_crossing_time_s = (blade_radius_m / v_th_warm) if v_th_warm > 0 else float("inf")
    recombination_time_s = PHYS["plasma_recomb_time_s"]
    cold_state_prep_time_s = refill_crossing_time_s + recombination_time_s
    cold_injection_fast_enough = cold_state_prep_time_s < 0.1 * period_s
    route_a_arithmetic_possible = (continuous_to_eye and resupply_negligible and v_duty < 1e3
                                   and cold_injection_fast_enough)
    # Legacy/internal name: it means only that the idealized timing arithmetic
    # closes. No distributed, uniform, neutral-vapour injector cycling opposite
    # a hot free-air plasma has been demonstrated.
    route_a_works = route_a_arithmetic_possible
    route_a_demonstrated = False

    # --- ROUTE B: separate them in SPACE ----------------------------------
    gap_m = (blade_d_mm * MM) / 30.0     # a ~1 mm core-to-sheath standoff
    t_mix = convective_mixing_time_s(gap_m, PHYS["plasma_temp_K"], amu)
    mix_frac_of_cycle = t_mix / period_s
    # radiation is the intuitive culprit but is NOT the one that bites
    sheath_flux = SIGMA_SB * PHYS["plasma_temp_K"] ** 4
    route_b_works = t_mix > period_s

    return dict(
        fusion_hz=fusion_hz, fusion_threshold_hz=fusion_threshold_hz,
        period_s=period_s, continuous_to_eye=continuous_to_eye,
        v_free_m_s=v_free, v_duty_m_s=v_duty, slowing_penalty=penalty,
        duty_below_c=still_slow,
        v_th_hot_m_s=v_th_hot, blowout_m=blowout_m,
        refill_kg=refill_kg, refill_pg=refill_kg * 1e15,
        refill_kg_s=refill_kg_s, refill_ug_hr=refill_ug_hr,
        resupply_negligible=resupply_negligible,
        seed_density_m3=n_seed, collision_mfp_m=collision_mfp_m,
        collisions_to_thermalize=collisions_to_thermalize,
        thermalization_time_s=thermalization_time_s,
        collisional_recovery_possible=collisional_recovery_possible,
        v_th_warm_m_s=v_th_warm,
        refill_crossing_time_s=refill_crossing_time_s,
        recombination_time_s=recombination_time_s,
        cold_state_prep_time_s=cold_state_prep_time_s,
        cold_injection_fast_enough=cold_injection_fast_enough,
        route_a_arithmetic_possible=route_a_arithmetic_possible,
        route_a_demonstrated=route_a_demonstrated,
        thermal_recovery_possible=cold_injection_fast_enough,  # legacy alias
        route_a_works=route_a_works,
        gap_mm=gap_m * 1000.0, mixing_time_s=t_mix, mixing_time_us=t_mix * 1e6,
        mix_frac_of_cycle=mix_frac_of_cycle, sheath_flux_w_m2=sheath_flux,
        route_b_works=route_b_works,
        hold_and_cut_arithmetic_possible=(route_a_arithmetic_possible or route_b_works),
        hold_and_cut_possible=False,
        hold_and_cut_status=("FRONTIER -- idealized cold-injection timing can close on paper, "
                             "but open-column neutral-vapour sequencing is undemonstrated"),
    )


# =============================================================================
# SECTION 4b-5 -- REQUIREMENT TRACEABILITY AUDIT
# =============================================================================
# "Ensure that all details are in the model and program." This walks the design
# brief clause by clause and, for each, names the mechanism, the function that
# computes it, the number it produces, and whether it is met. It is a coverage
# report: anything not implemented would show up here as a gap rather than
# quietly not existing.

def requirement_audit():
    """Clause-by-clause coverage of the brief. Returns rows:
    (clause, mechanism, function, computed value, model-check, evidence-tag).
    Coverage means the clause is represented by a real computation; the
    evidence tag separately prevents 'implemented in the model' from being
    misread as 'demonstrated hardware'."""
    r = photon_buffer_report()
    z = zero_velocity_report()
    bs = beam_stabilization_report()
    d = duty_cycle_blade_report()
    mb = hilt_mass_budget()
    hyb = hilt_hybrid_stack_report()
    glv = thermal_glove_report()
    hc = heat_cone_report()
    frpt = full_feasibility_report()
    fuelr = fuel_regeneration_report()
    pk = hilt_packaging_report()
    rows = [
        ("the exact shape of the photonic crystal buffering",
         "chirped W1 line-defect: a(z) grows so the band edge sinks onto w0",
         "phc_taper_profile / optimize_phc_taper",
         f"a {r['a_in_nm']:.3f}->{r['a_out_nm']:.3f} nm over {r['taper_periods']:.0f} periods "
         f"({r['chirp_per_period_pm']:.2f} pm each)", True),
        ("...buffering (the reservoir before deceleration)",
         "uniform W1 section held well below the band edge",
         "phc_group_index",
         f"n_g = {r['n_g_in']:.0f}, low-loss, feeds the taper", True),
        ("...decelerating the light",
         "quadratic band edge: v_g ~ sqrt(w_edge - w0)",
         "phc_group_index / phc_taper_profile",
         f"n_g {r['n_g_in']:.0f} -> {r['n_g_max']:.0f}, v_g -> {r['v_g_taper_frac_c']*100:.2f}% c, "
         f"packet squeezed {r['compression']:.0f}x", True),
        ("directed flow (one way out, not back)",
         "band-edge mirror forward + switched EO gate through it",
         "phc_bandgap_barrier_j",
         f"{r['barrier_ev']:.3f} eV wall; {r['gate_len_um']:.0f} um gate opens forward only", True),
        ("beam stabilization binding",
         "nonlinear self-focusing cancels diffraction -> spatial soliton",
         "self_focusing_critical_power_w / rayleigh_range_m",
         f"P_cr = {bs['p_cr_medium_w']*1000:.3f} mW, pump {bs['trapped_in_medium']:.0f}x over; "
         f"unbound it would spread {bs['spread_ratio']:.0f}x", bs["beam_is_stabilized"]),
        ("holds the light at a slowed speed",
         "EIT dark-state polariton, v_g = c cos^2(theta)",
         "eit_group_velocity_m_s / eit_min_group_velocity_m_s",
         f"{r['v_g_eit_m_s']:.2f} m/s nominal; {z['v_slow_best_nm_s']:.2f} nm/s at the coherence "
         f"ceiling", True),
        ("...stationary",
         "control field gated off -> pure spin wave; residual set by switch extinction",
         "residual_group_velocity_m_s / zero_point_displacement_m",
         f"{z['v_res_best_m_s']:.2e} m/s, conditional drift {z['drift_best_fm']:.2f} fm "
         f"({z['floor_margin']:.0f}x below a zero-point reference scale)",
         z["storage_stationary_conditional"] and not z["storage_stationary_demonstrated"]),
        ("after stopping at the end of the photonic crystal",
         "stop line where delta = 0; no guided mode exists beyond it",
         "phc_bandedge_lattice_m / phc_bandedge_detuning",
         f"a_stop = {r['a_stop_nm']:.1f} nm; the taper terminates exactly there", True),
        ("only pushed out by more light",
         "photon-number conservation: v_front = Phi/(n A)",
         "piston_front_velocity_m_s",
         f"{r['power_demo_w']*1e9:.2f} nW -> {r['v_demo_m_s']:.0f} m/s; cut the supply and it stops",
         True),
        ("the binding not allowing it to run off",
         "band-edge barrier vs. accumulated interaction energy",
         "containment_density_ceiling_m3",
         f"dE/mu = {r['barrier_over_mu']:.0f}x -> contained up to {r['n_held_m3']:.2e} m^-3",
         r["contained"]),
        ("resulting in a beam of solid light",
         "held photon-gas pressure vs. the 'feels solid' threshold",
         "photon_gas_pressure_pa / solid_pct",
         f"energy-density pressure reference {r['gas_pressure_pa']/1000:.1f} kPa at "
         f"{r['n_held_m3']:.2e} m^-3, but zero static shear", False),
        ("...as a BEAM, outside the hilt (project goal)",
         "seed the open column so the blade itself is the slow-light medium",
         "seed_density_for_od_m3 / eit_min_group_velocity_m_s",
         f"{bs['seed_density_m3']:.2e} m^-3 (dilute) -> {bs['v_seeded_m_s']:.2f} m/s over "
         f"{bs['blade_len_m']:.1f} m; gap closed {bs['orders_gap_closed']:.1f} orders", True),
        ("...at the density the project goals specify (1e20-1e25 m^-3)",
         "dopant/barrier-limited stored density",
         "stored_photon_density_m3 / containment_density_ceiling_m3",
         f"{r['n_held_m3']:.2e} m^-3 (optimistic collective-memory upper envelope)",
         r["density_in_target_band"]),
        ("...and it can still cut (hold AND cut)",
         "time-multiplex above flicker fusion; re-seed each cycle",
         "duty_cycle_blade_report",
         f"{d['fusion_hz']:.0f} Hz duty -> {d['v_duty_m_s']:.1f} m/s ({d['slowing_penalty']:.0f}x "
         f"penalty), resupply {d['refill_ug_hr']:.1f} ug/hr", d["hold_and_cut_possible"]),
        ("best-possible lightweight hilt material (<=3 lb, bare-hand safe)",
         "CFRP-PEEK40 shell + hybrid aerogel/MLI stacks (28,800-build sweep over the "
         "Insulatrix/CeramicCement/RTP2.0 databases)",
         "hilt_mass_budget / hilt_hybrid_stack_report",
         f"{mb['total_kg']:.3f} kg = {mb['total_lb']:.2f} lb, grip skin "
         f"{hyb['grip_skin_c']:.1f} C (limit {PHYS['grip_skin_limit_k'] - 273.15:.0f} C)",
         mb["meets_target"] and hyb["bare_hand_safe"]),
        ("coned top that directs most heat upward or forward",
         "reflective AlN frustum + aluminized liner + buoyant chimney over the emitter",
         "heat_cone_report",
         f"{hc['fwd_fraction'] * 100:.0f}% of the blade base's radiation re-vectored forward + "
         f"{hc['chimney_w']:.0f} W chimney draft", hc["fwd_fraction"] > 0.5),
        ("fabric-like glove that handles extreme heat",
         "4-ply NFPA-1971-style layup (PBI shell / aerogel felt / PTFE / Nomex)",
         "thermal_glove_report",
         f"TPP ~{glv['tpp_cal_cm2']:.0f} cal/cm2, {glv['t_contact_burn_s']:.0f} s to burn on a "
         f"{PHYS['radiator_temp_k']:.0f} K touch, {glv['mass_kg'] * 1000:.0f} g",
         glv["tpp_cal_cm2"] > 4.0 and glv["t_contact_burn_s"] > 5.0),
        ("internal chemical photon engine",
         "combustion-pumped conversion -> high-finesse charge/dump cavity",
         "full_feasibility_report",
         f"{frpt['p_blackbody_w']:.0f} W broadband -> {frpt['p_chem_w']:.0f} W coherent; "
         f"{frpt['engine_runtime_s']:.1f} s thermal-limited burn, even the optimistic focal scale is "
         f"{frpt['breakdown_spot_d_mm']:.2f} mm -- not full-column reionization",
         frpt["cavity_dump_energy_j"] > 0.0 and not frpt["dump_reionizes_full_column"]
         and frpt["appears_continuous"]),
        ("long-term reactant use with near-zero refuelling",
         "captured ash regenerated in an external powered dock; working mass cycles",
         "fuel_regeneration_report / hilt_packaging_report",
         f"{fuelr['regen_s_full']/60:.0f} min full-charge dock regeneration, top-up every "
         f"{fuelr['cycles_to_topup']:.0f} ignitions; packaging closure {pk['all_fit']}",
         fuelr["cycles_to_topup"] >= 500.0 and pk["all_fit"]),
    ]
    evidence = [
        "MODELED -- sub-picometre fabrication is frontier",
        "MODELED",
        "MODELED",
        "SPECULATIVE -- directed switching not demonstrated at this scale",
        "CONDITIONAL -- self-trapping only inside the nonlinear medium",
        "DEMONSTRATED IN LAB -- cryogenic/atomic, not blade-scale",
        "DEMONSTRATED IN LAB -- stationary light storage, not blade-scale",
        "MODELED",
        "MODELED",
        "SPECULATIVE -- containment coefficients unvalidated",
        "WALL -- no rigid macroscopic solid-light blade",
        "FRONTIER -- seeded open-column slow light undemonstrated at blade scale",
        "SPECULATIVE -- 1% spin-excitation upper envelope, not demonstrated dense storage",
        "FRONTIER -- time-multiplex concept, not demonstrated",
        "ENGINEERING MODEL -- plausible, not hardware-validated",
        "ENGINEERING MODEL -- plausible, not hardware-validated",
        "ENGINEERING MODEL -- incidental-contact protection, not direct blade immersion",
        "FRONTIER -- combustion-pumped laser and controlled dense reactant feed undemonstrated",
        "ENGINEERING MODEL -- dock regeneration plausible; cryogenic oxidizer handling frontier",
    ]
    return [tuple(row) + (tag,) for row, tag in zip(rows, evidence)]


def photon_binding_report(blade_d_mm=None, plasma_temp_k=None):
    """Compute the full honest photon-binding chain once, for the console
    report, the M overlay, and the BINDING scene HUD."""
    blade_d_mm = DIMS["blade_d_mm"] if blade_d_mm is None else blade_d_mm
    plasma_temp_k = PHYS["plasma_temp_K"] if plasma_temp_k is None else plasma_temp_k
    wl_m = PHYS["wavelength_nm"] * NM
    n_g = PHYS["slow_light_factor"]

    v_g = slow_light_group_velocity(n_g)
    # Aspirational dispersion-curvature mass input. Do not derive it from n_g:
    # slow group velocity alone does not determine polariton effective mass.
    m_eff = PHYS["m_eff_kg"]
    m_eff_slow_light_heuristic = effective_photon_mass_kg(wl_m, n_g)
    mu = interaction_chemical_potential_j(PHYS["interaction_blueshift_mev"])
    n_target = PHYS["n_target_m3"]

    c_s = fluid_speed_of_sound(mu, m_eff)
    xi = healing_length_m(mu, m_eff)
    bulk = fluid_bulk_modulus_pa(mu, n_target)
    shear_super = supersolid_shear_modulus_pa(bulk, PHYS["supersolid_shear_fraction"])

    t_ceiling = binding_temperature_ceiling_k(mu)
    kT_plasma = KB * plasma_temp_k
    thermal_ratio = kT_plasma / mu   # >>1 means thermally unbound

    r_b = rydberg_blockade_radius_m(PHYS["rydberg_c6_si"], PHYS["rydberg_eit_bandwidth_hz"])
    i_kerr_unity = kerr_intensity_for_unity(PHYS["kerr_n2_m2_per_w"], PHYS["medium_n0"])

    blade_d_m = blade_d_mm * MM
    tau_required = lateral_load_shear_stress_pa(PHYS["lateral_load_n"], blade_d_m)
    # can even an optimistic supersolid resist the block?
    shear_margin = shear_super / tau_required if tau_required > 0 else float("inf")

    # what it would ACTUALLY take: density for a rubber-like bulk modulus at
    # the (already optimistic) blueshift ceiling -- B = mu*n  ->  n = B/mu.
    rubber_bulk_pa = 1.0e6
    n_for_rubber = rubber_bulk_pa / mu if mu > 0 else float("inf")
    density_gap = n_for_rubber / n_target if n_target > 0 else float("inf")

    # --- mechanical response: the actual "holding resistance" ---------------
    v_crit = landau_critical_velocity(c_s)
    swing = PHYS["swing_tip_speed_m_s"]
    superfluid_slips = swing < v_crit            # slow motion -> frictionless slip-through
    tau_heal = healing_time_s(mu)
    de = deborah_number(tau_heal, PHYS["strike_duration_s"])
    behaves_solid = de >= 1.0
    dP = compression_restoring_pressure_pa(bulk, PHYS["compression_strain"])
    blade_area = math.pi * (blade_d_m / 2.0) ** 2
    spring_force_n = dP * blade_area             # force felt for a 10% squeeze
    e_pair = rydberg_pair_binding_energy_j(PHYS["rydberg_eit_bandwidth_hz"])
    ss_period = supersolid_lattice_period_m(xi)

    steel_bulk_pa = 1.6e11
    return dict(
        n_group=n_g, v_g_m_s=v_g, v_g_frac_c=v_g / c, m_eff_kg=m_eff,
        m_eff_status="ASSUMED dispersion-curvature scale, not derived from group index",
        m_eff_slow_light_heuristic_kg=m_eff_slow_light_heuristic,
        m_eff_vs_electron=m_eff / 9.109e-31,
        mu_j=mu, mu_mev=PHYS["interaction_blueshift_mev"],
        c_s_m_s=c_s, healing_length_m=xi, healing_length_um=xi * 1e6,
        bulk_pa=bulk, bulk_vs_steel=bulk / steel_bulk_pa,
        shear_super_pa=shear_super,
        t_ceiling_k=t_ceiling, kT_plasma_j=kT_plasma, thermal_ratio=thermal_ratio,
        binds_at_plasma_temp=(thermal_ratio < 1.0),
        rydberg_blockade_um=r_b * 1e6,
        kerr_i_unity_w_m2=i_kerr_unity,
        tau_required_pa=tau_required, shear_margin=shear_margin,
        can_parry=(shear_margin >= 1.0),
        n_for_rubber_m3=n_for_rubber, density_gap=density_gap,
        v_crit_m_s=v_crit, swing_speed_m_s=swing, superfluid_slips=superfluid_slips,
        healing_time_s=tau_heal, deborah=de, behaves_solid=behaves_solid,
        compress_pressure_pa=dP, spring_force_n=spring_force_n,
        pair_binding_j=e_pair, pair_binding_uev=e_pair / ECHARGE * 1e6,
        supersolid_period_um=ss_period * 1e6,
    )


# =============================================================================
# SECTION 4c -- MATERIAL-CUTTING PHYSICS (honest ablation energy balance)
# =============================================================================
# The blade cuts the way a real high-power thermal source does: it deposits a
# heat flux into the workpiece; the material recedes only as fast as that flux
# can supply the full enthalpy of heating + melting + vaporizing the material
# it removes, minus what conducts away sideways. This is standard laser-drilling
# / ablation-front physics -- nothing cuts "because lightsaber".

def volumetric_ablation_energy_j_m3(mat, t_amb_k=300.0):
    """Energy to take unit volume of a material from ambient all the way to
    vapor: E_v = rho * [ c_p*(T_vap - T_amb) + L_fusion + L_vaporization ].
    (J/m^3). The dominant, honest cost of removing material."""
    dT = max(0.0, mat["t_vap"] - t_amb_k)
    return mat["rho"] * (mat["cp"] * dT + mat["l_f"] + mat["l_v"])


def plasma_contact_flux_w_m2(plasma_temp_k, reflectivity, view_factor=1.0, t_work_k=300.0,
                              plasma_emissivity=None):
    """Upper-envelope radiative heat flux the plasma channel couples INTO a
    workpiece on contact: q = (1 - R) * eps_plasma * F * sigma *
    (T_plasma^4 - T_work^4). A thin real arc is not a perfect blackbody, so
    this remains optimistic; it is the temperature-dependent contact term and
    ties the plasma-temperature slider directly to cutting performance."""
    plasma_emissivity = PHYS["blade_emissivity_upper"] if plasma_emissivity is None else plasma_emissivity
    return ((1.0 - reflectivity) * plasma_emissivity * view_factor * SIGMA_SB
            * (plasma_temp_k ** 4 - t_work_k ** 4))


def conduction_loss_flux_w_m2(mat, kerf_width_m, kerf_frac=0.5):
    """Heat conducted sideways out of the kerf instead of ablating: q_cond ~
    k*(T_melt - T_amb)/L, L = kerf_frac * kerf_width. High-k materials
    (aluminium, copper, diamond) bleed the incoming flux away faster than it
    can ablate -- the honest reason diamond is nearly uncuttable thermally."""
    length = max(1e-6, kerf_frac * kerf_width_m)
    return mat["k"] * (mat["t_melt"] - PHYS["T_amb_K"]) / length


def cut_recession_velocity_m_s(mat, plasma_temp_k, kerf_width_m):
    """Ablation-front recession velocity u = q_net / E_v, where q_net is the
    contact flux minus sideways conduction loss. If q_net <= 0 the blade warms
    the material but cannot cut it. Returns (u_m_s, q_contact, q_cond, q_net,
    E_v)."""
    q_contact = plasma_contact_flux_w_m2(plasma_temp_k, mat["refl"], PHYS["cut_view_factor"])
    q_cond = conduction_loss_flux_w_m2(mat, kerf_width_m, PHYS["cut_conduction_kerf_frac"])
    q_net = q_contact - q_cond
    e_v = volumetric_ablation_energy_j_m3(mat)
    u = max(0.0, q_net) / e_v if e_v > 0 else 0.0
    return u, q_contact, q_cond, q_net, e_v


def cutting_report(material_key, plasma_temp_k=None, blade_d_mm=None, thickness_mm=20.0):
    """Full cutting analysis for one material against the live blade settings."""
    plasma_temp_k = PHYS["plasma_temp_K"] if plasma_temp_k is None else plasma_temp_k
    blade_d_mm = DIMS["blade_d_mm"] if blade_d_mm is None else blade_d_mm
    mat = MATERIALS[material_key]
    kerf_w = blade_d_mm * MM
    u, q_contact, q_cond, q_net, e_v = cut_recession_velocity_m_s(mat, plasma_temp_k, kerf_w)
    can_cut = u > 0.0
    thickness_m = thickness_mm * MM
    t_through = thickness_m / u if u > 0 else float("inf")
    # Instantaneous removal power = net flux times the kerf front area
    # (kerf width x through-thickness), not an arbitrary blade-diameter square.
    removal_area = kerf_w * thickness_m
    p_removal = q_net * removal_area if q_net > 0 else 0.0
    return dict(
        material=material_key, note=mat["note"],
        e_v_j_m3=e_v, q_contact_w_m2=q_contact, q_cond_w_m2=q_cond, q_net_w_m2=q_net,
        can_cut=can_cut, recession_mm_s=u * 1000.0,
        thickness_mm=thickness_mm, through_time_s=t_through,
        removal_area_m2=removal_area,
        removal_power_w=p_removal, conduction_limited=(q_cond >= q_contact),
    )


# =============================================================================
# SECTION 4d -- ENGINEERING AROUND THE WALLS (magnetic plasma-arc blade)
# =============================================================================
# The rule: treat every "impossibility" as an engineering hurdle. The one true
# wall -- a rigid SOLID-LIGHT blade -- is bypassed, not by making photons rigid
# (that stays impossible), but by achieving the *functions* (fixed-length
# blade, cutting, clash/deflection) with a CURRENT-CARRYING PLASMA ARC. A
# current in a plasma column does three real things at once:
#   (1) self-confines the column by the Z-pinch (Bennett equilibrium) -> a
#       fixed-length column confinement stress (not static shear rigidity),
#   (2) pushes on a SECOND energised blade by the Ampere force between parallel
#       currents in ideal geometry -> a force sensitivity, not demonstrated blade clash,
#   (3) dissipates power in the arc column -> the (large but finite) energy cost.
# The component formulas are standard EM/plasma scalings, but their assembly
# into a stable metre-scale opposed-current blade is not demonstrated hardware.

def ampere_force_per_length_n_m(i1_a, i2_a, gap_m):
    """Force per unit length between two parallel currents (Ampere's force
    law): F/L = mu0 I1 I2 / (2 pi d). Attractive for parallel, repulsive for
    antiparallel -- either way, a real mechanical force between two blades."""
    return MU0 * i1_a * i2_a / (2 * math.pi * gap_m)


def current_for_clash_a(force_n, contact_len_m, gap_m):
    """Invert Ampere's law: the blade current needed for a target clash force
    over a given contact length and channel separation.
    F = (mu0 I^2 / 2 pi d) * L  ->  I = sqrt(F * 2 pi d / (mu0 L))."""
    return math.sqrt(force_n * 2 * math.pi * gap_m / (MU0 * contact_len_m))


def z_pinch_surface_field_t(current_a, radius_m):
    """Azimuthal magnetic field at the surface of a current-carrying column,
    B = mu0 I / (2 pi r) -- the field that pinches the plasma inward."""
    return MU0 * current_a / (2 * math.pi * radius_m)


def magnetic_pressure_pa(b_t):
    """Magnetic pressure P = B^2 / (2 mu0). For a Z-pinch this is a confining
    normal stress on plasma. It is not a static shear modulus and must not be
    interpreted as mechanical solidity."""
    return b_t ** 2 / (2 * MU0)


# ---- PHOTON/PLASMA PRESSURE REFERENCES (NOT SOLID LIGHT) -------------------
# Magnetic and radiation pressures are real normal stresses, but they are not
# a static shear modulus and do not make a plasma or photon population solid.
# The legacy "solid %" quantities in this file are therefore only tactile-
# pressure reference percentages. They are retained so the numerical scaling
# and power cost remain visible without repeating the category error.

def photon_number_density_m3(intensity_w_m2, wavelength_m):
    """Photon number density in a beam: n = (I/c) / E_photon (energy density
    over per-photon energy). This is the 'packing' the redefined solid light is
    about -- target 1e20..1e25 m^-3, orders above an ordinary laser."""
    energy_density = intensity_w_m2 / c
    return energy_density / photon_energy_j(wavelength_m)


def blackbody_photon_density_m3(temp_k):
    """Equilibrium blackbody photon density,
    n = 16 pi zeta(3) (k_B T / h c)^3. This is the correct thermal-radiation
    density scale for a hot plasma surface/cavity; using electrical arc power
    divided by blade cross-section as a directed optical flux is not valid."""
    if temp_k <= 0.0:
        return 0.0
    zeta3 = 1.202056903159594
    return 16.0 * math.pi * zeta3 * (KB * temp_k / (hbar * 2.0 * math.pi * c)) ** 3


def equilibrium_blackbody_radiation_pressure_pa(temp_k):
    """Equilibrium blackbody radiation pressure P = u/3 = 4 sigma T^4 / (3c).
    This is an internal thermal-radiation reference, not axial thrust or shear
    strength of a blade."""
    if temp_k <= 0.0:
        return 0.0
    return 4.0 * SIGMA_SB * temp_k ** 4 / (3.0 * c)


def radiation_pressure_pa(intensity_w_m2, reflectivity=0.0):
    """Radiation pressure a beam exerts on an object: P = (1+R) I / c
    (absorbing R=0, perfectly reflecting R=1 doubles it). Part of the dense
    beam's real solid-like 'push'."""
    return (1.0 + reflectivity) * intensity_w_m2 / c


def beam_intensity_for_density(n_target_m3, wavelength_m):
    """Inverse: the beam intensity needed to reach a target photon density."""
    return n_target_m3 * photon_energy_j(wavelength_m) * c


def solid_pct(pressure_reference_pa, feel_solid_pa=10000.0):
    """Legacy pressure-reference percentage. 10 kPa is only a tactile pressure
    comparison, not a mechanical modulus: isotropic magnetic or radiation
    pressure has no static shear strength and therefore does not make a plasma
    or photon population solid. Kept for backwards-compatible diagnostics; do
    not interpret this number as percent solidity."""
    return 100.0 * pressure_reference_pa / feel_solid_pa


def current_for_solid_pct(target_pct, radius_m, feel_solid_pa=10000.0):
    """Invert the Z-pinch magnetic-pressure -> 'solid %' relation to find the
    blade current that reaches a target pressure-reference percentage. This is
    an algebraic inversion of magnetic pressure only. It is a sensitivity input,
    not evidence that pressure is shear strength or that the blade is solid."""
    p_target = (target_pct / 100.0) * feel_solid_pa
    return math.sqrt(p_target * 8 * math.pi ** 2 * radius_m ** 2 / MU0)


def optimize_saber():
    """Legacy operating-point sensitivity audit. It computes the current needed
    for the arbitrary tactile-pressure target and the larger Ampere-force
    reference, then prices the resulting power/runtime trade. This is not an
    optimisation of a real solid blade: pressure is not shear strength, and no
    stable opposed free-air current channels are demonstrated."""
    r = PHYS["arc_blade_dia_mm"] * MM / 2.0
    L = DIMS["blade_len_m"]
    i_clash = current_for_clash_a(PHYS["clash_force_target_n"],
                                  PHYS["clash_contact_len_m"], PHYS["clash_gap_m"])
    i_solid = current_for_solid_pct(PHYS["target_solid_pct"], r)
    i_opt = max(i_clash, i_solid)                       # satisfy both requirements
    i_bennett = bennett_pinch_current_a(PHYS["arc_plasma_density_m3"], r, PHYS["arc_plasma_temp_k"])
    p_arc = arc_column_power_w(i_opt, L, PHYS["arc_field_gradient_v_m"])
    p_idle = idle_power_w(i_opt, i_bennett, L, PHYS["arc_field_gradient_v_m"])
    pw = hybrid_power_system(p_arc, p_idle)
    clash_at_opt = ampere_force_per_length_n_m(i_opt, i_opt, PHYS["clash_gap_m"]) \
        * PHYS["clash_contact_len_m"]
    b = z_pinch_surface_field_t(i_opt, r)
    p_mag = magnetic_pressure_pa(b)
    beam_area = math.pi * r ** 2
    p_rad = radiation_pressure_pa(p_arc / beam_area, reflectivity=1.0)
    solid = solid_pct(p_mag + p_rad)
    return dict(
        i_clash_a=i_clash, i_solid_a=i_solid, i_opt_a=i_opt,
        p_arc_w=p_arc, runtime_s=pw["hilt_glow_s"], clash_n=clash_at_opt,
        solid_pct=solid, driver=("solid-%" if i_solid > i_clash else "clash"),
        meets_runtime=(pw["hilt_glow_s"] >= PHYS["min_runtime_s"]),
    )


def bennett_pinch_current_a(density_m3, radius_m, temp_k):
    """Bennett equilibrium: the current that magnetically confines a plasma
    column of a given line density and temperature. I^2 = 8 pi N k_B (Ti+Te) /
    mu0, N = n * pi r^2 (line density), Ti ~ Te ~ T. If the blade's operating
    current exceeds this, the same current that lets it clash also holds it
    together -- one current, three jobs."""
    line_density = density_m3 * math.pi * radius_m ** 2
    return math.sqrt(8 * math.pi * line_density * KB * (2 * temp_k) / MU0)


def arc_column_power_w(current_a, length_m, field_gradient_v_m):
    """Electrical power dissipated in the arc column: P = E_arc * I * L, where
    E_arc is the arc voltage gradient (V/m). This is the real, finite energy
    cost of holding a metre-long high-current air arc."""
    return field_gradient_v_m * current_a * length_m


def hybrid_power_system(p_full_w, p_idle_w):
    """Finish the SELF-CONTAINED hurdle with a hybrid power system: a
    supercapacitor buffers the ms-scale pulsed-arc peaks (its job -- huge peak
    power, dumps kJ in ms), while a high-density in-hilt battery sustains the
    arc. The Ampere clash needs NO separate energy burst (both blades are
    already energised), so the real cost is just holding the arc lit. `p_idle_w`
    is the sustaining power at the idle current (kept above Bennett so the blade
    stays confined). Runtime is an honest 'ignite-for-a-fight' spec set by energy
    density, NOT a physics wall (a bigger pack -> longer blade)."""
    buffer_e = p_full_w * PHYS["arc_pulse_buffer_s"]             # energy the supercap must buffer
    sc_mass = (buffer_e / 3600.0) / PHYS["supercap_wh_per_kg"]   # kg of supercaps for that buffer
    hilt_j = PHYS["hilt_pack_kwh"] * 3.6e6
    pack_j = PHYS["backpack_energy_wh"] * 3.6e3
    hilt_glow_s = hilt_j / p_idle_w
    hilt_full_s = hilt_j / p_full_w
    backpack_glow_s = pack_j / p_idle_w
    return dict(
        buffer_energy_j=buffer_e, supercap_mass_kg=sc_mass,
        p_idle_w=p_idle_w, hilt_glow_s=hilt_glow_s, hilt_full_s=hilt_full_s,
        backpack_glow_s=backpack_glow_s,
        # self-contained if a heavy but handheld hilt pack gives a usable
        # ignite-for-a-fight window (movie-style ignite/retract, not always-on)
        self_contained=(hilt_glow_s >= PHYS["min_runtime_s"]),
    )


def idle_power_w(design_current_a, bennett_current_a, length_m, field_gradient_v_m):
    """Sustaining ('idle') arc power: run at the LOWER of a fraction of the
    design current or safely above the Bennett confinement current -- whichever
    keeps the blade lit and confined at least cost."""
    idle_current = max(PHYS["idle_current_frac"] * design_current_a, 1.12 * bennett_current_a)
    idle_current = min(idle_current, design_current_a)
    return arc_column_power_w(idle_current, length_m, field_gradient_v_m)


def photonic_mott_report():
    """The REAL 'solid light': a photonic Mott insulator (Simon group, Nature
    2019). Photons in a coupled-cavity lattice, with strong on-site interaction
    U and tunnelling J, freeze into a CRYSTALLINE Mott-insulator state -- the
    only 'solid light' with the crystalline order that carries static shear.
    This function reports the real physics AND the honest gap to a warm,
    metre-scale, free-standing blade (temperature and scale, both huge)."""
    U = PHYS["mott_interaction_uev"] * 1e-6 * ECHARGE   # on-site interaction (J)
    T_ceiling_k = U / KB                                 # k_B T < U for the Mott order to survive
    demo_T_k = PHYS["mott_demo_temp_mk"] * 1e-3
    temp_gap = PHYS["arc_plasma_temp_k"] / demo_T_k      # how much hotter the plasma blade is
    # a metre blade at the cavity-lattice spacing = this many ordered sites
    spacing = PHYS["mott_site_spacing_um"] * UM
    sites_per_m = 1.0 / spacing
    blade_sites = sites_per_m * DIMS["blade_len_m"]
    return dict(
        U_over_J=PHYS["mott_U_over_J"], is_solid=(PHYS["mott_U_over_J"] > 3.4),
        mott_T_ceiling_k=T_ceiling_k, demo_temp_k=demo_T_k, temp_gap=temp_gap,
        blade_sites=blade_sites, spacing_um=PHYS["mott_site_spacing_um"],
    )


def weapon_lethality(p_full_w, clash_current_a):
    """This is a WEAPON, by design. Report the lethality honestly (it is not a
    safe toy and is not meant to be): the plasma cuts flesh essentially
    instantly, and the blade circuit stores far more than a lethal electrical
    dose. These are honest weapon metrics, not a build/harm guide."""
    flesh = cutting_report("flesh (soft tissue)", PHYS["arc_plasma_temp_k"], PHYS["arc_blade_dia_mm"])
    stored_e = p_full_w * PHYS["arc_pulse_buffer_s"]           # blade-circuit stored energy (supercap buffer)
    lethal_margin = stored_e / PHYS["lethal_electrocution_j"]  # stored energy vs a lethal dose
    return dict(
        flesh_recession_mm_s=flesh["recession_mm_s"],
        stored_j=stored_e, lethal_margin=lethal_margin,
        clash_current_a=clash_current_a,
    )


def engineered_saber_report():
    """Run the failure -> engineering-workaround analysis for a REAL lightsaber
    and return a scorecard. Each lightsaber FUNCTION is scored PASS / PARTIAL /
    WALL with the real number behind it. The design point is the current-
    carrying magnetic plasma-arc blade defined in PHYS above."""
    r = PHYS["arc_blade_dia_mm"] * MM / 2.0
    L = DIMS["blade_len_m"]
    n = PHYS["arc_plasma_density_m3"]
    T = PHYS["arc_plasma_temp_k"]

    # Reference design current: the larger of the Ampere-force sensitivity
    # current and the arbitrary tactile-pressure target. This is a consistent
    # scaling point only, not an optimized or demonstrated blade design.
    i_clash = current_for_clash_a(PHYS["clash_force_target_n"],
                                  PHYS["clash_contact_len_m"], PHYS["clash_gap_m"])
    i_solid = current_for_solid_pct(PHYS["target_solid_pct"], r)
    i_design = max(i_clash, i_solid)
    i_full_block = current_for_clash_a(PHYS["lateral_load_n"],
                                       PHYS["clash_contact_len_m"], PHYS["clash_gap_m"])

    # confinement (hurdle: plasma disperses -> Z-pinch / Bennett)
    i_bennett = bennett_pinch_current_a(n, r, T)
    self_confined = i_design >= i_bennett
    b_surf = z_pinch_surface_field_t(i_design, r)
    p_mag = magnetic_pressure_pa(b_surf)
    photon_bulk = fluid_bulk_modulus_pa(interaction_chemical_potential_j(
        PHYS["interaction_blueshift_mev"]), PHYS["n_target_m3"])
    stiffness_gain = p_mag / photon_bulk if photon_bulk else float("inf")
    # clash force delivered at the optimised current (>= the nominal target)
    clash_force_opt = ampere_force_per_length_n_m(i_design, i_design, PHYS["clash_gap_m"]) \
        * PHYS["clash_contact_len_m"]

    # power (hurdle: 11 MW blackbody myth -> real arc power at the design current)
    p_arc = arc_column_power_w(i_design, L, PHYS["arc_field_gradient_v_m"])
    p_idle = idle_power_w(i_design, i_bennett, L, PHYS["arc_field_gradient_v_m"])
    pw = hybrid_power_system(p_arc, p_idle)     # FINISHED self-contained hurdle
    runtime_s = pw["hilt_glow_s"]

    # cutting (already solved) -- steel as the reference
    steel = cutting_report("mild steel", PHYS["arc_plasma_temp_k"], PHYS["arc_blade_dia_mm"])

    # thermal/grip (already solved) -- pull the conduction result
    rpt = full_feasibility_report()

    leth = weapon_lethality(p_arc, i_design)    # it is a WEAPON, by design
    mott = photonic_mott_report()               # the REAL 'solid light' (crystal)

    # Thermal-photon reference. Electrical arc power divided by blade
    # cross-section is NOT an axial optical intensity, because the arc radiates
    # radially as a hot non-equilibrium plasma. The thermal-equilibrium photon
    # density/pressure at the plasma temperature is a far more honest upper
    # reference scale than that invalid directed-beam conversion.
    beam_area = math.pi * r ** 2
    beam_intensity = p_arc / beam_area if beam_area > 0 else 0.0  # electrical W/m^2 diagnostic only
    n_photon = blackbody_photon_density_m3(T)
    p_rad = equilibrium_blackbody_radiation_pressure_pa(T)
    pressure_reference = p_mag + p_rad
    solid_percent = solid_pct(pressure_reference)   # legacy tactile-pressure reference only

    # honest per-function scorecard
    functions = [
        ("Fixed-length glowing blade", "FRONTIER",
         f"local Z-pinch pressure balance is satisfied (Bennett {i_bennett:.0f} A < design "
         f"{i_design:.0f} A), but a straight metre free-air arc still lacks a demonstrated "
         f"current-return path, guide field and GHz-scale MHD control"),
        ("Cuts real materials", "PARTIAL",
         f"upper-envelope ablation balance: steel {steel['recession_mm_s']:.2f} mm/s at {T:.0f} K "
         f"on contact; a plasma torch can cut, but a free blade shape is unproven and diamond remains uncuttable"),
        ("Blade-vs-blade CLASH / deflect", "FRONTIER",
         f"Ampere force is real in parallel conductors: {clash_force_opt:.0f} N at {i_design:.0f} A "
         f"({i_full_block:.0f} A for a full {PHYS['lateral_load_n']:.0f} N block), but stable opposed "
         f"free-air current channels are not demonstrated"),
        ("Real blade 'stiffness'", "WALL",
         f"local Z-pinch magnetic pressure {p_mag/1000:.1f} kPa can contribute radial plasma "
         f"confinement stress, but pressure is not static shear modulus; the blade remains a fluid plasma"),
        ("Grip stays cool", "PARTIAL",
         f"the hilt conduction stack can hold the grip surface near ambient (+{rpt['dT_stack_k']:.0f} K "
         f"on the hot side), but blade radiation at the nearby hand is the dominant unsolved exposure"),
        ("Self-contained power", "PARTIAL",
         f"hybrid supercap ({pw['supercap_mass_kg']:.1f} kg buffers the pulsed arc) + "
         f"{PHYS['hilt_pack_kwh']:.1f} kWh in-hilt battery -> only {pw['hilt_glow_s']:.0f} s active blade per "
         f"charge in this scaling study; the pack mass is far outside the 3 lb hilt and the chemistry "
         f"is not volume-closed in this arc concept"),
        ("LETHAL WEAPON IF REALIZED", "HAZARD",
         f"the postulated {i_design/1000:.1f} kA + {p_arc/1e6:.1f} MW device would be lethal: flesh "
         f"{leth['flesh_recession_mm_s']:.0f} mm/s and {leth['lethal_margin']:.0e}x a lethal electrical "
         f"dose stored. This is a hazard/feasibility calculation, not a build design"),
        ("'Solid light' (dense photon gas)", "WALL",
         f"thermal-equilibrium photon density at {T:.0f} K is only n={n_photon:.1e} m^-3 "
         f"(below the 1e20 m^-3 target) and its pressure scale {p_rad:.2f} Pa has no static shear; "
         f"the {solid_percent:.0f}% figure is only a tactile-pressure reference dominated by magnetic confinement"),
        ("Rigid crystalline 'solid light'", "WALL",
         f"a true rigid solid IS impossible warm; the real Mott insulator (U/J={mott['U_over_J']:.0f}, "
         f"crystalline) exists only at ~{mott['demo_temp_k']*1000:.0f} mK on a chip "
         f"({mott['temp_gap']:.0e}x too hot for a blade); density alone cannot substitute for crystalline shear order"),
    ]
    n_pass = sum(1 for _, s, _ in functions if s == "PASS")
    n_partial = sum(1 for _, s, _ in functions if s == "PARTIAL")
    return dict(
        i_design_a=i_design, i_full_block_a=i_full_block, i_bennett_a=i_bennett,
        i_clash_a=i_clash, i_solid_a=i_solid, clash_force_opt_n=clash_force_opt,
        optimised=False,  # legacy key: pressure-target arithmetic is not a physical optimisation
        pressure_target_dominates_current=(i_solid > i_clash),
        self_confined=self_confined, b_surf_t=b_surf, p_mag_pa=p_mag,
        stiffness_gain=stiffness_gain, p_arc_w=p_arc, runtime_s=runtime_s,
        steel_recession_mm_s=steel["recession_mm_s"], functions=functions,
        power=pw, lethality=leth, mott=mott,
        beam_intensity_w_m2=beam_intensity, photon_density_m3=n_photon,
        rad_pressure_pa=p_rad, eff_stiffness_pa=pressure_reference,  # legacy key; pressure only
        pressure_reference_pa=pressure_reference,
        solid_percent=solid_percent,
        pressure_is_not_shear_strength=True,
        magnetic_pressure_is_confinement_not_solidity=True,
        static_shear_strength_pa=0.0,
        photon_density_is_blackbody_reference=True,
        electrical_power_per_cross_section_w_m2=beam_intensity,
        beam_power_is_not_axial_optical_intensity=True,
        n_pass=n_pass, n_partial=n_partial, n_total=len(functions),
    )


# =============================================================================
# SECTION 4e -- THIRD DEVICE: p-B11 FUSION PHOTON-BOLT PISTOL (Projectgoal2.md)
# =============================================================================
# The "Lumina Blaster": a handheld directed-energy sidearm firing 2x .50-BMG-
# energy "photon bolts" from an aneutronic proton-boron-11 micro-fusion pulse,
# shaped by a photonic crystal. The energy budget is REAL and self-consistent;
# the honest walls (handheld p-B11 ignition, X-ray->visible conversion, and the
# fact that free light is a c-speed PULSE, not a slow solid "bullet") are
# computed and reported, not glossed over.

def pb11_reactions_for_energy(delivered_j, conv_eff):
    """Number of p+11B reactions to DELIVER a given energy at a given
    conversion efficiency: N = E_delivered / (eta * 8.7 MeV)."""
    if delivered_j <= 0:
        return 0.0
    if conv_eff <= 0:
        return float("inf")
    e_react = PHYS["pb11_energy_mev"] * 1e6 * ECHARGE
    return delivered_j / (conv_eff * e_react)


def pb11_fuel_mass_kg(reactions):
    """Fuel consumed: each reaction burns one proton plus one boron-11
    nucleus (12.01713 u from the atomic masses)."""
    u = 1.66053907e-27
    return max(0.0, reactions) * 12.01713 * u


def pulse_peak_power_w(energy_j, pulse_s):
    """Peak power of the delivered bolt: P = E / dt."""
    return energy_j / pulse_s if pulse_s > 0 else float("inf")


def focal_fluence_j_cm2(energy_j, spot_dia_mm):
    """Energy fluence at the focal spot (J/cm^2) -- what actually does the
    damage. Compared against the real laser-ablation threshold of metals."""
    area_cm2 = math.pi * (spot_dia_mm / 10.0 / 2.0) ** 2
    return energy_j / area_cm2 if area_cm2 > 0 else float("inf")


def diffraction_divergence_spot_mm(aperture_mm, range_m, wavelength_nm=None):
    """Ideal diffraction-limited beam growth for a circular aperture:
    theta = 1.22 lambda/D to the first Airy minimum. Real beams are worse by
    their M^2 factor and atmospheric propagation, so this is a lower bound on
    spot growth, not a promised spot size."""
    wavelength_nm = PHYS["blaster_wavelength_nm"] if wavelength_nm is None else wavelength_nm
    lam = wavelength_nm * NM
    theta = 1.22 * lam / (aperture_mm * MM)   # ideal circular-aperture Airy half-angle
    grow_mm = 2.0 * theta * range_m * 1000.0
    return aperture_mm + grow_mm


def photon_recoil_ns(energy_j):
    """Radiation-pressure recoil momentum of the bolt: p = E/c. (Compared to a
    real bullet's momentum, it is negligible -- the 'fusion kick' is fiction.)"""
    return energy_j / c


def blaster_report():
    """Full honest analysis of the p-B11 photon-bolt pistol: real energy budget,
    real focal damage, and the honest walls -- returned as a scorecard."""
    e_delivered = PHYS["blaster_shots_target"] * PHYS["fifty_bmg_energy_j"]
    n_ideal = pb11_reactions_for_energy(e_delivered, 1.0)          # doc's ~100% assumption
    n_real = pb11_reactions_for_energy(e_delivered, PHYS["blaster_conv_eff"])
    fuel_ideal_ug = pb11_fuel_mass_kg(n_ideal) * 1e9
    fuel_real_ug = pb11_fuel_mass_kg(n_real) * 1e9
    p_peak = pulse_peak_power_w(e_delivered, PHYS["blaster_pulse_s"])
    fluence = focal_fluence_j_cm2(e_delivered, PHYS["blaster_focal_spot_mm"])
    ablation_margin = fluence / PHYS["ablation_threshold_j_cm2"]
    spot_at_range = diffraction_divergence_spot_mm(PHYS["blaster_aperture_mm"], PHYS["blaster_range_m"])
    stays_tight = spot_at_range < 2.0 * PHYS["blaster_aperture_mm"]
    recoil = photon_recoil_ns(e_delivered)
    bullet_recoil = 15.0                                           # ~.50 BMG momentum, kg*m/s
    oam = blaster_oam_report()
    binding = blaster_enhanced_binding_report()
    gaul = blaster_gauntlet_report()
    fus = blaster_fusion_reactor_report()
    dur = blaster_durability_report()
    functions = [
        ("Delivers 2x .50-BMG energy", "CONDITIONAL",
         f"{e_delivered/1000:.0f} kJ from {n_real:.2e} p-B11 reactions (~{fuel_real_ug:.1f} ug fuel "
         f"at {PHYS['blaster_conv_eff']*100:.0f}% conv; {fuel_ideal_ug:.1f} ug at the doc's 100%)"),
        ("Conditional focal damage arithmetic", "CONDITIONAL",
         f"fluence {fluence:.2e} J/cm^2 at a {PHYS['blaster_focal_spot_mm']:.0f} mm spot = "
         f"{ablation_margin:.0e}x the metal ablation threshold if the undemonstrated source existed"),
        ("Beam stays tight to range", "CONDITIONAL",
         f"a {PHYS['blaster_aperture_mm']:.0f} mm aperture diffracts to only "
         f"{spot_at_range:.0f} mm at {PHYS['blaster_range_m']:.0f} m in the vacuum/geometric-optics model"),
        ("Atmospheric propagation", "WALL",
         "nonlinear air ionization, scattering, turbulence and thermal blooming are not modeled; "
         "the vacuum diffraction/fluence arithmetic is therefore only a conditional upper bound"),
        ("Primary p-B11 channel is aneutronic", "CONDITIONAL",
         "p+11B -> 3 alpha has no primary neutron, but real fuel/plasma systems have side reactions, "
         "bremsstrahlung and impurities; it is nuclear physics, not 'clean chemistry'"),
        ("Handheld p-B11 fusion source", "WALL",
         "aneutronic p-B11 has NEVER reached net energy (needs ~600 keV ions, huge density); a "
         "handheld igniting micro-DPF is far beyond current tech -- the true blocker"),
        ("X-ray -> visible ~100% conversion", "PARTIAL",
         f"real down-conversion + collection is a fraction, not unity; at {PHYS['blaster_conv_eff']*100:.0f}% you "
         f"burn {fuel_real_ug/fuel_ideal_ug:.1f}x more fuel per shot"),
        ("'Solid photon bullet' in flight", "FICTION",
         f"once free of the crystal it is LIGHT: it travels at c (arrives instantly, not a slow bolt) "
         f"and its recoil is p=E/c={recoil*1000:.1f} mN*s = {recoil/bullet_recoil:.0e}x a bullet's -- no kick, no mass"),
        ("Photonic-crystal densification", "PARTIAL",
         "slow-light spatiotemporal solitons ('light bullets') are real INSIDE a nonlinear medium; "
         "they do not persist as a dense free-space slug -- the crystal shapes the pulse, not a projectile"),
        ("TWISTED photon bolt (OAM vortex, not straight)", "CONDITIONAL",
         f"l={oam['topological_charge']} OAM, optical phase pitch {oam['optical_phase_pitch_mm']:.5f} mm "
         f"({oam['twist_rate_rev_m']:.0f} rev/m is visual only) -- not a persistent bolt; "
         f"maximum mean absorbed torque {oam['torque_on_target']:.2f} N*m during the pulse"),
        ("Enhanced binding in the PhC densifier", "SCENARIO",
         f"non-additive optical upper envelope {binding['p_upper_envelope_kpa']:.1f} kPa, but demonstrated "
         f"Kerr/Rydberg scale is only {binding['p_demonstrated_pa']:.2f} Pa; "
         "free-space binding is not established"),
        ("Gauntlet grip (thin heat-diminishing)", "PARTIAL",
         f"{gaul['thickness_mm']:.1f}mm aerogel-fabric + {gaul['peltier_w']:.0f}W Peltier -> "
         f"hand at {gaul['hand_temp_c']:.0f} C only if the hot side is rejected; passive case "
         f"would be {gaul['passive_hand_temp_c']:.0f} C"),
        ("Minuscule fusion reactor (supplemental)", "ASSUMED",
         f"{fus['reactor_mass_kg'] * 1000:.0f}g, {fus['reactor_vol_cm3']:.0f}cm^3, "
         f"{fus['p_electric_w']:.0f}W electric ({fus['eta'] * 100:.0f}%) if the reactor existed; "
         f"{fus['technology_status']}"),
        ("Insulation sleeve (the hilt's durability stack)", "CONDITIONAL" if dur["skin_safe"] and not dur["layer_violations"] else "WALL",
         f"{dur['stack_mm']:.0f}mm Insulatrix/RTP2.0 gradient sleeve on the chamber: skin "
         f"{dur['skin_c']:.0f} C after a {dur['pellets_per_mag']}-shot string "
         f"({'touch-safe' if dur['skin_safe'] else 'TOO HOT'}; "
         f"{len(dur['layer_violations'])} ply violations)"),
        ("Sustained-fire heat rejection", "PASS" if dur["rejects_waste"] else "PARTIAL",
         f"only {dur['p_rejected_w']:.0f}W chimney-draft environmental rejection "
         f"vs {dur['p_heat_total_w']:.0f}W waste+wall+Peltier input; the "
         f"{dur['active_pump_capacity_w']:.0f}W pump redistributes heat but is not a sink -- duty-limited"),
        ("Shots per magazine", "CONDITIONAL",
         f"{dur['pellets_per_mag']} p-B11 pellets x ~{dur['fuel_ug_per_shot']:.1f} ug = "
         f"{dur['pellets_per_mag']} shots before a magazine swap"),
        ("Service interval (wear, not fuel)", "CONDITIONAL" if dur["shots_to_service"] >= 1e4 else "PARTIAL",
         f"{dur['limiting']['part']} at ~{dur['shots_to_service']:.0f} shots -> "
         f"depot service; fuel is never the limit"),
    ]
    n_pass = sum(1 for _, s, _ in functions if s == "PASS")
    return dict(
        e_delivered_j=e_delivered, n_reactions=n_real, fuel_real_ug=fuel_real_ug,
        fuel_ideal_ug=fuel_ideal_ug, p_peak_w=p_peak, fluence_j_cm2=fluence,
        ablation_margin=ablation_margin, spot_at_range_mm=spot_at_range,
        stays_tight=stays_tight, recoil_ns=recoil, functions=functions,
        n_pass=n_pass, n_total=len(functions),
        oam=oam, binding=binding, gauntlet=gaul, fusion=fus, durability=dur,
    )


def optimize_blaster():
    """Safety/feasibility audit for the pistol simulation.

    This intentionally does NOT optimise destructive output, charge size, rate
    of fire, penetration, or targeting. It checks energy bookkeeping and the
    protective/duty-cycle consequences of the already-specified fictional
    operating point. The handheld fusion source is not demonstrated, so every
    damage-related number remains conditional arithmetic rather than a design
    recommendation."""
    r = blaster_report()
    kj_per_ug = (r["e_delivered_j"] / 1000.0) / r["fuel_real_ug"]
    dur = r["durability"]
    return dict(
        conv_eff=PHYS["blaster_conv_eff"], focal_spot_mm=PHYS["blaster_focal_spot_mm"],
        kj_per_ug=kj_per_ug, fluence_j_cm2=r["fluence_j_cm2"],
        ablation_margin=r["ablation_margin"], fuel_real_ug=r["fuel_real_ug"],
        conditional_arithmetic_only=True,
        no_destructive_optimization=True,
        heat_total_w=dur["p_heat_total_w"], environmental_rejection_w=dur["p_rejected_w"],
        active_heat_pump_capacity_w=dur["active_pump_capacity_w"],
        heat_rejection_deficit_w=dur["p_unrejected_w"],
        dur_skin_safe=dur["skin_safe"], dur_rejects=dur["rejects_waste"],
        dur_shots_to_service=dur["shots_to_service"],
        dur_limiting=dur["limiting"]["part"],
        dur_pellets_per_mag=dur["pellets_per_mag"],
        dur_sleeve_mass_g=dur["sleeve_mass_g"],
        dur_layer_violations=dur["layer_violations"],
    )


# =============================================================================
# SECTION 4f -- FULL-SYSTEM "solve EVERY barrier" (assume massive parallel R&D)
# =============================================================================
# Treat every wall as a solvable engineering problem. Each workaround below is
# modelled with REAL physics that computes what it would TAKE, and every result
# is tagged: REAL (buildable now) / FRONTIER (physics sound, beyond current tech
# but not forbidden) / ASSUMED (needs an undemonstrated breakthrough). Nothing
# is faked -- the honesty is in the tags and the residual numbers.

def alfven_speed_m_s(b_t, density_m3, ion_mass_amu):
    """Alfven speed v_A = B / sqrt(mu0 * rho), rho = n * m_ion. Sets how fast
    MHD (kink/sausage) instabilities of a Z-pinch grow."""
    rho = density_m3 * ion_mass_amu * 1.66053907e-27
    return b_t / math.sqrt(MU0 * rho) if rho > 0 else float("inf")


def mhd_growth_rate_hz(v_alfven_m_s, radius_m):
    """Order-of-magnitude MHD instability growth rate in Hz. The usual fluid
    estimate gamma ~ v_A/a is an inverse-time (s^-1) rate; comparing it with a
    control-loop bandwidth quoted in Hz requires the 2 pi convention to be made
    explicit. We conservatively report gamma/(2 pi) in Hz and retain the raw
    inverse-time value separately at report level."""
    return (v_alfven_m_s / (2.0 * math.pi * radius_m)) if radius_m > 0 else float("inf")


def stabilization_margin(feedback_bandwidth_hz, growth_rate_hz):
    """Active feedback can suppress an instability only if the control loop is
    FASTER than the mode grows: margin = f_feedback / gamma. Margin >> 1 means
    the loop can catch and cancel the mode (as tokamak RWM/NTM control does at
    kHz -- here we need GHz for the fast kink, which is the FRONTIER part)."""
    return feedback_bandwidth_hz / growth_rate_hz if growth_rate_hz > 0 else float("inf")


def chemical_primary_runtime_s(power_w, fuel_kg, energy_density_j_kg, eff):
    """Runtime from a chemical primary (metal-fuel combustion): t = (fuel *
    HoC * eta) / P. Chemical energy density (~31 MJ/kg for Al, ~16.4 MJ/kg for its stoichiometric oxygen mix) is ~18x a
    battery, so this genuinely buys minutes -- the honest cost is fuel-flow mass."""
    return fuel_kg * energy_density_j_kg * eff / power_w if power_w > 0 else float("inf")


def blade_radiant_flux_w_m2(blade_power_w, length_m, standoff_m, forward_frac,
                             axial_offset_m=None):
    """Upper-envelope radiant flux at the wielder's hand from the glowing blade.

    The blade is treated as a uniform line source. Rather than spreading its
    power evenly over a notional cylinder (which averages away the hot nearest
    end), integrate the inverse-square contribution along the finite line:
    q = (P_side/L)/(4 pi rho) * [atan((L+a)/rho) + atan(a/rho)], where rho is
    perpendicular standoff and a is the axial distance behind the blade root.
    This is a scalar/no-cosine upper envelope for a small receiver; orientation
    can reduce it, but never makes the exposure safe. If only a scalar standoff
    is supplied it is conservatively interpreted as rho with a=0."""
    side_power = blade_power_w * (1.0 - forward_frac)
    if length_m <= 0 or standoff_m <= 0:
        return float("inf")
    rho = max(standoff_m, 1e-9)
    a = max(0.0, 0.0 if axial_offset_m is None else axial_offset_m)
    power_per_len = side_power / length_m
    angular_factor = (math.atan((length_m + a) / rho) + math.atan(a / rho))
    return power_per_len * angular_factor / (4.0 * math.pi * rho)


def blade_hand_standoff_components_m(blade_d_mm=None, glove_t_mm=None):
    """(radial, axial) closest-approach components from blade edge to glove."""
    blade_d_mm = DIMS["blade_d_mm"] if blade_d_mm is None else blade_d_mm
    glove_t_mm = 3.35 if glove_t_mm is None else glove_t_mm
    radial_gap_m = (DIMS["grip_od_mm"] * MM / 2.0 + glove_t_mm * MM
                    - blade_d_mm * MM / 2.0)
    axial_gap_m = (DIMS["head_len_mm"] - DIMS["aperture_z_mm"]) * MM
    return max(radial_gap_m, 1e-6), max(axial_gap_m, 0.0)


def blade_hand_standoff_m(blade_d_mm=None, glove_t_mm=None):
    """Euclidean closest approach from the blade edge to the gloved hand."""
    radial_gap_m, axial_gap_m = blade_hand_standoff_components_m(blade_d_mm, glove_t_mm)
    return math.hypot(radial_gap_m, axial_gap_m)


def dense_beam_photon_pressure(target_density_m3, wavelength_m):
    """Radiation pressure of a beam AT a target photon density, and the beam
    power it costs (over the blade cross-section): pushing photon density up
    for more 'solid %' is real but power-prohibitive -- the honest limit of the
    density route (the magnetic Z-pinch route is far more power-efficient)."""
    intensity = beam_intensity_for_density(target_density_m3, wavelength_m)
    p_rad = radiation_pressure_pa(intensity, reflectivity=1.0)
    return p_rad, intensity


def full_system_report():
    """The complete 'every barrier solved (in principle)' lightsaber system.
    Assembles the six barriers, each with the workaround PHYSICS and an honesty
    tag. Returns the design point + a per-barrier list."""
    eng = engineered_saber_report()
    r = PHYS["arc_blade_dia_mm"] * MM / 2.0
    L = DIMS["blade_len_m"]
    i = eng["i_design_a"]

    # Barrier 2: active MHD stabilisation
    b = eng["b_surf_t"]
    v_a = alfven_speed_m_s(b, PHYS["arc_plasma_density_m3"], PHYS["avg_ion_mass_amu"])
    gamma = mhd_growth_rate_hz(v_a, r)
    stab = stabilization_margin(PHYS["feedback_bandwidth_hz"], gamma)

    # Barrier 3: chemical-primary runtime
    p_arc = eng["p_arc_w"]
    p_idle = eng["power"]["p_idle_w"]
    hilt_chem_s = chemical_primary_runtime_s(p_idle, PHYS["hilt_fuel_kg"],
                                             PHYS["chem_heat_of_combustion_j_kg"], PHYS["chem_to_arc_eff"])
    pack_chem_s = chemical_primary_runtime_s(p_idle, PHYS["backpack_fuel_kg"],
                                             PHYS["chem_heat_of_combustion_j_kg"], PHYS["chem_to_arc_eff"])

    # Barrier 5: residual radiant flux to the user (sun is ~1360 W/m^2 for scale)
    rho_hand, axial_hand = blade_hand_standoff_components_m(PHYS["arc_blade_dia_mm"], 3.35)
    standoff_m = math.hypot(rho_hand, axial_hand)
    flux = blade_radiant_flux_w_m2(p_arc, L, rho_hand, PHYS["sheath_forward_frac"],
                                   axial_offset_m=axial_hand)
    suns = flux / 1360.0

    # Barrier 1: density route (power-prohibitive) vs magnetic route (efficient)
    p_rad_dense, i_dense = dense_beam_photon_pressure(PHYS["dense_photon_target_m3"], 500 * NM)
    p_dense_beam = i_dense * math.pi * r ** 2

    barriers = [
        ("1 Solid light (dense photon-plasma)", "WALL",
         f"magnetic pressure {eng['p_mag_pa']/1000:.0f} kPa is only a confinement stress reference "
         f"({eng['solid_percent']:.0f}% of an arbitrary tactile scale), with zero static shear. "
         f"Thermal photon density is {eng['photon_density_m3']:.1e}/m^3, below target. Reaching "
         f"{PHYS['dense_photon_target_m3']:.0e}/m^3 as a directed beam would cost "
         f"{p_dense_beam/1e6:.0f} MW -- and would still not be rigid"),
        ("2 Plasma instability (kink/sausage)", "FRONTIER",
         f"growth rate gamma ~ v_A/(2 pi a) = {gamma:.1e} Hz (v_A={v_a/1000:.0f} km/s); active feedback at "
         f"{PHYS['feedback_bandwidth_hz']:.0e} Hz over {PHYS['stab_control_channels']} channels -> "
         f"margin {stab:.0f}x. Stabilisable IN PRINCIPLE (as tokamaks do at kHz); GHz control of a "
         f"metre free-air arc is beyond today's tech -- FRONTIER, not forbidden"),
        ("3 Energy density / runtime", "PARTIAL",
         f"chemical primary (metal fuel, {PHYS['chem_heat_of_combustion_j_kg']/1e6:.0f} MJ/kg ~= "
         f"{PHYS['chem_heat_of_combustion_j_kg']/3.6e6:.1f} kWh/kg, ~18x a battery): "
         f"{hilt_chem_s:.1f} s on {PHYS['hilt_fuel_kg']:.1f} kg hilt fuel, "
         f"{pack_chem_s/60:.1f} min on {PHYS['backpack_fuel_kg']:.0f} kg backpack + supercap peaks"),
        ("4 Current return / safety", "FRONTIER",
         "coaxial return (inner current out, outer sheath back -- real coaxial-plasma-gun geometry) or a "
         "dielectric plasma sheath closes the circuit; a small net-current imbalance still gives the "
         "blade-vs-blade clash. Safe high-kA handling is engineering, not a physics wall"),
        ("5 Heat radiated at the user", "PARTIAL",
         f"grip stays <45 C (real stack). But the BLADE radiates: even with a sheath re-vectoring "
         f"{PHYS['sheath_forward_frac']*100:.0f}% forward, ~{flux/1000:.0f} kW/m^2 (~{suns:.0f} suns) still "
         f"reaches the hand at {standoff_m*100:.1f} cm closest approach. Mitigated, not eliminated -- honest"),
        ("6 Handheld fusion", "DROPPED",
         "pure p-B11 fusion is dropped for the saber (never net-energy); the chemical primary is the "
         "baseline. Micro-fusion assist only IF that breakthrough is later assumed"),
    ]
    n_real = sum(1 for _, s, _ in barriers if s.startswith("SOLVED"))
    n_frontier = sum(1 for _, s, _ in barriers if s in ("FRONTIER", "PARTIAL"))
    return dict(
        barriers=barriers, n_real=n_real, n_frontier=n_frontier, n_total=len(barriers),
        gamma_hz=gamma, gamma_inverse_time_s=v_a / r if r > 0 else float("inf"),
        v_alfven_m_s=v_a, stab_margin=stab,
        hilt_chem_s=hilt_chem_s, pack_chem_s=pack_chem_s,
        radiant_flux_w_m2=flux, radiant_suns=suns, radiant_standoff_m=standoff_m,
        dense_p_rad_pa=p_rad_dense, dense_beam_power_w=p_dense_beam,
        i_design_a=i, solid_percent=eng["solid_percent"], p_arc_w=p_arc,
    )


def optimize_system(iters=None, seed=117):
    """Parameter-space sensitivity scan over blade current, diameter, plasma
    density and feedback bandwidth. Candidates must satisfy the simplified
    Bennett-confinement, feedback-margin and runtime-arithmetic constraints.
    Among those, the scan minimises arc power rather than maximising the
    fictitious 'solid' metric. This is a constraint/sensitivity study only --
    current return, heat, mass, user exposure and real MHD control are absent,
    so the result is not a buildable operating point."""
    iters = PHYS["system_search_iters"] if iters is None else iters
    rng = random.Random(seed)
    best = None
    for _ in range(iters):
        i_a = rng.uniform(1500.0, 6000.0)
        dia_mm = rng.uniform(5.0, 14.0)
        dens = 10 ** rng.uniform(21.0, 22.5)
        fb_hz = 10 ** rng.uniform(8.0, 10.0)
        rad = dia_mm * MM / 2.0
        i_bennett = bennett_pinch_current_a(dens, rad, PHYS["arc_plasma_temp_k"])
        if i_a < i_bennett:
            continue                                    # not confined
        b = z_pinch_surface_field_t(i_a, rad)
        v_a = alfven_speed_m_s(b, dens, PHYS["avg_ion_mass_amu"])
        gamma = mhd_growth_rate_hz(v_a, rad)
        if stabilization_margin(fb_hz, gamma) < 10.0:
            continue                                    # not stabilisable with margin
        p_arc = arc_column_power_w(i_a, DIMS["blade_len_m"], PHYS["arc_field_gradient_v_m"])
        p_idle = idle_power_w(i_a, i_bennett, DIMS["blade_len_m"], PHYS["arc_field_gradient_v_m"])
        runtime = chemical_primary_runtime_s(p_idle, PHYS["hilt_fuel_kg"],
                                             PHYS["chem_heat_of_combustion_j_kg"], PHYS["chem_to_arc_eff"])
        if runtime < PHYS["min_runtime_s"]:
            continue                                    # not self-contained
        p_mag = magnetic_pressure_pa(b)
        p_rad = radiation_pressure_pa(p_arc / (math.pi * rad ** 2), 1.0)
        solid = solid_pct(p_mag + p_rad)                # tactile-pressure reference only
        score = -p_arc                                  # minimise power within the toy feasible set
        if best is None or score > best["score"]:
            best = dict(score=score, current_a=i_a, dia_mm=dia_mm, density_m3=dens,
                        feedback_hz=fb_hz, solid_pct=solid, p_arc_w=p_arc,
                        runtime_s=runtime, stab_margin=stabilization_margin(fb_hz, gamma),
                        objective="minimise arc power subject to simplified constraints",
                        pressure_reference_not_solidity=True,
                        demonstrated_hardware=False)
    return best or dict(score=0.0, solid_pct=0.0, note="no feasible point found")


def full_feasibility_report(blade_len_m=None, blade_d_mm=None, plasma_temp_k=None):
    """Compute every number in the honest physics narrative once, in one
    place, for both the console --feasibility report and the in-app M overlay.
    Optional overrides let the live UI sliders (blade length/diameter/temp)
    drive the same real formulas the console report uses."""
    blade_len_m = DIMS["blade_len_m"] if blade_len_m is None else blade_len_m
    blade_d_mm = DIMS["blade_d_mm"] if blade_d_mm is None else blade_d_mm
    plasma_temp_k = PHYS["plasma_temp_K"] if plasma_temp_k is None else plasma_temp_k

    wl_m = PHYS["wavelength_nm"] * NM
    e_photon = photon_energy_j(wl_m)

    waist_m = PHYS["beam_waist_um"] * UM
    i_focus_avg, i_focus_peak = gaussian_focus_intensity(PHYS["laser_power_w"], waist_m)
    below_lo, ratio_lo = breakdown_margin(i_focus_peak)

    blade_d_m = blade_d_mm * MM
    i_column = column_intensity(PHYS["laser_power_w"], blade_d_m)
    col_below_lo, col_ratio_lo = breakdown_margin(i_column)

    p_rad, area = blade_power_budget(blade_len_m, blade_d_m, plasma_temp_k, PHYS["blade_emissivity_upper"])

    e_form, e_sus = laser_power_budget()
    runtime_h = supercap_runtime_hours(PHYS["energy_bank_wh"], e_sus)

    # Real cylindrical-shell area for each layer (not a placeholder): the
    # graphene spreader lines the head, the aerogel/MLI/outer-aerogel/shell
    # stack lines the grip -- using true DIMS areas instead of a fixed guess
    # is the difference between a meaningless number and an honest one.
    head_r_in = DIMS["head_od_mm"] * MM / 2.0 - DIMS["grip_wall_mm"] * MM
    graphene_area = 2 * math.pi * head_r_in * (DIMS["head_len_mm"] * MM)
    grip_r_in = DIMS["grip_od_mm"] * MM / 2.0 - DIMS["grip_wall_mm"] * MM
    aerogel_area = 2 * math.pi * grip_r_in * (DIMS["grip_len_mm"] * MM)
    grip_r_out = DIMS["grip_od_mm"] * MM / 2.0
    shell_area = 2 * math.pi * grip_r_out * (DIMS["grip_len_mm"] * MM)
    layers = [
        (DIMS["graphene_layer_t_mm"] * MM, PHYS["k_graphene_w_mk"], graphene_area),
        (DIMS["aerogel_t_mm"] * MM, PHYS["k_polyimide_aerogel_w_mk"], aerogel_area),
        (DIMS["outer_aerogel_t_mm"] * MM, PHYS["k_carbon_aerogel_w_mk"], aerogel_area),
        (DIMS["grip_wall_mm"] * MM, PHYS["k_shell_w_mk"], shell_area),
    ]
    dT_stack, r_total = multilayer_conduction_drop_k(PHYS["laser_power_sustain_w"], layers)
    # The N-shield MLI formula is real, but radiative heat transfer scales as
    # T^3: at the grip's modest ~320 K environment it is utterly negligible
    # next to conduction (a real assembled MLI blanket's parasitic standoff
    # conduction would dominate anyway) -- MLI only matters where it's
    # actually hot, i.e. the engine bay below, not this laser-cooling path.
    # Reported here purely descriptively for comparison.
    mli_eps_eff = mli_effective_emissivity(DIMS["mli_layers"], PHYS["eps_mli_shield"],
                                            PHYS["eps_surface"], PHYS["eps_surface"])
    dT_mli_grip = PHYS["laser_power_sustain_w"] * linearized_radiative_resistance_k_per_w(
        mli_eps_eff, aerogel_area, 320.0)

    ratio_solid, n_c = polariton_feasibility_ratio(
        PHYS["n_target_m3"], PHYS["T_beam_target_K"], PHYS["m_eff_kg"])

    # --- Internal chemical photon engine (replaces the Orbitron fusion pod) -
    emitter_area = cylinder_surface_area(DIMS["combustor_len_mm"] * MM, DIMS["combustor_d_mm"] * MM)
    p_blackbody = chem_emitter_optical_power_w(PHYS["chem_chamber_temp_k"], emitter_area, PHYS["combustor_emissivity"])
    rt_length = helix_path_length_m(DIMS["cavity_coil_od_mm"] * MM, DIMS["cavity_turns"], DIMS["cavity_pitch_mm"] * MM)
    direct_fraction = cavity_direct_blackbody_fraction(
        PHYS["chem_chamber_temp_k"], wl_m, rt_length, PHYS["cavity_mirror_R"])
    # A passive high-finesse cavity accepts only an absurdly narrow slice of
    # blackbody radiation. The coherent input therefore comes from an assumed
    # combustion-pumped laser-gain/conversion stage at the optimistic
    # pump-to-coherent efficiency in PHYS, not directly from the blackbody.
    p_chem = p_blackbody * PHYS["chem_pump_to_coherent_eff"]
    eta_coherent = chem_overall_photon_efficiency()
    fuel_flow = chem_fuel_flow_kg_s(p_chem, eta_coherent, PHYS["chem_heat_of_combustion_j_kg"])
    total_reactant_kg = DIMS["cartridges"] * DIMS["cartridge_mass_g"] / 1000.0
    chem_runtime_s = reactant_runtime_s(total_reactant_kg, fuel_flow)
    finesse = cavity_finesse(PHYS["cavity_mirror_R"])
    tau_intrinsic = cavity_photon_lifetime_s(rt_length, PHYS["cavity_mirror_R"])
    slow_len_m = DIMS["phc_chip_d_mm"] * MM
    slow_eff_factor = slow_light_effective_factor(
        PHYS["slow_light_factor"], slow_len_m, rt_length)
    tau_eff = slow_light_lifetime_s(
        tau_intrinsic, PHYS["slow_light_factor"], slow_len_m, rt_length)
    t_charge = charge_time_s(tau_eff, PHYS["cavity_charge_lifetimes"])
    charge_fill = cavity_charge_fill_fraction(t_charge, tau_eff)
    dump_energy = cavity_dump_energy_j(p_chem, tau_eff) * charge_fill
    dump_peak_power = cavity_dump_peak_power_w(dump_energy, PHYS["shutter_open_s"])
    rep_rate = repetition_rate_hz(t_charge)
    appears_continuous = flicker_appears_continuous(rep_rate, PHYS["human_flicker_fusion_hz"])
    pulses_available = chem_runtime_s / t_charge if t_charge > 0 else 0.0
    dump_column_intensity = column_intensity(dump_peak_power, blade_d_m)
    dump_below_threshold, dump_ratio_to_threshold = breakdown_margin(
        dump_column_intensity, pulse_s=PHYS["shutter_open_s"])
    air_bd_lo, air_bd_hi = air_breakdown_band_w_m2(PHYS["shutter_open_s"])
    breakdown_area_m2 = dump_peak_power / air_bd_lo if air_bd_lo > 0 else 0.0
    breakdown_spot_d_m = 2.0 * math.sqrt(breakdown_area_m2 / math.pi) if breakdown_area_m2 > 0 else 0.0

    # --- Engine-bay heat rejection: waste heat, heat pipes, radiator, buffer
    waste_heat_w, p_chem_input_w = engine_waste_heat_w(p_chem, eta_coherent)
    captured_goal_w = waste_heat_w * PHYS["heat_pipe_capture_frac"]
    heat_pipe_capacity_w = (DIMS["heat_pipe_count"]
                            * PHYS["heat_pipe_capacity_each_w"])
    captured_w = min(captured_goal_w, heat_pipe_capacity_w)
    heat_pipe_capture_effective_frac = (captured_w / waste_heat_w
                                        if waste_heat_w > 0 else 0.0)
    heat_pipe_capacity_ok = heat_pipe_capacity_w >= captured_goal_w
    parasitic_w = waste_heat_w - captured_w

    fin_len = DIMS["radiator_fin_len_mm"] * MM
    n_fins = DIMS["radiator_fins"]
    bay_r_out = DIMS["engine_bay_od_mm"] * MM / 2.0
    finned_len = DIMS["engine_bay_len_mm"] * MM * 0.6
    fin_area_each = 2.0 * (fin_len * finned_len)
    bare_area = 2 * math.pi * bay_r_out * finned_len
    radiator_area = n_fins * fin_area_each + bare_area
    radiator_capacity_w = radiator_dissipation_w(radiator_area, PHYS["radiator_temp_k"], PHYS["T_amb_K"],
                                                  PHYS["radiator_emissivity"], PHYS["radiator_h_conv_w_m2k"])
    # Baseline honesty: no undemonstrated microfusion brick, hence no fusion-
    # powered active cooling. The 700 W value remains available only to class
    # builds that explicitly opt into the ASSUMED reactor what-if.
    fusion_cooling_w = 0.0
    # Energy conservation does not care whether heat first travels through a
    # heat pipe or leaks locally: every waste watt must either be rejected or
    # be stored in the buffer/structure. Capture fraction affects hot spots
    # and whether the radiator can be used effectively, but the total thermal
    # load is the full waste stream minus actual rejection.
    net_before_active_cooling_w = max(0.0, waste_heat_w - radiator_capacity_w)
    net_to_buffer_w = max(0.0, net_before_active_cooling_w - fusion_cooling_w)
    buffer_capacity_j = thermal_buffer_capacity_j(PHYS["buffer_mass_kg"], PHYS["buffer_cp_j_kgk"],
                                                   PHYS["buffer_delta_t_max_k"])
    thermal_runtime_s = thermally_limited_runtime_s(buffer_capacity_j, net_to_buffer_w)
    engine_runtime_s = min(chem_runtime_s, thermal_runtime_s)

    # engine bay's own local insulation stack, driven by the residual
    # (uncaptured) parasitic leak -- HfC crucible + aerogel/outer-aerogel +
    # structural shell in series (conduction only; the MLI radiative term at
    # these temperatures/gaps is dominated by huge uncertainty in the
    # effective gap temperature, so it's reported separately, not folded in,
    # to avoid manufacturing false precision).
    hfc_area = cylinder_surface_area(DIMS["combustor_len_mm"] * MM, DIMS["combustor_d_mm"] * MM)
    bay_r_in = DIMS["engine_bay_od_mm"] * MM / 2.0 - DIMS["grip_wall_mm"] * MM
    bay_area = 2 * math.pi * bay_r_in * (DIMS["engine_bay_len_mm"] * MM)
    engine_layers = [
        (DIMS["hfc_crucible_t_mm"] * MM, PHYS["k_hfc_w_mk"], hfc_area),
        (DIMS["bay_alumina_foam_t_mm"] * MM, PHYS["k_alumina_foam_w_mk"], bay_area),
        (DIMS["bay_ceramic_fiber_t_mm"] * MM, PHYS["k_ceramic_fiber_w_mk"], bay_area),
        (DIMS["bay_aerogel_t_mm"] * MM, PHYS["k_aerogel_w_mk"], bay_area),
        (DIMS["bay_mli_t_mm"] * MM, 0.1, bay_area),
        (DIMS["bay_carbon_gel_t_mm"] * MM, PHYS["k_carbon_aerogel_w_mk"], bay_area),
        (DIMS["grip_wall_mm"] * MM, PHYS["k_shell_w_mk"], bay_area),
    ]
    dT_engine_bay, r_engine_bay = multilayer_conduction_drop_k(parasitic_w, engine_layers)

    return dict(
        e_photon_j=e_photon, wl_nm=PHYS["wavelength_nm"],
        i_focus_avg=i_focus_avg, i_focus_peak=i_focus_peak,
        focus_below_threshold=below_lo, focus_ratio_to_threshold=ratio_lo,
        i_column=i_column, column_below_threshold=col_below_lo,
        column_ratio_to_threshold=col_ratio_lo,
        blade_p_rad_w=p_rad, blade_area_m2=area,
        blade_rad_is_blackbody_upper_bound=True,
        e_form_w=e_form, e_sus_w=e_sus, runtime_h=runtime_h,
        dT_stack_k=dT_stack, r_total_k_per_w=r_total,
        ratio_solid=ratio_solid, n_c_solid=n_c,
        p_chem_w=p_chem, p_blackbody_w=p_blackbody,
        pump_to_coherent_eff=PHYS["chem_pump_to_coherent_eff"],
        chem_eta_overall=eta_coherent,
        direct_cavity_blackbody_fraction=direct_fraction,
        direct_fraction_is_spectral_upper_bound=True,
        direct_cavity_coupled_w=p_blackbody * direct_fraction,
        cavity_roundtrip_status=("OPTIMISTIC -- mirror_R is treated as effective round-trip survival; "
                                 "a many-reflection folded cavity would compound additional losses"),
        coherent_source_status=("FRONTIER -- a handheld combustion-pumped laser/gain "
                                "stage at this efficiency is not demonstrated"),
        combustion_feed_status=("FRONTIER -- dense Al + liquid-O2-class reactant storage/feed "
                                "is volume-closed but controlled non-detonating combustion "
                                "and cryogenic handling are not demonstrated"),
        crucible_chemical_status=("WALL -- HfC has a melting-point margin, but oxidation, creep, "
                                  "thermal shock and compatible containment in an Al/O2 flame at "
                                  "3800 K are not demonstrated; melt margin alone is not viability"),
        fuel_flow_kg_s=fuel_flow, chem_runtime_s=chem_runtime_s,
        cavity_finesse=finesse, cavity_tau_intrinsic_s=tau_intrinsic, cavity_tau_eff_s=tau_eff,
        slow_light_segment_len_m=slow_len_m,
        slow_light_fill_fraction=(slow_len_m / rt_length if rt_length > 0 else 0.0),
        slow_light_effective_factor=slow_eff_factor,
        cavity_dump_energy_j=dump_energy, cavity_dump_peak_power_w=dump_peak_power,
        charge_time_s=t_charge, charge_lifetimes=PHYS["cavity_charge_lifetimes"],
        charge_fill_fraction=charge_fill,
        rep_rate_hz=rep_rate, appears_continuous=appears_continuous,
        pulses_available=pulses_available,
        dump_column_intensity_w_m2=dump_column_intensity,
        air_breakdown_lo_w_m2=air_bd_lo, air_breakdown_hi_w_m2=air_bd_hi,
        breakdown_spot_d_mm=breakdown_spot_d_m * 1000.0,
        dump_reionizes_full_column=(not dump_below_threshold), dump_ratio_to_threshold=dump_ratio_to_threshold,
        dump_reionizes_seed_filament=breakdown_spot_d_m > 0.001,
        power_shortfall=(p_rad / e_sus) if e_sus > 0 else float("inf"),
        blade_vs_chem_coherent_shortfall=(p_rad / p_chem) if p_chem > 0 else float("inf"),
        blade_vs_blackbody_shortfall=(p_rad / p_blackbody) if p_blackbody > 0 else float("inf"),
        mli_eps_eff=mli_eps_eff, dT_mli_grip_k=dT_mli_grip,
        waste_heat_w=waste_heat_w, p_chem_input_w=p_chem_input_w,
        captured_goal_w=captured_goal_w, captured_w=captured_w,
        heat_pipe_capacity_w=heat_pipe_capacity_w,
        heat_pipe_capture_effective_frac=heat_pipe_capture_effective_frac,
        heat_pipe_capacity_ok=heat_pipe_capacity_ok,
        heat_pipe_status=("FRONTIER -- four 3 mm heat pipes cannot transport tens of kW; "
                          "even an optimistic kW-class total falls far short"),
        parasitic_w=parasitic_w,
        radiator_area_m2=radiator_area, radiator_capacity_w=radiator_capacity_w,
        net_to_buffer_w=net_to_buffer_w,
        net_before_active_cooling_w=net_before_active_cooling_w,
        buffer_capacity_j=buffer_capacity_j,
        fusion_active_cooling_w=fusion_cooling_w,
        fusion_active_cooling_optional_w=PHYS.get("fusion_active_cooling_w", 0.0),
        thermal_runtime_s=thermal_runtime_s, engine_runtime_s=engine_runtime_s,
        dT_engine_bay_k=dT_engine_bay,
    )


# =============================================================================
# SECTION 5 -- GEOMETRY: the buildable hilt, the external chemical photon pod,
#               and the microcavity showcase, all assembled from the DIMS spec.
# =============================================================================

def _tube_between(p0, p1, r, seg=8, color=(200, 200, 200)):
    """A simple round tube (fiber, umbilical cable, standoff) between two 3D
    points, generated directly in the segment's local basis. This is the hot
    geometry primitive (hundreds of calls per hilt), so it avoids building a
    temporary Python-list cylinder and rotating it afterwards."""
    p0 = np.asarray(p0, dtype=float); p1 = np.asarray(p1, dtype=float)
    d = p1 - p0
    length = float(np.linalg.norm(d))
    if length < 1e-9:
        return [], []
    z_axis = d / length
    ref = np.array([0.0, 0.0, 1.0]) if abs(z_axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(ref, z_axis); x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    seg = max(6, int(seg))
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    ring_offsets = r * (np.cos(ang)[:, None] * x_axis + np.sin(ang)[:, None] * y_axis)
    verts = np.vstack((p0 + ring_offsets, p1 + ring_offsets, p0, p1)).tolist()
    c0, c1 = 2 * seg, 2 * seg + 1
    faces = []
    for i in range(seg):
        a, b = i, (i + 1) % seg
        faces.append((a, b, seg + b, seg + a))
        faces.append((c0, b, a))
        faces.append((c1, seg + a, seg + b))
    return verts, faces


def _helix_tube(coil_r, tube_r, turns, pitch, n_seg=120, tube_seg=8):
    """A tube following a helical path (the spiral photon-buildup cavity's
    delay-line waveguide) -- sampled as short straight tube segments via
    _tube_between, the same approximation style used for fins/pipes elsewhere
    in this file."""
    n = max(8, int(n_seg))
    ts = np.linspace(0.0, turns * 2 * np.pi, n + 1)
    pts = [(coil_r * math.cos(t), coil_r * math.sin(t), pitch * t / (2 * math.pi)) for t in ts]
    chunks = [_tube_between(p0, p1, tube_r, seg=tube_seg) for p0, p1 in zip(pts[:-1], pts[1:])]
    return _combine(chunks)


def _apply_exploded_layout(parts, axis_len, shell_keys=frozenset()):
    """Author a proper exploded-assembly layout so the EXPLODE view genuinely
    separates every component (the ad-hoc per-part offsets barely moved).
    Concentric shell/liner parts PEEL radially outward at staggered fan angles
    (revealing the nested layers); the remaining internal parts FAN apart along
    the long axis in assembly (z) order. Offsets are relative to each part's
    real position, so the assembled (explode_amt=0) view is unchanged."""
    metas = []
    for p in parts:
        vv = [m.world_verts() for m in p.meshes if len(m.verts)]
        if not vv:
            metas.append((p, 0.0, 0.0)); continue
        V = np.vstack(vv)
        metas.append((p, float(V[:, 2].mean()), float(np.max(np.hypot(V[:, 0], V[:, 1])))))

    shells = sorted((m for m in metas if m[0].key in shell_keys), key=lambda m: m[2])
    inner = sorted((m for m in metas if m[0].key not in shell_keys), key=lambda m: m[1])

    ns = max(1, len(shells))
    for i, (p, zc, rmax) in enumerate(shells):
        ang = 2 * math.pi * (i / ns) + 0.5
        mag = axis_len * (0.30 + 0.14 * i / ns)          # bigger tubes splay further
        p.explode = np.array([mag * math.cos(ang), mag * math.sin(ang), 0.0])

    if inner:
        z0 = min(m[1] for m in inner)
        z1 = max(m[1] for m in inner)
        span = (z1 - z0) or 1.0
        for i, (p, zc, rmax) in enumerate(inner):
            frac = (zc - z0) / span
            target_z = (frac - 0.5) * axis_len * 1.9      # stretch the stack along Z
            rn_x = axis_len * 0.07 * ((i % 3) - 1)        # small radial spread so
            rn_y = axis_len * 0.05 * (1 if i % 2 else -1)  # coincident parts don't overlap
            p.explode = np.array([rn_x, rn_y, target_z - zc])
    return parts


def _build_hilt_geometry(spec=None):
    """Build the hand-held prop geometry from primitives. ``build_hilt`` is
    the public cached/clone wrapper; this function is the expensive generator.
    The hand-held prop: front tip (z=0) to pommel rear, all in metres, to
    real scale. Returns (parts, z_end, blade_r). See DIMS for every source
    dimension.

    With `spec=None` this is the flagship reference build (all hardware).
    With a HILT_CLASSES spec dict it is a LABELLED VISUAL SCALE STUDY: every
    radius, length and position is multiplied by spec["scale"] and hardware
    flags are honoured. Fixed wall/insulation manufacturing floors do NOT
    shrink that way in reality, so feasibility is governed by the separate
    mass/thermal/packaging audit rather than by this rendering."""
    parts = []

    head_len = DIMS["head_len_mm"] * MM
    grip_len = DIMS["grip_len_mm"] * MM
    engine_bay_len = DIMS["engine_bay_len_mm"] * MM
    pommel_len = DIMS["pommel_len_mm"] * MM
    z_grip0 = head_len
    z_engine0 = head_len + grip_len
    z_pommel0 = z_engine0 + engine_bay_len
    z_end = z_pommel0 + pommel_len

    head_r = DIMS["head_od_mm"] * MM / 2.0
    grip_r = DIMS["grip_od_mm"] * MM / 2.0
    engine_bay_r = DIMS["engine_bay_od_mm"] * MM / 2.0
    pommel_r = DIMS["pommel_od_mm"] * MM / 2.0
    wall = DIMS["grip_wall_mm"] * MM

    # ---- beam aperture (front output window) ------------------------------
    ap_z = DIMS["aperture_z_mm"] * MM
    ap_r = DIMS["aperture_od_mm"] * MM / 2.0
    v, f = _annulus(ap_r, ap_r * 0.7, 0.0, ap_z, seg=36)
    parts.append(Part("aperture", "Beam Output Aperture", [Mesh(v, f, C_APERTURE, "aperture window")],
                       [f"clear aperture {DIMS['aperture_od_mm']:.0f} mm OD"],
                       order=12, explode=(0, 0, -0.06)))

    # ---- collimating lens (f=5mm, per exact laser spec) --------------------
    lens_z = DIMS["lens_z_mm"] * MM
    lens_r = DIMS["lens_d_mm"] * MM / 2.0
    lens_t = DIMS["lens_thick_mm"] * MM
    v, f = _solid_cylinder(lens_r, lens_z - lens_t / 2, lens_z + lens_t / 2, seg=32)
    parts.append(Part("lens", "Collimating Lens", [Mesh(v, f, C_LENS, "lens f=5mm")],
                       [f"dia {DIMS['lens_d_mm']:.0f} mm, f=5 mm -> {PHYS['beam_waist_um']:.0f} um waist"],
                       order=11, explode=(0, 0, -0.05)))

    # ---- photonic-crystal microcavity chip (ON-AXIS, TRUE SCALE) -----------
    # 80x80x0.5 um: at true scale this is a few PIXELS -- see the dedicated
    # MICROCAVITY SHOWCASE (view 6) for a legible, honestly-zoomed build.
    phc_z = DIMS["phc_z_mm"] * MM
    w = DIMS["phc_chip_w_mm"] * MM; dd = DIMS["phc_chip_d_mm"] * MM; t = DIMS["phc_chip_t_mm"] * MM
    v, f = _box(0, 0, phc_z, w, dd, t)
    parts.append(Part("phc", "Photonic-Crystal Microcavity (WS2/CsPbBr3)",
                       [Mesh(v, f, C_PHC_CHIP, "PhC microcavity chip")],
                       [f"{DIMS['phc_chip_w_mm']:.0f} mm substrate carrying the {DIMS['micro_plate_um']:.0f} um active microplate -- see SHOWCASE (key 6)",
                        f"lattice a={DIMS['micro_lattice_nm']:.0f} nm, hole d={DIMS['micro_hole_nm']:.0f} nm"],
                       order=10, explode=(0, 0, -0.04)))

    # ---- PhC BUFFER / STOP-LIGHT CHIP (SECTION 4b-1), TRUE SCALE -----------
    # The chirped W1 taper + band-edge mirror + EIT storage core that buffers
    # the pump, decelerates it, stops it at a plane and vents it forward only
    # when more light pushes. Its real footprint is the derived taper length
    # plus the storage cell -- a fraction of a millimetre, so at true scale it
    # is a sliver here; see the BUFFER SHOWCASE (key 3) for the legible build.
    _bufr = photon_buffer_report()
    buf_len_m = _bufr["taper_len_m"] + DIMS["buf_store_len_um"] * UM
    buf_z = phc_z - DIMS["phc_chip_t_mm"] * MM - buf_len_m / 2.0
    v, f = _box(0, 0, buf_z, DIMS["phc_chip_w_mm"] * MM * 0.6,
                DIMS["phc_chip_d_mm"] * MM * 0.6, buf_len_m)
    parts.append(Part("phc_buffer", "PhC Buffer / Stop-Light Chip (chirped W1 + EIT store)",
                       [Mesh(v, f, C_BUF_TAPER, "buffer chip")],
                       [f"true length {buf_len_m*1e6:.0f} um "
                        f"({_bufr['taper_len_um']:.0f} um chirp + {DIMS['buf_store_len_um']:.0f} um store)",
                        f"a: {_bufr['a_in_nm']:.3f} -> {_bufr['a_out_nm']:.3f} nm over "
                        f"{_bufr['taper_periods']:.0f} periods",
                        f"n_g {_bufr['n_g_in']:.0f} -> {_bufr['n_g_max']:.0f} -> v_g = 0 (EIT dark state)",
                        f"holds {_bufr['n_held_m3']:.1e} m^-3 = "
                        f"pressure reference {_bufr['gas_pressure_pa']/1000:.0f} kPa, no static shear -- see BUFFER view (key 3)",
                        f"needs >= {_bufr['channels_needed']:.0f} parallel channels for the "
                        f"{PHYS['laser_power_w']:.0f} W pump"],
                       order=11, explode=(0, 0, -0.055)))

    # ---- laser diode package (off-axis) + fiber stub to the on-axis chip --
    laser_z = DIMS["laser_z_mm"] * MM
    pkg = DIMS["laser_pkg_mm"] * MM; pkg_h = DIMS["laser_pkg_h_mm"] * MM
    pkg_x = 0.007
    v, f = _box(pkg_x, 0, laser_z, pkg, pkg, pkg_h)
    fv, ff = _tube_between((pkg_x, 0, laser_z), (0, 0, phc_z), 0.00025, seg=8)
    vv, ffz = _combine([(v, f), (fv, ff)])
    parts.append(Part("laser", "CW Diode Laser (AlGaAs, TO-3/butterfly)",
                       [Mesh(vv, ffz, C_LASER_PKG, "laser diode + fiber")],
                       [f"{PHYS['wavelength_nm']:.0f} nm, {PHYS['laser_power_w']:.0f} W max CW",
                        f"pkg {DIMS['laser_pkg_mm']:.0f}x{DIMS['laser_pkg_mm']:.0f}x{DIMS['laser_pkg_h_mm']:.1f} mm",
                        "M2<1.5, linewidth<0.5nm, TE linear pol."],
                       order=9, explode=(0.03, 0, -0.02)))

    # ---- integrated TEC (thermoelectric cooler) plate ----------------------
    tec_t = DIMS["tec_t_mm"] * MM
    v, f = _box(pkg_x, 0, laser_z + pkg_h / 2 + tec_t / 2, pkg * 0.9, pkg * 0.9, tec_t)
    parts.append(Part("tec", "Thermoelectric Cooler", [Mesh(v, f, C_TEC, "TEC")],
                       ["stabilizes 20-30 C to prevent wavelength drift"],
                       order=8, explode=(0.035, 0, -0.01)))

    # ---- compact radial heatsink collar (repackaged from flat 2x2cm spec) -
    # NOTE (honest SWaP finding): the spec's flat 2cm x 2cm fin block does not
    # fit alongside the lens/PhC/laser in a 34mm-diameter head; repackaged
    # here as an equivalent-area radial fin collar around the diode package,
    # the standard real solution for compact laser-diode thermal design.
    hs_z = DIMS["heatsink_z_mm"] * MM
    n_fins = DIMS["heatsink_fins"]
    collar_chunks = []
    for i in range(n_fins):
        ang = 2 * math.pi * i / n_fins
        fx = pkg_x + 0.006 * math.cos(ang)
        fy = 0.006 * math.sin(ang)
        collar_chunks.append(_box(fx, fy, hs_z, 0.0015, 0.0015, 0.014))
    v, f = _combine(collar_chunks)
    parts.append(Part("heatsink", "Aluminium Radial Heatsink", [Mesh(v, f, C_HEATSINK, "heatsink fins")],
                       [f"{DIMS['heatsink_fins']} fins, dissipates ~5 W, keeps grip <40C"],
                       order=7, explode=(0.045, 0, 0.0)))

    # ---- head housing shell (CFRP-PEEK40 braided tube) ---------------------
    v, f = _annulus(head_r, head_r - wall, 0.0, head_len, seg=48)
    parts.append(Part("head_shell", "Emitter Head Housing", [Mesh(v, f, C_CFRP, "head shell")],
                       [f"OD {DIMS['head_od_mm']:.0f} mm, len {DIMS['head_len_mm']:.0f} mm, {PHYS['shell_name']}"],
                       order=13, explode=(0, 0, -0.10)))

    # ---- spiral glass housing (OAM twist, piezo-actuated alignment): -------
    # N-arm borosilicate spiral wound around the head's optical path, 3
    # lattice rings + a piezoelectric base ring for alignment/modulation.
    # Its SPATIAL helix matches the PhC pitch; it does not mechanically chase
    # the GHz optical phase front. Stored photons carry OAM; the blade leaves
    # the hilt TWISTED.
    _oam = oam_binding_synch_report()
    _n_arms = PHYS.get("hilt_spiral_arms", 3)
    _glass_n = PHYS.get("hilt_spiral_glass_n", 1.52)
    _spiral_r = head_r + 0.001
    _spiral_tube_r = 0.002
    _spiral_twist = _oam["twist_rate_rad_m"]
    _spiral_chunks = []
    _n_spiral_seg = 176
    for arm in range(_n_arms):
        arm_offset = 2.0 * math.pi * arm / _n_arms
        for i in range(_n_spiral_seg):
            fz = i / _n_spiral_seg
            fz2 = (i + 1) / _n_spiral_seg
            z1 = 0.001 + fz * (head_len - 0.002)
            z2 = 0.001 + fz2 * (head_len - 0.002)
            phi1 = arm_offset + _spiral_twist * (head_len - z1) * 0.3
            phi2 = arm_offset + _spiral_twist * (head_len - z2) * 0.3
            p1 = (_spiral_r * math.cos(phi1), _spiral_r * math.sin(phi1), z1)
            p2 = (_spiral_r * math.cos(phi2), _spiral_r * math.sin(phi2), z2)
            _spiral_chunks.append(_tube_between(p1, p2, _spiral_tube_r, seg=11))
    _ring_chunks = []
    for ring_i in range(3):
        ring_z = head_len * (0.25 + 0.25 * ring_i)
        ring_r = _spiral_r + 0.0005
        n_ring_seg = 72
        for j in range(n_ring_seg):
            a0 = 2.0 * math.pi * j / n_ring_seg
            a1 = 2.0 * math.pi * (j + 1) / n_ring_seg
            p1 = (ring_r * math.cos(a0), ring_r * math.sin(a0), ring_z)
            p2 = (ring_r * math.cos(a1), ring_r * math.sin(a1), ring_z)
            _ring_chunks.append(_tube_between(p1, p2, 0.0008, seg=6))
    _piezo_chunks = []
    piezo_z = 0.002
    piezo_r = _spiral_r + 0.001
    n_piezo_seg = 54
    for j in range(n_piezo_seg):
        a0 = 2.0 * math.pi * j / n_piezo_seg
        a1 = 2.0 * math.pi * (j + 1) / n_piezo_seg
        p1 = (piezo_r * math.cos(a0), piezo_r * math.sin(a0), piezo_z)
        p2 = (piezo_r * math.cos(a1), piezo_r * math.sin(a1), piezo_z)
        _piezo_chunks.append(_tube_between(p1, p2, 0.0012, seg=8))
    v, f = _combine(_spiral_chunks + _ring_chunks)
    pv, pf = _combine(_piezo_chunks)
    parts.append(Part("spiral_glass", "Spiral Glass Housing (OAM twist, in synch with PhC)",
                       [Mesh(v, f, C_LENS, "spiral glass housing"),
                        Mesh(pv, pf, C_ELECTRONICS, "piezoelectric actuator ring")],
                       [f"{_n_arms}-arm borosilicate spiral, n={_glass_n:.2f}",
                        f"structural/display twist {_oam['twist_rate_rev_m']:.0f} rev/m (not the optical phase pitch)",
                        "piezoelectric alignment/modulation only; bulk phase tracking impossible",
                        "3 inner lattice rings + piezo actuator base ring",
                        "OAM storage is demonstrated only in controlled cryogenic EIT, not this combustion hilt",
                        "blade vortex surface is a visual mnemonic, not literal solid corkscrew light"],
                       order=14, explode=(0, 0, -0.09)))

    # ---- graphene-diamond thermal spreader (lines the head, high-k) -------
    gl_t = DIMS["graphene_layer_t_mm"] * MM
    v, f = _annulus(head_r - wall, head_r - wall - gl_t, 0.0, head_len, seg=48)
    parts.append(Part("graphene", "Graphene-Diamond Thermal Spreader", [Mesh(v, f, C_GRAPHENE, "graphene spreader")],
                       [f"k~{PHYS['k_graphene_w_mk']:.0f} W/m-K, {gl_t*1000:.1f} mm liner"],
                       order=14, explode=(0, 0, -0.08)))

    # ---- confinement rings at the beam base (magnetic/electrostatic) ------
    blade_r = DIMS["blade_d_mm"] * MM / 2.0
    gap = DIMS["confine_ring_gap_mm"] * MM
    tube_r = DIMS["confine_tube_d_mm"] * MM / 2.0
    ring_chunks = []
    for i in range(DIMS["confine_rings"]):
        rr = blade_r + gap + i * (2 * tube_r + 0.0015)
        v, f = _torus(rr, tube_r, seg_major=34, seg_tube=10)
        ring_chunks.append(_translate((v, f), (0, 0, -0.002 - i * 0.003)))
    v, f = _combine(ring_chunks)
    parts.append(Part("confine", "Magnetic/Electrostatic Confinement Rings", [Mesh(v, f, C_CONFINE, "confinement rings")],
                       [f"{DIMS['confine_rings']} rings, electromagnetic E x B confinement",
                        "limited plasma-column stability, NOT rigid"],
                       order=15, explode=(0, 0, -0.03)))

    # ---- heat-director cone (coned top, vectors blade-base heat forward) ---
    # AlN frustum + aluminized inner liner, stand off the head on CFRP struts
    # with base intake vents: hot gas chimney-drafts up and out the cone mouth
    # instead of washing back over the grip. Numbers are ray-marched.
    _hc = heat_cone_report()
    _cl = DIMS["cone_len_mm"] * MM
    _rb = DIMS["cone_base_od_mm"] * MM / 2.0
    _rt = DIMS["cone_tip_od_mm"] * MM / 2.0
    _cw = DIMS["cone_wall_mm"] * MM
    _zc1 = -DIMS["cone_gap_mm"] * MM
    _zc0 = _zc1 - _cl
    v, f = _frustum(_rb, _rb - _cw, _rt, _rt - _cw, _zc0, _zc1, seg=48)
    _lin = DIMS["cone_liner_t_mm"] * MM
    vl, fl = _frustum(_rb - _cw, _rb - _cw - _lin,
                      _rt - _cw, _rt - _cw - _lin, _zc0, _zc1, seg=48)
    _vent_chunks = []
    _zvent = _zc1 - 0.006
    for _i in range(DIMS["cone_vents"]):
        _a = 2.0 * math.pi * _i / DIMS["cone_vents"]
        _vent_chunks.append(_tube_between(
            ((_rb - _cw) * math.cos(_a), (_rb - _cw) * math.sin(_a), _zvent),
            (_rb * math.cos(_a), _rb * math.sin(_a), _zvent),
            DIMS["cone_vent_d_mm"] * MM / 2.0, seg=6))
    vv, ff = _combine(_vent_chunks)
    _strut_chunks = []
    for _i in range(DIMS["cone_struts"]):
        _a = 2.0 * math.pi * _i / DIMS["cone_struts"] + math.pi / 4.0
        _strut_chunks.append(_tube_between(
            (head_r * 0.94 * math.cos(_a), head_r * 0.94 * math.sin(_a), -0.0005),
            ((_rb - _cw) * math.cos(_a), (_rb - _cw) * math.sin(_a), _zc1),
            DIMS["cone_strut_w_mm"] * MM / 2.0, seg=8))
    sv, sf = _combine(_strut_chunks)
    parts.append(Part("heat_cone", "Heat-Director Cone (coned top, vectors heat forward)",
                       [Mesh(v, f, C_CONE, "AlN frustum wall"),
                        Mesh(vl, fl, C_CONE_LINER, "aluminized inner liner"),
                        Mesh(vv, ff, C_TI_HFC_DK, "base intake vents"),
                        Mesh(sv, sf, C_CFRP, "standoff struts")],
                       [f"{DIMS['cone_len_mm']:.0f} mm frustum, "
                        f"{DIMS['cone_base_od_mm']:.0f} -> {DIMS['cone_tip_od_mm']:.0f} mm OD",
                        f"ray-marched: {_hc['fwd_fraction']*100:.0f}% of the blade base's "
                        f"radiation re-vectored FORWARD",
                        f"{_hc['back_fraction']*100:.0f}% escapes the base gap, "
                        f"{_hc['absorbed_fraction']*100:.1f}% absorbed by the liner",
                        f"chimney: {_hc['chimney_v_m_s']:.1f} m/s draft, "
                        f"{_hc['chimney_w']:.0f} W of head plume ducted forward",
                        f"{DIMS['cone_vents']} vents + {DIMS['cone_struts']} struts, "
                        f"{DIMS['cone_gap_mm']:.0f} mm standoff gap",
                        f"AlN wall: skin ~{_hc['cone_skin_k']-273.15:.0f} C in a burst "
                        f"(rated {PHYS['cone_t_max_k']-273.15:.0f} C) -- a heat part, not a grip",
                        "handles only the blade segment INSIDE it -- stated, not hidden"],
                       order=13, explode=(0, 0, -0.14)))

    # ---- grip shell (what the hand holds) ----------------------------------
    v, f = _annulus(grip_r, grip_r - wall, z_grip0, z_engine0, seg=44)
    parts.append(Part("grip_shell", "Grip Housing (CFRP-PEEK40)", [Mesh(v, f, C_CFRP, "grip shell")],
                       [f"OD {DIMS['grip_od_mm']:.0f} mm, len {DIMS['grip_len_mm']:.0f} mm",
                        f"{PHYS['shell_name']} braided tube, {DIMS['grip_wall_mm']:.1f} mm wall",
                        f"rho {PHYS['rho_shell_kg_m3']:.0f} kg/m3 -- 3.1x lighter than the old Ti-HfC",
                        f"working strength {PHYS['shell_sigma_working_mpa']:.0f} MPa"],
                       order=16, explode=(0, 0, 0.0)))

    # ---- layered thermal isolation in the grip: primary aerogel -> MLI ------
    # radiation barrier -> outer aerogel foam -> structural shell (already
    # built above). Inside-out order matches the real spec: this is what
    # keeps the grip at ambient while the laser/TEC side runs warmer
    # (see --feasibility for the actual numbers).
    ag_t = DIMS["aerogel_t_mm"] * MM
    mli_t = DIMS["mli_band_t_mm"] * MM
    outer_ag_t = DIMS["outer_aerogel_t_mm"] * MM
    r_shell_in = grip_r - wall
    r_outerag_in = r_shell_in - outer_ag_t
    r_mli_in = r_outerag_in - mli_t
    r_aerogel_in = r_mli_in - ag_t
    gz0, gz1 = z_grip0 + 0.002, z_engine0 - 0.002

    v, f = _annulus(r_aerogel_in + ag_t, r_aerogel_in, gz0, gz1, seg=44)
    parts.append(Part("aerogel", "Polyimide Aerogel Liner (G1-flex)", [Mesh(v, f, C_POLYIMIDE, "polyimide aerogel liner")],
                       [f"k~{PHYS['k_polyimide_aerogel_w_mk']*1000:.0f} mW/m-K, {ag_t*1000:.1f} mm",
                        "flexible TP-compatible aerogel -- survives knocks that crack silica"],
                       order=17, explode=(0, 0, 0.02)))

    v, f = _annulus(r_mli_in + mli_t, r_mli_in, gz0, gz1, seg=44)
    parts.append(Part("mli_band", f"MLI Radiation Barrier ({DIMS['mli_layers']}-layer pack)",
                       [Mesh(v, f, C_MLI, "MLI band")],
                       [f"{DIMS['mli_layers']} aluminized-foil shields, eps~{PHYS['eps_mli_shield']:.2f} each",
                        "rendered as ONE representative band, not 30 separate meshes",
                        "real N-shield formula computed in --feasibility (dominant at high T)"],
                       order=18, explode=(0, 0, 0.025)))

    v, f = _annulus(r_outerag_in + outer_ag_t, r_outerag_in, gz0, gz1, seg=44)
    parts.append(Part("outer_aerogel", "Carbon Aerogel Outer Layer (IR-opaque)", [Mesh(v, f, C_CARBON_GEL, "carbon aerogel")],
                       [f"{outer_ag_t*1000:.1f} mm, k={PHYS['k_carbon_aerogel_w_mk']*1000:.0f} mW/m-K -- lowest-k in the db",
                        "IR-opaque: also blocks what little radiation crosses the MLI"],
                       order=19, explode=(0, 0, 0.03)))

    # ---- ceramic/silicone ergonomic grip-pad rings (outer surface texture) -
    n_pads = DIMS["grip_pad_rings"]
    pad_t = DIMS["grip_pad_t_mm"] * MM
    pad_w = (z_engine0 - z_grip0) / (n_pads * 2.2)
    chunks = []
    for i in range(n_pads):
        pz = z_grip0 + (i + 0.5) * (z_engine0 - z_grip0) / n_pads
        v, f = _annulus(grip_r + pad_t, grip_r, pz - pad_w / 2, pz + pad_w / 2, seg=40)
        chunks.append((v, f))
    v, f = _combine(chunks)
    parts.append(Part("grip_pad", "Ceramic/Silicone Grip-Pad Rings", [Mesh(v, f, C_GRIP_PAD, "grip pad")],
                       [f"{n_pads}x raised ergonomic rings, negligible added thermal resistance"],
                       order=20, explode=(0, 0.015, 0.0)))

    # ---- thermal glove / gauntlet (separate 4-ply fabric assembly, ---------
    # modeled as plies wrapped over the grip the way the real glove is worn)
    _glv = thermal_glove_report()
    _gz0 = z_grip0 + 0.001
    _gz1 = z_engine0 - 0.001
    _gply = [("Nomex knit liner", DIMS["glove_liner_t_mm"], C_GLOVE_KNIT),
             ("PTFE moisture barrier", DIMS["glove_barrier_t_mm"], C_MLI),
             ("aerogel-felt batt", DIMS["glove_aerogel_t_mm"], C_AEROGEL),
             ("aluminized PBI shell", DIMS["glove_shell_t_mm"], C_GLOVE_OUTER)]
    _gmeshes = []
    _gr = grip_r
    for _pn, _pt, _pc in _gply:
        _t = _pt * MM
        _pv, _pf = _annulus(_gr + _t, _gr, _gz0, _gz1, seg=54)
        _gmeshes.append(Mesh(_pv, _pf, _pc, f"glove ply: {_pn}"))
        _gr += _t
    _st_chunks = []
    for _ri in range(5):
        _rz = _gz0 + (_ri + 0.5) * (_gz1 - _gz0) / 5.0
        _stv, _stf = _annulus(_gr + 0.0007, _gr, _rz - 0.0008, _rz + 0.0008, seg=54)
        _st_chunks.append((_stv, _stf))
    _stv, _stf = _combine(_st_chunks)
    _cv, _cf = _frustum(_gr + 0.0035, _gr + 0.0025, _gr - 0.0005, _gr - 0.0015,
                        _gz1, _gz1 + DIMS["glove_cuff_len_mm"] * MM * 0.35, seg=54)
    parts.append(Part("gauntlet", "Thermal Glove (4-ply fabric, NFPA-1971-style)",
                       _gmeshes + [Mesh(_stv, _stf, C_GLOVE_OUTER, "stitched grip-texture rings"),
                                   Mesh(_cv, _cf, C_GLOVE_OUTER, "flared cuff (wrist)")],
                       [f"{_glv['t_total_mm']:.1f} mm fabric, {_glv['gsm_total']*1000:.0f} g/m2, "
                        f"{_glv['mass_kg']*1000:.0f} g",
                        "plies (out->in): aluminized PBI shell / aerogel-felt batt / "
                        "PTFE barrier / Nomex liner",
                        f"TPP-style rating ~{_glv['tpp_cal_cm2']:.0f} cal/cm^2 "
                        "(NFPA-1971 2 cal/cm2-s method)",
                        f"{_glv['t_contact_burn_s']:.0f} s to burn touching the "
                        f"{PHYS['radiator_temp_k']:.0f} K fin pack",
                        f"blade-flux rating: outer face fails in {_glv['t_blade_outer_degrade_s']:.3f} s "
                        "at full output -- distance is the real shield (stated)",
                        f"hand side over the grip: {_glv['hand_temp_c']:.0f} C",
                        "passive baseline: no fantasy 50 W Peltier band; active",
                        "cooling is audited separately and rejected for heat-sinking"],
                       order=21, explode=(0, 0.02, 0.0)))

    # ---- driver electronics board ------------------------------------------
    el_z = DIMS["electronics_z_mm"] * MM
    el_l = DIMS["electronics_l_mm"] * MM; el_w = DIMS["electronics_w_mm"] * MM; el_t = DIMS["electronics_t_mm"] * MM
    v, f = _box(0, -0.008, el_z, el_w, el_t, el_l)
    parts.append(Part("electronics", "Constant-Current Driver + Control PCB", [Mesh(v, f, C_ELECTRONICS, "driver PCB")],
                       ["2-3 A / 2-3 V constant current, <1% power ripple",
                        "feedback stabilization, safety interlock logic"],
                       order=18, explode=(0, -0.02, 0.0)))

    # ---- supercapacitor / battery bank (on-axis, widest power component) --
    sc_z = DIMS["supercap_z_mm"] * MM
    sc_r = DIMS["supercap_d_mm"] * MM / 2.0
    sc_l = DIMS["supercap_len_mm"] * MM
    v, f = _solid_cylinder(sc_r, sc_z - sc_l / 2, sc_z + sc_l / 2, seg=36)
    parts.append(Part("supercap", "Supercapacitor / Li-ion Bank", [Mesh(v, f, C_SUPERCAP, "power bank")],
                       [f"{PHYS['energy_bank_wh']:.0f} Wh, equivalent-volume conformal cell array",
                        f"visual proxy dia {DIMS['supercap_d_mm']:.0f} mm; packaging audit uses "
                        f"{PHYS['pack_wh_per_l']:.0f} Wh/L",
                        "baseline continuous power; the internal engine assists in pulsed bursts"],
                       order=19, explode=(0, 0, 0.05)))

    # ---- engine bay: internal chemical photon engine (combustor + cavity + --
    # shutter + cartridges) lives here, bulged slightly from the 60 mm grip.
    # Honest SWaP note: fitting a genuine engine required lengthening the
    # hilt beyond the minimal 20-30 cm prop spec -- reported, not hidden.
    v, f = _annulus(engine_bay_r, engine_bay_r - wall, z_engine0, z_pommel0, seg=44)
    parts.append(Part("engine_bay_shell", "Engine Bay Housing (CFRP-PEEK40)", [Mesh(v, f, C_CFRP, "engine bay shell")],
                       [f"OD {DIMS['engine_bay_od_mm']:.0f} mm, len {DIMS['engine_bay_len_mm']:.0f} mm",
                        "bulged from the 60 mm grip to fit the internal engine"],
                       order=29, explode=(0, 0, 0.03)))

    # ---- engine-bay gradient insulation (5-layer B1 stack, inside the bay --
    # shell): refractory hot-face -> aerogel -> MLI -> carbon-aerogel cold-face
    _bt = (DIMS["bay_alumina_foam_t_mm"] + DIMS["bay_ceramic_fiber_t_mm"]
           + DIMS["bay_aerogel_t_mm"] + DIMS["bay_mli_t_mm"]
           + DIMS["bay_carbon_gel_t_mm"]) * MM
    v, f = _annulus(engine_bay_r - wall, engine_bay_r - wall - _bt,
                    z_engine0 + 0.002, z_pommel0 - 0.002, seg=44)
    parts.append(Part("bay_insulation", "Engine-Bay Gradient Insulation (5-layer, B1)",
                       [Mesh(v, f, C_ALUMINA, "B1-gradient bay stack")],
                       [f"{_bt*1000:.1f} mm total: alumina-foam/ceramic-fiber/"
                        "silica-aerogel/MLI/carbon-aerogel",
                        "refractory hot-face -> aerogel -> MLI -> carbon-aerogel cold-face",
                        "each layer sees less dT than the last (the synergy)"],
                       order=29, explode=(0, 0, 0.045)))
    parts.extend(build_engine_parts(z0=z_engine0, include_fiber=True))

    # ---- pommel housing + rear cap ------------------------------------------
    v1, f1 = _annulus(pommel_r, pommel_r - wall, z_pommel0, z_end, seg=44)
    v2, f2 = _solid_cylinder(pommel_r - wall, z_end, z_end + wall, seg=44)
    vv, ff = _combine([(v1, f1), (v2, f2)])
    parts.append(Part("pommel_shell", "Pommel Housing (CFRP-PEEK40)", [Mesh(vv, ff, C_CFRP, "pommel")],
                       [f"OD {DIMS['pommel_od_mm']:.0f} mm, len {DIMS['pommel_len_mm']:.0f} mm"],
                       order=20, explode=(0, 0, 0.08)))

    # ---- minuscule p-B11 fusion reactor in the pommel (IEC grid): ----------
    # supplemental power only -- runs the EIT control field, PhC tuning and
    # the gauntlet's Peltier assist; the chemical engine still makes the light.
    _fus = micro_fusion_reactor_report()
    _fus_r = (3.0 * PHYS["fusion_reactor_volume_cm3"] / (4.0 * math.pi)) ** 0.3333333333333333 * 0.01
    _fus_z = z_pommel0 + pommel_len * 0.6
    v_shell, f_shell = _annulus(_fus_r, _fus_r - 0.001, _fus_z - 0.008, _fus_z + 0.008, seg=32)
    _core_r = _fus_r * 0.5
    v_core, f_core = _solid_cylinder(_core_r, _fus_z - 0.005, _fus_z + 0.005, seg=24)
    _iec_chunks = []
    for ring_i in range(3):
        ring_z = _fus_z - 0.004 + 0.004 * ring_i
        ring_r = _fus_r * 0.75
        for j in range(36):
            a0 = 2.0 * math.pi * j / 36
            a1 = 2.0 * math.pi * (j + 1) / 36
            p1 = (ring_r * math.cos(a0), ring_r * math.sin(a0), ring_z)
            p2 = (ring_r * math.cos(a1), ring_r * math.sin(a1), ring_z)
            _iec_chunks.append(_tube_between(p1, p2, 0.0003, seg=6))
    v_iec, f_iec = _combine(_iec_chunks)
    parts.append(Part("fusion_reactor", "Assumed Minuscule p-B11 Fusion Reactor (aneutronic)",
                       [Mesh(v_shell, f_shell, C_BL_CHAMBER, "reactor shell"),
                        Mesh(v_core, f_core, C_BL_CHAMBER, "fusion core (glowing)"),
                        Mesh(v_iec, f_iec, C_ELECTRONICS, "IEC electrode grid")],
                       [f"{PHYS['fusion_reactor_power_w']:.0f} W thermal, "
                        f"{PHYS['fusion_reactor_eta']*100:.0f}% direct conversion",
                        f"{_fus['p_electric_w']:.0f} W electric -> powers the EIT control "
                        "field + PhC tuning + active cooling",
                        f"mass: {PHYS['fusion_reactor_mass_kg']*1000:.0f}g, vol: "
                        f"{PHYS['fusion_reactor_volume_cm3']:.0f} cm^3 (minuscule)",
                        f"fuel: {_fus['fuel_ug_s']:.2f} ug/s, 1g lasts {_fus['runtime_min']:.0f} min",
                        "aneutronic: p + 11B -> 3 alpha + 8.7 MeV (no neutrons)",
                        "waste: helium -> heat pipes -> radiator (no activation)",
                        "IEC grid: 3 electrostatic confinement electrode rings",
                        "ROLE: chemical engine creates light; ASSUMED fusion powers "
                        "EIT hold + PhC active tuning",
                        "STATUS: what-if only -- handheld net-energy p-B11 is undemonstrated",
                        f"auxiliary electric power: {_fus['p_electric_w']:.0f} W what-if",
                        f"{'FITS' if _fus['fits_in_pommel'] else 'TOO LARGE'} in pommel, "
                        f"{'fightable' if _fus['is_fightable'] else 'too heavy'}"],
                       order=22, explode=(0, 0, 0.12)))

    # ---- activation button / safety interlock stud -------------------------
    bt_z = DIMS["button_z_mm"] * MM
    bt_r = DIMS["button_d_mm"] * MM / 2.0
    v, f = _solid_cylinder(bt_r, 0, 0.003, seg=16)
    v = (np.asarray(v) @ rot_x(math.pi / 2).T + np.array([0, pommel_r, bt_z])).tolist()
    parts.append(Part("button", "Activation Button / Safety Interlock", [Mesh(v, f, C_BUTTON, "activation button")],
                       ["press-hold ignition, auto-shutoff on release",
                        "thermal/overheat interlock (trips if the engine over-fires)"],
                       order=21, explode=(0, 0.02, 0.0)))

    hilt_shells = {"head_shell", "graphene", "grip_shell", "aerogel", "mli_band",
                   "outer_aerogel", "grip_pad", "pommel_shell", "engine_bay_shell",
                   "bay_insulation", "heat_cone", "gauntlet", "confine"}
    _apply_exploded_layout(parts, z_end, hilt_shells)

    if spec is not None:
        # class build: hardware flags remove subsystems the class does not fit,
        # then the whole hilt is miniaturised by the class's scale factor.
        drop = set()
        if not spec.get("cone", False):
            drop.add("heat_cone")
        if not spec.get("glove", False):
            drop.add("gauntlet")
        if not spec.get("fusion", False):
            drop.add("fusion_reactor")
        parts = [p for p in parts if p.key not in drop]
        s = float(spec.get("scale", 1.0))
        if s != 1.0:
            for p in parts:
                for m in p.meshes:
                    m.verts = m.verts * s
                    m.pivot = m.pivot * s
                p.explode = p.explode * s
            z_end *= s
            blade_r *= s
            # the spec strings were authored at full scale -- append each
            # part's true measured envelope so the hover card never
            # misrepresents the miniature (e.g. a 0.42x aperture is 8.4 mm,
            # not the "20 mm OD" its full-scale line quotes).
            for p in parts:
                if not p.meshes:
                    continue
                w = np.vstack([m.world_verts() for m in p.meshes])
                d = (w.max(axis=0) - w.min(axis=0)) * 1000.0
                p.specs.append(
                    f"visual scale {s:.2f}x study -- rendered envelope "
                    f"{d[0]:.1f} x {d[1]:.1f} x {d[2]:.1f} mm; "
                    "fixed wall/insulation floors are audited in --hilt-classes")
    return parts, z_end, blade_r


_HILT_PROTO = None


def _clone_parts_shallow(parts):
    """Clone the logical part/mesh graph while sharing immutable vertex and
    face arrays. Scaling rebinds ``verts``/``pivot``/``explode`` rather than
    mutating them, and rendering never writes geometry, so this is safe and is
    orders of magnitude cheaper than regenerating thousands of tube facets."""
    out = []
    for p in parts:
        meshes = [Mesh(m.verts, m.faces, m.color, m.name, m.group,
                       m.pivot, m.spin, m.alpha) for m in p.meshes]
        out.append(Part(p.key, p.name, meshes, list(p.specs), p.order,
                        np.array(p.explode, copy=True)))
    return out


def build_hilt(spec=None):
    """The hand-held prop: front tip (z=0) to pommel rear, all in metres, to
    real scale. Returns (parts, z_end, blade_r).

    The flagship geometry is generated once and cloned for the weight-class
    ladder. This is a semantics-preserving performance optimisation: class
    builds still apply the same hardware drops, labelled visual-scale
    miniaturisation, measured-envelope annotations and finite geometry checks
    as before. Engineering feasibility is separately audited volumetrically."""
    global _HILT_PROTO
    if _HILT_PROTO is None:
        _HILT_PROTO = _build_hilt_geometry()
    proto_parts, z_end, blade_r = _HILT_PROTO
    parts = _clone_parts_shallow(proto_parts)

    drop = set()
    # The impossible/undemonstrated microfusion brick is not part of the
    # non-fictional baseline. It exists only in class builds that explicitly
    # opt into the ASSUMED what-if (currently class 13).
    if spec is None or not spec.get("fusion", False):
        drop.add("fusion_reactor")
    if spec is not None:
        if not spec.get("cone", False):
            drop.add("heat_cone")
        if not spec.get("glove", False):
            drop.add("gauntlet")
    parts = [p for p in parts if p.key not in drop]
    if spec is not None:
        s = float(spec.get("scale", 1.0))
        if s != 1.0:
            for p in parts:
                for m in p.meshes:
                    m.verts = m.verts * s
                    m.pivot = m.pivot * s
                p.explode = p.explode * s
            z_end *= s
            blade_r *= s
            for p in parts:
                if not p.meshes:
                    continue
                w = np.vstack([m.world_verts() for m in p.meshes])
                d = (w.max(axis=0) - w.min(axis=0)) * 1000.0
                p.specs.append(
                    f"visual scale {s:.2f}x study -- rendered envelope "
                    f"{d[0]:.1f} x {d[1]:.1f} x {d[2]:.1f} mm; "
                    "fixed wall/insulation floors are audited in --hilt-classes")
    return parts, z_end, blade_r


def _parts_z_bounds(parts):
    """True (z_min, z_max) extent (m) of a part list at angle 0 -- measured
    bounds including emitter/cone protrusion forward of z=0, used for honest
    'real scale' labels and camera framing instead of the body-only z_end."""
    lo = np.inf; hi = -np.inf
    for p in parts:
        for m in p.meshes:
            w = m.world_verts()
            lo = min(lo, w[:, 2].min()); hi = max(hi, w[:, 2].max())
    if lo > hi:
        return 0.0, 0.0
    return lo, hi


def _parts_z_span(parts):
    lo, hi = _parts_z_bounds(parts)
    return hi - lo


def class_geometry_spec(entry):
    """Geometry spec for a class entry. Infeasible classes may still carry a
    labelled visual scale study in ``geom_spec``; it is not an engineering
    sign-off (that is the ladder/packaging audit's job)."""
    return entry["spec"] if entry.get("spec") is not None else entry.get("geom_spec")


def build_hilt_class(cls):
    """Fully modeled geometry for weight class `cls` (1..13): the same parts
    inventory as the flagship, scaled by the class's miniaturisation factor
    with its hardware flags applied. Returns (parts, z_end, blade_r)."""
    entry = HILT_CLASSES[int(cls) - 1]
    parts, z_end, blade_r = build_hilt(class_geometry_spec(entry))
    return parts, z_end, blade_r


def export_hilt_class_objs(out_dir="export/classes"):
    """Write one OBJ per weight class -- all 13 hilts as real modeled
    geometry (scaled miniatures where the class spec miniaturises)."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for entry in HILT_CLASSES:
        gspec = class_geometry_spec(entry)
        parts, z_end, blade_r = build_hilt(gspec)
        name = f"class_{entry['cls']:02d}_{entry['style'].lower()}_{entry['cap_lb']:.1f}lb"
        path = os.path.join(out_dir, f"{name}.obj")
        with open(path, "w") as fh:
            fh.write(f"# {name} -- class {entry['cls']} '{entry['style']}' hilt "
                     f"(visual scale {gspec.get('scale', 1.0) if gspec else 1.0}; "
                     "ladder audit governs feasibility), exported by LS.py\n")
            voff = 1
            for part in parts:
                for mesh in part.meshes:
                    fh.write(f"o {part.key}_{mesh.name or 'mesh'}\n")
                    for x, y, z in mesh.verts:
                        fh.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
                    for face in mesh.faces:
                        fh.write("f " + " ".join(str(i + voff) for i in face) + "\n")
                    voff += len(mesh.verts)
        print(f"wrote {path}")
        paths.append(path)
    return paths


def build_blade_mesh(length_m, diameter_m, temp_k, z_front=-0.005):
    """The plasma channel itself, with a STYLIZED macroscopic vortex surface.
    Real OAM is an azimuthal optical phase winding at wavelength scale; it
    does not inherently create this large visible corkscrew intensity shape.
    The mesh uses the structural/display twist only as a visual mnemonic.
    Built fresh whenever length/diameter/temp change. Not part of build_hilt()
    because the emission only exists while ignited."""
    r = diameter_m / 2.0
    z0 = z_front
    z1 = z_front - length_m

    l = oam_topological_charge()
    twist_rate = spiral_phc_twist_rate_rad_m(l)
    n_seg, n_ring = 88, 40

    # lobed vortex surface: cross-section is r*(1+0.08*cos(l*(ang-phi))),
    # the l-fold lobe pattern twisting with z at the PhC twist rate
    v, f = [], []
    for i in range(n_seg + 1):
        fz = i / n_seg
        z = z0 + (z1 - z0) * fz
        phi = twist_rate * (z0 - z) * l
        for j in range(n_ring):
            ang = 2.0 * math.pi * j / n_ring + phi
            r_mod = r * (1.0 + 0.08 * math.cos(l * (ang - phi)))
            x = r_mod * math.cos(ang)
            y = r_mod * math.sin(ang)
            v.append((x, y, z))
    for i in range(n_seg):
        for j in range(n_ring):
            j2 = (j + 1) % n_ring
            f.append((i * n_ring + j, i * n_ring + j2, (i + 1) * n_ring + j2))
            f.append((i * n_ring + j, (i + 1) * n_ring + j2, (i + 1) * n_ring + j))

    # faint vortex rings inside the column -- the OAM helical lattice
    _vortex_chunks = []
    n_vortex = 6
    for vi in range(n_vortex):
        vz = z0 + (z1 - z0) * (vi + 0.5) / n_vortex
        vphi = twist_rate * (z0 - vz) * l
        vring_r = r * 0.7
        vring_tube = r * 0.05
        n_vs = 54
        for j in range(n_vs):
            a0 = 2.0 * math.pi * j / n_vs + vphi
            a1 = 2.0 * math.pi * (j + 1) / n_vs + vphi
            p1 = (vring_r * math.cos(a0), vring_r * math.sin(a0), vz)
            p2 = (vring_r * math.cos(a1), vring_r * math.sin(a1), vz)
            _vortex_chunks.append(_tube_between(p1, p2, vring_tube, seg=6))
    vv_vortex, ff_vortex = _combine(_vortex_chunks)

    cap_v, cap_f = _sphere(r, seg=26)
    cap_v = (np.asarray(cap_v) @ rot_x(math.pi / 2).T + np.array([0, 0, z1])).tolist()
    vv, ff = _combine([(v, f), (cap_v, cap_f), (vv_vortex, ff_vortex)])
    color = blackbody_rgb(temp_k)
    oam = oam_binding_synch_report()
    return Part("blade", "Ionized-Air Emission Column (stylized OAM vortex surface)",
                [Mesh(vv, ff, color, "twisted plasma blade")],
                [f"{length_m*100:.0f} cm x {diameter_m*1000:.0f} mm, ~{temp_k:.0f} K glow",
                 f"OAM design charge l={l}; visual structural twist {oam['twist_rate_rev_m']:.0f} rev/m",
                 f"{oam['oam_per_photon_hbar']:.0f} hbar/photon is phase angular momentum, not a solid corkscrew",
                 "NOT a rigid solid -- an ionized gas/laser emission column"],
                order=22, explode=(0, 0, 0.0))


def build_engine_parts(z0=0.0, include_fiber=True):
    """The internal CHEMICAL photon engine in the hilt's engine bay. A metal-
    powder/oxidizer combustion chamber heats a refractory emitter to real
    blackbody-radiating temperatures. That broadband pump cannot usefully
    feed the narrow high-finesse cavity directly, so the model inserts an
    explicitly FRONTIER-tagged pumped-gain/conversion stage; only its coherent
    output charges the folded delay-line cavity with an inline photonic-crystal
    slow-light segment (real group-index enhancement, separate from and
    multiplicative with the mirror finesse); a fast photonic-crystal shutter
    then cavity-dumps the accumulated energy in a directed burst. This is
    the SAME real mechanism as a Q-switched / cavity-dumped laser (closed-
    shutter charge, fast output coupling) -- NOT the 'chaotic bouncing
    causes parametric amplification' framing of the original note, which
    would need an active gain medium to exceed input power without
    violating energy conservation. Shared by build_hilt() (in place, at
    hilt-relative z0) and build_engine_showcase() (standalone, z0=0)."""
    parts = []
    bay_len = DIMS["engine_bay_len_mm"] * MM
    bay_r = DIMS["engine_bay_od_mm"] * MM / 2.0
    wall = DIMS["grip_wall_mm"] * MM

    # ---- combustion / blackbody emitter (rear of the bay) ------------------
    comb_r = DIMS["combustor_d_mm"] * MM / 2.0
    comb_len = DIMS["combustor_len_mm"] * MM
    comb_z1 = z0 + bay_len - 0.006
    comb_z0 = comb_z1 - comb_len
    v, f = _solid_cylinder(comb_r, comb_z0, comb_z1, seg=32)
    _comb_fin_chunks = []
    n_comb_fins = 9
    for fi in range(n_comb_fins):
        fa = 2.0 * math.pi * fi / n_comb_fins
        fx = comb_r * 0.5 * math.cos(fa)
        fy = comb_r * 0.5 * math.sin(fa)
        _comb_fin_chunks.append(_box(fx, fy, (comb_z0 + comb_z1) / 2.0,
                                     comb_r * 0.4, 0.001, comb_len * 0.9))
    v_cf, f_cf = _combine(_comb_fin_chunks)
    parts.append(Part("combustor", "Combustion / Blackbody Emitter Chamber",
                      [Mesh(v, f, C_CHAMBER, "combustor"),
                       Mesh(v_cf, f_cf, C_HFC, "internal heat-transfer fins")],
                       [f"Al/O2 metal-powder combustion, refractory liner ~{PHYS['chem_chamber_temp_k']:.0f} K",
                        "real Stefan-Boltzmann thermal emission -- see feasibility for W output",
                        f"{n_comb_fins} internal radial fins for heat transfer to the emitter"],
                       order=30, explode=(0, 0, 0.05)))

    # ---- HfC/ZrC crucible lining -- the ACTUAL hot chemical zone (not the --
    # TEC-cooled laser/PhC, which never needs a 4200 K-rated ceramic).
    hfc_t = DIMS["hfc_crucible_t_mm"] * MM
    v, f = _annulus(comb_r + hfc_t, comb_r, comb_z0 - 0.002, comb_z1 + 0.002, seg=40)
    _band_chunks = []
    n_bands = 4
    band_span = (comb_z1 - comb_z0) / n_bands
    for bi in range(n_bands):
        bz = comb_z0 + (bi + 0.5) * band_span
        bv, bf = _annulus(comb_r + hfc_t + 0.0005, comb_r + hfc_t,
                          bz - 0.0008, bz + 0.0008, seg=36)
        _band_chunks.append((bv, bf))
    bv_bands, bf_bands = _combine(_band_chunks)
    parts.append(Part("hfc_crucible", "HfC/ZrC Crucible Liner",
                      [Mesh(v, f, C_HFC, "HfC crucible"),
                       Mesh(bv_bands, bf_bands, C_CHAMBER, "thermal relief bands")],
                       [f"HfC: melting point ~{PHYS['hfc_melting_k']:.0f} K, k~{PHYS['k_hfc_w_mk']:.0f} W/m-K",
                        f"{DIMS['hfc_crucible_t_mm']:.0f} mm liner contains the combustion zone",
                        f"{n_bands} thermal-expansion relief bands"],
                       order=29, explode=(0, 0, 0.04)))

    # ---- pumped laser gain/conversion assembly ------------------------------
    # The honesty-critical active stage between blackbody pump and cavity: a
    # small gain rod plus pump-turning/conditioning optics. It is intentionally
    # labelled FRONTIER rather than treated as a passive optical part.
    gain_len = 0.008
    gain_z1 = comb_z0 - 0.003
    gain_z0 = gain_z1 - gain_len
    vg, fg = _solid_cylinder(0.005, gain_z0, gain_z1, seg=28)
    vg1, fg1 = _annulus(0.008, 0.005, gain_z0 - 0.001, gain_z1 + 0.001, seg=32)
    parts.append(Part("laser_gain_stage", "Combustion-Pumped Laser Gain/Conversion Stage",
                      [Mesh(vg, fg, C_LASER_PKG, "gain rod"),
                       Mesh(vg1, fg1, C_CONFINE, "pump-conditioning optics")],
                      ["FRONTIER tagged: converts a fraction of broadband combustion emission",
                       f"to coherent {PHYS['wavelength_nm']:.0f} nm light at "
                       f"{PHYS['chem_pump_to_coherent_eff']*100:.1f}% pump-to-coherent efficiency",
                       "a passive blackbody cannot directly feed the narrow cavity linewidth"],
                      order=30, explode=(0, 0, 0.025)))

    # ---- reactant micro-cartridges in the pommel rack ----------------------
    # They cannot physically sit beside the combustor inside the insulated
    # engine bore (the old drawing embedded them in the insulation). The
    # packaging-consistent layout puts them immediately behind the bay in the
    # pommel, with short metered feed tubes forward into the combustor.
    n_cart = DIMS["cartridges"]
    cart_len = DIMS["cartridge_len_mm"] * MM; cart_r = DIMS["cartridge_d_mm"] * MM / 2.0
    cz = (comb_z0 + comb_z1) / 2.0
    rack_z0 = z0 + bay_len + 0.002
    chunks = []
    feeds = []
    spacing = cart_r + 0.0005
    for i in range(n_cart):
        x = (i - (n_cart - 1) / 2.0) * 2.0 * spacing
        v, f = _solid_cylinder(cart_r, rack_z0, rack_z0 + cart_len, seg=10)
        chunks.append(_translate((v, f), (x, 0.0, 0.0)))
        fv, ff = _tube_between((x, 0.0, rack_z0), (x * 0.35, 0.0, comb_z1), 0.00045, seg=8)
        feeds.append((fv, ff))
    v, f = _combine(chunks)
    v_feed, f_feed = _combine(feeds)
    parts.append(Part("cartridges", "Reactant Micro-Cartridges (pommel rack)",
                      [Mesh(v, f, C_STANDOFF, "cartridges"),
                       Mesh(v_feed, f_feed, C_HEATPIPE, "metered feed tubes")],
                       [f"{n_cart}x {DIMS['cartridge_mass_g']:.0f} g metal-powder/oxidizer charge",
                        "enlarged dense cartridges: liquid-O2-class volume closure (FRONTIER handling)",
                        "pommel rack: fits inside the real bore instead of overlapping insulation",
                        "short metered feed tubes forward into the combustor"],
                       order=31, explode=(0, 0.01, 0.0)))

    # ---- folded slow-light delay-line cavity (middle of the bay) -----------
    coil_r = DIMS["cavity_coil_od_mm"] * MM / 2.0
    tube_r = DIMS["cavity_tube_d_mm"] * MM / 2.0
    turns = DIMS["cavity_turns"]; pitch = DIMS["cavity_pitch_mm"] * MM
    v, f = _helix_tube(coil_r, tube_r, turns, pitch, n_seg=turns * 40, tube_seg=13)
    cav_z0 = z0 + 0.014
    v = (np.asarray(v) + np.array([0.0, 0.0, cav_z0])).tolist()
    _strut_chunks = []
    n_struts = 3
    cav_height = turns * pitch
    for si in range(n_struts):
        sa = 2.0 * math.pi * si / n_struts
        sx = coil_r * math.cos(sa)
        sy = coil_r * math.sin(sa)
        _strut_chunks.append(_box(sx * 0.5, sy * 0.5, cav_z0 + cav_height / 2,
                                  abs(sx) + 0.001, abs(sy) + 0.001, cav_height * 0.9))
    v_struts, f_struts = _combine(_strut_chunks)
    parts.append(Part("cavity", "Folded Slow-Light Delay-Line Cavity",
                       [Mesh(v, f, C_CONFINE, "spiral cavity"),
                        Mesh(v_struts, f_struts, C_STANDOFF, "support struts")],
                       [f"{turns} turns, supermirror R~{PHYS['cavity_mirror_R']:.5f}",
                        f"inline PhC slow-light segment: {PHYS['slow_light_factor']:.0f}x group-index boost",
                        "closed-shutter resonant buildup -- real cavity ring-down/Q-switch",
                        "physics, NOT amplification from passive bouncing alone",
                        f"{n_struts} radial support struts centering the coil in the bay"],
                       order=32, explode=(0, 0, 0.0)))

    # ---- conformal alumina thermal buffer ----------------------------------
    # Dense ceramic heat-storage brick, split into machined annular/edge
    # sections around the coil and combustor. The packaging report uses the
    # real displaced volume; this geometry shows the conformal brick sections
    # rather than pretending empty bay volume is available as a solid cylinder.
    bore_r = bay_r - wall - ((DIMS["bay_alumina_foam_t_mm"] + DIMS["bay_ceramic_fiber_t_mm"]
                              + DIMS["bay_aerogel_t_mm"] + DIMS["bay_mli_t_mm"]
                              + DIMS["bay_carbon_gel_t_mm"]) * MM)
    buf_r = bore_r - 0.0005
    buf_chunks = []
    cav_z1 = cav_z0 + cav_height
    bv, bf = _annulus(buf_r, coil_r + tube_r + 0.0005, cav_z0, cav_z1, seg=40)
    buf_chunks.append((bv, bf))
    gap_z1 = comb_z0 - 0.002
    bv, bf = _annulus(buf_r, comb_r * 0.65, cav_z1 + 0.002, gap_z1, seg=40)
    buf_chunks.append((bv, bf))
    hfc_outer = comb_r + hfc_t
    bv, bf = _annulus(buf_r, hfc_outer + 0.0005, comb_z0, comb_z1, seg=40)
    buf_chunks.append((bv, bf))
    bv, bf = _annulus(buf_r, comb_r * 0.45, comb_z1 + 0.001,
                      min(z0 + bay_len - 0.002, comb_z1 + 0.005), seg=40)
    buf_chunks.append((bv, bf))
    v_buf, f_buf = _combine(buf_chunks)
    parts.append(Part("thermal_buffer", "Conformal Alumina Thermal Buffer",
                      [Mesh(v_buf, f_buf, C_ALUMINA, "thermal buffer brick")],
                      [f"{PHYS['buffer_mass_kg']*1000:.0f} g {PHYS['buffer_material']}",
                       "machined around the cavity/combustor; dense ceramic replaces",
                       "the volume-impossible carbon foam buffer",
                       "absorbs the burst heat the small radiator cannot reject"],
                      order=34, explode=(0, -0.015, 0.0)))

    # ---- photonic-crystal shutter (front of the bay, faces the beam path) --
    sh_z = z0 + 0.007
    sh_r = DIMS["shutter_d_mm"] * MM / 2.0
    v, f = _solid_cylinder(sh_r, sh_z, sh_z + 0.003, seg=40)
    grid = DIMS["shutter_grid"]
    hole_chunks = []
    hr = sh_r * 1.7 / grid * 0.35
    for i in range(grid):
        for j in range(grid):
            x = (i - grid / 2.0 + 0.5) * (sh_r * 1.7 / grid)
            y = (j - grid / 2.0 + 0.5) * (sh_r * 1.7 / grid)
            if x * x + y * y > (sh_r * 0.9) ** 2:
                continue
            hv, hf = _solid_cylinder(hr, sh_z + 0.001, sh_z + 0.0031, seg=10)
            hole_chunks.append(_translate((hv, hf), (x, y, 0)))
    hv, hf = _combine(hole_chunks)
    _act_r = sh_r + 0.001
    v_act, f_act = _annulus(_act_r, _act_r - 0.0008, sh_z, sh_z + 0.003, seg=40)
    vv, ff = _combine([(v, f)])
    parts.append(Part("shutter", "Photonic-Crystal Shutter Array (directional dump)",
                       [Mesh(vv, ff, C_TI_HFC, "shutter disc"),
                        Mesh(hv, hf, C_HOLE, "shutter elements"),
                        Mesh(v_act, f_act, C_ELECTRONICS, "EO actuator ring")],
                       [f"{grid}x{grid} fast MEMS/electro-optic apertures, ~{PHYS['shutter_open_s']*1e9:.1f} ns open",
                        "closed during buildup, opens toward the beam path for the directional dump",
                        "electro-optic actuator ring drives the shutter open"],
                       order=33, explode=(0, 0, -0.02)))

    # ---- graphene/diamond heat pipes: carry waste heat radially OUT to the -
    # radiator, away from the grip (per the layered thermal-isolation spec).
    n_pipes = DIMS["heat_pipe_count"]
    pipe_r = DIMS["heat_pipe_d_mm"] * MM / 2.0
    pipe_r0 = comb_r + hfc_t + 0.001
    pipe_r1 = bay_r - 0.004
    chunks = []
    for i in range(n_pipes):
        ang = 2 * math.pi * i / n_pipes
        p0 = (pipe_r0 * math.cos(ang), pipe_r0 * math.sin(ang), cz)
        p1 = (pipe_r1 * math.cos(ang), pipe_r1 * math.sin(ang), cz)
        v, f = _tube_between(p0, p1, pipe_r, seg=10)
        chunks.append((v, f))
    v, f = _combine(chunks)
    _man_chunks = []
    n_man_seg = 48
    for j in range(n_man_seg):
        a0 = 2.0 * math.pi * j / n_man_seg
        a1 = 2.0 * math.pi * (j + 1) / n_man_seg
        p1 = (pipe_r1 * math.cos(a0), pipe_r1 * math.sin(a0), cz)
        p2 = (pipe_r1 * math.cos(a1), pipe_r1 * math.sin(a1), cz)
        _man_chunks.append(_tube_between(p1, p2, pipe_r * 0.7, seg=6))
    v_man, f_man = _combine(_man_chunks)
    parts.append(Part("heat_pipes", "Graphene/Diamond Heat Pipes + Manifold",
                       [Mesh(v, f, C_HEATPIPE, "heat pipes"),
                        Mesh(v_man, f_man, C_HEATPIPE, "manifold ring")],
                       [f"{n_pipes}x 3 mm pipes; capture goal {PHYS['heat_pipe_capture_frac']*100:.0f}% "
                        "but transport capacity is only kW-class",
                        "FRONTIER: cannot move tens of kW to the radiator -- see feasibility",
                        "outer manifold ring distributes heat to all radiator fins"],
                       order=35, explode=(0.02, 0.0, 0.0)))

    # ---- hilt-mounted radiator: wraps the engine bay exterior --------------
    fins = DIMS["radiator_fins"]
    fin_len = DIMS["radiator_fin_len_mm"] * MM
    fin_axial = DIMS["engine_bay_len_mm"] * MM * 0.5
    chunks = []
    for i in range(fins):
        ang = 2 * math.pi * i / fins
        rx, ry = (bay_r + fin_len / 2) * math.cos(ang), (bay_r + fin_len / 2) * math.sin(ang)
        v, f = _box(rx, ry, cz, fin_len, 0.0015, fin_axial)
        vrot = np.asarray(v) - np.array([rx, ry, cz])
        cq, sq = math.cos(ang), math.sin(ang)
        rz = np.array([[cq, -sq, 0], [sq, cq, 0], [0, 0, 1]])
        vrot = vrot @ rz.T + np.array([rx, ry, cz])
        chunks.append((vrot.tolist(), f))
    v, f = _combine(chunks)
    parts.append(Part("radiator", "Hilt-Mounted Radiator Fins", [Mesh(v, f, C_RADIATOR, "radiator fins")],
                       [f"{fins} fins around the engine bay exterior -- sheds only a small",
                        "fraction of the waste heat (see feasibility): a thermal buffer, not",
                        "steady-state radiation, is what actually limits engine runtime"],
                       order=36, explode=(0, 0, 0.06)))

    # ---- delivery fiber: physically carries the dump forward to the PhC ----
    if include_fiber:
        phc_z = DIMS["phc_z_mm"] * MM
        v, f = _tube_between((0, 0, sh_z), (0, 0, phc_z), 0.0004, seg=8)
        parts.append(Part("delivery_fiber", "Engine Delivery Fiber (to beam path)",
                           [Mesh(v, f, C_LASER_PKG, "delivery fiber")],
                           ["carries the cavity-dump pulse forward to join the diode laser's",
                            "path at the photonic-crystal microcavity"],
                           order=34, explode=(0, 0, 0.0)))

    return parts


def build_engine_showcase():
    """The internal engine, standalone, for a dedicated close-up inspection
    view (the same Parts build_hilt() places inside the engine bay, just
    re-rooted at z0=0 with no forward delivery fiber to clutter the view)."""
    parts = build_engine_parts(z0=0.0, include_fiber=False)
    bay_len = DIMS["engine_bay_len_mm"] * MM
    _apply_exploded_layout(parts, bay_len * 2.4, {"hfc_crucible"})
    return parts, bay_len


BINDING_ZOOM = 4.0   # binding showcase: blade cross-section enlarged 4x for legibility


def build_binding_showcase():
    """A cutaway of the blade's internal STRUCTURE, showing -- to scale with
    each other, enlarged 4x -- the concentric physics zones that would bind
    slowed photons into a coherent mass, plus the confinement and the Rydberg-
    EIT medium that mediates the interaction. This is the visual companion to
    SECTION 4b: it makes 'the effects that bind photons' inspectable. A half
    cutaway (front semicircle removed) exposes the nested cores."""
    parts = []
    Z = BINDING_ZOOM
    seg_len = 0.09 * Z              # a representative axial slice of blade
    r_blade = (DIMS["blade_d_mm"] * MM / 2.0) * Z
    z0, z1 = -seg_len / 2, seg_len / 2

    # concentric radii (fractions of the blade radius), outer -> inner
    r_sheath = r_blade
    r_slow = r_blade * 0.72
    r_core = r_blade * 0.42

    # ---- outer ionized-air plasma sheath (the glowing, hot, visible part) --
    v, f = _half_annulus(r_sheath, r_slow, z0, z1)
    parts.append(Part("bind_sheath", "Ionized-Air Plasma Sheath (~7500 K)", [Mesh(v, f, C_SHEATH, "plasma sheath")],
                       ["the ONLY part that actually exists in the built blade:",
                        "a hot glowing ionized-air column, k_B T ~ 215x any binding energy"],
                       order=0, explode=(0, 0.05, 0)))

    # ---- EIT / photonic-crystal slow-light region --------------------------
    v, f = _half_annulus(r_slow, r_core, z0, z1)
    parts.append(Part("bind_slow", "Slow-Light Zone (EIT + photonic crystal)", [Mesh(v, f, C_SLOWZONE, "slow-light zone")],
                       [f"group index n_g~{PHYS['slow_light_factor']:.0f}: v_g ~ c/{PHYS['slow_light_factor']:.0f}",
                        "slowing the light gives the photons an effective MASS (see MATH)"],
                       order=1, explode=(0, 0.03, 0)))

    # ---- bound-photon condensate core --------------------------------------
    v, f = _half_cylinder(r_core, z0, z1)

    # OAM vortex rings inside the bound core -- the twisted bound state
    _bind_vortex = []
    n_bv = 4
    for vi in range(n_bv):
        vz = z0 + (z1 - z0) * (vi + 0.5) / n_bv
        vring_r = r_core * 0.6
        vring_tube = r_core * 0.06
        n_vs = 32
        for j in range(n_vs):
            a0 = 2.0 * math.pi * j / n_vs
            a1 = 2.0 * math.pi * (j + 1) / n_vs
            p1 = (vring_r * math.cos(a0), vring_r * math.sin(a0), vz)
            p2 = (vring_r * math.cos(a1), vring_r * math.sin(a1), vz)
            _bind_vortex.append(_tube_between(p1, p2, vring_tube, seg=6))
    v_bv, f_bv = _combine(_bind_vortex)
    parts.append(Part("bind_core", "Bound-Photon Condensate Core (OAM vortex)",
                      [Mesh(v, f, C_BOUNDCORE, "bound core"),
                       Mesh(v_bv, f_bv, C_BL_BOLT, "OAM vortex rings")],
                       [f"interaction blueshift mu~{PHYS['interaction_blueshift_mev']:.0f} meV -> a compressive",
                        "'hold' (bulk modulus), but below the Landau v_c it is a frictionless",
                        "superfluid: slow motion slips through (see MATH)",
                        f"{n_bv} OAM vortex rings showing the twisted bound state"],
                       order=2, explode=(0, 0.02, 0)))

    # ---- supersolid density-modulation lattice (the crystalline order that -
    # ALONE could carry static shear = the parry). Shown SCHEMATICALLY on the
    # cutaway face: the real period is ~1.8 um (SECTION 4b), far below blade
    # scale, so the node spacing here is representative, not to scale.
    node_chunks = []
    b = photon_binding_report()
    n_across = 6
    spacing_z = seg_len / (n_across + 1)
    spacing_y = (2 * r_core * 0.82) / (n_across + 1)
    node_r = min(spacing_z, spacing_y) * 0.32
    for iz in range(n_across):
        zc = z0 + (iz + 1) * spacing_z
        row_off = 0.5 * spacing_y if iz % 2 else 0.0   # triangular stagger
        for iy in range(n_across):
            yc = -r_core * 0.82 + (iy + 1) * spacing_y + row_off - spacing_y * 0.5
            if abs(yc) > r_core * 0.86:
                continue
            sv, sf = _sphere(node_r, seg=10)
            # protrude slightly onto the exposed cut face (+x) so they're visible
            node_chunks.append(_translate((sv, sf), (node_r * 0.5, yc, zc)))
    v, f = _combine(node_chunks)
    parts.append(Part("bind_lattice", "Supersolid Density Modulation (schematic)",
                       [Mesh(v, f, C_LATTICE, "supersolid lattice")],
                       ["the crystalline order that ALONE gives static shear (the parry);",
                        f"real period ~{b['supersolid_period_um']:.1f} um (um-scale, cryogenic, 1-2D only)"],
                       order=3, explode=(0, 0.04, 0)))

    # ---- Rydberg-EIT vapour cell + crossed control beams (the interaction) -
    cell_r = r_blade * 0.16
    cell_z = z1 + seg_len * 0.28
    v, f = _solid_cylinder(cell_r, z1 + 0.004, cell_z, seg=28)
    beam_chunks = []
    for ang in (0.5, -0.5):
        p0 = (-cell_r * 1.6 * math.cos(ang), cell_r * 1.6 * math.sin(ang), z1 + 0.006)
        p1 = (cell_r * 1.6 * math.cos(ang), -cell_r * 1.6 * math.sin(ang), cell_z - 0.002)
        bv, bf = _tube_between(p0, p1, node_r * 0.35, seg=6)
        beam_chunks.append((bv, bf))
    bv, bf = _combine(beam_chunks)
    parts.append(Part("bind_eit", "Rydberg-EIT Cell + Control Beams",
                       [Mesh(v, f, C_EITCELL, "EIT cell"), Mesh(bv, bf, C_SLOWZONE, "control beams")],
                       [f"ultracold atomic vapour; blockade radius {b['rydberg_blockade_um']:.0f} um mediates the",
                        "strongest real photon-photon force (bound photon pairs, Firstenberg 2013);",
                        f"pair binding energy ~{b['pair_binding_uev']:.3f} ueV"],
                       order=4, explode=(0, 0, 0.03)))

    # ---- confinement field rings (electromagnetic containment) -------------
    ring_chunks = []
    for i in range(5):
        zc = z0 + (i + 0.5) * seg_len / 5
        v, f = _torus(r_sheath * 1.06, r_sheath * 0.05, seg_major=44, seg_tube=12)
        ring_chunks.append(_translate((v, f), (0, 0, zc)))
    v, f = _combine(ring_chunks)
    parts.append(Part("bind_field", "Electromagnetic Confinement Rings", [Mesh(v, f, C_FIELDLINE, "confinement")],
                       ["radial E x B confinement holds the column together;",
                        "provides shape, NOT the internal binding"],
                       order=5, explode=(0, 0, 0)))

    return parts, seg_len


CUT_BLOCK_W, CUT_BLOCK_H, CUT_BLOCK_D = 0.30, 0.16, 0.05   # cut-test workpiece (m)
CUT_TIME_ACCEL = 25.0    # sim runs at 25x real time so a real 146 s cut is watchable


def build_cut_test(material_key, plasma_temp_k=None, blade_d_mm=None, blade_len_m=None,
                   cut_depth_m=None):
    """The cutting TEST bench: the blade descending into a block of the chosen
    material, with a glowing kerf whose DEPTH is the ACCUMULATED ablation depth
    (`cut_depth_m`) from the live dynamic test. If cut_depth_m is None it falls
    back to a representative 10 s dwell (the static preview). Rebuilt whenever
    material / settings / cut progress change."""
    plasma_temp_k = PHYS["plasma_temp_K"] if plasma_temp_k is None else plasma_temp_k
    blade_d_mm = DIMS["blade_d_mm"] if blade_d_mm is None else blade_d_mm
    blade_len_m = DIMS["blade_len_m"] if blade_len_m is None else blade_len_m
    parts = []

    block_w, block_h, block_d = CUT_BLOCK_W, CUT_BLOCK_H, CUT_BLOCK_D
    rep = cutting_report(material_key, plasma_temp_k, blade_d_mm, thickness_mm=block_h * 1000)
    mat_color = MATERIAL_COLORS.get(material_key, C_WORKPIECE)

    if cut_depth_m is None:
        kerf_depth = min(block_h, rep["recession_mm_s"] * MM * 10.0)  # static preview
    else:
        kerf_depth = min(block_h, max(0.0, cut_depth_m))
    kerf_w = blade_d_mm * MM

    # ---- material block (with a slot where the blade has cut in) ------------
    if kerf_depth > 1e-4:
        left_w = (block_w - kerf_w) / 2
        v1, f1 = _box(-(kerf_w / 2 + left_w / 2), block_h / 2, 0, left_w, block_h, block_d)
        v2, f2 = _box(+(kerf_w / 2 + left_w / 2), block_h / 2, 0, left_w, block_h, block_d)
        floor_h = block_h - kerf_depth                       # remaining material under the cut
        v3, f3 = _box(0, floor_h / 2, 0, kerf_w, floor_h, block_d)
        v, f = _combine([(v1, f1), (v2, f2), (v3, f3)])
    else:
        v, f = _box(0, block_h / 2, 0, block_w, block_h, block_d)
    parts.append(Part("workpiece", f"Workpiece: {material_key}", [Mesh(v, f, mat_color, material_key)],
                       [MATERIALS[material_key]["note"],
                        (f"recession {rep['recession_mm_s']:.2f} mm/s at {plasma_temp_k:.0f} K"
                         if rep["can_cut"] else "CANNOT CUT: conduction bleeds heat away faster than supplied")],
                       order=0, explode=(0, 0, -0.12)))

    # ---- glowing kerf floor (only if actually cutting) ---------------------
    if kerf_depth > 1e-4:
        floor_top = block_h - kerf_depth
        v, f = _box(0, floor_top + 0.004, 0, kerf_w * 0.98, 0.008, block_d)
        pct = 100.0 * kerf_depth / block_h
        depth_note = (f"{kerf_depth*1000:.0f} mm deep ({pct:.0f}% through {block_h*1000:.0f} mm)")
        parts.append(Part("kerf", "Glowing Ablation Kerf", [Mesh(v, f, blackbody_rgb(plasma_temp_k), "kerf")],
                           [f"kerf width = blade dia {blade_d_mm:.0f} mm", depth_note],
                           order=1, explode=(0, 0, 0)))

    # ---- the blade descending into the cut ---------------------------------
    # TRUE full column: the whole blade_len_m column stands proud of the block,
    # not a truncated prop -- the App reframes the camera for the real span.
    blade_bottom = block_h - kerf_depth
    blade_top = block_h + blade_len_m
    r = kerf_w / 2
    v, f = _solid_cylinder(r, blade_bottom, blade_top, seg=36)
    v = (np.asarray(v) @ rot_x(-math.pi / 2).T).tolist()  # stand it up along +Y
    # rot_x(-90): (x,y,z)->(x,z,-y) maps the cylinder's +Z axis onto +Y, so
    # the column rises ABOVE the block with its tip parked at the kerf floor.
    parts.append(Part("cut_blade", "Plasma Blade (contact edge)", [Mesh(v, f, blackbody_rgb(plasma_temp_k), "blade")],
                       [f"full column {blade_len_m:.2f} m at true scale, dia {blade_d_mm:.0f} mm",
                        f"{plasma_temp_k:.0f} K -> contact flux {rep['q_contact_w_m2']/1e6:.1f} MW/m^2",
                        f"net (minus sideways conduction) {rep['q_net_w_m2']/1e6:.1f} MW/m^2"],
                       order=2, explode=(0, 0.1, 0)))

    return parts, block_w, rep


def _half_annulus(r_out, r_in, z0, z1, seg=48):
    """A half (rear semicircle) annular shell -- used for blade cutaways so the
    front is open and the nested cores are visible."""
    return _annulus_arc(r_out, r_in, z0, z1, math.pi * 0.5, math.pi * 1.5, seg)


def _half_cylinder(r, z0, z1, seg=48):
    v, f = _annulus_arc(r, r * 0.001, z0, z1, math.pi * 0.5, math.pi * 1.5, seg)
    return v, f


def _annulus_arc(r_out, r_in, z0, z1, a0, a1, seg=48):
    """Partial annular shell between angles a0..a1 (outer wall, inner wall,
    two axial caps, two radial end caps)."""
    seg = max(6, int(seg))
    ang = np.linspace(a0, a1, seg + 1)
    n = seg + 1
    verts, faces = [], []
    for z in (z0, z1):
        for a in ang:
            verts.append((r_out * math.cos(a), r_out * math.sin(a), z))
        for a in ang:
            verts.append((r_in * math.cos(a), r_in * math.sin(a), z))

    def oo(layer, i): return layer * (2 * n) + i
    def ii(layer, i): return layer * (2 * n) + n + i

    for i in range(seg):
        faces.append((oo(0, i), oo(0, i + 1), oo(1, i + 1), oo(1, i)))
        faces.append((ii(0, i), ii(1, i), ii(1, i + 1), ii(0, i + 1)))
        faces.append((oo(0, i), ii(0, i), ii(0, i + 1), oo(0, i + 1)))
        faces.append((oo(1, i), oo(1, i + 1), ii(1, i + 1), ii(1, i)))
    faces.append((oo(0, 0), oo(1, 0), ii(1, 0), ii(0, 0)))
    faces.append((oo(0, seg), ii(0, seg), ii(1, seg), oo(1, seg)))
    return verts, faces


def build_blaster(fired=False):
    """The p-B11 photon-bolt pistol (Projectgoal2.md), to scale. Muzzle at
    front (-Z), receiver back along +Z, pistol grip hanging below. Front->back:
    adaptive-optics muzzle, reflective barrel, photonic-crystal densifier,
    p-B11 DPF fusion chamber, then the receiver + grip/magazine. When `fired`,
    the 2-inch disc + cone-nose photon bolt is shown leaving the muzzle."""
    parts = []
    def zc(name): return DIMS[name] * MM

    body_r = DIMS["bl_body_od_mm"] * MM / 2.0
    z = 0.0

    # ---- adaptive-optics muzzle ring (front): LiDAR + MEMS mirror array ----
    mz_r = DIMS["bl_muzzle_od_mm"] * MM / 2.0
    v, f = _annulus(mz_r, mz_r - 0.004, z, z + 0.010, seg=40)
    _ap_r = mz_r * 0.6
    v_ap, f_ap = _annulus(_ap_r, _ap_r - 0.002, z + 0.002, z + 0.008, seg=36)
    _mems_chunks = []
    n_mems = 9
    for mi in range(n_mems):
        ma = 2.0 * math.pi * mi / n_mems
        mx = (_ap_r + 0.001) * math.cos(ma)
        my = (_ap_r + 0.001) * math.sin(ma)
        _mems_chunks.append(_box(mx, my, z + 0.005, 0.003, 0.003, 0.002))
    v_mems, f_mems = _combine(_mems_chunks)
    parts.append(Part("bl_muzzle", "Adaptive-Optics Muzzle (rangefinder + MEMS focus)",
                       [Mesh(v, f, C_BL_MUZZLE, "muzzle ring"),
                        Mesh(v_ap, f_ap, C_BL_BOLT, "exit aperture"),
                        Mesh(v_mems, f_mems, C_ELECTRONICS, "MEMS mirror array")],
                       ["LiDAR rangefinder + MEMS mirrors auto-focus the bolt",
                        "to the target distance (collimation set per shot)",
                        f"8 MEMS mirror segments + inner exit aperture ({_ap_r*1000:.0f}mm radius)"],
                       order=0, explode=(0, 0, -0.10)))
    z += 0.010

    # ---- reflective barrel + external ribbed cooling fins -------------------
    br_r = DIMS["bl_barrel_od_mm"] * MM / 2.0
    blen = DIMS["bl_barrel_len_mm"] * MM
    v, f = _annulus(br_r, br_r - 0.003, z, z + blen, seg=36)
    _rib_chunks = []
    n_ribs = 7
    for ri in range(n_ribs):
        rz = z + (ri + 0.5) * blen / n_ribs
        rv, rf = _annulus(br_r + 0.002, br_r, rz - 0.001, rz + 0.001, seg=32)
        _rib_chunks.append((rv, rf))
    rv_ribs, rf_ribs = _combine(_rib_chunks)
    parts.append(Part("bl_barrel", "Reflective Barrel (mirror-angled, ribbed cooling)",
                       [Mesh(v, f, C_BL_BARREL, "barrel"),
                        Mesh(rv_ribs, rf_ribs, C_BL_MUZZLE, "cooling ribs")],
                       ["dielectric + grazing-incidence mirrors vector every",
                        "photon forward -- near-zero dwell, ~100% out the muzzle",
                        f"{n_ribs} ribbed cooling fins along the barrel"],
                       order=1, explode=(0, 0, -0.06)))
    z += blen

    # ---- photonic-crystal densifier: lattice grooves + chiral OAM lattice ---
    cr_r = DIMS["bl_crystal_od_mm"] * MM / 2.0
    clen = DIMS["bl_crystal_len_mm"] * MM
    v, f = _solid_cylinder(cr_r, z, z + clen, seg=36)
    groove = []
    n_grooves = 9
    _bl_oam = PHYS.get("blaster_oam_charge", 3)
    _bl_twist = PHYS.get("blaster_oam_twist_rev_m", 80.0)
    for i in range(n_grooves):
        gz0 = z + (i + 0.3) * clen / n_grooves
        gz1 = z + (i + 0.7) * clen / n_grooves
        gv, gf = _annulus(cr_r + 0.0012, cr_r - 0.0005, gz0, gz1, seg=32)
        groove.append((gv, gf))
    _chiral_chunks = []
    for arm in range(_bl_oam):
        arm_off = arm * 2.0 * math.pi / _bl_oam
        n_cs = 44
        for i in range(n_cs):
            t0 = i / n_cs
            t1 = (i + 1) / n_cs
            cz0 = z + t0 * clen
            cz1 = z + t1 * clen
            ca0 = arm_off + t0 * _bl_twist * clen * 2.0 * math.pi * 0.1
            ca1 = arm_off + t1 * _bl_twist * clen * 2.0 * math.pi * 0.1
            p1 = (cr_r * math.cos(ca0), cr_r * math.sin(ca0), cz0)
            p2 = (cr_r * math.cos(ca1), cr_r * math.sin(ca1), cz1)
            _chiral_chunks.append(_tube_between(p1, p2, 0.0004, seg=5))
    gv, gf = _combine(groove)
    cv, cf = _combine(_chiral_chunks)
    parts.append(Part("bl_crystal", "Photonic-Crystal Densifier (slow-light + OAM chiral lattice)",
                       [Mesh(v, f, C_BL_CRYSTAL, "PhC densifier"),
                        Mesh(gv, gf, C_BL_MUZZLE, "lattice grooves"),
                        Mesh(cv, cf, C_BL_BOLT, "chiral OAM lattice")],
                       ["slow-light loop densifies + groups the photons into a",
                        "coherent packet (spatiotemporal 'light bullet' IN the crystal)",
                        f"{n_grooves} lattice grooves + {_bl_oam}-arm chiral OAM helical lattice",
                        "the chiral lattice imprints the l=3 OAM twist onto the bolt"],
                       order=2, explode=(0, 0, -0.03)))
    z += clen

    # ---- p-B11 DPF fusion chamber (anode + cathode ring + insulator) -------
    ch_r = DIMS["bl_chamber_od_mm"] * MM / 2.0
    chlen = DIMS["bl_chamber_len_mm"] * MM
    v, f = _annulus(ch_r, ch_r - 0.002, z, z + chlen, seg=36)
    _anode_r = ch_r * 0.3
    v_anode, f_anode = _solid_cylinder(_anode_r, z + 0.002, z + chlen - 0.002, seg=22)
    _cath_r = ch_r * 0.85
    v_cath, f_cath = _annulus(_cath_r, _cath_r - 0.0015, z, z + 0.004, seg=32)
    v_ins, f_ins = _annulus(ch_r * 0.55, ch_r * 0.35, z + 0.001, z + 0.003, seg=24)
    parts.append(Part("bl_chamber", "p-B11 Dense-Plasma-Focus Fusion Chamber",
                       [Mesh(v, f, C_BL_CHAMBER, "DPF chamber shell"),
                        Mesh(v_anode, f_anode, C_ELECTRONICS, "central anode"),
                        Mesh(v_cath, f_cath, C_BL_BARREL, "cathode ring"),
                        Mesh(v_ins, f_ins, C_AEROGEL, "insulator ring")],
                       [f"p + 11B -> 3 alpha + {PHYS['pb11_energy_mev']:.1f} MeV (aneutronic)",
                        "a ~0.5 ug fuel speck -> 36 kJ = 2x .50 BMG per shot",
                        "DPF geometry: central anode + outer cathode ring + insulator",
                        "the pinch forms at the anode tip -> fusion -> photon burst"],
                       order=3, explode=(0, 0.05, 0.0)))
    z += chlen

    # ---- durability upgrades: the hilt's improvements applied to the pistol
    _bd = blaster_durability_report()
    _ins_r_out = ch_r + _bd["stack_mm"] * MM + PHYS["blaster_ins_wall_mm"] * MM
    _iz0, _iz1 = z - chlen + 0.004, z - 0.004
    v_is, f_is = _annulus(_ins_r_out, ch_r + 0.001, _iz0, _iz1, seg=36)
    _ply_chunks = []
    _r_ply = ch_r + 0.001
    for _mk, _tmm in _bd["stack"]:
        _r_ply += _tmm * MM
        _pv, _pf = _annulus(_r_ply + 0.0004, _r_ply - 0.0002, _iz0, _iz1, seg=28)
        _ply_chunks.append((_pv, _pf))
    v_ply, f_ply = _combine(_ply_chunks)
    parts.append(Part("bl_insulation", "Insulation Sleeve (Insulatrix/RTP2.0 gradient)",
                       [Mesh(v_is, f_is, C_AEROGEL, "insulation sleeve"),
                        Mesh(v_ply, f_ply, C_BL_MUZZLE, "ply seams")],
                       [f"{_bd['stack_mm']:.0f}mm gradient stack (the hilt's durability",
                        "stack, thinned to a pistol sleeve): alumina foam ->",
                        "ceramic fibre -> silica aerogel -> MLI -> carbon aerogel",
                        f"skin {_bd['skin_c']:.0f} C after a "
                        f"{_bd['pellets_per_mag']}-shot string "
                        f"({'touch-safe' if _bd['skin_safe'] else 'HOT'})",
                        f"sleeve mass {_bd['sleeve_mass_g']:.0f}g"],
                       order=8, explode=(0, 0.06, 0.0)))

    # ---- coned heat-director shroud over the vent band: ducts the plume
    # FORWARD (toward the muzzle), away from the trigger hand -- the same
    # stack-effect chimney model as the hilt's emitter cone
    _hs0, _hs1 = z + 0.002, DIMS["bl_body_len_mm"] * MM - 0.004
    v_hd, f_hd = _frustum(body_r + 0.001, body_r - 0.001,
                          body_r + 0.005, body_r - 0.001, _hs0, _hs1, seg=36)
    parts.append(Part("bl_heatdir", "Heat-Director Shroud (vents forward, off the grip)",
                       [Mesh(v_hd, f_hd, C_BL_MUZZLE, "director collar")],
                       ["coned collar over the receiver vent band -- the same",
                        "stack-effect chimney model as the hilt's heat cone:",
                        f"{_bd['vent_w']:.0f}W draft at {_bd['chimney_v_m_s']:.1f} m/s",
                        "ducts hot air forward, away from the trigger hand"],
                       order=9, explode=(0, 0.0, 0.04)))

    # ---- receiver / body + rail + cooling vent slots ------------------------
    body_len = DIMS["bl_body_len_mm"] * MM
    z_body1 = body_len
    v, f = _annulus(body_r, body_r - 0.004, z, z_body1, seg=36)
    v2, f2 = _box(0, body_r * 0.7, (z + z_body1) / 2, 0.008, 0.006, (z_body1 - z) * 0.6)  # top rail
    _vent_chunks = []
    n_vents = 9
    for vi in range(n_vents):
        vz = z + (vi + 0.5) * (z_body1 - z) / n_vents
        for side in (-1, 1):
            _vent_chunks.append(_box(side * body_r * 0.9, 0, vz, 0.002, 0.004, 0.004))
    v_vents, f_vents = _combine(_vent_chunks)
    vv, ff = _combine([(v, f), (v2, f2)])
    parts.append(Part("bl_body", "Receiver / Body (matte, vented, glowing PhC accents)",
                       [Mesh(vv, ff, C_BL_BODY, "receiver"),
                        Mesh(v_vents, f_vents, C_BL_MUZZLE, "cooling vents")],
                       [f"{DIMS['bl_body_len_mm']:.0f} mm x {DIMS['bl_body_od_mm']:.0f} mm, "
                        f"~{PHYS['blaster_mass_kg']:.1f} kg pistol form",
                        "top optics rail",
                        f"{n_vents * 2} cooling vent slots (fusion waste heat dissipation)"],
                       order=4, explode=(0, 0, 0.06)))

    # ---- pistol grip + fuel magazine + trigger guard (hangs below) ---------
    grip_len = DIMS["bl_grip_len_mm"] * MM
    grip_r = DIMS["bl_grip_od_mm"] * MM / 2.0
    grip_z = z_body1 - 0.05
    ang = math.radians(DIMS["bl_grip_angle_deg"] - 90.0)
    gv, gf = _solid_cylinder(grip_r, 0.0, grip_len, seg=32)
    R = rot_x(math.pi / 2 + ang)             # point it down (-Y), raked
    gv = (np.asarray(gv) @ R.T + np.array([0, -body_r, grip_z])).tolist()
    _pellet_chunks = []
    n_pellets = 7
    _pellet_r = grip_r * 0.25
    for pi in range(n_pellets):
        pz = grip_len * (pi + 0.5) / n_pellets
        pv, pf = _sphere(_pellet_r, seg=11)
        pv = (np.asarray(pv) @ rot_x(math.pi / 2).T + np.array([0, 0, pz])).tolist()
        _pellet_chunks.append((pv, pf))
    pv_pellets, pf_pellets = _combine(_pellet_chunks)
    pv_pellets = (np.asarray(pv_pellets) @ R.T + np.array([0, -body_r, grip_z])).tolist()
    tv, tf = _box(0, -grip_r * 0.3, grip_len * 0.15, grip_r * 0.8, grip_r * 0.4, 0.004)
    tv = (np.asarray(tv) @ R.T + np.array([0, -body_r, grip_z])).tolist()
    parts.append(Part("bl_grip", "Grip + Fuel-Pellet Magazine",
                       [Mesh(gv, gf, C_BL_GRIP, "grip"),
                        Mesh(pv_pellets, pf_pellets, C_BL_CHAMBER, "fuel pellets"),
                        Mesh(tv, tf, C_BL_MUZZLE, "trigger guard")],
                       ["drop-in magazine of p-B11 fuel pellets (dozens of shots)",
                        f"{n_pellets} visible fuel pellets in the magazine stack",
                        "trigger + safety interlocks in the frame"],
                       order=5, explode=(0, -0.05, 0.0)))

    # ---- gauntlet grip: aerogel-fabric heat glove around the grip ----------
    _bg = blaster_gauntlet_report()
    _gt = PHYS["blaster_gauntlet_t_mm"] * MM
    gv2, gf2 = _solid_cylinder(grip_r + _gt, 0.0, grip_len, seg=32)
    R2 = rot_x(math.pi / 2 + ang)
    gv2 = (np.asarray(gv2) @ R2.T + np.array([0, -body_r, grip_z])).tolist()
    _bg_rings = []
    for ri in range(3):
        rz = grip_len * (ri + 0.5) / 3
        rv, rf = _annulus(grip_r + _gt + 0.0003, grip_r + _gt - 0.0001,
                          rz - 0.001, rz + 0.001, seg=28)
        rv = (np.asarray(rv) @ R2.T + np.array([0, -body_r, grip_z])).tolist()
        _bg_rings.append((rv, rf))
    rv_bg, rf_bg = _combine(_bg_rings)
    parts.append(Part("bl_gauntlet", "Gauntlet Grip (heat-resistant safety glove)",
                       [Mesh(gv2, gf2, C_AEROGEL, "gauntlet glove"),
                        Mesh(rv_bg, rf_bg, C_BL_MUZZLE, "surface rings")],
                       [f"{_bg['thickness_mm']:.1f}mm aerogel-fabric (k={_bg['k_w_mk']:.3f} W/m-K)",
                        f"Peltier micro-cooler ({_bg['peltier_w']:.0f}W, fusion-powered)",
                        "3 surface texture rings for grip",
                        f"hand at {_bg['hand_temp_c']:.0f} C "
                        f"({'COOL' if _bg['hand_feels_cool'] else 'warm'})",
                        "a visible heat-resistant safety glove for holding"],
                       order=5, explode=(0, -0.08, 0.0)))

    # ---- minuscule p-B11 IEC fusion reactor inside the receiver ------------
    _bf = blaster_fusion_reactor_report()
    _fr_r = (3.0 * PHYS["blaster_fusion_vol_cm3"] / (4.0 * math.pi)) ** 0.3333333333333333 * 0.01
    _fr_z = z_body1 * 0.5
    v_shell, f_shell = _annulus(_fr_r, _fr_r - 0.0008, _fr_z - 0.006, _fr_z + 0.006, seg=32)
    _bcore_r = _fr_r * 0.5
    v_core, f_core = _solid_cylinder(_bcore_r, _fr_z - 0.004, _fr_z + 0.004, seg=22)
    _biec_chunks = []
    for ring_i in range(3):
        ring_z = _fr_z - 0.003 + 0.003 * ring_i
        ring_r = _fr_r * 0.75
        for j in range(24):
            a0 = 2.0 * math.pi * j / 24
            a1 = 2.0 * math.pi * (j + 1) / 24
            p1 = (ring_r * math.cos(a0), ring_r * math.sin(a0), ring_z)
            p2 = (ring_r * math.cos(a1), ring_r * math.sin(a1), ring_z)
            _biec_chunks.append(_tube_between(p1, p2, 0.00025, seg=5))
    v_iec, f_iec = _combine(_biec_chunks)
    parts.append(Part("bl_fusion", "Minuscule p-B11 Fusion Reactor (powers binding + cooling)",
                       [Mesh(v_shell, f_shell, C_BL_CHAMBER, "reactor shell"),
                        Mesh(v_core, f_core, C_BL_CHAMBER, "fusion core (glowing)"),
                        Mesh(v_iec, f_iec, C_ELECTRONICS, "IEC electrode grid")],
                       [f"{PHYS['blaster_fusion_power_w']:.0f}W thermal -> "
                        f"{_bf['p_electric_w']:.0f}W electric ({_bf['eta']*100:.0f}%)",
                        f"mass: {_bf['reactor_mass_kg']*1000:.0f}g, vol: "
                        f"{_bf['reactor_vol_cm3']:.0f} cm^3",
                        "aneutronic p-B11, waste: helium -> heat pipes -> receiver fins",
                        "IEC grid: 3 electrostatic confinement electrode rings",
                        f"powers: cooling ({_bf['active_cooling_w']:.0f}W) + optics "
                        f"({_bf['optics_w']:.0f}W) + PhC ({_bf['phc_w']:.0f}W)",
                        f"spare: {_bf['spare_w']:.0f}W, "
                        f"{'FITS' if _bf['fits_in_receiver'] else 'TOO LARGE'} in receiver",
                        f"{'fightable' if _bf['is_fightable'] else 'too heavy'} "
                        f"({_bf['reactor_mass_kg']*1000:.0f}g)"],
                       order=7, explode=(0, 0.03, 0.0)))

    # ---- the OAM-twisted photon bolt leaving the muzzle (only when fired) --
    if fired:
        disc_r = DIMS["bl_bolt_disc_mm"] * MM / 2.0
        cone_l = DIMS["bl_bolt_cone_mm"] * MM
        bolt_z = -0.06                        # out in front of the muzzle
        v1, f1 = _solid_cylinder(disc_r, bolt_z, bolt_z + 0.014, seg=28)      # flat rear disc
        v2, f2 = _cone(disc_r, disc_r * 0.02, bolt_z, bolt_z - cone_l, seg=28)  # cone nose forward
        vv, ff = _combine([(v1, f1), (v2, f2)])

        # triple-helix OAM arms: primary (outer) + secondary (inner, phase-
        # shifted, thinner) ribbon surfaces that corkscrew along the bolt
        _oam = blaster_oam_report()
        twist = _oam["twist_rate_rev_m"]
        n_arms = _oam["topological_charge"]
        arm_verts, arm_faces = [], []
        n_seg = 54
        for arm in range(n_arms):
            arm_offset = arm * 2.0 * math.pi / n_arms
            for i in range(n_seg):
                t0 = i / n_seg
                t1 = (i + 1) / n_seg
                z0 = bolt_z + 0.014 - t0 * (0.014 + cone_l)
                z1 = bolt_z + 0.014 - t1 * (0.014 + cone_l)
                r0 = disc_r * (1.0 - t0 * 0.9)
                r1 = disc_r * (1.0 - t1 * 0.9)
                ang0 = arm_offset + t0 * twist * (0.014 + cone_l) * 2.0 * math.pi
                ang1 = arm_offset + t1 * twist * (0.014 + cone_l) * 2.0 * math.pi
                arm_verts.append([r0 * math.cos(ang0), r0 * math.sin(ang0), z0])
                arm_verts.append([r0 * math.cos(ang0) * 0.3, r0 * math.sin(ang0) * 0.3, z0])
                arm_verts.append([r1 * math.cos(ang1) * 0.3, r1 * math.sin(ang1) * 0.3, z1])
                arm_verts.append([r1 * math.cos(ang1), r1 * math.sin(ang1), z1])
                base = len(arm_verts) - 4
                arm_faces.append([base, base + 1, base + 2, base + 3])
        arm2_verts, arm2_faces = [], []
        for arm in range(n_arms):
            arm_offset = arm * 2.0 * math.pi / n_arms + math.pi / n_arms
            for i in range(n_seg):
                t0 = i / n_seg
                t1 = (i + 1) / n_seg
                z0 = bolt_z + 0.014 - t0 * (0.014 + cone_l)
                z1 = bolt_z + 0.014 - t1 * (0.014 + cone_l)
                r0 = disc_r * 0.7 * (1.0 - t0 * 0.9)
                r1 = disc_r * 0.7 * (1.0 - t1 * 0.9)
                ang0 = arm_offset + t0 * twist * (0.014 + cone_l) * 2.0 * math.pi
                ang1 = arm_offset + t1 * twist * (0.014 + cone_l) * 2.0 * math.pi
                arm2_verts.append([r0 * math.cos(ang0), r0 * math.sin(ang0), z0])
                arm2_verts.append([r0 * math.cos(ang0) * 0.15, r0 * math.sin(ang0) * 0.15, z0])
                arm2_verts.append([r1 * math.cos(ang1) * 0.15, r1 * math.sin(ang1) * 0.15, z1])
                arm2_verts.append([r1 * math.cos(ang1), r1 * math.sin(ang1), z1])
                base = len(arm2_verts) - 4
                arm2_faces.append([base, base + 1, base + 2, base + 3])
        parts.append(Part("bl_bolt", "Photon Pulse (stylized l=3 OAM helix)",
                           [Mesh(vv, ff, C_BL_BOLT, "photon bolt"),
                            Mesh(arm_verts, arm_faces, C_BL_MUZZLE, "OAM primary arms"),
                            Mesh(arm2_verts, arm2_faces, C_BL_BOLT, "OAM secondary arms")],
                           [f"l={_oam['topological_charge']} OAM phase design; helix is visual mnemonic "
                            f"({_oam['twist_rate_rev_m']:.0f} rev/m)",
                            "free-space pulse diffracts normally; OAM does not confine it",
                            "travels at c (arrives effectively instantly)",
                            "-- a LIGHT pulse, not a slow solid slug (honest: --blaster)"],
                           order=6, explode=(0, 0, -0.12)))

    return parts, body_len


def build_microcavity_showcase():
    """The SAME photonic-crystal microcavity from the hilt, rebuilt at a fixed
    documented zoom (SHOWCASE_ZOOM = 2000x: 1 model-mm on screen = 500 nm
    real) so the lattice is actually legible. A representative NxN patch of
    the full lattice is rendered (the full plate is ~133x133 lattice cells --
    rendering all of them is unnecessary for legibility and is noted on
    screen, not silently implied to be the whole device). The substrate/DBR
    slab is sized to match the rendered PATCH, not the full 80 um plate --
    otherwise the substrate would be ~7x wider than the holes drawn on it."""
    parts = []
    Z = SHOWCASE_ZOOM
    lattice_m = DIMS["micro_lattice_nm"] * NM * Z
    hole_r = DIMS["micro_hole_nm"] * NM * Z / 2.0
    n_side = DIMS["micro_patch_holes"]
    patch_m = n_side * lattice_m
    plate_m = patch_m * 1.15   # substrate/DBR slab: small margin beyond the shown holes
    full_side_cells = round(DIMS["micro_plate_um"] * 1000.0 / DIMS["micro_lattice_nm"])

    # ---- DBR mirror stack beneath the microplate (alternating quarter-wave)
    layer_t = DIMS["micro_dbr_layer_nm"] * NM * Z
    chunks_a, chunks_b = [], []
    z = 0.0
    for i in range(DIMS["micro_dbr_pairs"]):
        chunks_a.append(_box(0, 0, z - layer_t / 2, plate_m, plate_m, layer_t))
        z -= layer_t
        chunks_b.append(_box(0, 0, z - layer_t / 2, plate_m, plate_m, layer_t))
        z -= layer_t
    va, fa = _combine(chunks_a)
    vb, fb = _combine(chunks_b)
    parts.append(Part("dbr_a", "DBR Mirror (high-index layers)", [Mesh(va, fa, C_DBR_A, "DBR high-n")],
                       [f"{DIMS['micro_dbr_pairs']} pairs, {DIMS['micro_dbr_layer_nm']:.0f} nm/layer (quarter-wave @800nm)"],
                       order=0, explode=(0, 0, -0.3)))
    parts.append(Part("dbr_b", "DBR Mirror (low-index layers)", [Mesh(vb, fb, C_DBR_B, "DBR low-n")],
                       ["distributed Bragg reflector -- real photonic-crystal element"],
                       order=1, explode=(0, 0, -0.2)))

    # ---- WS2 / CsPbBr3 microplate with the triangular PhC hole lattice ----
    plate_t = 0.5 * UM * Z
    v, f = _box(0, 0, plate_t / 2, plate_m, plate_m, plate_t)
    hole_chunks = []
    rows = n_side
    for j in range(rows):
        for i in range(n_side):
            x = (i - n_side / 2.0) * lattice_m + (0.5 * lattice_m if j % 2 else 0.0)
            y = (j - rows / 2.0) * lattice_m * math.sqrt(3) / 2.0
            if abs(x) > plate_m / 2 - hole_r or abs(y) > plate_m / 2 - hole_r:
                continue
            hv, hf = _solid_cylinder(hole_r, plate_t * 0.4, plate_t * 0.6 + 1e-6, seg=10)
            hole_chunks.append(_translate((hv, hf), (x, y, 0)))
    hv, hf = _combine(hole_chunks)
    vv, ff = _combine([(v, f)])
    parts.append(Part("microplate", "WS2/CsPbBr3 Microplate (rendered patch)",
                       [Mesh(vv, ff, C_MICROPLATE, "microplate")],
                       [f"full plate is {DIMS['micro_plate_um']:.0f}x{DIMS['micro_plate_um']:.0f} um x 0.5 um "
                        f"(~{full_side_cells}x{full_side_cells} lattice cells)",
                        f"shown here: a {n_side}x{n_side} cell patch, "
                        f"SHOWCASE ZOOM {Z:.0f}x (1 mm here = {1000/Z*1e3:.0f} nm real)"],
                       order=2, explode=(0, 0, 0.0)))
    parts.append(Part("holes", f"PhC Air-Hole Lattice ({n_side}x{rows} of ~{full_side_cells}x{full_side_cells} shown)",
                       [Mesh(hv, hf, C_HOLE, "PhC holes")],
                       [f"triangular lattice, a={DIMS['micro_lattice_nm']:.0f} nm, d={DIMS['micro_hole_nm']:.0f} nm",
                        "slow-light v_g reduction factor ~10-100x (real PhC waveguide physics)"],
                       order=3, explode=(0, 0, 0.15 * plate_m / 0.02)))

    # ---- true-scale reference dot: what this plate ACTUALLY looks like ----
    true_r = max(DIMS["micro_plate_um"] * UM / 2.0, 1e-6)  # not zoomed
    v, f = _sphere(true_r, seg=8)
    v = (np.asarray(v) + np.array([patch_m * 0.65, patch_m * 0.65, 0.0])).tolist()
    parts.append(Part("truescale_dot", "True-Scale Reference (unzoomed)", [Mesh(v, f, (255, 60, 60), "true scale dot")],
                       [f"this dot is the ACTUAL {DIMS['micro_plate_um']:.0f} um size at 1:1 -- everything",
                        f"else in this view is enlarged {Z:.0f}x for visibility"],
                       order=4, explode=(0, 0, 0)))

    return parts, patch_m


BUFFER_ZOOM = 20000.0   # PhC buffer showcase: 1 mm on screen == 50 nm real


def build_buffer_showcase():
    """THE EXACT SHAPE -- the photonic-crystal buffer that decelerates light,
    stops it at a definite plane, binds it there, and lets it out only when
    more light pushes from behind.

    Built along +Z as the light travels, at a fixed documented zoom
    (BUFFER_ZOOM = 20000x: 1 mm on screen = 50 nm real), because the whole
    structure is genuinely ~70 um long (compact design) with 216 nm features:

      [1] input mode taper      -- couples the pump into the W1 guided mode
      [2] uniform buffer        -- straight lattice, n_g ~ 5, the fast reservoir
      [3] CHIRPED decelerator   -- lattice constant grows 214.92 -> 216.00 nm,
                                   sweeping the band edge onto w0; n_g 5 -> 167
      [4] STOP LINE             -- the plane where delta = 0 and v_g -> 0
      [5] band-edge mirror      -- lattice beyond the stop line: no mode exists
                                   at w0, so this is the forward WALL
      [6] EIT storage core      -- the doped line-defect core + control beam
                                   that takes v_g the rest of the way to zero
                                   and HOLDS the column (the binding)
      [7] EO release gate       -- a defect channel switched through the wall;
                                   the only way out, and only forward
      [8] the held packet       -- the stationary photon column itself, drawn
                                   at the density the physics says it holds

    The hole positions come from phc_taper_profile() -- the SAME function the
    physics report uses -- so the drawn shape and the computed numbers cannot
    disagree. As in the microcavity showcase, a documented SUBSET of the taper
    is drawn (60 of ~557 periods, spanning the full chirp range), and that is
    stated on screen rather than implied to be the whole structure."""
    parts = []
    Z = BUFFER_ZOOM
    rep = photon_buffer_report()
    n_draw = DIMS["buf_render_periods"]
    rows, opt = phc_taper_profile(n_points=n_draw)

    a_stop = phc_bandedge_lattice_m() * Z
    slab_t = DIMS["buf_slab_t_nm"] * NM * Z
    n_rows = DIMS["buf_rows"]
    # W1 = one missing row of a triangular lattice: rows sit at
    # y = +-(j + 0.5) * a * sqrt(3)/2 , j = 0..n_rows-1
    row_y = [(j + 0.5) * a_stop * math.sqrt(3) / 2.0 for j in range(n_rows)]
    half_w = (row_y[-1] + a_stop) if row_y else a_stop

    couple_len = DIMS["buf_couple_len_um"] * UM * Z
    unif_len = DIMS["buf_uniform_len_um"] * UM * Z
    taper_len = n_draw * a_stop                     # DRAWN length of the taper window
    mirror_len = DIMS["buf_mirror_len_um"] * UM * Z
    gate_len = DIMS["buf_gate_len_um"] * UM * Z

    z_couple0 = 0.0
    z_unif0 = z_couple0 + couple_len
    z_taper0 = z_unif0 + unif_len
    z_stop = z_taper0 + taper_len                   # THE STOP LINE
    z_mirror1 = z_stop + mirror_len
    z_gate1 = z_mirror1 + gate_len
    total_len = z_gate1

    # Air holes are bored through the slab THICKNESS (the local X axis here),
    # so build each as a cylinder along Z and swap its axis into X.
    def _bored_hole(z_pos, y_pos, r):
        # seg=6: each hole projects to only a few pixels even at 20000x, so a
        # hexagonal bore is visually identical to a rounder one and keeps the
        # ~1000-hole lattice inside the software rasteriser's budget.
        hv, hf = _solid_cylinder(r, -slab_t * 0.55, slab_t * 0.55, seg=6)
        v = [(z, y, x) for (x, y, z) in hv]          # cylinder axis Z -> X (slab normal)
        return _translate((v, hf), (0.0, y_pos, z_pos))

    # ---- [0] the suspended slab (the host membrane) ------------------------
    v, f = _box(0, 0, total_len / 2, slab_t, 2 * half_w, total_len)
    parts.append(Part("buf_slab", "Suspended PhC Slab (Si / Si3N4 membrane)",
                       [Mesh(v, f, C_BUF_SLAB, "slab")],
                       [f"thickness {DIMS['buf_slab_t_nm']:.0f} nm (real photonic-wire value),",
                        "triangular air-hole lattice with one row omitted = W1 line defect",
                        f"the {n_rows} inner hole rows each side are drawn; a real W1 uses ~5-7",
                        "  rows for confinement (the outer ones carry almost no field)",
                        f"SHOWCASE ZOOM {Z:.0f}x  (1 mm here = {1e6/Z*1e3:.0f} nm real)"],
                       order=0, explode=(0.25, 0, 0)))

    # ---- [1] input mode taper ----------------------------------------------
    v, f = _cone(half_w * 0.34, half_w * 0.10, z_couple0, z_unif0, seg=20)
    parts.append(Part("buf_couple", "[1] Input Mode Taper (pump -> W1 mode)",
                       [Mesh(v, f, C_BUF_UNIFORM, "mode taper")],
                       [f"adiabatic width taper, {DIMS['buf_couple_len_um']:.0f} um:",
                        "matches the fibre/diode mode to the line-defect mode",
                        "so the pump enters without reflecting off the lattice"],
                       order=1, explode=(0, 0, -0.35 * total_len)))

    # ---- [2] uniform buffer lattice (n_g ~ 5) -------------------------------
    a_unif = phc_lattice_for_group_index(PHYS["phc_ng_in"]) * Z
    r_unif = a_unif * PHYS["phc_hole_r_over_a"]
    chunks = []
    n_unif = max(1, int(unif_len / a_unif))
    for i in range(n_unif):
        zc = z_unif0 + (i + 0.5) * a_unif
        for j, y0 in enumerate(row_y):
            stagger = 0.5 * a_unif if j % 2 else 0.0
            for sgn in (+1, -1):
                chunks.append(_bored_hole(zc + stagger, sgn * y0, r_unif))
    v, f = _combine(chunks)
    parts.append(Part("buf_uniform", f"[2] Uniform Buffer Lattice  (n_g~{PHYS['phc_ng_in']:.0f}, {n_unif} periods)",
                       [Mesh(v, f, C_BUF_UNIFORM, "uniform lattice")],
                       [f"constant a = {a_unif/Z/NM:.2f} nm, hole d = {2*r_unif/Z/NM:.1f} nm",
                        f"far below the band edge -> fast and low-loss: v_g = c/{PHYS['phc_ng_in']:.0f}",
                        "this is the reservoir the pump fills BEFORE deceleration starts"],
                       order=2, explode=(0, 0.6 * half_w, 0)))

    # ---- [3] THE CHIRPED DECELERATOR -- the shape that stops the light -----
    chunks = []
    z_cursor = z_taper0
    for row in rows:
        a_i = row["a_m"] * Z
        r_i = row["r_m"] * Z
        zc = z_cursor + a_i * 0.5
        for j, y0 in enumerate(row_y):
            stagger = 0.5 * a_i if j % 2 else 0.0
            for sgn in (+1, -1):
                chunks.append(_bored_hole(zc + stagger, sgn * y0, r_i))
        z_cursor += a_i
    v, f = _combine(chunks)
    parts.append(Part("buf_taper", f"[3] CHIRPED DECELERATOR  ({n_draw} of {rep['taper_periods']:.0f} periods drawn)",
                       [Mesh(v, f, C_BUF_TAPER, "chirped lattice")],
                       [f"THE SHAPE: a grows {rep['a_in_nm']:.3f} -> {rep['a_out_nm']:.3f} nm "
                        f"({rep['chirp_total_nm']:.3f} nm total)",
                        f"applied {rep['chirp_per_period_pm']:.2f} pm per period over "
                        f"{rep['taper_len_um']:.1f} um ({rep['taper_periods']:.0f} periods)",
                        f"raising a lowers the local band edge onto w0 -> n_g rises "
                        f"{PHYS['phc_ng_in']:.0f} -> {rep['n_g_max']:.0f}",
                        f"v_g falls c -> c/{rep['n_g_max']:.0f} = {rep['v_g_taper_frac_c']*100:.2f}% c; "
                        f"the packet is squeezed {rep['compression']:.0f}x",
                        f"DRAWN: {n_draw} periods spanning the FULL chirp -- the real taper",
                        f"       applies the same range over {rep['taper_periods']:.0f} periods (gentler)"],
                       order=3, explode=(0, -0.6 * half_w, 0)))

    # ---- [4] the stop line (v_g -> 0 plane) --------------------------------
    v, f = _box(0, 0, z_stop, slab_t * 2.6, 2 * half_w * 1.05, a_stop * 0.6)
    parts.append(Part("buf_stopline", "[4] STOP LINE  (delta = 0, v_g -> 0)",
                       [Mesh(v, f, C_BUF_STOPLN, "stop line")],
                       [f"a(z) reaches a_stop = u_edge*lambda0 = {rep['a_stop_nm']:.1f} nm here",
                        "the guided mode's band edge now sits exactly on the operating",
                        "frequency: forward of this plane NO propagating mode exists",
                        f"crystal alone reaches n_g={rep['n_g_max']:.0f}, not infinity "
                        f"(disorder + adiabaticity)"],
                       order=4, explode=(0, 0, 0.10 * total_len)))

    # ---- [5] band-edge mirror -- the forward wall ---------------------------
    a_mir = a_stop * 1.02
    r_mir = a_mir * PHYS["phc_hole_r_over_a"]
    chunks = []
    n_mir = max(1, int(mirror_len / a_mir))
    for i in range(n_mir):
        zc = z_stop + (i + 0.5) * a_mir
        for j, y0 in enumerate(row_y):
            stagger = 0.5 * a_mir if j % 2 else 0.0
            for sgn in (+1, -1):
                chunks.append(_bored_hole(zc + stagger, sgn * y0, r_mir))
        # the mirror also FILLS the line defect -- that is what makes it a wall
        chunks.append(_bored_hole(zc, 0.0, r_mir))
    v, f = _combine(chunks)
    parts.append(Part("buf_mirror", "[5] Band-Edge Mirror  (the forward WALL)",
                       [Mesh(v, f, C_BUF_MIRROR, "band-edge mirror")],
                       ["lattice continues at a > a_stop, and the line defect is FILLED:",
                        "at w0 this region is pure photonic band gap -- a perfect mirror",
                        f"barrier height dE = hbar*w0*(gap/midgap)/2 = {rep['barrier_ev']:.3f} eV",
                        f"= {rep['barrier_over_mu']:.0f}x the interaction energy the column builds up",
                        "-> THIS is why the stopped light cannot run off forward"],
                       order=5, explode=(0, 0, 0.20 * total_len)))

    # ---- [6] EIT storage core + control beam (the BINDING) -----------------
    core_r = DIMS["buf_eit_core_d_nm"] * NM * Z / 2.0
    z_store0 = z_stop - taper_len * 0.30
    v, f = _solid_cylinder(core_r, 0, 1, seg=20)
    v = [(x, y, z * (z_stop + a_stop * 0.5 - z_store0) + z_store0) for (x, y, z) in v]
    ctrl = []
    for sgn in (+1, -1):
        p0 = (sgn * half_w * 1.5, half_w * 1.5, z_store0 + (z_stop - z_store0) * 0.15)
        p1 = (0.0, 0.0, z_stop - a_stop * 0.5)
        ctrl.append(_tube_between(p0, p1, core_r * 0.30, seg=6))
    cv, cf = _combine(ctrl)
    parts.append(Part("buf_store", "[6] EIT Storage Core + Control Beam  (THE HOLD)",
                       [Mesh(v, f, C_BUF_STORE, "storage core"),
                        Mesh(cv, cf, C_BUF_CONTROL, "control beam")],
                       [f"doped Lambda-system core ({DIMS['buf_eit_core_d_nm']:.0f} nm) filling the line defect",
                        f"over the last {DIMS['buf_store_len_um']:.0f} um, OD = {PHYS['eit_optical_depth']:.0f}",
                        f"control ON:  v_g = {rep['v_g_eit_m_s']:.2f} m/s "
                        f"(n_g = {rep['n_g_eit']:.2e}) -- slower than walking",
                        f"control OFF: theta -> {rep['theta_off_deg']:.0f} deg, the excitation becomes a PURE",
                        "  atomic spin wave -- v_g is EXACTLY zero, and there is no",
                        "  propagating photon component left that COULD run off",
                        f"real: stopped light retrieved after {rep['storage_demo_s']:.0f} s in Pr:Y2SiO5 (2013)"],
                       order=6, explode=(0, 0.9 * half_w, 0)))

    # ---- [7] EO release gate -- the directed way out ------------------------
    v, f = _box(0, 0, (z_mirror1 + z_gate1) / 2, slab_t * 1.8, a_stop * 2.2, gate_len)
    parts.append(Part("buf_gate", "[7] EO Release Gate  (directed flow OUT)",
                       [Mesh(v, f, C_BUF_GATE, "release gate")],
                       [f"a {DIMS['buf_gate_len_um']:.0f} um defect channel switched through the wall:",
                        "closed = band-gap mirror (column held); open = a guided mode",
                        "exists again, forward only -> the column vents INTO the beam",
                        f"alternative one-way element (Faraday isolator) would need "
                        f"{rep['faraday_len_um']:.0f} um",
                        "  of Bi:YIG plus a magnet -- the switched gate is shorter and passive"],
                       order=7, explode=(0, 0, 0.32 * total_len)))

    # ---- [8] the held photon column ----------------------------------------
    # drawn as a stack of density nodes filling the store: this is the packet
    # that is stationary, bound, and pushed forward only by fresh light.
    node_chunks = []
    n_nodes = 14
    for i in range(n_nodes):
        f_ = (i + 0.5) / n_nodes
        zc = z_store0 + (z_stop - z_store0) * f_
        rr = core_r * (0.30 + 0.55 * f_)     # denser toward the stop line
        sv, sf = _sphere(rr, seg=10)
        node_chunks.append(_translate((sv, sf), (0, 0, zc)))
    v, f = _combine(node_chunks)
    parts.append(Part("buf_packet", "[8] Held Photon Column  (stationary, bound)",
                       [Mesh(v, f, C_BUF_PACKET, "held column")],
                       [f"held density n = {rep['n_held_m3']:.2e} m^-3 "
                        f"(ceiling set by the {rep['held_by']})",
                        f"-> isotropic pressure reference {rep['gas_pressure_pa']/1000:.1f} kPa "
                        "(energy-density scale, not shear strength)",
                        f"{rep['n_stored_photons']:.2e} photons = {rep['e_stored_j']*1e12:.3f} pJ stored",
                        "PISTON: it advances ONLY as fast as fresh light arrives,",
                        f"  v_front = Phi/(n*A); {rep['power_demo_w']*1e9:.2f} nW gives "
                        f"{rep['v_demo_m_s']:.0f} m/s",
                        f"  above {rep['piston_max_pump_w']*1000:.0f} mW per channel the store saturates"],
                       order=8, explode=(0, -0.9 * half_w, 0)))

    return parts, total_len


# =============================================================================
# SECTION 6 -- RENDERER (software painter's algorithm; orbit/pan/zoom, section
#               cut, exploded view, hover-inspect, part labels)
# =============================================================================

_TEXT_CACHE = {}

def _text(font, text, color):
    """Cached font.render -- UI text is redrawn every frame but almost never
    changes, so rasterising it once per (font, string, colour) removes dozens
    of font-raster calls from the per-frame path."""
    key = (id(font), text, color)
    img = _TEXT_CACHE.get(key)
    if img is None:
        if len(_TEXT_CACHE) > 4000:
            _TEXT_CACHE.clear()
        img = font.render(text, True, color)
        _TEXT_CACHE[key] = img
    return img


def _label(surf, font, text, pos, accent=False):
    color = C_ACCENT if accent else C_TEXT
    img = _text(font, text, color)
    x, y = pos
    bg = pygame.Surface((img.get_width() + 8, img.get_height() + 4), pygame.SRCALPHA)
    pygame.draw.rect(bg, (10, 12, 16, 178), bg.get_rect(), border_radius=3)
    # a 1px accent edge so labels read clearly over busy geometry
    edge = C_ACCENT if accent else (60, 78, 104)
    pygame.draw.rect(bg, (*edge, 120), bg.get_rect(), 1, border_radius=3)
    surf.blit(bg, (x + 4, y - img.get_height() / 2 - 2))
    surf.blit(img, (x + 8, y - img.get_height() / 2))


def _panel(surf, x, y, w, h, alpha=205, accent=None, radius=4, shadow=True):
    """Rounded translucent panel. If `accent` (an RGB tuple) is given, a thin
    left-edge stripe is drawn in that colour -- a quiet visual cue that ties a
    panel to a subsystem (engine armed, cut result, etc.) without recolouring
    the whole readout. A soft drop shadow (default on) lifts the panel off the
    backdrop for a subtle sense of depth."""
    if w <= 0 or h <= 0:
        return   # degenerate layout (tiny window) -- nothing to draw
    if shadow and alpha > 0:
        sh = pygame.Surface((w + 8, h + 8), pygame.SRCALPHA)
        pygame.draw.rect(sh, (0, 0, 0, 60), (4, 4, w, h), border_radius=radius + 2)
        surf.blit(sh, (x - 4, y - 2))
    p = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.draw.rect(p, (*C_PANEL, alpha), p.get_rect(), border_radius=radius)
    pygame.draw.rect(p, (*C_PANEL_EDGE, min(255, alpha + 40)), p.get_rect(), 1,
                     border_radius=radius)
    if accent is not None:
        # left accent stripe, inset so it sits inside the border
        sx, sy, sw, sh = 2, 4, 3, h - 8
        pygame.draw.rect(p, (*accent, 220), (sx, sy, sw, sh), border_radius=2)
    surf.blit(p, (x, y))


def _bar(surf, font, x, y, w, frac, color, label, val):
    h = 14
    pygame.draw.rect(surf, C_PANEL_HI, (x, y, w, h), border_radius=3)
    fw = max(0, min(w, int(w * clamp(frac, 0.0, 1.0))))
    if fw > 0:
        pygame.draw.rect(surf, color, (x, y, fw, h), border_radius=3)
    pygame.draw.rect(surf, (10, 12, 16), (x, y, w, h), 1, border_radius=3)
    img = _text(font, f"{label}: {val}", C_TEXT)
    surf.blit(img, (x + 4, y - 1))


class Renderer:
    """Projects + paints a list[Part] built by one of the build_* functions
    above. One instance per scene (hilt / chem photon pod / microcavity showcase)."""

    def __init__(self, parts, home_az=0.55, home_el=0.30, home_dist=0.55, scale=1.0,
                 center=(0.0, 0.0, 0.0), home_pan=(0.0, 0.0)):
        self.parts = parts
        self._home = (home_az, home_el, home_dist)
        # screen-space offset of the default framing (pixels). Long, thin
        # scenes (the PhC buffer is a ~14:1 waveguide) need to sit clear of the
        # right-hand readout panel instead of running underneath it.
        self._home_pan = np.asarray(home_pan, dtype=float)
        self.az, self.el, self.dist = home_az, home_el, home_dist
        self.pan = self._home_pan.copy()
        self.light = np.array([0.4, 0.6, 1.0]); self.light /= np.linalg.norm(self.light)
        self.exploded = False
        self.explode_amt = 0.0
        self.section = False
        self.hovered = None
        self.selected = None
        self.scale = scale   # metres-per-model-unit already baked into geometry; kept for zoom clamps
        self.center = np.asarray(center, dtype=float)   # orbit pivot (screen-centered point)

    def reset_view(self):
        self.az, self.el, self.dist = self._home
        self.pan = self._home_pan.copy()

    def zoom_at(self, factor, mouse_pos=None, rect=None):
        old = self.dist
        self.dist = max(0.05 * self.scale, min(20.0 * self.scale, self.dist * factor))
        if old <= 1e-9 or mouse_pos is None or rect is None or not rect.collidepoint(mouse_pos):
            return
        anchor = np.array([mouse_pos[0] - (rect.x + rect.w / 2.0),
                            mouse_pos[1] - (rect.y + rect.h / 2.0)], dtype=float)
        k = old / self.dist
        self.pan = anchor - (anchor - self.pan) * k

    def orbit(self, dx, dy, fine=False):
        sens = 0.004 if fine else 0.009
        self.az += dx * sens
        self.el = max(-1.55, min(1.55, self.el + dy * sens))

    def pan_by(self, dx, dy, fine=False):
        sens = 0.45 if fine else 1.0
        self.pan += np.array([dx * sens, dy * sens])

    def tick(self, dt):
        target = 1.0 if self.exploded else 0.0
        self.explode_amt += (target - self.explode_amt) * min(1.0, dt * 4.0)

    def active_part(self):
        i = self.selected if self.selected is not None else self.hovered
        return self.parts[i] if i is not None and 0 <= i < len(self.parts) else None

    _SECTIONABLE = {"head_shell", "grip_shell", "pommel_shell", "graphene",
                    "aerogel", "mli_band", "outer_aerogel", "grip_pad",
                    "engine_bay_shell", "combustor", "hfc_crucible", "buf_slab"}

    def _bake_group(self, parts):
        """Concatenate a group of parts into one global vertex array + one
        face array per arity, with per-face base colour / watertight-cull /
        part-index / sectionable metadata. Runs once per renderer (static
        geometry -- no mesh in this model spins or deforms) and once per call
        for the small dynamic extras (the ignited blade)."""
        Vs, vpart = [], []
        g = {3: dict(F=[], FC=[], CU=[], P=[]), 4: dict(F=[], FC=[], CU=[], P=[])}
        other = []   # unusual-arity faces: (part_idx, vertex_offset, face list)
        voff = 0
        for pi, part in enumerate(parts):
            for m in part.meshes:
                if not m._prep:
                    m._prepare()
                V = m.world_verts()
                Vs.append(V)
                vpart.append(np.full(V.shape[0], pi, dtype=np.int64))
                for k in (3, 4):
                    F = m._prep_f[k - 3]
                    if F is None or F.shape[0] == 0:
                        continue
                    g[k]["F"].append(F + voff)
                    g[k]["FC"].append(np.tile(np.asarray(m.color, dtype=float),
                                              (F.shape[0], 1)))
                    g[k]["CU"].append(np.full(F.shape[0], m._cullable, dtype=bool))
                    g[k]["P"].append(np.full(F.shape[0], pi, dtype=np.int64))
                if m._prep_other:
                    other.append((pi, voff, m._prep_other))
                voff += V.shape[0]
        V = np.vstack(Vs) if Vs else np.zeros((0, 3))
        vpart = np.concatenate(vpart) if vpart else np.zeros(0, dtype=np.int64)
        for k in (3, 4):
            for kk in g[k]:
                g[k][kk] = np.concatenate(g[k][kk]) if g[k][kk] else (
                    np.zeros((0, k), dtype=np.int64) if kk == "F"
                    else np.zeros(0))
        return V, vpart, g, other

    def _bake(self):
        if getattr(self, "_baked_parts", None) is self.parts:
            return
        self._V, self._vpart, self._F, self._other = self._bake_group(self.parts)
        self._expl = np.array([p.explode for p in self.parts], dtype=float)
        self._sect_part = np.array([p.key in self._SECTIONABLE
                                    for p in self.parts], dtype=bool)
        # per-part centroid + radius in world units, for hover discs/labels
        self._cen = np.zeros((len(self.parts), 3))
        self._rad = np.zeros(len(self.parts))
        counts = np.bincount(self._vpart, minlength=len(self.parts))
        np.add.at(self._cen, self._vpart, self._V)
        nz = counts > 0
        self._cen[nz] /= counts[nz, None]
        d = self._V - self._cen[self._vpart]
        self._rad = np.zeros(len(self.parts))
        rr = np.linalg.norm(d, axis=1)
        np.maximum.at(self._rad, self._vpart, rr)
        self._baked_parts = self.parts

    def render(self, surf, rect, show_labels, label_font, mouse_pos=None, interactive=True,
               extra_parts=None, fast=False):
        self._bake()
        clip = surf.get_clip(); surf.set_clip(rect)
        cx = rect.x + rect.w / 2.0 + self.pan[0]
        cy = rect.y + rect.h / 2.0 + self.pan[1]
        focal = min(rect.w, rect.h) * 1.05
        Rcam = rot_x(self.el) @ rot_y(self.az)
        light_v = self.light

        all_parts = list(self.parts) + list(extra_parts or [])
        n_self = len(self.parts)
        expl = np.concatenate((self._expl,
                               np.array([p.explode for p in extra_parts or []],
                                        dtype=float).reshape(-1, 3))) \
            if extra_parts else self._expl
        sect_part = np.concatenate((self._sect_part,
                                    np.array([p.key in self._SECTIONABLE
                                              for p in (extra_parts or [])]))) \
            if extra_parts else self._sect_part

        V, vpart, Fg, other = self._V, self._vpart, self._F, self._other
        if extra_parts:
            Ve, vpe, Fe, oe = self._bake_group(list(extra_parts))
            V = np.concatenate((V, Ve))
            vpart = np.concatenate((vpart, vpe + n_self))
            Fg = {k: dict(F=np.concatenate((Fg[k]["F"], Fe[k]["F"] + self._V.shape[0])),
                          FC=np.concatenate((Fg[k]["FC"], Fe[k]["FC"])),
                          CU=np.concatenate((Fg[k]["CU"], Fe[k]["CU"])),
                          P=np.concatenate((Fg[k]["P"], Fe[k]["P"] + n_self)))
                  for k in (3, 4)}
            other = self._other + oe

        # fused camera transform for the whole scene in two vector ops:
        # cam = (V + explode*p - center) @ R^T + [0,0,dist]
        off_per_part = expl * self.explode_amt
        Tall = (off_per_part - self.center) @ Rcam.T
        Tall[:, 2] += self.dist
        cam = V @ Rcam.T + Tall[vpart]
        zc = cam[:, 2]
        front = zc > 1e-6
        safez = np.where(front, zc, 1.0)
        sxa = np.where(front, cx + focal * cam[:, 0] / safez, 0.0)
        sya = np.where(front, cy - focal * cam[:, 1] / safez, 0.0)

        near = self.dist * 0.6
        far = self.dist * 2.8
        fog_span = max(1e-6, far - near)
        vx0, vy0 = rect.x, rect.y
        vx1, vy1 = rect.x + rect.w, rect.y + rect.h
        hi = self.selected if self.selected is not None else self.hovered
        polys = []
        labels = []
        screeninfo = []

        for k in (3, 4):
            if fast:
                # preview: stride-2 face decimation BEFORE the heavy math so
                # every subsequent op runs on half the faces; a post-cull cap
                # then bounds the pygame call count outright
                d = 3
                F, FCk, CUk, Pk = (Fg[k]["F"][::d], Fg[k]["FC"][::d],
                                   Fg[k]["CU"][::d], Fg[k]["P"][::d])
            else:
                F, FCk, CUk, Pk = Fg[k]["F"], Fg[k]["FC"], Fg[k]["CU"], Fg[k]["P"]
            if F.shape[0] == 0:
                continue
            pv = cam[F]                                # (nf, k, 3)
            nrm = np.cross(pv[:, 1] - pv[:, 0], pv[:, 2] - pv[:, 0])
            keep = (pv[:, :, 2] > 1e-6).all(axis=1)
            # watertight backface cull: only faces flagged cullable can drop
            keep &= (nrm[:, 2] <= 1e-9) | (~CUk)
            xs, ys = sxa[F], sya[F]
            keep &= (xs.max(axis=1) >= vx0) & (xs.min(axis=1) <= vx1) & \
                    (ys.max(axis=1) >= vy0) & (ys.min(axis=1) <= vy1)
            if fast:
                bw = xs.max(axis=1) - xs.min(axis=1)
                bh = ys.max(axis=1) - ys.min(axis=1)
                keep &= (bw >= 4.0) | (bh >= 4.0)
            if self.section:
                # vectorized section cut: sectionable parts drop faces whose
                # world-x centroid clears the cut plane (same test as before)
                sect_f = sect_part[Pk]
                wx = V[F].mean(axis=1)[:, 0] + off_per_part[Pk, 0] - self.center[0]
                keep &= ~(sect_f & (wx > 0.0005))
            F, pv, nrm = F[keep], pv[keep], nrm[keep]
            fp = Pk[keep]
            fcb = FCk[keep]
            if fast and pv.shape[0] > 1200:
                stride = int(math.ceil(pv.shape[0] / 1200.0))
                F, pv, nrm, fp, fcb = (F[::stride], pv[::stride],
                                       nrm[::stride], fp[::stride], fcb[::stride])
            if pv.shape[0] == 0:
                continue
            nl = np.linalg.norm(nrm, axis=1)
            nl[nl == 0.0] = 1.0
            nrm /= nl[:, None]
            nrm[nrm[:, 2] > 0] *= -1.0
            shade = 0.45 + 0.55 * np.clip(nrm @ light_v, 0.0, None)
            avg_d = pv[:, :, 2].mean(axis=1)
            fog = np.clip((avg_d - near) / fog_span, 0.0, 1.0) * 0.18
            fc_base = fcb
            if hi is not None:
                fc_base = np.where((fp == hi)[:, None],
                                   fc_base * 0.70 + 255.0 * 0.30, fc_base)
            fcs = (fc_base * (shade * (1.0 - fog))[:, None]
                   + BG_BOT * fog[:, None]).astype(np.int64)
            spts = np.stack((sxa[F], sya[F]), axis=-1).tolist()
            if fast:
                polys.extend((avg_d[i], spts[i], fcs[i].tolist(), None)
                             for i in range(pv.shape[0]))
            else:
                # highlighted parts get a 2px amber outline (drawn 2px later)
                outl = np.where(fp == hi, 1, 0) if hi is not None else None
                polys.extend(zip(avg_d.tolist(), spts, fcs.tolist(),
                                 outl.tolist() if outl is not None
                                 else [0] * pv.shape[0]))

        # scalar fallback for unusual-arity faces (none in practice)
        for pi, voff, flist in other:
            highlight = (pi == hi)
            col = all_parts[pi].meshes[0].color if highlight else None
            for face in flist:
                face = np.asarray(face, dtype=np.int64) + voff
                if self.section and sect_part[pi] and \
                        (V[face].mean(axis=0)[0] + off_per_part[pi, 0]
                         - self.center[0]) > 0.0005:
                    continue
                pv = cam[face]
                if not (pv[:, 2] > 1e-6).all():
                    continue
                nrm = np.cross(pv[1] - pv[0], pv[2] - pv[0])
                nl = np.linalg.norm(nrm) or 1.0
                nrm = nrm / nl
                if nrm[2] > 0:
                    nrm = -nrm
                shade = 0.45 + 0.55 * max(0.0, float(nrm @ light_v))
                avg_d = float(pv[:, 2].mean())
                fogv = max(0.0, min(1.0, (avg_d - near) / fog_span)) * 0.18
                base = _mix(all_parts[pi].meshes[0].color, (255, 255, 255), 0.30) \
                    if highlight else all_parts[pi].meshes[0].color
                fc = tuple(int(b * shade * (1.0 - fogv) + BG_BOT[i] * fogv)
                           for i, b in enumerate(base))
                polys.append((avg_d, [(sxa[i], sya[i]) for i in face], fc,
                              1 if highlight else 0))

        if interactive or show_labels:
            # vectorized hover discs + label anchors from baked centroids
            cen_cam = self._cen @ Rcam.T + Tall[:n_self]
            pcen = cen_cam[:, 2]
            infront = pcen > 1e-6
            for pi in np.nonzero(infront)[0]:
                pcx = cx + focal * cen_cam[pi, 0] / pcen[pi]
                pcy = cy - focal * cen_cam[pi, 1] / pcen[pi]
                rad = focal * self._rad[pi] / pcen[pi] * 0.55 + 6
                screeninfo.append((int(pi), pcx, pcy, rad, pcen[pi]))
                if show_labels and label_font:
                    labels.append((pcen[pi], (pcx, pcy), self.parts[pi].name))

        polys.sort(key=lambda t: t[0], reverse=True)
        for _, pts, fc, outl in polys:
            if len(pts) >= 3:
                try:
                    pygame.draw.polygon(surf, fc, pts)
                    # highlighted parts get a 2px amber outline (wider = glows)
                    if outl is not None:
                        pygame.draw.polygon(
                            surf, (255, 210, 120) if outl else (28, 34, 46),
                            pts, 2 if outl else 1)
                except Exception:
                    pass

        if show_labels and label_font:
            labels.sort(key=lambda t: t[0])
            used = []
            for _, (lxp, lyp), text in labels:
                ly2 = lyp
                for uy in used:
                    if abs(ly2 - uy) < 15:
                        ly2 = uy + 15
                used.append(ly2)
                _label(surf, label_font, text, (lxp, ly2))

        # expose the part screen discs so hover can be re-tested per mousemove
        # WITHOUT re-rendering the scene (see App._draw: hovered is part of the
        # render cache key, so a boundary crossing redraws, a plain move doesn't)
        if screeninfo:
            self._last_screeninfo = screeninfo
        if interactive and mouse_pos is not None:
            self.update_hover(mouse_pos)

        surf.set_clip(clip)

    def update_hover(self, mouse_pos):
        """Re-run the part-hit test against the screen discs captured by the
        last render() call -- O(#parts), microseconds, no redraw needed."""
        if mouse_pos is None:
            return
        mxp, myp = mouse_pos
        best, bestd = None, 1e18
        for pi, pcx, pcy, rad, depth in getattr(self, "_last_screeninfo", ()):
            if math.hypot(mxp - pcx, myp - pcy) <= rad and depth < bestd:
                bestd, best = depth, pi
        self.hovered = best if best is not None and best < len(self.parts) else None

    def project(self, p_local, rect):
        """Project a single local-space point with the SAME camera transform
        used by render() (for the blade glow overlay drawn by the App)."""
        cx = rect.x + rect.w / 2.0 + self.pan[0]
        cy = rect.y + rect.h / 2.0 + self.pan[1]
        focal = min(rect.w, rect.h) * 1.05
        Rcam = rot_x(self.el) @ rot_y(self.az)
        p = (np.asarray(p_local, dtype=float) - self.center) @ Rcam.T
        p[2] += self.dist
        if p[2] <= 1e-6:
            return None
        return (cx + focal * p[0] / p[2], cy - focal * p[1] / p[2], p[2])


# =============================================================================
# SECTION 7 -- APPLICATION (pygame shell: 3 scenes, live physics HUD, CLI)
# =============================================================================

SCENES = ("hilt", "engine", "buffer", "binding", "cut", "showcase", "blaster")
SCENE_TITLES = {
    "hilt": f"'{BLADE_NAME}' HILT  (real scale: ~440 mm long incl. heat cone, 60-68 mm dia)",
    "engine": "INTERNAL ENGINE BAY CLOSE-UP  (combustion-pumped slow-light cavity, no nuclear component)",
    "buffer": f"PhC BUFFER -> STOP -> BIND -> PISTON  (the exact shape, zoomed {BUFFER_ZOOM:.0f}x -- true length ~120 um)",
    "binding": f"PHOTON-BINDING CUTAWAY  (blade cross-section, {BINDING_ZOOM:.0f}x -- the effects that would bind slowed light)",
    "cut": "MATERIAL CUT TEST  (real ablation energy balance -- [ ]/,/. change temp/material)",
    "showcase": f"PHOTONIC-CRYSTAL MICROCAVITY SHOWCASE  (zoomed {SHOWCASE_ZOOM:.0f}x, true scale ~80 um)",
    "blaster": f"'{GUN_NAME}' PHOTON-BOLT PISTOL  (p-B11, to scale -- SPACE to fire, --blaster for the math)",
}

INFO_TEXT = [
    "WHAT THIS MODEL IS",
    "A to-scale digital twin of the BUILDABLE 'lightsaber' concept identified",
    "in Projectgoal.md: a diode-laser-driven ionized-air plasma channel,",
    "enhanced by a real room-temperature exciton-polariton photonic-crystal",
    "microcavity, powered by a Li-ion energy bank PLUS an INTERNAL",
    "chemical photon engine living inside the hilt's own engine bay -- no",
    "nuclear component: combustion heats a blackbody emitter that continuously",
    "pumps a folded slow-light delay-line cavity, which a fast photonic-",
    "crystal shutter cavity-dumps toward the beam path in a directed burst.",
    "",
    "WHAT THE ENGINE ACTUALLY DOES (AND DOESN'T)",
    "The concept this engine is built from described photons 'spiraling in",
    "vortex modes with parametric amplification' from chaotic bouncing alone.",
    "Without an active gain medium, a passive cavity cannot exceed its input",
    "power -- that would violate energy conservation. What IS real, and what's",
    "built here, is: (1) a folded cavity HOLDS light longer via mirror finesse",
    "and a genuine photonic-crystal SLOW-LIGHT segment (real group-index",
    "enhancement); (2) the shutter stays closed while this charges, then",
    "opens for a cavity-dump burst -- the same mechanism as a Q-switched",
    "laser. The dump is far too brief and fuel-limited to replace the blade's",
    "continuous radiative loss. With the literature breakdown band converted",
    "correctly to SI units it also cannot reionize the full plasma column; at",
    "best it seeds a millimetre-scale focal filament. Bounded, not magical.",
    "Press M for the numbers.",
    "",
    "HOW LIGHT IS ACTUALLY BUFFERED, STOPPED AND HELD (view 3 -- the exact shape)",
    "The brief asks for a photonic crystal whose SHAPE buffers light, holds it at",
    "a slowed speed, stationary, at the crystal's end, and lets it out only when",
    "more light pushes from behind. View 3 builds exactly that, at 20000x, and",
    "every stage is published physics: [2] a uniform W1 line-defect lattice is the",
    "fast buffer (n_g~5); [3] CHIRPING the lattice constant 214.923 -> 215.999 nm",
    "over 120 um sinks the local band edge onto the operating frequency, so v_g",
    "falls continuously to 0.6% of c and the packet is squeezed 33x; [4] at the",
    "STOP LINE the mode ends and [5] the lattice beyond it is a 0.155 eV band-gap",
    "WALL -- 52x the interaction energy the column can build, which is precisely",
    "why it cannot run off; [6] an EIT dark state finishes the job, rotating the",
    "polariton toward an atomic spin wave whose ideal group velocity approaches zero",
    "(light really has been stopped and retrieved after 60 s, Pr:YSO 2013); and",
    "[8] because the column has v_g=0, photon-number conservation means it can",
    "in the continuum piston model, advance is set by fresh light: v_front = Phi/(n*A).",
    "The demonstration flux is sub-nW after the collective-memory correction.",
    "The optimistic held-density ceiling is 9.4e22 m^-3, a 7.8 kPa pressure reference",
    "with zero static shear; calling that 'solid' would be wrong. Two honest",
    "results come out of the same math: the crystal ALONE cannot reach v_g=0",
    "(disorder backscatter ~n_g^2 caps it at n_g~167 -- the taper length is",
    "DERIVED from where that limit crosses the adiabatic one), and none of the",
    "hold survives the exit: in the blade's plasma n_g-1 = 3e-6, so the emitted",
    "light is ordinary light at c. Press M in view 3 for every step. (--buffer)",
    "",
    "THE PHOTON-BINDING QUESTION (view 4 -- the effects that would bind light)",
    "'What holds slowed photons together as a solid mass?' is answered with real",
    "physics, in five steps: (1) SLOW LIGHT gives photons an effective mass",
    "(m = E/c^2 * n_g); (2) a nonlinear MEDIUM makes them interact -- the",
    "Rydberg-EIT blockade is the strongest real one and made actual bound photon",
    "pairs in the lab; (3) that gives a fluid with a BULK modulus (a compressive",
    "'hold'); but (4) a superfluid has ZERO static SHEAR modulus, so it cannot",
    "resist a sideways sword-block unless it forms crystalline (supersolid)",
    "order; and (5) it only binds at all while k_B*T < mu, i.e. cryogenically.",
    "The built 7500 K plasma blade is ~215x too hot -- press M for every number.",
    "",
    "THE CUT TEST (view 5 -- real ablation math, ,/. change material)",
    "The blade cuts the way any real high-power thermal source does: an energy",
    "balance at the ablation front (recession u = q_net / E_v). It cuts steel,",
    "titanium, concrete, flesh, even the fictional 'durasteel' analog -- but",
    "CANNOT cut diamond, whose enormous thermal conductivity conducts the heat",
    "away faster than the plasma supplies it. A real, non-obvious result.",
    "",
    "ENGINEERING AROUND THE WALLS (run: python3 LS.py --engineer)",
    "Treating every barrier as a hurdle: the rigid SOLID-LIGHT blade is the one",
    "true wall (a superfluid has zero static shear), so we BYPASS it -- achieve",
    "the FUNCTIONS with a current-carrying magnetic PLASMA-ARC blade. One blade",
    "current does three real jobs: it self-confines the column (Z-pinch/Bennett,",
    "a fixed-length blade with ~kPa magnetic 'stiffness', ~4000x the photon",
    "fluid), it CLASHES with a second blade by the Ampere force (~67 N at ~3.2",
    "kA, a real felt parry), and it cuts by ablation. The price is real and",
    "honestly reported: ~3.0 MW, kA currents, backpack/tether power, lethal --",
    "engineering COSTS, not physical impossibilities. A lightsaber that glows,",
    "holds a fixed length, cuts, and clashes with another blade IS buildable.",
    "",
    "WHAT REMAINS IMPOSSIBLE (bypassed, not solved)",
    "The literal indefinite, rigid, swingable 'solid light' blade -- a metre-",
    "scale room/high-temperature exciton-polariton supersolid -- is NOT",
    "buildable: real polariton condensates exist at um-mm scale, near room temp,",
    "for ps-ns lifetimes, with zero static shear. So it is not the mechanism;",
    "magnetism does the clash instead. This tool reports that gap quantitatively",
    "(press M) rather than assuming it away.",
    "",
    "HONEST DESIGN CHOICES BAKED INTO THE GEOMETRY",
    "- Hilt sized to a real hand (~60 mm grip OD once insulated), NOT the 200 mm bench-",
    "  package figure from the aspirational laser section. Fitting a genuine",
    "  internal engine (not just a token part) required a dedicated, slightly",
    "  bulged engine bay and a longer hilt (~390 mm total) than the minimal",
    "  20-30 cm prop spec -- an honest SWaP consequence, reported not hidden.",
    "- The flat 20x20 mm heatsink spec is repackaged as an equivalent-area",
    "  radial fin collar so it actually fits the 64 mm head housing.",
    "- The photonic-crystal microcavity is genuinely ~80 um: shown true-scale",
    "  in the hilt (a few pixels) AND at a documented 2000x zoom (view 6).",
    "",
    "Press M for the live physics/feasibility readout behind these claims.",
]


def _wrap(font, text, max_w):
    words = text.split(" ")
    lines, cur = [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if font.size(trial)[0] > max_w and cur:
            lines.append(cur); cur = w
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


class _Button:
    """A mouse-clickable rectangle -- the control panel's basic building
    block, matching the reference programs' pattern of a fully mouse-
    operable UI (not just keyboard shortcuts)."""

    def __init__(self, rect, label, on_click, active_fn=None, pulse=False):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.on_click = on_click
        self.active_fn = active_fn
        self.hover = False
        self.pulse = pulse   # when True + active, the button gently pulses

    def is_active(self):
        return bool(self.active_fn()) if self.active_fn else False

    def hit(self, pos):
        return self.rect.collidepoint(pos)

    def draw(self, surf, font, mouse_pos=None, t_elapsed=0.0):
        active = self.is_active()
        self.hover = bool(mouse_pos and self.rect.collidepoint(mouse_pos))
        if active:
            bg = C_ACCENT
            edge = (160, 230, 255)
            # subtle pulse: modulate brightness ~8% at ~1.5 Hz so active
            # state-action buttons (IGNITE, ARM) feel "alive" without flashing
            if self.pulse:
                p = 0.5 + 0.5 * math.sin(t_elapsed * 2.0 * math.pi * 1.5)
                bg = tuple(int(c * (0.92 + 0.08 * p)) for c in bg)
        elif self.hover:
            bg = C_HOVER
            edge = C_ACCENT_DIM
        else:
            bg = C_PANEL_HI
            edge = (10, 12, 16)
        pygame.draw.rect(surf, bg, self.rect, border_radius=3)
        pygame.draw.rect(surf, edge, self.rect, 1, border_radius=3)
        fg = (10, 12, 16) if active else (C_TEXT if not self.hover else (235, 240, 248))
        img = _text(font, self.label, fg)
        surf.blit(img, (self.rect.centerx - img.get_width() // 2,
                        self.rect.centery - img.get_height() // 2))


class _Slider:
    """A mouse-draggable value bar for a continuous parameter (blade length/
    diameter/plasma temperature) -- lets the live physics numbers be driven
    by the mouse, not just bracket keys."""

    def __init__(self, rect, lo, hi, get_value, set_value, label, fmt="{:.2f}"):
        self.rect = pygame.Rect(rect)
        self.lo, self.hi = lo, hi
        self.get_value = get_value
        self.set_value = set_value
        self.label = label
        self.fmt = fmt
        self.dragging = False

    def hit(self, pos):
        return self.rect.collidepoint(pos)

    def set_from_x(self, x):
        frac = clamp((x - self.rect.x) / max(1, self.rect.w), 0.0, 1.0)
        self.set_value(self.lo + frac * (self.hi - self.lo))

    def draw(self, surf, font, mouse_pos=None):
        val = self.get_value()
        frac = clamp((val - self.lo) / (self.hi - self.lo), 0.0, 1.0)
        # track with a subtle inner shadow (darker bottom edge)
        pygame.draw.rect(surf, C_PANEL_HI, self.rect, border_radius=3)
        # filled portion with a vertical gradient (brighter at top)
        fw = int(self.rect.w * frac)
        if fw > 2:
            fill_rect = pygame.Rect(self.rect.x, self.rect.y, fw, self.rect.h)
            pygame.draw.rect(surf, C_ACCENT, fill_rect, border_radius=3)
            # top highlight: a 1px brighter line at the top of the fill
            top_hi = pygame.Surface((fw, 2), pygame.SRCALPHA)
            top_hi.fill((255, 255, 255, 40))
            surf.blit(top_hi, (self.rect.x, self.rect.y))
        pygame.draw.rect(surf, (10, 12, 16), self.rect, 1, border_radius=3)
        # draggable knob -- a small raised disc at the current value, so the
        # affordance reads as "grab and slide" instead of a bare bar
        kx = self.rect.x + fw
        ky = self.rect.centery
        kr = self.rect.h // 2 + 2
        knob_hit = pygame.Rect(kx - kr - 2, ky - kr - 2, 2 * (kr + 2), 2 * (kr + 2))
        hovered = bool(mouse_pos and knob_hit.collidepoint(mouse_pos))
        active = hovered or self.dragging
        # glow halo when hovered or dragging (additive, subtle)
        if active:
            glow = pygame.Surface((2 * kr + 12, 2 * kr + 12), pygame.SRCALPHA)
            for r, a in ((kr + 5, 20), (kr + 3, 40)):
                pygame.draw.circle(glow, (*C_ACCENT, a), (kr + 6, kr + 6), r)
            surf.blit(glow, (kx - kr - 6, ky - kr - 6), special_flags=pygame.BLEND_RGBA_ADD)
        knob_col = (230, 245, 255) if active else (190, 220, 245)
        pygame.draw.circle(surf, knob_col, (kx, ky), kr)
        # inner highlight on the knob (top-left, simulates a light source)
        pygame.draw.circle(surf, (255, 255, 255), (kx - 1, ky - 1), max(1, kr - 3), 1)
        pygame.draw.circle(surf, C_ACCENT_DIM, (kx, ky), kr, 1)
        img = _text(font, f"{self.label}: {self.fmt.format(val)}", C_TEXT)
        surf.blit(img, (self.rect.x + 3, self.rect.y - 14))


class App:
    def __init__(self, hilt_spec=None):
        pygame.init()
        pygame.display.set_caption("LS.py -- Lightsaber Engineering Digital Twin")
        self.W, self.H = 1280, 800
        self.screen = pygame.display.set_mode((self.W, self.H), pygame.RESIZABLE)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas,menlo,monospace", 15)
        self.font_sm = pygame.font.SysFont("consolas,menlo,monospace", 12)
        self.font_big = pygame.font.SysFont("consolas,menlo,monospace", 20, bold=True)

        self.hilt_parts, self.hilt_len, self.blade_base_r = build_hilt(hilt_spec)
        # which weight-class model is loaded: 0 = flagship, 1..13 = HILT_CLASSES
        self.hilt_cls = 0
        self.hilt_scale = 1.0
        self._hilt_z0, self._hilt_z1 = _parts_z_bounds(self.hilt_parts)
        self.hilt_span_m = self._hilt_z1 - self._hilt_z0
        if hilt_spec is not None:
            self.hilt_scale = float(hilt_spec.get("scale", 1.0))
            for i, e in enumerate(HILT_CLASSES):
                if class_geometry_spec(e) == hilt_spec:
                    self.hilt_cls = i + 1
                    break
        self.engine_parts, self.engine_len = build_engine_showcase()
        self.binding_parts, self.binding_seg = build_binding_showcase()
        self.buffer_parts, self.buffer_len = build_buffer_showcase()
        self.showcase_parts, self.patch_m = build_microcavity_showcase()
        self.material_idx = 4   # start on mild steel
        self._quit = False      # set by the QUIT button; the run loop breaks on it
        cut_parts, cut_w, _ = build_cut_test(MATERIAL_KEYS[self.material_idx])
        self.blaster_fired = False
        self.blaster_fired_at = None   # timestamp of last fire (for muzzle flash decay)
        blaster_parts, self.blaster_len = build_blaster(fired=False)

        self.renderers = {
            # the hilt is a long thin rod along Z -- orbit around its MIDPOINT
            # and view from a raking near-side angle (az~1.3 rad) so the full
            # length reads as a profile ("sword") view, not end-on down the barrel.
            "hilt": Renderer(self.hilt_parts, home_az=1.30, home_el=0.32,
                              home_dist=self.hilt_span_m * 1.05,
                              scale=self.hilt_span_m,
                              center=(0, 0, (self._hilt_z0 + self._hilt_z1) / 2)),
            # the engine bay is short/fat (len ~ 2x diameter), a normal 3/4 view frames it well
            "engine": Renderer(self.engine_parts, home_az=0.55, home_el=0.25,
                                home_dist=self.engine_len * 1.9, scale=self.engine_len,
                                center=(0, 0, self.engine_len / 2)),
            # the buffer is a long thin waveguide along +Z (light travels +Z):
            # a raking side view reads the whole buffer -> taper -> stop-line ->
            # mirror -> gate sequence in order, with the lattice face toward us
            "buffer": Renderer(self.buffer_parts, home_az=1.42, home_el=0.34,
                                home_dist=self.buffer_len * 0.62, scale=self.buffer_len,
                                center=(0, 0, self.buffer_len * 0.50),
                                home_pan=(-105, 80)),
            # blade cutaway: az~2.3 shows the concentric layers edge-on as a
            # clean cross-section (sheath / slow-light / bound core / lattice)
            "binding": Renderer(self.binding_parts, home_az=2.30, home_el=0.30,
                                 home_dist=self.binding_seg * 2.3, scale=self.binding_seg,
                                 center=(0, 0, 0)),
            # cut bench: front 3/4 view of the block + descending blade
            "cut": Renderer(cut_parts, home_az=0.5, home_el=0.28,
                            home_dist=cut_w * 1.7, scale=cut_w,
                            center=(0, 0.06, 0)),
            # az~2.8 views from the microplate's PATTERNED face (holes + top
            # surface), not from behind through the DBR stack -- the DBR is
            # built extending to -Z, so the naive small-az view looks through
            # its back first and hides the very surface this scene exists to show.
            "showcase": Renderer(self.showcase_parts, home_az=2.80, home_el=0.30,
                                  home_dist=self.patch_m * 2.6, scale=self.patch_m,
                                  center=(0, 0, -0.0015)),
            # the pistol is a long body along +Z with a grip below -- a raking
            # side view (like the hilt) reads the whole profile
            "blaster": Renderer(blaster_parts, home_az=1.30, home_el=0.28,
                                 home_dist=self.blaster_len * 1.9, scale=self.blaster_len,
                                 center=(0, -0.01, self.blaster_len / 2)),
        }
        self.cut_w = cut_w
        self.cut_rep = None
        # live cut-test state (dynamic simulation)
        self.cut_running = False
        self.cut_depth_m = 0.0
        self.cut_elapsed_s = 0.0         # true physical seconds of cutting
        self.cut_done_s = None           # physical time when it broke through
        self.scene = "hilt"
        self._scene_fade = 0.0          # 1.0 = just switched, decays to 0
        self._scene_fade_dur = 0.35     # seconds for the fade to clear

        self.show_labels = True
        self.show_info = False
        self.show_math = False
        self.show_zero = False        # Z: the "how close to zero" derivation (Section 4b-2)
        self.overlay_page = 0         # current page of a multi-page overlay
        self._overlay_pages = 1       # set by _draw_overlay from the last draw
        self.show_blueprint = False
        self.engine_armed = False
        self.engine_armed_since = None
        self.engine_cooldown_until = 0.0
        self.engine_warn = ""

        self.ignited = False
        self.ignite_amt = 0.0
        self.blade_len_m = DIMS["blade_len_m"]
        self.blade_d_mm = DIMS["blade_d_mm"]
        self.plasma_temp_k = PHYS["plasma_temp_K"]
        self.t_elapsed = 0.0

        self.dragging = False
        self.panning = False
        self.mouse_pos = (0, 0)
        self.active_slider = None
        self._rpt_memo = {}

        self._build_controls()

    def _check_thermal_limit(self):
        """Auto-disarm the engine once it has been firing longer than the
        REAL thermally-limited runtime (see full_feasibility_report) --
        not a scripted timer, the actual buffer-capacity/waste-heat number,
        then lock out re-arming for a cooldown period (4x the burst length,
        a stand-in for the buffer bleeding its absorbed heat back down)."""
        if not self.engine_armed or self.engine_armed_since is None:
            return
        rpt = self._feas()
        elapsed = self.t_elapsed - self.engine_armed_since
        if elapsed > rpt["thermal_runtime_s"]:
            self.engine_armed = False
            self.engine_armed_since = None
            self.engine_cooldown_until = self.t_elapsed + rpt["thermal_runtime_s"] * 4.0
            self.engine_warn = "THERMAL LIMIT REACHED -- ENGINE AUTO-DISARMED, COOLING DOWN"

    def _rend(self):
        return self.renderers[self.scene]

    def _render_preview(self, rnd, cache, rect, extra):
        """Half-resolution interaction preview: during camera drags / explode
        transitions the 3D pass renders at 0.5x and is upscaled on the blit.
        Polygon draw calls (~85k/frame on the hilt at full res) and fill cost
        both drop ~4x while motion blur hides the softness; the settled frame
        always re-renders at full quality the moment interaction stops."""
        lw, lh = max(1, rect.w // 2), max(1, rect.h // 2)
        lo = pygame.Surface((lw, lh), pygame.SRCALPHA)
        rnd.pan *= 0.5
        rnd.render(lo, pygame.Rect(0, 0, lw, lh), False, self.font_sm,
                   interactive=False, extra_parts=extra, fast=True)
        rnd.pan /= 0.5
        cache.blit(pygame.transform.smoothscale(lo, (rect.w, rect.h)), rect)

    def _feas(self):
        """Memoised full_feasibility_report for the current blade settings --
        the report is recomputed by several per-frame call sites (HUD, pulse
        strobe, thermal watchdog) and only changes with the three sliders."""
        key = (self.blade_len_m, self.blade_d_mm, self.plasma_temp_k)
        if getattr(self, "_feas_key", None) != key:
            self._feas_rpt = full_feasibility_report(*key)
            self._feas_key = key
        return self._feas_rpt

    def _rpt(self, fn, *args):
        """Memoised physics report for the per-frame HUD panels -- the
        reports are pure functions of fixed constants plus slider settings,
        so caching on the argument tuple keeps the numbers live without
        recomputing them 60x a second."""
        key = (fn, args)
        r = self._rpt_memo.get(key)
        if r is None:
            r = fn(*args)
            self._rpt_memo[key] = r
        return r

    def _set_scene(self, key):
        """Switch scene and trigger a brief fade-in so the change reads as a
        transition instead of a hard cut. Pure visual; no physics effect."""
        if key == self.scene:
            return
        self.scene = key
        self._scene_fade = 1.0

    # ---- hilt model navigation ----------------------------------------------
    def _hilt_class_label(self):
        """Display name of the currently loaded hilt model."""
        if self.hilt_cls == 0:
            return "FLAGSHIP"
        e = HILT_CLASSES[self.hilt_cls - 1]
        return f"CLS {e['cls']:02d} {e['style'].upper()} ({e['cap_lb']:.1f} lb cap)"

    def _model_btn_label(self):
        """Model-name text for the control-panel indicator button."""
        n = len(HILT_CLASSES) + 1
        name = "FLAGSHIP" if self.hilt_cls == 0 else HILT_CLASSES[self.hilt_cls - 1]["style"].upper()
        return f"MODEL {self.hilt_cls:02d}/{n}: {name}"

    def _scene_title(self):
        """Topbar title; the hilt scene names the loaded weight-class model."""
        if self.scene == "hilt":
            if self.hilt_cls:
                e = HILT_CLASSES[self.hilt_cls - 1]
                gspec = class_geometry_spec(e)
                return (f"CLASS {e['cls']} '{e['style'].upper()}' HILT  (real scale: "
                        f"~{self.hilt_span_m*1000:.0f} mm long, {e['cap_lb']:.1f} lb cap, "
                        f"visual scale {gspec.get('scale', 1.0) if gspec else 1.0}x -- TAB cycles models)")
            return (f"'{BLADE_NAME}' HILT  (real scale: ~{self.hilt_span_m*1000:.0f} mm "
                    f"long incl. heat cone, 60-68 mm dia)")
        return SCENE_TITLES[self.scene]

    def _set_hilt_class(self, idx):
        """Load a different hilt model: rebuild the geometry at the class's
        scale with its hardware flags, swap it into the hilt renderer, and
        keep the user's exploded/section state. 0 = flagship, 1..13 = classes."""
        n = len(HILT_CLASSES) + 1
        self.hilt_cls = idx % n
        spec = None if self.hilt_cls == 0 else class_geometry_spec(HILT_CLASSES[self.hilt_cls - 1])
        self.hilt_scale = 1.0 if spec is None else float(spec.get("scale", 1.0))
        self.hilt_parts, self.hilt_len, self.blade_base_r = build_hilt(spec)
        self._hilt_z0, self._hilt_z1 = _parts_z_bounds(self.hilt_parts)
        self.hilt_span_m = self._hilt_z1 - self._hilt_z0
        old = self.renderers["hilt"]
        nr = Renderer(self.hilt_parts, home_az=1.30, home_el=0.32,
                      home_dist=self.hilt_span_m * 1.05, scale=self.hilt_span_m,
                      center=(0, 0, (self._hilt_z0 + self._hilt_z1) / 2))
        nr.exploded, nr.explode_amt = old.exploded, old.explode_amt
        nr.section = old.section
        self.renderers["hilt"] = nr
        if getattr(self, "btn_model", None) is not None:
            self.btn_model.label = self._model_btn_label()
        self._scene_fade = 1.0
        self._set_scene("hilt")

    def _cycle_hilt_class(self, d):
        self._set_hilt_class(self.hilt_cls + d)

    def _cycle_scene(self, d):
        """Step through the 7 engineering views in order (wraps around)."""
        self._set_scene(SCENES[(SCENES.index(self.scene) + d) % len(SCENES)])

    def _view_rect(self):
        return pygame.Rect(0, 34, self.W, max(1, self.H - 34 - 26))

    def _page_overlay(self, attr):
        """Overlay keys open, then page, then close: press once to show page 1,
        again for page 2, and once more (past the last page) to dismiss. Keeps
        long derivations reachable without inventing extra keybindings."""
        if not getattr(self, attr):
            # exclusive: all three overlays share `overlay_page` and the math
            # view is `elif`-gated behind ZERO, so opening one must close the
            # siblings or an invisible overlay silently steals page advances
            for other in ("show_info", "show_math", "show_zero"):
                if other != attr:
                    setattr(self, other, False)
            self.overlay_page = 0
            return True
        if self.overlay_page + 1 < self._overlay_pages:
            self.overlay_page += 1
            return True
        self.overlay_page = 0
        return False

    def _toggle(self, obj, attr):
        setattr(obj, attr, not getattr(obj, attr))

    def _cur_material(self):
        return MATERIAL_KEYS[self.material_idx]

    def _cycle_material(self, delta):
        self.material_idx = (self.material_idx + delta) % len(MATERIAL_KEYS)
        self._reset_cut()   # start a fresh cut on the new material

    def _reset_cut(self):
        self.cut_depth_m = 0.0
        self.cut_elapsed_s = 0.0
        self.cut_done_s = None
        self.cut_running = False

    def _toggle_cut_run(self):
        """SPACE in the CUT scene runs/pauses the live cut; restarts if done."""
        if self.cut_done_s is not None:
            self._reset_cut()
        self.cut_running = not self.cut_running

    def _advance_cut(self, dt):
        """Integrate the ablation depth at the REAL recession rate (accelerated
        by CUT_TIME_ACCEL so a 100+ s cut is watchable). Stops at breakthrough."""
        if not self.cut_running:
            return
        rep = cutting_report(self._cur_material(), self.plasma_temp_k, self.blade_d_mm,
                             thickness_mm=CUT_BLOCK_H * 1000)
        if not rep["can_cut"]:
            return  # uncuttable: clock does not advance, kerf stays at 0
        step = dt * CUT_TIME_ACCEL
        self.cut_elapsed_s += step
        self.cut_depth_m = min(CUT_BLOCK_H, self.cut_depth_m + rep["recession_mm_s"] * MM * step)
        if self.cut_depth_m >= CUT_BLOCK_H and self.cut_done_s is None:
            self.cut_done_s = self.cut_elapsed_s
            self.cut_running = False

    def _rebuild_cut(self):
        """Rebuild the cut-test geometry at the current accumulated cut depth
        and swap it into its renderer, preserving the user's camera."""
        parts, w, rep = build_cut_test(self._cur_material(), self.plasma_temp_k,
                                        self.blade_d_mm, self.blade_len_m,
                                        cut_depth_m=self.cut_depth_m)
        rc = self.renderers["cut"]
        rc.parts = parts
        self.cut_w = w
        # the blade is drawn at its TRUE full length, so the bench's vertical
        # span changes with the blade-length slider -- refit the framing to
        # the real geometry (proportional dist keeps the user's zoom level,
        # home/reset reframes correctly, zoom clamps follow the new span).
        top = CUT_BLOCK_H + self.blade_len_m
        span = max(w, top)
        old = getattr(self, "_cut_span", None)
        if old != span:
            if old:
                rc.dist *= span / old
            else:
                rc.dist = span * 1.12
            az, el, _ = rc._home
            rc._home = (az, el, span * 1.12)
            rc.scale = span
            rc.center = np.array([0.0, top * 0.45, 0.0])
            self._cut_span = span
        return rep

    def _fire_blaster(self):
        """Toggle the photon bolt leaving the muzzle (rebuild the pistol with/
        without the bolt), preserving the camera."""
        self.blaster_fired = not self.blaster_fired
        if self.blaster_fired:
            self.blaster_fired_at = self.t_elapsed
        parts, _ = build_blaster(fired=self.blaster_fired)
        self.renderers["blaster"].parts = parts

    def _toggle_engine_armed(self):
        if self.engine_armed:
            self.engine_armed = False
            self.engine_armed_since = None
            return
        if self.t_elapsed < self.engine_cooldown_until:
            return  # still cooling down from the last thermal-limited burst
        self.engine_armed = True
        self.engine_armed_since = self.t_elapsed
        self.engine_warn = ""

    def _build_controls(self):
        """Mouse-operable control panel, left side: scene buttons, view
        toggles, blade sliders, and action buttons -- everything the keyboard
        shortcuts do, also clickable/draggable, matching how Main.py/
        GmansRunV1.17.py mirror every key with an on-screen control."""
        x0, w, bh, gap = 10, 190, 20, 5
        y = 40
        self.buttons = []
        self.sliders = []

        scenes = (("HILT", "hilt"), ("ENGINE", "engine"), ("BUFFER", "buffer"),
                  ("BIND", "binding"), ("CUT", "cut"), ("MICRO", "showcase"),
                  ("BLAST", "blaster"))
        bw = (w - gap * 2) // 3
        n_scene_rows = (len(scenes) + 2) // 3
        for i, (label, key) in enumerate(scenes):
            row, col = divmod(i, 3)
            self.buttons.append(_Button((x0 + col * (bw + gap), y + row * (bh + gap), bw, bh), label,
                                         (lambda k=key: self._set_scene(k)),
                                         (lambda k=key: self.scene == k)))
        y += n_scene_rows * (bh + gap) + 6

        # scene cycling: step through the 7 engineering views in order (the
        # PgUp/PgDn keys do the same) -- the direct 1-7 buttons stay fastest
        bw2 = (w - gap) // 2
        self.buttons.append(_Button((x0, y, bw2, bh), "< VIEW",
                                     lambda: self._cycle_scene(-1), None))
        self.buttons.append(_Button((x0 + bw2 + gap, y, bw2, bh), "VIEW >",
                                     lambda: self._cycle_scene(+1), None))
        y += bh + gap + 2

        # hilt-model navigation: the flagship + all 13 weight classes share the
        # HILT scene -- cycle with these buttons (or TAB / Shift-TAB); the wide
        # button shows the loaded model and jumps to the hilt view
        self.buttons.append(_Button((x0, y, bw2, bh), "< MODEL",
                                     lambda: self._cycle_hilt_class(-1), None))
        self.buttons.append(_Button((x0 + bw2 + gap, y, bw2, bh), "MODEL >",
                                     lambda: self._cycle_hilt_class(+1), None))
        y += bh + gap
        self.btn_model = _Button((x0, y, w, bh), "MODEL", lambda: self._set_scene("hilt"),
                                 lambda: self.scene == "hilt")
        self.buttons.append(self.btn_model)
        self.btn_model.label = self._model_btn_label()
        y += bh + gap + 6

        toggles = [
            ("EXPLODE", lambda: self._toggle(self._rend(), "exploded"), lambda: self._rend().exploded),
            ("SECTION", lambda: self._toggle(self._rend(), "section"), lambda: self._rend().section),
            ("LABELS", lambda: self._toggle(self, "show_labels"), lambda: self.show_labels),
            ("BLUEPRINT", lambda: self._toggle(self, "show_blueprint"), lambda: self.show_blueprint),
            ("RESET VIEW", lambda: self._rend().reset_view(), None),
            # mouse-wheel zoom mirrored as buttons (the panel mirrors every key)
            ("ZOOM +", lambda: self._rend().zoom_at(0.86), None),
            ("ZOOM -", lambda: self._rend().zoom_at(1.16), None),
        ]
        for i, (label, cb, active) in enumerate(toggles):
            row, col = divmod(i, 2)
            self.buttons.append(_Button((x0 + col * (bw2 + gap), y + row * (bh + gap), bw2, bh),
                                         label, cb, active))
        y += ((len(toggles) + 1) // 2) * (bh + gap) + 6

        self.buttons.append(_Button((x0, y, w, bh + 4), "IGNITE BLADE",
                                     lambda: self._toggle(self, "ignited"), lambda: self.ignited,
                                     pulse=True))
        y += bh + 4 + gap
        self.buttons.append(_Button((x0, y, w, bh + 4), "ARM ENGINE",
                                     self._toggle_engine_armed, lambda: self.engine_armed,
                                     pulse=True))
        y += bh + 4 + gap
        # blaster action: fires/retracts the photon bolt and takes you to the
        # pistol view so the shot is actually visible (SPACE does this in-scene)
        self.buttons.append(_Button((x0, y, w, bh + 4), "FIRE BOLT",
                                     lambda: (self._set_scene("blaster"), self._fire_blaster()),
                                     lambda: self.blaster_fired, pulse=True))
        y += bh + 4 + gap
        # material cycler + live-cut controls (drive the CUT scene)
        self.buttons.append(_Button((x0, y, bw2, bh), "< MATERIAL",
                                     lambda: self._cycle_material(-1), None))
        self.buttons.append(_Button((x0 + bw2 + gap, y, bw2, bh), "MATERIAL >",
                                     lambda: self._cycle_material(+1), None))
        y += bh + gap
        self.buttons.append(_Button((x0, y, bw2, bh), "RUN CUT",
                                     self._toggle_cut_run, lambda: self.cut_running))
        self.buttons.append(_Button((x0 + bw2 + gap, y, bw2, bh), "RESET CUT",
                                     self._reset_cut, None))
        y += bh + 16

        self.sliders.append(_Slider((x0, y, w, 14), 0.5, 1.0,
                                     lambda: self.blade_len_m, lambda v: setattr(self, "blade_len_m", v),
                                     "LENGTH m", "{:.2f}"))
        y += 26
        self.sliders.append(_Slider((x0, y, w, 14), 20.0, 50.0,
                                     lambda: self.blade_d_mm, lambda v: setattr(self, "blade_d_mm", v),
                                     "DIA mm", "{:.0f}"))
        y += 26
        self.sliders.append(_Slider((x0, y, w, 14), 5000.0, 10000.0,
                                     lambda: self.plasma_temp_k, lambda v: setattr(self, "plasma_temp_k", v),
                                     "TEMP K", "{:.0f}"))
        y += 26 + 8

        # overlay pages (I/M/Z) + file export + exit -- the last keyboard-only
        # corners of the interface, now mouse-reachable like everything else
        bw3 = (w - gap * 2) // 3
        for i, (label, attr) in enumerate((("INFO", "show_info"), ("MATH", "show_math"),
                                          ("ZERO", "show_zero"))):
            self.buttons.append(_Button((x0 + i * (bw3 + gap), y, bw3, bh), label,
                                         (lambda a=attr: self._toggle(self, a)),
                                         (lambda a=attr: getattr(self, a))))
        y += bh + gap
        self.buttons.append(_Button((x0, y, bw2, bh), "EXPORT OBJ",
                                     lambda: export_obj_all(self.hilt_parts, self.engine_parts,
                                                             self.showcase_parts,
                                                             self.buffer_parts), None))
        self.buttons.append(_Button((x0 + bw2 + gap, y, bw2, bh), "QUIT",
                                     lambda: setattr(self, "_quit", True), None))

    def run(self):
        while True:
            dt = self.clock.tick(60) / 1000.0
            if not self._events() or self._quit:
                break
            self._rend().tick(dt)
            target = 1.0 if self.ignited else 0.0
            self.ignite_amt += (target - self.ignite_amt) * min(1.0, dt * 2.2)
            # decay the scene-change fade
            if self._scene_fade > 0.0:
                self._scene_fade = max(0.0, self._scene_fade - dt / self._scene_fade_dur)
            self.t_elapsed += dt
            self._check_thermal_limit()
            if self.scene == "cut":
                self._advance_cut(dt)
            self._draw()
            pygame.display.flip()
        pygame.quit()

    # ---- input --------------------------------------------------------
    def _events(self):
        rect = self._view_rect()
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return False
            elif e.type == pygame.VIDEORESIZE:
                # floor the size: SDL refuses degenerate surfaces and the
                # whole layout collapses below ~48px anyway
                self.W, self.H = max(48, e.w), max(48, e.h)
                self.screen = pygame.display.set_mode((self.W, self.H), pygame.RESIZABLE)
                self._bg_surface = None   # force backdrop rebuild at new size
            elif e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_ESCAPE, pygame.K_q):
                    return False
                elif e.key == pygame.K_1:
                    self._set_scene("hilt")
                elif e.key == pygame.K_2:
                    self._set_scene("engine")
                elif e.key == pygame.K_3:
                    self._set_scene("buffer")
                elif e.key == pygame.K_4:
                    self._set_scene("binding")
                elif e.key == pygame.K_5:
                    self._set_scene("cut")
                elif e.key == pygame.K_6:
                    self._set_scene("showcase")
                elif e.key == pygame.K_7:
                    self._set_scene("blaster")
                elif e.key == pygame.K_COMMA:
                    self._cycle_material(-1)
                elif e.key == pygame.K_PERIOD:
                    self._cycle_material(+1)
                elif e.key == pygame.K_p:
                    self.show_blueprint = not self.show_blueprint
                elif e.key == pygame.K_e:
                    self._rend().exploded = not self._rend().exploded
                elif e.key == pygame.K_x:
                    self._rend().section = not self._rend().section
                elif e.key == pygame.K_l:
                    self.show_labels = not self.show_labels
                elif e.key == pygame.K_r:
                    self._rend().reset_view()
                elif e.key in (pygame.K_SPACE, pygame.K_b):
                    # context-sensitive: run/pause the live cut in the CUT scene,
                    # FIRE the bolt in the BLASTER scene, else ignite the blade
                    if self.scene == "cut":
                        self._toggle_cut_run()
                    elif self.scene == "blaster":
                        self._fire_blaster()
                    else:
                        self.ignited = not self.ignited
                elif e.key == pygame.K_UP:
                    self.blade_len_m = min(1.0, self.blade_len_m + 0.05)
                elif e.key == pygame.K_DOWN:
                    self.blade_len_m = max(0.5, self.blade_len_m - 0.05)
                elif e.key == pygame.K_RIGHT:
                    self.blade_d_mm = min(50.0, self.blade_d_mm + 2.0)
                elif e.key == pygame.K_LEFT:
                    self.blade_d_mm = max(20.0, self.blade_d_mm - 2.0)
                elif e.key == pygame.K_RIGHTBRACKET:
                    self.plasma_temp_k = min(10000.0, self.plasma_temp_k + 250.0)
                elif e.key == pygame.K_LEFTBRACKET:
                    self.plasma_temp_k = max(5000.0, self.plasma_temp_k - 250.0)
                elif e.key == pygame.K_f:
                    self._toggle_engine_armed()
                elif e.key == pygame.K_i:
                    self.show_info = self._page_overlay("show_info")
                elif e.key == pygame.K_m:
                    self.show_math = self._page_overlay("show_math")
                elif e.key == pygame.K_z:
                    self.show_zero = self._page_overlay("show_zero")
                elif e.key in (pygame.K_TAB, getattr(pygame, "K_BACKTAB", -1)):
                    # Shift-TAB steps backward; pygame 2 delivers it as
                    # K_TAB+KMOD_SHIFT (pygame 1.x used the legacy K_BACKTAB)
                    self._cycle_hilt_class(-1 if getattr(e, "mod", 0) & pygame.KMOD_SHIFT else +1)
                elif e.key == pygame.K_PAGEUP:
                    self._cycle_scene(-1)
                elif e.key == pygame.K_PAGEDOWN:
                    self._cycle_scene(+1)
                elif e.key == pygame.K_o:
                    export_obj_all(self.hilt_parts, self.engine_parts, self.showcase_parts,
                                   self.buffer_parts)
            elif e.type == pygame.MOUSEBUTTONDOWN:
                if e.button == 1:
                    hit_control = False
                    for b in self.buttons:
                        if b.hit(e.pos):
                            b.on_click()
                            hit_control = True
                            break
                    if not hit_control:
                        for s in self.sliders:
                            if s.hit(e.pos):
                                self.active_slider = s
                                s.dragging = True
                                s.set_from_x(e.pos[0])
                                hit_control = True
                                break
                    if not hit_control:
                        self.dragging = True
                elif e.button in (2, 3):
                    self.panning = True
                elif e.button in (4, 5):
                    factor = 0.86 if e.button == 4 else 1.16
                    self._rend().zoom_at(factor, e.pos, rect)
            elif e.type == pygame.MOUSEBUTTONUP:
                self.dragging = self.panning = False
                if self.active_slider is not None:
                    self.active_slider.dragging = False
                self.active_slider = None
            elif e.type == pygame.MOUSEMOTION:
                self.mouse_pos = e.pos
                dx, dy = e.rel
                fine = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)
                if self.active_slider is not None:
                    self.active_slider.set_from_x(e.pos[0])
                elif self.dragging:
                    self._rend().orbit(dx, dy, fine=fine)
                elif self.panning:
                    self._rend().pan_by(dx, dy, fine=fine)
            elif e.type == pygame.MOUSEWHEEL:
                factor = 0.86 ** e.y if e.y > 0 else 1.16 ** (-e.y)
                self._rend().zoom_at(factor, pygame.mouse.get_pos(), rect)
        return True

    # ---- drawing --------------------------------------------------------
    def _rebuild_background(self):
        """Cache the backdrop: a smooth 1px vertical gradient + a faint
        engineering grid + a soft radial vignette. Rebuilt only on resize so
        the per-frame cost is a single blit instead of redrawing bands."""
        bg = pygame.Surface((self.W, self.H))
        for y in range(self.H):
            t = y / max(1, self.H - 1)
            pygame.draw.line(bg, _mix(BG_TOP, BG_BOT, t), (0, y), (self.W, y))
        # faint grid (40px) -- a quiet cue that this is an engineering viewport,
        # not a game backdrop; kept very dim so it never competes with the model
        grid = pygame.Surface((self.W, self.H), pygame.SRCALPHA)
        for gx in range(0, self.W, 40):
            pygame.draw.line(grid, (*C_GRID_FAINT, 16), (gx, 0), (gx, self.H), 1)
        for gy in range(0, self.H, 40):
            pygame.draw.line(grid, (*C_GRID_FAINT, 16), (0, gy), (self.W, gy), 1)
        bg.blit(grid, (0, 0))
        # radial vignette: darken the corners so the eye is drawn to the centred model
        vig = pygame.Surface((self.W, self.H), pygame.SRCALPHA)
        cx, cy = self.W / 2.0, self.H / 2.0
        rmax = math.hypot(cx, cy)
        # cheap radial fill via concentric rings (only ~24 steps -- light enough once)
        for i in range(24, 0, -1):
            f = i / 24.0
            a = int(70 * (f ** 2.2))
            pygame.draw.circle(vig, (0, 0, 0, a), (int(cx), int(cy)), int(rmax * f), 0)
        bg.blit(vig, (0, 0))
        self._bg_surface = bg

    def _draw(self):
        surf = self.screen
        if getattr(self, "_bg_surface", None) is None or self._bg_surface.get_size() != (self.W, self.H):
            self._rebuild_background()
        surf.blit(self._bg_surface, (0, 0))

        rect = self._view_rect()
        # the CUT scene depends on live material/temp/blade settings -- rebuild
        # its geometry only when one of those inputs actually changes.
        if self.scene == "cut":
            ck = (self.material_idx, self.plasma_temp_k, self.blade_d_mm,
                  self.blade_len_m, self.cut_depth_m)
            if ck != getattr(self, "_cut_geom_key", None):
                self.cut_rep = self._rebuild_cut()
                self._cut_geom_key = ck
        else:
            self.cut_rep = None

        rnd = self._rend()
        pulse_mult = 1.0
        eff_len = (self.blade_len_m * self.ignite_amt
                   if self.scene == "hilt" and self.ignite_amt > 0.005 else 0.0)
        if eff_len > 0 and self.engine_armed:
            # tie the render directly to the real physics: the engine's
            # cavity-dump repetition rate (see full_feasibility_report)
            # drives a visible strobe whenever it sits below the human
            # flicker-fusion threshold (~50 Hz) -- not a cosmetic effect,
            # the actual honest consequence of the numbers in the M overlay.
            rep_rate = self._feas()["rep_rate_hz"]
            phase = (self.t_elapsed * rep_rate) % 1.0
            pulse_mult = 1.0 if phase < 0.5 else 0.35

        # render cache: the 3D pass is the app's heaviest cost (tens of
        # thousands of faces). It only needs redoing when the camera, the
        # view state, or the dynamic geometry actually changes -- otherwise
        # the cached frame is re-blitted at display rate.
        # During camera drags / explode transitions the renderer runs in
        # 'fast' preview mode (sub-pixel faces and small-face seams dropped)
        # so motion stays fluid; the flag is part of the key so the settled
        # full-quality frame is always rendered once interaction ends.
        busy = bool(self.dragging or self.panning or self.active_slider is not None
                    or abs(rnd.explode_amt - (1.0 if rnd.exploded else 0.0)) > 0.002)
        vp_mouse = self.mouse_pos
        if not busy:
            # O(#parts) hover update against the last render's screen discs --
            # a boundary crossing flips rnd.hovered (which IS in the cache key)
            # so it still triggers one redraw, but a plain mousemove no longer
            # re-renders 42k faces just to test a hit circle
            rnd.update_hover(vp_mouse)
        cache_key = (self.scene, rnd.az, rnd.el, rnd.dist, busy,
                     round(float(rnd.center[0]), 5), round(float(rnd.center[1]), 5),
                     round(float(rnd.center[2]), 5), rnd.scale,
                     float(rnd.pan[0]), float(rnd.pan[1]),
                     round(rnd.explode_amt, 4), rnd.section, rnd.hovered,
                     rnd.selected, self.show_labels, eff_len > 0,
                     rect.x, rect.y, rect.w, rect.h, self.W, self.H,
                     self.plasma_temp_k)
        if eff_len > 0:
            cache_key += ("blade", round(self.ignite_amt, 3), self.blade_len_m,
                          self.blade_d_mm, pulse_mult)
        if self.scene == "cut":
            cache_key += ("cut", round(self.cut_depth_m, 6), self.material_idx,
                          self.cut_running, self.blade_len_m, self.blade_d_mm)
        if self.scene == "blaster":
            cache_key += ("fired", self.blaster_fired)
        if (cache_key != getattr(self, "_render_key", None)
                or getattr(self, "_scene_cache", None) is None
                or self._scene_cache.get_size() != (self.W, self.H)):
            cache = pygame.Surface((self.W, self.H), pygame.SRCALPHA)
            extra = []
            if eff_len > 0:
                blade_part = build_blade_mesh(eff_len, self.blade_d_mm * MM,
                                              self.plasma_temp_k,
                                              z_front=-0.004 * self.hilt_scale)
                if self.engine_armed:
                    dimmed = [Mesh(m.verts, m.faces, _mix((0, 0, 0), m.color, pulse_mult), m.name)
                              for m in blade_part.meshes]
                    blade_part = Part(blade_part.key, blade_part.name, dimmed, blade_part.specs,
                                      blade_part.order, blade_part.explode)
                extra = [blade_part]
                # the ignited blade extends well beyond the hilt's own framing --
                # temporarily pull the camera back (and recenter) so it stays
                # in view, then restore the user's zoom/pan state afterward.
                orig_dist, orig_center = rnd.dist, rnd.center.copy()
                rnd.dist, rnd.center = self._blade_cam(rnd, eff_len)
                if busy:
                    self._render_preview(rnd, cache, rect, extra)
                else:
                    rnd.render(cache, rect, self.show_labels, self.font_sm,
                               mouse_pos=vp_mouse, interactive=True,
                               extra_parts=extra, fast=False)
                rnd.dist, rnd.center = orig_dist, orig_center
            else:
                if busy:
                    self._render_preview(rnd, cache, rect, extra)
                else:
                    rnd.render(cache, rect, self.show_labels, self.font_sm,
                               mouse_pos=vp_mouse, interactive=True,
                               extra_parts=extra, fast=False)
            self._scene_cache = cache
            self._render_key = cache_key
        if eff_len > 0:
            self._draw_blade_glow(rect, eff_len, pulse_mult)
        surf.blit(self._scene_cache, (0, 0))

        # blaster muzzle flash: a brief radial bloom at the muzzle when the
        # bolt is away -- decays over ~0.4s so the fire event reads as an event
        if self.scene == "blaster" and self.blaster_fired:
            self._draw_blaster_flash(rect)

        # cut-scene kerf glow: a soft bloom at the cut front that pulses gently
        # while the cut is running, giving visual feedback that the simulation
        # is active (the kerf geometry itself is already rebuilt each frame)
        if self.scene == "cut" and self.cut_depth_m > 1e-4:
            self._draw_kerf_glow(rect)

        if self.show_blueprint:
            self._draw_blueprint(rect)

        self._draw_topbar()
        if self.scene == "hilt" and not self.show_blueprint:
            self._draw_model_chip()
        # in blueprint mode the drawing (title block + BOM) replaces the
        # live HUD panel so the schematic reads clean
        if not self.show_blueprint:
            if self.scene == "buffer":
                self._draw_buffer_panel()
            elif self.scene == "binding":
                self._draw_binding_panel()
            elif self.scene == "cut":
                self._draw_cut_panel()
            elif self.scene == "blaster":
                self._draw_blaster_panel()
            else:
                self._draw_physics_panel()
        self._draw_controls_panel()
        self._draw_hover_card()
        self._draw_controls_bar()
        if self.show_info:
            self._draw_overlay("REAL-SCIENCE ASSESSMENT  (press I to close)", INFO_TEXT)
        if self.show_zero:
            self._draw_zero_overlay()
        elif self.show_math:
            self._draw_math_overlay()
        # scene-change fade: a brief darkening veil that lifts as the new scene
        # settles -- reads as a transition instead of a hard cut. Drawn last so
        # it sits over the model but under nothing else.
        if self._scene_fade > 0.001:
            veil = pygame.Surface((self.W, self.H), pygame.SRCALPHA)
            veil.fill((0, 0, 0, int(140 * self._scene_fade)))
            self.screen.blit(veil, (0, 0))

    def _draw_model_chip(self):
        """Small chip naming the loaded hilt model -- the at-a-glance 'which
        model am I looking at' indicator; also advertises the cycle shortcut so
        model navigation is discoverable. Sits bottom-centre above the keycap
        bar: the top edge is claimed by the physics panel on the right and the
        control panel on the left, so it lives where nothing else draws."""
        n = len(HILT_CLASSES) + 1
        label = self._hilt_class_label()
        txt = f"{label}  --  TAB / Shift-TAB or MODEL buttons cycle {n} hilt models"
        img = _text(self.font_sm, txt, C_TEXT)
        w = img.get_width() + 20
        x = self.W // 2 - w // 2
        # shrink to the bare model name if the full hint would push over the
        # left control panel or past the right edge of the window
        if x < 212 or x + w > self.W - 10:
            img = _text(self.font_sm, label, C_TEXT)
            w = img.get_width() + 20
            x = max(212, min(self.W - w - 10, self.W // 2 - w // 2))
        y = self.H - 26 - img.get_height() - 16
        _panel(self.screen, x, y, w, img.get_height() + 10, alpha=205, shadow=False)
        self.screen.blit(img, (x + 10, y + 5))

    def _blade_cam(self, rnd, eff_len):
        """The (dist, center) the ignited blade is rendered through -- pulled
        back and recentered so the whole span stays framed. Anything that
        draws blade-aligned overlays (glow) must reuse this transform. Uses
        the measured z-bounds (cone protrusion included), not the body-only
        hilt_len."""
        zf = -0.004 * self.hilt_scale            # blade standoff (matches mesh)
        span = (self._hilt_z1 - zf) + eff_len    # rear of hilt .. blade tip
        mid = (self._hilt_z1 + zf - eff_len) / 2.0
        return (rnd.dist * (span / self.hilt_span_m), np.array([0.0, 0.0, mid]))

    def _draw_blade_glow(self, rect, eff_len, pulse_mult=1.0):
        rnd = self._rend()
        # the blade is rendered through the pulled-back ignition camera --
        # project the glow through the SAME transform or the shaft lands
        # thousands of px off the blade.
        orig_dist, orig_center = rnd.dist, rnd.center.copy()
        rnd.dist, rnd.center = self._blade_cam(rnd, eff_len)
        zf = -0.004 * self.hilt_scale   # same standoff build_blade_mesh uses
        p0 = rnd.project((0, 0, zf), rect)
        p1 = rnd.project((0, 0, zf - eff_len), rect)
        rnd.dist, rnd.center = orig_dist, orig_center
        if p0 is None or p1 is None:
            return
        color = blackbody_rgb(self.plasma_temp_k)
        overlay = pygame.Surface((self.W, self.H), pygame.SRCALPHA)
        # blade shaft glow -- layered translucent lines that bloom outward
        for rad, a in ((26, 26), (18, 40), (11, 70), (6, 120)):
            pygame.draw.line(overlay, (*color, int(a * pulse_mult)), p0[:2], p1[:2], rad)
        # emitter flare: a bright radial bloom at the hilt aperture where the
        # blade emerges -- the natural hot spot of a real plasma channel, and a
        # visual cue that the blade originates FROM the hilt (not floating)
        fx, fy = int(p0[0]), int(p0[1])
        for rad, a in ((34, 18), (22, 36), (14, 70), (8, 130), (4, 200)):
            pygame.draw.circle(overlay, (*color, int(a * pulse_mult)), (fx, fy), rad)
        # a tiny white-hot core at the very tip of the emitter
        pygame.draw.circle(overlay, (255, 255, 255, int(220 * pulse_mult)), (fx, fy), 2)
        self.screen.blit(overlay, (0, 0), special_flags=pygame.BLEND_RGBA_ADD)

    def _draw_kerf_glow(self, rect):
        """Soft bloom at the cut front (kerf floor) that pulses gently while
        the cut is running -- visual feedback that the simulation is active.
        The kerf geometry itself is already rebuilt each frame by _rebuild_cut."""
        kerf_y = CUT_BLOCK_H - self.cut_depth_m
        # project the kerf floor centre (x=0, y=kerf_y, z=0) to screen
        p = self._rend().project((0, kerf_y, 0), rect)
        if p is None:
            return
        kx, ky = int(p[0]), int(p[1])
        color = blackbody_rgb(self.plasma_temp_k)
        # pulse only while actively cutting; steady glow when paused/done
        if self.cut_running and self.cut_done_s is None:
            pulse = 0.75 + 0.25 * math.sin(self.t_elapsed * 2.0 * math.pi * 2.0)
        else:
            pulse = 0.6
        overlay = pygame.Surface((self.W, self.H), pygame.SRCALPHA)
        for rad, a in ((22, 20), (15, 40), (10, 70), (6, 110)):
            pygame.draw.circle(overlay, (*color, int(a * pulse)), (kx, ky), rad)
        self.screen.blit(overlay, (0, 0), special_flags=pygame.BLEND_RGBA_ADD)

    def _draw_blaster_flash(self, rect):
        """Radial muzzle bloom that decays over ~0.4s after firing -- a visual
        cue for the fire event. Pure graphics; the bolt itself is geometry."""
        fired_at = getattr(self, "blaster_fired_at", None)
        if fired_at is None:
            return
        age = self.t_elapsed - fired_at
        if age > 0.4:
            return
        # decay envelope: bright at t=0, gone by t=0.4s
        decay = max(0.0, 1.0 - age / 0.4)
        # muzzle sits at the front of the blaster (z=0 in model space)
        p = self._rend().project((0, 0, 0.0), rect)
        if p is None:
            return
        mx, my = int(p[0]), int(p[1])
        flash_col = C_BL_BOLT   # blue-white, matching the bolt
        overlay = pygame.Surface((self.W, self.H), pygame.SRCALPHA)
        for rad, a in ((40, 20), (28, 40), (18, 80), (10, 140), (5, 210)):
            pygame.draw.circle(overlay, (*flash_col, int(a * decay)), (mx, my), rad)
        # white-hot core
        pygame.draw.circle(overlay, (255, 255, 255, int(230 * decay)), (mx, my), 3)
        self.screen.blit(overlay, (0, 0), special_flags=pygame.BLEND_RGBA_ADD)

    def _draw_topbar(self):
        _panel(self.screen, 0, 0, self.W, 30, alpha=225, shadow=False)
        # a thin scene-accent stripe along the bottom of the topbar -- a subtle
        # 2px coloured line that identifies the current scene at a glance
        sac = SCENE_ACCENT.get(self.scene, C_ACCENT)
        pygame.draw.rect(self.screen, sac, (0, 28, self.W, 2))
        # a small status dot before the title -- a quick visual anchor for the
        # engine state (green=laser-only, amber=armed, red=cooldown) that echoes
        # the right-hand text label without replacing it
        if self.t_elapsed < self.engine_cooldown_until:
            dot_col = C_BAD
        elif self.engine_armed:
            dot_col = C_WARN
        else:
            dot_col = C_GOOD
        pygame.draw.circle(self.screen, dot_col, (16, 15), 5)
        pygame.draw.circle(self.screen, (10, 12, 16), (16, 15), 5, 1)
        # scene number chip (e.g. "3/7") so the user knows which scene they're
        # on and how many remain -- mirrors the keycap-chip style
        scene_idx = SCENES.index(self.scene) + 1
        chip_txt = _text(self.font_sm, f"{scene_idx}/{len(SCENES)}", sac)
        cw, ch = chip_txt.get_width() + 10, chip_txt.get_height() + 4
        cxp, cyp = 28, 8
        pygame.draw.rect(self.screen, C_KEYCAP, (cxp, cyp, cw, ch), border_radius=3)
        pygame.draw.rect(self.screen, sac, (cxp, cyp, cw, ch), 1, border_radius=3)
        self.screen.blit(chip_txt, (cxp + 5, cyp + 2))
        if self.t_elapsed < self.engine_cooldown_until:
            remain = self.engine_cooldown_until - self.t_elapsed
            cfg = f"{self.engine_warn} ({remain:.1f}s cooldown)"
            cfg_color = C_BAD
        else:
            cfg = "ENGINE ARMED (pulsed seed flash)" if self.engine_armed else "LASER ONLY (baseline)"
            cfg_color = C_WARN if self.engine_armed else C_GOOD
        img2 = _text(self.font, f"engine: {cfg}", cfg_color)
        # clamp the title so it never collides with the right-side engine
        # status -- class names + real-scale notes can run long at narrow widths
        title = f"LS.py  |  {self._scene_title()}"
        img = _text(self.font, title, C_TEXT)
        title_x = cxp + cw + 8
        max_tw = (self.W - img2.get_width() - 12) - title_x - 8
        if max_tw >= 40 and img.get_width() > max_tw:
            keep = max(0, int(len(title) * max_tw / max(1, img.get_width())) - 2)
            while keep > 0 and len(title) > keep + 1 and \
                    self.font.size(title[:keep].rstrip() + "...")[0] > max_tw:
                keep -= 1
            img = _text(self.font, title[:keep].rstrip() + ("..." if keep else ""),
                        C_TEXT)
        if max_tw >= 40:
            self.screen.blit(img, (title_x, 6))
        self.screen.blit(img2, (self.W - img2.get_width() - 12, 6))

    def _draw_controls_bar(self):
        y = self.H - 26
        _panel(self.screen, 0, y, self.W, 26, alpha=225)
        # render the hint as keycap chips + plain descriptions so the actual
        # keys pop out from the prose -- easier to scan than a flat string
        chips = [("1-7", "scene"), ("PGUP/DN", "view"), ("drag", "orbit"), ("wheel", "zoom"),
                 ("R-M", "pan"), ("E", "explode"), ("X", "section"), ("L", "labels"),
                 ("P", "blueprint"), ("Z", "zero"), ("SPACE", "ignite/run-cut"),
                 ("F", "arm"), ("TAB", "model"), ("UP/DN", "len"), ("L/R", "dia"), ("[ ]", "temp"),
                 (",/.", "material"), ("I", "info"), ("M", "math"), ("O", "export"),
                 ("ESC", "quit")]
        x = 10
        cy = y + 13
        for key, desc in chips:
            kimg = _text(self.font_sm, key, C_TEXT)
            kw = kimg.get_width() + 8
            kh = kimg.get_height() + 2
            dimg = _text(self.font_sm, desc, C_TEXT_DIM)
            # stop before a chip would run past the window edge -- a half-drawn
            # hint offscreen is worse than simply omitting the rest
            if x + kw + 3 + dimg.get_width() > self.W - 8:
                break
            kx = x
            ky = cy - kh // 2
            pygame.draw.rect(self.screen, C_KEYCAP, (kx, ky, kw, kh), border_radius=2)
            pygame.draw.rect(self.screen, C_KEYCAP_EDGE, (kx, ky, kw, kh), 1, border_radius=2)
            self.screen.blit(kimg, (kx + 4, ky))
            x += kw + 3
            self.screen.blit(dimg, (x, ky))
            x += dimg.get_width() + 10

    def _draw_physics_panel(self):
        rpt = self._feas()
        eng = self._rpt(engineered_saber_report)
        w = min(480, self.W - 20)
        x = self.W - w - 10
        y = 40
        lines = []
        if self.scene == "hilt":
            lines += [("HILT MODEL", None),
                      (f" {self._hilt_class_label()}", C_TEXT),
                      (f" true span {self.hilt_span_m*1000:.0f} mm, "
                       f"aperture {self.blade_base_r*2000:.1f} mm, "
                       f"scale {self.hilt_scale:.2f}x", C_TEXT),
                      (f" TAB / Shift-TAB or MODEL buttons cycle all {len(HILT_CLASSES)+1} builds",
                       C_TEXT_DIM)]
        lines += [
            ("LASER", None),
            (f" {PHYS['wavelength_nm']:.0f} nm, E_photon={rpt['e_photon_j']*1e19:.2f}e-19 J", C_TEXT_DIM),
            (f" focus peak I={rpt['i_focus_peak']:.2e} W/m2  "
             f"({'below' if rpt['focus_below_threshold'] else 'ABOVE'} ns-air threshold, "
             f"{rpt['focus_ratio_to_threshold']:.2e}x)",
             C_WARN if rpt["focus_below_threshold"] else C_GOOD),
            ("PLASMA COLUMN (full blade aperture)", None),
            (f" I={rpt['i_column']:.2e} W/m2 vs {rpt['air_breakdown_lo_w_m2']:.0e}-"
             f"{rpt['air_breakdown_hi_w_m2']:.0e} W/m2 ns-air band", C_TEXT_DIM),
            (f" -> {rpt['column_ratio_to_threshold']:.2e}x threshold "
             f"({'CANNOT sustain column' if rpt['column_below_threshold'] else 'plausible'})",
             C_BAD if rpt["column_below_threshold"] else C_GOOD),
            ("THERMAL", None),
            (f" blackbody upper bound {rpt['blade_p_rad_w']:.3g} W at {self.plasma_temp_k:.0f} K", C_TEXT_DIM),
            (f" laser draw: {rpt['e_form_w']:.1f} W form / {rpt['e_sus_w']:.1f} W sustain", C_TEXT_DIM),
            (f" power shortfall (blade vs laser elec.): {rpt['power_shortfall']:.2e}x", C_BAD),
            (f" laser-side may rise +{rpt['dT_stack_k']:.1f} K above ambient, grip stays AT ambient", C_GOOD),
            ("POWER BUDGET", None),
            (f" energy bank {PHYS['energy_bank_wh']:.0f} Wh -> {rpt['runtime_h']:.1f} h @ sustain draw", C_TEXT_DIM),
            ("CHEM ENGINE (internal, press F to arm)", None),
            (f" combustor emits {rpt['p_blackbody_w']:.2e} W blackbody; "
             f"gain stage supplies {rpt['p_chem_w']:.1f} W coherent", C_TEXT_DIM),
            (f" fuel flow {rpt['fuel_flow_kg_s']*1000:.2f} g/s -> burn time {rpt['chem_runtime_s']:.1f} s", C_TEXT_DIM),
            (f" tau_eff={rpt['cavity_tau_eff_s']*1000:.2f} ms (length-weighted x{rpt['slow_light_effective_factor']:.2f}) -> "
             f"{rpt['cavity_dump_energy_j']:.1f} J/dump", C_TEXT_DIM),
            (f" dump peak {rpt['cavity_dump_peak_power_w']:.2e} W -> "
             f"{'REIONIZES full column' if rpt['dump_reionizes_full_column'] else 'below full-column breakdown'} "
             f"({rpt['dump_ratio_to_threshold']:.2e}x)",
             C_GOOD if rpt["dump_reionizes_full_column"] else C_BAD),
            (f" repeat {rpt['rep_rate_hz']:.1f} Hz -> "
             f"{'looks continuous' if rpt['appears_continuous'] else 'visible flicker'} (eye fusion ~50Hz)",
             C_GOOD if rpt["appears_continuous"] else C_WARN),
            (f" ~{rpt['pulses_available']:.0f} pulses available per cartridge set", C_TEXT_DIM),
            ("ENGINE HEAT REJECTION (HfC crucible + MLI + heat pipes)", None),
            (f" waste heat {rpt['waste_heat_w']:.2e} W ({(1-rpt['chem_eta_overall'])*100:.1f}% of chem input, "
             f"coherent eta={rpt['chem_eta_overall']*100:.2f}%)", C_TEXT_DIM),
            (f" heat-pipe transport limit {rpt['heat_pipe_capacity_w']:.0f} W vs "
             f"{rpt['captured_goal_w']:.2e} W capture goal; radiator only {rpt['radiator_capacity_w']:.1f} W", C_BAD),
            (f" total unrejected heat -> {PHYS['buffer_mass_kg']*1000:.0f}g buffer/structure absorbs it, "
             f"{rpt['thermal_runtime_s']:.2f} s to limit", C_WARN),
            (f" engine runtime: min(fuel {rpt['chem_runtime_s']:.1f}s, thermal {rpt['thermal_runtime_s']:.2f}s) "
             f"= {rpt['engine_runtime_s']:.2f} s", C_BAD),
            (f" residual leak, conduction only: +{rpt['dT_engine_bay_k']:.2e} K "
             f"(steady-state impossible)", C_BAD),
            ("ASPIRATIONAL SOLID BEAM (NOT built)", None),
            (f" target n / BEC critical n_c: {rpt['ratio_solid']:.2e}x", C_BAD),
            (f"'{BLADE_NAME}' -- plasma-arc scaling study (python3 LS.py --engineer)", None),
            (f" Ampere-force arithmetic {eng['clash_force_opt_n']:.0f} N @ {eng['i_design_a']:.0f} A; "
             f"magnetic pressure reference {eng['solid_percent']:.0f}%, zero shear", C_WARN),
            (f" power scaling: {eng['power']['hilt_glow_s']:.0f} s with a multi-kg pack "
             f"({eng['p_arc_w']/1e6:.1f} MW arc) -- not a closed hilt", C_WARN),
            (f" hazard bounded; buildable-today PASS count {eng['n_pass']} of {eng['n_total']}", C_WARN),
        ]
        # keep the panel inside the viewport: on short windows the tail lines
        # would otherwise draw under the bottom keycap bar
        max_h = max(60, self.H - y - 34)
        lines = lines[:max(1, (max_h - 14) // 15)]
        h = 14 + len(lines) * 15
        ac = SCENE_ACCENT.get(self.scene, C_ACCENT)
        _panel(self.screen, x, y, w, h, accent=ac)
        yy = y + 6
        for text, color in lines:
            if color is None:
                pygame.draw.rect(self.screen, ac,
                                 (x + 6, yy + 3, 3, self.font_sm.get_height() - 4),
                                 border_radius=1)
                img = _text(self.font_sm, text, ac)
                self.screen.blit(img, (x + 14, yy))
            else:
                img = _text(self.font_sm, text, color)
                self.screen.blit(img, (x + 14, yy))
            yy += 15

    def _draw_controls_panel(self):
        x0, w = 10, 190
        y0 = 36
        # the INFO/ZERO/EXPORT/QUIT buttons sit BELOW the last slider -- size
        # the panel to the lowest control, not the slider block
        y1 = max(self.sliders[-1].rect.bottom,
                 self.buttons[-1].rect.bottom) + 8
        _panel(self.screen, x0 - 6, y0, w + 12, y1 - y0, alpha=205)
        for b in self.buttons:
            b.draw(self.screen, self.font_sm, mouse_pos=self.mouse_pos,
                   t_elapsed=self.t_elapsed)
        for s in self.sliders:
            s.draw(self.screen, self.font_sm, mouse_pos=self.mouse_pos)

    def _draw_line_panel(self, lines, w=None, y_offset=0, accent=None):
        """Right-side titled readout panel: lines are (text, color|None); None
        color renders as an accent SECTION header (with a left accent bar so
        sections read as grouped blocks, not just coloured text). If `accent`
        is given (an RGB tuple), it overrides the default C_ACCENT for the
        section headers and the panel's left stripe -- scene theming."""
        w = w or min(480, self.W - 20)
        x = self.W - w - 10
        y = 40 + y_offset
        # cap the panel at the viewport: long readouts must not run under the
        # bottom keycap bar on short windows
        max_h = max(60, self.H - y - 34)
        lines = lines[:max(1, (max_h - 14) // 15)]
        h = 14 + len(lines) * 15
        ac = accent or C_ACCENT
        _panel(self.screen, x, y, w, h, accent=ac)
        yy = y + 6
        for text, color in lines:
            if color is None:
                # section header: a short accent bar to the left of the text
                pygame.draw.rect(self.screen, ac,
                                 (x + 6, yy + 3, 3, self.font_sm.get_height() - 4),
                                 border_radius=1)
                img = _text(self.font_sm, text, ac)
                self.screen.blit(img, (x + 14, yy))
            else:
                img = _text(self.font_sm, text, color)
                self.screen.blit(img, (x + 14, yy))
            yy += 15

    def _draw_stage_flow(self, stages, w=480):
        """A compact horizontal flow diagram: coloured boxes for each stage
        connected by arrows. Drawn above the buffer text panel as a visual
        map of the buffer -> stop -> bind -> piston chain."""
        x = self.W - w - 10
        y = 40
        n = len(stages)
        box_w = (w - (n - 1) * 16) // n   # 16px per arrow gap
        box_h = 18
        for i, (label, color) in enumerate(stages):
            bx = x + i * (box_w + 16)
            # box with the stage's colour as a left stripe + dark fill
            _panel(self.screen, bx, y, box_w, box_h, alpha=225, accent=color)
            img = _text(self.font_sm, label, color)
            self.screen.blit(img, (bx + 8, y + (box_h - img.get_height()) // 2))
            # arrow to the next stage
            if i < n - 1:
                ax = bx + box_w + 2
                ay = y + box_h // 2
                pygame.draw.line(self.screen, C_TEXT_DIM, (ax, ay), (ax + 10, ay), 1)
                pygame.draw.polygon(self.screen, C_TEXT_DIM,
                                    [(ax + 10, ay - 3), (ax + 10, ay + 3), (ax + 13, ay)])

    def _draw_buffer_panel(self):
        """Live summary of the buffer -> stop -> bind -> piston chain and how
        close to zero the hold gets. Deliberately terse: the full derivation of
        every line is one keypress away in the M overlay."""
        r = self._rpt(photon_buffer_report)
        z = self._rpt(zero_velocity_report)
        bs = self._rpt(beam_stabilization_report, self.blade_len_m, self.blade_d_mm)
        # stage-flow diagram: a row of coloured boxes + arrows showing the chain
        # at a glance, drawn just above the text panel
        self._draw_stage_flow([
            ("BUFFER", C_BUF_UNIFORM), ("STOP", C_BUF_STOPLN),
            ("BIND", C_BUF_STORE), ("PISTON", C_BUF_GATE)],
            w=min(520, self.W - 20))
        lines = [
            ("BUFFER -> STOP -> BIND -> PISTON  (M proofs, Z zero)", None),
            ("[2-3] SHAPE: chirped W1 lattice", C_ACCENT),
            (f"   a {r['a_in_nm']:.3f} -> {r['a_out_nm']:.3f} nm / {r['taper_periods']:.0f} periods"
             f" = {r['chirp_per_period_pm']:.2f} pm each", C_TEXT_DIM),
            (f"   over {r['taper_len_um']:.1f} um (DERIVED: adiabatic = disorder limit)", C_TEXT_DIM),
            (f"   n_g {r['n_g_in']:.0f}->{r['n_g_max']:.0f}, v_g {r['v_g_taper_frac_c']*100:.2f}% c,"
             f" packet squeezed {r['compression']:.0f}x", C_GOOD),
            ("[4-5] STOP LINE + band-edge wall", C_ACCENT),
            (f"   past a_stop={r['a_stop_nm']:.1f} nm NO mode exists; dE={r['barrier_ev']:.3f} eV"
             f" = {r['barrier_over_mu']:.0f}x mu", C_TEXT_DIM),
            (f"   -> CONTAINED, cannot run off forward: "
             f"{'YES' if r['contained'] else 'no'}", C_GOOD if r["contained"] else C_BAD),
            ("[6] HOLD: EIT dark state", C_ACCENT),
            (f"   control OFF -> pure spin wave; {r['storage_demo_s']:.0f} s storage is real"
             f" (Pr:YSO)", C_GOOD),
            (f"   held {r['n_held_m3']:.2e} /m3 -> {r['gas_pressure_pa']/1000:.1f} kPa pressure"
             " reference; no static shear", C_WARN),
            ("[8] PISTON: pushed out by more light", C_ACCENT),
            (f"   v_front = Phi/(n*A): {r['power_demo_w']*1e9:.2f} nW -> {r['v_demo_m_s']:.0f} m/s;"
             f" cut supply, it stops", C_GOOD),
            (f"   saturates >{r['piston_max_pump_w']*1000:.0f} mW/ch -> {r['channels_needed']:.0f}"
             f" channels for {r['pump_power_w']:.0f} W", C_WARN),
            ("=> HOW CLOSE TO ZERO  (SECTION 4b-2)", None),
            (f"   crystal floor {z['v_crystal_m_s']:.1e} m/s; best fab only"
             f" {z['crystal_best_gain']:.1f}x better", C_BAD),
            (f"   slow-light cap tau*dw = sqrt(OD) = {z['dbp_max']:.1f}"
             f" -> {z['v_slow_best_nm_s']:.2f} nm/s @ {z['hold_max_s']/3600:.0f} h", C_TEXT_DIM),
            (f"   STORED ({z['extinction_db']:.0f} dB gate) {z['v_res_best_m_s']:.1e} m/s ="
             f" {z['orders_below_c']:.0f} orders < c", C_GOOD),
            (f"   drift over the WHOLE hold: {z['drift_best_fm']:.2f} fm", C_GOOD),
            ("     = 2*pi*L/(sqrt(OD)*ext): hold time cancels, duration is free", C_TEXT_DIM),
            (f"   -> {z['floor_margin']:.0f}x below the host-ion zero-point REFERENCE"
             " (not a position floor)", C_WARN),
            ("=> BEAM STABILIZATION + EXIT GAP  (SECTION 4b-3)", None),
            (f"   bare {bs['waist_um']:.0f} um column spreads {bs['spread_ratio']:.0f}x over the blade"
             f" (z_R={bs['rayleigh_m']*1000:.0f} mm)", C_TEXT_DIM),
            (f"   P_cr = 3.77L^2/(8*pi*n0*n2) = {bs['p_cr_medium_w']*1000:.2f} mW;"
             f" pump is {bs['trapped_in_medium']:.0f}x over", C_TEXT_DIM),
            ("   -> SELF-TRAPPED: a soliton, not a diverging glow",
             C_GOOD if bs["beam_is_stabilized"] else C_BAD),
            (f"   (same formula gives {bs['p_cr_air_gw']:.1f} GW in air = the measured"
             f" filament threshold)", C_TEXT_DIM),
            (f"   seed the blade: {bs['seed_density_m3']:.1e} /m3 (dilute) -> v_g ="
             f" {bs['v_seeded_m_s']:.2f} m/s over {bs['blade_len_m']:.1f} m", C_GOOD),
            (f"   -> exit gap CLOSES by {bs['orders_gap_closed']:.1f} orders", C_GOOD),
            (f"   residual is THERMAL: {bs['plasma_ratio']:.0f}x Doppler/window at"
             f" {PHYS['plasma_temp_K']:.0f} K", C_BAD),
            ("   -> hold it OR cut with it, not both", C_BAD),
        ]
        self._draw_line_panel(lines, w=min(520, self.W - 20), y_offset=26)

    def _draw_layer_legend(self, layers, w=480):
        """A compact horizontal legend of colour chips + labels for the
        concentric layers in the binding cutaway, drawn above the text panel."""
        x = self.W - w - 10
        y = 40
        n = len(layers)
        # measure label widths to space evenly
        chip_gap = 8
        label_gap = 6
        item_ws = []
        for label, color in layers:
            lw = _text(self.font_sm, label, C_TEXT).get_width()
            item_ws.append(12 + label_gap + lw)   # chip(10) + gap + label
        total = sum(item_ws) + chip_gap * (n - 1)
        cx = x + max(0, (w - total) // 2)
        _panel(self.screen, x, y, w, 20, alpha=225)
        for i, (label, color) in enumerate(layers):
            # colour chip
            pygame.draw.rect(self.screen, color, (cx, y + 5, 10, 10), border_radius=2)
            pygame.draw.rect(self.screen, (10, 12, 16), (cx, y + 5, 10, 10), 1, border_radius=2)
            cx += 12 + label_gap
            img = _text(self.font_sm, label, C_TEXT)
            self.screen.blit(img, (cx, y + 3))
            cx += self.font_sm.size(label)[0] + chip_gap

    def _draw_binding_panel(self):
        b = self._rpt(photon_binding_report, self.blade_d_mm, self.plasma_temp_k)
        # layer legend: colour chips for each concentric layer in the cutaway,
        # so the user can match the 3D colours to the named layers
        self._draw_layer_legend([
            ("Sheath", C_SHEATH), ("Slow", C_SLOWZONE),
            ("Core", C_BOUNDCORE), ("Lattice", C_LATTICE),
            ("EIT", C_EITCELL), ("Field", C_FIELDLINE)],
            w=min(480, self.W - 20))
        lines = [
            ("PHOTON BINDING -- can slowed light become a solid?", None),
            ("1) SLOW LIGHT gives photons mass", C_ACCENT),
            (f"   n_g={b['n_group']:.0f} -> v_g={b['v_g_frac_c']*100:.1f}% c, "
             f"m_eff={b['m_eff_kg']:.2e} kg ({b['m_eff_vs_electron']:.1e} m_e)", C_TEXT_DIM),
            ("2) A MEDIUM makes them interact", C_ACCENT),
            (f"   Rydberg-EIT blockade r_b={b['rydberg_blockade_um']:.0f} um (ultracold only)", C_TEXT_DIM),
            (f"   Kerr: needs I={b['kerr_i_unity_w_m2']:.1e} W/m2 for dn~n0", C_TEXT_DIM),
            (f"   interaction blueshift mu={b['mu_mev']:.0f} meV", C_TEXT_DIM),
            ("3) THE 'HOLD' (compressive stiffness)", C_ACCENT),
            (f"   c_s={b['c_s_m_s']/1000:.0f} km/s, healing xi={b['healing_length_um']:.2f} um", C_TEXT_DIM),
            (f"   bulk B={b['bulk_pa']:.2f} Pa = {b['bulk_vs_steel']:.1e}x steel", C_BAD),
            (f"   10% squeeze pushes back only {b['spring_force_n']*1000:.2f} mN", C_BAD),
            ("4) HOLDING RESISTANCE (superfluid dynamics)", C_ACCENT),
            (f"   Landau v_c={b['v_crit_m_s']/1000:.0f} km/s >> {b['swing_speed_m_s']:.0f} m/s swing", C_TEXT_DIM),
            ("   -> slow motion slips through FRICTIONLESS (no grip)", C_BAD),
            (f"   Deborah De={b['deborah']:.1e} << 1 -> flows like a fluid,", C_TEXT_DIM),
            ("      parts around a strike (cannot hit/be hit)", C_BAD),
            ("5) STATIC SHEAR -- the parry", C_ACCENT),
            (f"   superfluid shear=0; supersolid (period {b['supersolid_period_um']:.1f} um)", C_TEXT_DIM),
            (f"   still off by {1/b['shear_margin']:.1e}x -> CANNOT parry", C_BAD),
            ("6) AND only binds when k_B T < mu", C_ACCENT),
            (f"   T_max={b['t_ceiling_k']:.0f} K; plasma is {b['thermal_ratio']:.0f}x too hot",
             C_BAD),
        ]
        # Thermal photon/plasma references: explicitly not solid light.
        eng = self._rpt(engineered_saber_report)
        lines += [
            ("=> DENSE PHOTON/PLASMA REFERENCE -- NOT SOLID LIGHT", None),
            (f"   thermal photon density {eng['photon_density_m3']:.1e} /m3 below target", C_BAD),
            (f"   radiation {eng['rad_pressure_pa']:.2f} Pa + Z-pinch {eng['p_mag_pa']/1000:.1f} kPa "
             f"pressure reference; zero static shear", C_WARN),
            ("   plasma can exert force and heat, but it remains a fluid -- not a rigid blade", C_TEXT_DIM),
        ]
        self._draw_line_panel(lines, y_offset=26)

    def _draw_cut_panel(self):
        rep = self.cut_rep or cutting_report(self._cur_material(), self.plasma_temp_k, self.blade_d_mm)
        mat = MATERIALS[rep["material"]]
        cut_col = C_GOOD if rep["can_cut"] else C_BAD
        lines = [
            (f"CUT TEST -- {rep['material']}   ( ,/.  change )", None),
            (f" {mat['note']}", C_TEXT_DIM),
            ("MATERIAL (real properties)", C_ACCENT),
            (f" rho={mat['rho']:.0f}  cp={mat['cp']:.0f}  k={mat['k']:.0f} W/mK  R={mat['refl']:.2f}", C_TEXT_DIM),
            (f" T_melt={mat['t_melt']:.0f} K  T_vap={mat['t_vap']:.0f} K", C_TEXT_DIM),
            (f" ablation energy E_v={rep['e_v_j_m3']:.2e} J/m3", C_TEXT_DIM),
            ("ENERGY BALANCE AT THE KERF", C_ACCENT),
            (f" plasma flux in : {rep['q_contact_w_m2']/1e6:.1f} MW/m2 @ {self.plasma_temp_k:.0f} K", C_TEXT_DIM),
            (f" conduction out : {rep['q_cond_w_m2']/1e6:.1f} MW/m2 (k, kerf)", C_TEXT_DIM),
            (f" net available  : {rep['q_net_w_m2']/1e6:.1f} MW/m2", cut_col),
            ("RESULT", C_ACCENT),
            (f" {'CUTS' if rep['can_cut'] else 'CANNOT CUT'}: recession {rep['recession_mm_s']:.2f} mm/s",
             cut_col),
            (f" through {CUT_BLOCK_H*1000:.0f} mm in "
             f"{(str(round(CUT_BLOCK_H/ (rep['recession_mm_s']/1000),1))+' s') if rep['can_cut'] else 'never'}",
             cut_col),
            (" (conduction bleeds heat faster than supplied)" if rep["conduction_limited"]
             else f" removal power {rep['removal_power_w']/1000:.1f} kW", C_TEXT_DIM),
            ("LIVE CUT  (SPACE run/pause, RESET btn)", C_ACCENT),
        ]
        pct = 100.0 * self.cut_depth_m / CUT_BLOCK_H
        if not rep["can_cut"]:
            status, scol = "STALLED -- cannot cut this material", C_BAD
        elif self.cut_done_s is not None:
            status, scol = f"CUT THROUGH in {self.cut_done_s:.1f} s", C_GOOD
        elif self.cut_running:
            status, scol = f"CUTTING... {CUT_TIME_ACCEL:.0f}x speed", C_WARN
        else:
            status, scol = "paused (SPACE to run)", C_TEXT_DIM
        lines += [
            (f" {status}", scol),
            (f" depth {self.cut_depth_m*1000:5.1f} / {CUT_BLOCK_H*1000:.0f} mm  ({pct:3.0f}%)  "
             f"t={self.cut_elapsed_s:.1f} s", C_TEXT_DIM),
        ]
        self._draw_line_panel(lines, w=min(430, self.W - 20))
        # progress bar drawn just under the line panel -- a visual analog of
        # the depth number, colour-coded by status (warn=cutting, good=done,
        # bad=stalled). Uses the same _bar helper as the rest of the UI.
        pw = min(430, self.W - 20)
        px = self.W - pw - 10
        py = 40 + 14 + len(lines) * 15 + 6
        frac = clamp(self.cut_depth_m / CUT_BLOCK_H, 0.0, 1.0)
        bar_col = C_GOOD if self.cut_done_s is not None else (
            C_WARN if self.cut_running else (C_BAD if not rep["can_cut"] else C_ACCENT_DIM))
        _bar(self.screen, self.font_sm, px + 8, py, pw - 16, frac, bar_col,
             "PROGRESS", f"{pct:3.0f}%")

    def _draw_blaster_panel(self):
        r = self._rpt(blaster_report)
        lines = [
            (f"'{GUN_NAME}'  (SPACE to fire -- python3 LS.py --blaster)", None),
            ("FUEL & ENERGY (real, self-consistent)", C_ACCENT),
            (f" p + 11B -> 3 alpha + {PHYS['pb11_energy_mev']:.1f} MeV (aneutronic)", C_TEXT_DIM),
            (f" {r['e_delivered_j']/1000:.0f} kJ/shot = 2x .50 BMG from ~{r['fuel_real_ug']:.1f} ug fuel", C_GOOD),
            (f" {r['n_reactions']:.1e} reactions, {r['p_peak_w']/1e12:.0f} TW peak / "
             f"{PHYS['blaster_pulse_s']*1e9:.2f} ns", C_TEXT_DIM),
            ("DAMAGE AT THE FOCAL POINT", C_ACCENT),
            (f" fluence {r['fluence_j_cm2']:.1e} J/cm2 = {r['ablation_margin']:.0e}x ablation", C_GOOD),
            (f" beam stays {r['spot_at_range_mm']:.0f} mm tight at {PHYS['blaster_range_m']:.0f} m", C_TEXT_DIM),
            ("HONEST WALLS", C_ACCENT),
            (" handheld p-B11 fusion: never reached net energy (WALL)", C_BAD),
            (f" 'solid bolt' is LIGHT: flies at c, recoil {r['recoil_ns']*1000:.2f} mN.s "
             f"({r['recoil_ns']/15.0:.0e}x a bullet)", C_BAD),
            (" -> real fusion-pumped DEW; the slow glowing slug is fiction", C_WARN),
            ("DURABILITY (hilt upgrades applied)", C_ACCENT),
            (f" {r['durability']['stack_mm']:.0f}mm Insulatrix sleeve: skin "
             f"{r['durability']['skin_c']:.0f} C after a "
             f"{r['durability']['pellets_per_mag']}-shot string "
             f"({'safe' if r['durability']['skin_safe'] else 'HOT'})",
             C_GOOD if r['durability']['skin_safe'] else C_BAD),
            (f" cooling+vents {'shed' if r['durability']['rejects_waste'] else 'partially shed'} "
             f"the {r['durability']['p_heat_total_w']:.0f}W "
             f"load; {r['durability']['pellets_per_mag']} shots/mag",
             C_GOOD if r['durability']['rejects_waste'] else C_WARN),
            (f" service: {r['durability']['limiting']['part']} at "
             f"~{r['durability']['shots_to_service']:.3g} shots", C_TEXT_DIM),
            (f" scorecard: {r['n_pass']} of {r['n_total']} PASS", C_TEXT_DIM),
            (f" {'FIRED -- bolt away' if self.blaster_fired else 'ready (SPACE to fire)'}",
             C_GOOD if self.blaster_fired else C_TEXT_DIM),
        ]
        self._draw_line_panel(lines, w=min(440, self.W - 20))

    @staticmethod
    def _dim_string(m):
        return f"{m*1000:.1f} mm" if abs(m) < 1 else f"{m:.3f} m"

    def _draw_dim_line(self, pa, pb, text, bp, offset=(0, 0)):
        """Draw one dimension line (with end ticks + centred value) between two
        already-projected points -- the basic element of an engineering drawing.
        Uses anti-aliased lines so the dimension chain reads crisp at any zoom."""
        if pa is None or pb is None:
            return
        ax, ay = pa[0] + offset[0], pa[1] + offset[1]
        bx, by = pb[0] + offset[0], pb[1] + offset[1]
        pygame.draw.aaline(self.screen, bp, (ax, ay), (bx, by))
        # end ticks perpendicular-ish (short crosses) -- also anti-aliased
        for px, py in ((ax, ay), (bx, by)):
            pygame.draw.aaline(self.screen, bp, (px - 4, py - 4), (px + 4, py + 4))
        mid = ((ax + bx) / 2, (ay + by) / 2)
        _label(self.screen, self.font_sm, text, mid, accent=True)

    def _draw_blueprint(self, rect):
        """Real blueprint-schematic overlay: engineering-drawing frame + grid,
        projected OVERALL and PER-SECTION dimension chains, an auto-generated
        BILL OF MATERIALS (each part's L x D measured live from its geometry),
        and a title block -- turning the live to-scale model into a schematic."""
        bp = (150, 200, 255)
        grid = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
        # minor grid every 40px, major every 200px -- a real drawing has both
        for gx in range(0, rect.w, 40):
            a = 28 if gx % 200 == 0 else 14
            pygame.draw.line(grid, (*bp, a), (gx, 0), (gx, rect.h), 1)
        for gy in range(0, rect.h, 40):
            a = 28 if gy % 200 == 0 else 14
            pygame.draw.line(grid, (*bp, a), (0, gy), (rect.w, gy), 1)
        self.screen.blit(grid, (rect.x, rect.y))
        pygame.draw.rect(self.screen, bp, rect, 2)
        pygame.draw.rect(self.screen, bp, rect.inflate(-16, -16), 1)

        rnd = self._rend()
        # per-part bounding boxes in world coords -> live BOM + overall extents
        bom = []
        allv = []
        for part in rnd.parts:
            pv = [m.world_verts() for m in part.meshes]
            if not pv:
                continue
            V = np.vstack(pv)
            allv.append(V)
            zlen = float(V[:, 2].max() - V[:, 2].min())
            dia = 2.0 * float(np.max(np.hypot(V[:, 0], V[:, 1])))
            bom.append((part.name, zlen, dia, float(V[:, 2].min()), float(V[:, 2].max())))
        if not allv:
            return
        Vall = np.vstack(allv)
        zmin, zmax = float(Vall[:, 2].min()), float(Vall[:, 2].max())
        rmax = float(np.max(np.hypot(Vall[:, 0], Vall[:, 1])))

        # OVERALL length callout (offset outward along +Y so it clears the body)
        pa = rnd.project((0, rmax * 1.35, zmin), rect)
        pb = rnd.project((0, rmax * 1.35, zmax), rect)
        self._draw_dim_line(pa, pb, f"OAL {self._dim_string(zmax - zmin)}", bp)
        # OVERALL diameter callout at the front
        da = rnd.project((-rmax, 0, zmin), rect)
        db = rnd.project((rmax, 0, zmin), rect)
        self._draw_dim_line(da, db, f"OD {self._dim_string(2 * rmax)}", bp, offset=(0, -10))

        # per-SECTION dimension chain (hilt only: the named housing sections)
        if self.scene == "hilt":
            h = DIMS["head_len_mm"] * MM
            g = DIMS["grip_len_mm"] * MM
            eb = DIMS["engine_bay_len_mm"] * MM
            pm = DIMS["pommel_len_mm"] * MM
            stations = [(0.0, h, "HEAD"), (h, h + g, "GRIP"),
                        (h + g, h + g + eb, "ENGINE"), (h + g + eb, h + g + eb + pm, "POMMEL")]
            yoff = rmax * 1.9
            for s0, s1, nm in stations:
                psa = rnd.project((0, yoff, s0), rect)
                psb = rnd.project((0, yoff, s1), rect)
                self._draw_dim_line(psa, psb, f"{nm} {(s1-s0)*1000:.0f}", bp)

        # BILL OF MATERIALS table (right side, clear of the left control panel),
        # auto-measured from geometry
        rows_max = min(len(bom), 30)
        bw, rowh = 316, 14
        bx, byy = rect.right - bw - 22, rect.y + 24
        bom_h = 22 + rows_max * rowh + 8
        _panel(self.screen, bx, byy, bw, bom_h, alpha=225, accent=bp)
        pygame.draw.rect(self.screen, bp, (bx, byy, bw, bom_h), 1)
        self.screen.blit(_text(self.font_sm, "BILL OF MATERIALS  (L x OD, measured live)", bp),
                         (bx + 10, byy + 4))
        pygame.draw.line(self.screen, bp, (bx, byy + 20), (bx + bw, byy + 20), 1)
        for i, (nm, zlen, dia, _z0, _z1) in enumerate(bom[:rows_max]):
            yy = byy + 24 + i * rowh
            label = nm if len(nm) <= 30 else nm[:29] + "…"
            # subtle row striping for scanability
            if i % 2 == 1:
                pygame.draw.rect(self.screen, (20, 26, 38), (bx + 1, yy - 1, bw - 2, rowh))
            self.screen.blit(_text(self.font_sm, f"{i+1:2d} {label}", C_TEXT), (bx + 10, yy))
            dtxt = f"{zlen*1000:5.1f} x {dia*1000:5.1f}"
            self.screen.blit(_text(self.font_sm, dtxt, C_TEXT_DIM),
                             (bx + bw - self.font_sm.size(dtxt)[0] - 6, yy))

        # title block (bottom-right)
        tb_w, tb_h = 360, 92
        tx, ty = rect.right - tb_w - 20, rect.bottom - tb_h - 20
        _panel(self.screen, tx, ty, tb_w, tb_h, alpha=235, accent=bp)
        pygame.draw.rect(self.screen, bp, (tx, ty, tb_w, tb_h), 1)
        pygame.draw.line(self.screen, bp, (tx, ty + 22), (tx + tb_w, ty + 22), 1)
        pygame.draw.line(self.screen, bp, (tx + tb_w * 0.62, ty + 22), (tx + tb_w * 0.62, ty + tb_h), 1)
        self.screen.blit(_text(self.font_sm, "LS.py -- LIGHTSABER ENGINEERING DIGITAL TWIN", bp),
                         (tx + 10, ty + 4))
        view_lbl = self.scene.upper()
        if self.scene == "hilt" and self.hilt_cls:
            view_lbl += "/" + HILT_CLASSES[self.hilt_cls - 1]["style"].upper()
        left = [f"VIEW: {view_lbl}", "SCALE: to-scale (SI, mm)", f"PARTS: {len(bom)}"]
        right = [f"OAL: {self._dim_string(zmax - zmin)}", f"OD: {self._dim_string(2*rmax)}", "REV A | SHEET 1/1"]
        for i, r in enumerate(left):
            self.screen.blit(_text(self.font_sm, r, C_TEXT), (tx + 6, ty + 28 + i * 16))
        for i, r in enumerate(right):
            col = C_TEXT_DIM if i == 2 else C_TEXT
            self.screen.blit(_text(self.font_sm, r, col), (tx + int(tb_w * 0.62) + 6, ty + 28 + i * 16))

    def _draw_hover_card(self):
        part = self._rend().active_part()
        if part is None:
            return
        # wrap the spec lines to the card's inner width and size the card to
        # its content -- several specs run past 50 chars and would otherwise
        # draw clean off the fixed card edge
        max_w = min(560, self.W - 20)
        lines = []
        for s in part.specs:
            lines.extend(_wrap(self.font_sm, s, max_w - 34) or [""])
        widest = max((self.font_sm.size(s)[0] for s in lines), default=0)
        name_w = self.font.size(part.name)[0]
        w = max(300, min(max_w, max(widest, name_w) + 34))
        h = 26 + 16 * (len(lines) + 1)
        h = min(h, self.H - 60)
        x, y = 10, max(34, self.H - 26 - h - 8)
        # accent stripe ties the card to the highlighted part in the 3D view
        _panel(self.screen, x, y, w, h, accent=C_ACCENT)
        img = _text(self.font, part.name, C_ACCENT)
        self.screen.blit(img, (x + 12, y + 6))
        # thin separator under the title
        pygame.draw.line(self.screen, C_PANEL_EDGE,
                         (x + 8, y + 24), (x + w - 8, y + 24), 1)
        yy = y + 30
        for s in lines[:max(0, (h - 30) // 16)]:
            # bullet dot instead of a hyphen -- reads cleaner at small sizes
            pygame.draw.circle(self.screen, C_ACCENT_DIM, (x + 14, yy + 7), 2)
            img = _text(self.font_sm, s, C_TEXT_DIM)
            self.screen.blit(img, (x + 22, yy))
            yy += 16

    def _draw_overlay(self, title, text_lines, page=None):
        # pre-wrap; None marks a blank spacer line. Colon-prefixed "@" is a
        # section header we may use as a column-break hint.
        # Lay out in as few columns as the content needs (1, 2, or 3). Wrapping
        # depends on the column width, which depends on the column count, so
        # each candidate is re-wrapped and measured rather than guessed.
        avail_h = self.H - 100
        max_rows = max(8, (avail_h - 46) // 16)

        def layout(n_cols):
            cw = min(560, (self.W - 80) // n_cols)
            rows = []
            for line in text_lines:
                if line == "":
                    rows.append(None)
                else:
                    rows.extend(_wrap(self.font_sm, line, cw - 32))
            return cw, rows

        for cols in (1, 2, 3):
            col_w, wrapped = layout(cols)
            if len(wrapped) <= max_rows * cols:
                break
        # Content that still will not fit in three columns is PAGED rather than
        # silently clipped -- these derivations are the point of the tool, so
        # losing the last third of one off the bottom of the screen is not an
        # acceptable failure mode.
        per_page = max_rows * cols
        n_pages = max(1, math.ceil(len(wrapped) / per_page))
        self._overlay_pages = n_pages
        page = (self.overlay_page if page is None else page) % n_pages
        if n_pages > 1:
            wrapped = wrapped[page * per_page:(page + 1) * per_page]
            title = f"{title}   [page {page + 1}/{n_pages}]"
        w = col_w * cols + (20 if cols > 1 else 0)
        w = min(w, self.W - 40)
        # split into `cols` roughly-equal chunks, preferring to break on a blank
        n = len(wrapped)
        per = math.ceil(n / cols)
        chunks = []
        i = 0
        for _c in range(cols):
            end = min(n, i + per)
            # extend to the next blank to avoid splitting a section mid-way
            while end < n and wrapped[end] is not None and (end - i) < per + 8:
                end += 1
            chunks.append(wrapped[i:end])
            i = end
        rows = max((len(c) for c in chunks), default=0)
        h = min(self.H - 60, 46 + rows * 16 + 12)
        x, y = (self.W - w) // 2, (self.H - h) // 2
        _panel(self.screen, x, y, w, h, alpha=238, accent=C_ACCENT)
        clip = self.screen.get_clip()
        self.screen.set_clip(pygame.Rect(x, y, w, h))
        img = self.font_big.render(title, True, C_ACCENT)
        self.screen.blit(img, (x + 16, y + 12))
        # title separator: a thin accent-tinted line under the title
        pygame.draw.line(self.screen, C_PANEL_EDGE,
                         (x + 12, y + 36), (x + w - 12, y + 36), 1)
        # page indicator chip (top-right) when content is paged
        if n_pages > 1:
            chip_txt = _text(self.font_sm, f"page {page + 1}/{n_pages}", C_TEXT)
            cw_, ch_ = chip_txt.get_width() + 12, chip_txt.get_height() + 4
            cxp = x + w - cw_ - 10
            cyp = y + 10
            pygame.draw.rect(self.screen, C_KEYCAP, (cxp, cyp, cw_, ch_), border_radius=3)
            pygame.draw.rect(self.screen, C_KEYCAP_EDGE, (cxp, cyp, cw_, ch_), 1, border_radius=3)
            self.screen.blit(chip_txt, (cxp + 6, cyp + 2))
        for ci, chunk in enumerate(chunks):
            cx = x + 16 + ci * (col_w + 4)
            yy = y + 46
            for wln in chunk:
                if wln is None:
                    yy += 8
                    continue
                self.screen.blit(_text(self.font_sm, wln, C_TEXT), (cx, yy))
                yy += 16
        self.screen.set_clip(clip)

    def _draw_zero_overlay(self):
        """Z: the SECTION 4b-2 derivation of how close to stationary the held
        column actually gets. Its own overlay rather than another page of the M
        proofs -- both are long, and either alone fills the screen."""
        z = self._rpt(zero_velocity_report)
        zero_lines = [
            "Section 4b-1 gets light down to metres per second and then ASSERTS that",
            "switching the control field off makes v_g zero. Here that assertion is",
            "replaced by a derivation: three real limits, and the floor below which the",
            "question stops meaning anything.",
            "",
            f"  THE LADDER      vacuum                          {c:.3e} m/s",
            f"                  [1] chirped taper as designed   {z['v_crystal_m_s']:.3e} m/s "
            f"({z['v_crystal_frac_c']*100:.2f}% c)",
            f"                  [2] taper, best-reported fab    {z['v_crystal_best_m_s']:.3e} m/s "
            f"(n_g={z['n_g_crystal_best']:.0f})",
            f"                  [3] EIT, nominal control        {z['v_eit_nominal_m_s']:.3e} m/s",
            f"                  [4] EIT at the DBP limit, 60 s  {z['v_slow_demo_m_s']:.3e} m/s",
            f"                  [5] EIT at the limit, {z['hold_max_s']/3600:.0f} h hold  "
            f"{z['v_slow_best_m_s']:.3e} m/s = {z['v_slow_best_nm_s']:.2f} nm/s",
            f"                  [6] STORED, {z['extinction_db']:.0f} dB gated off      "
            f"{z['v_res_best_m_s']:.3e} m/s",
            f"                      -> {z['orders_below_c']:.1f} orders of magnitude below c",
            "",
            "  a) THE CRYSTAL CANNOT APPROACH ZERO. The taper optimum scales as",
            f"     (budget/loss)^(1/4), so an {PHYS['phc_loss_db_cm_ref']/PHYS['phc_loss_db_cm_best']:.0f}x loss improvement AND a "
            f"{PHYS['phc_loss_budget_max_db']/PHYS['phc_taper_loss_budget_db']:.1f}x looser budget",
            f"     together buy just {z['crystal_best_gain']:.2f}x (n_g {z['n_g_crystal']:.0f} -> "
            f"{z['n_g_crystal_best']:.0f}, for a {z['taper_len_best_um']:.0f} um taper).",
            "     Band-edge slow light saturates in the hundreds -- hence the EIT stage.",
            "",
            "  b) SLOW LIGHT IS CAPPED BY THE DELAY-BANDWIDTH PRODUCT. The EIT window",
            "     dw = Omega^2/(Gamma sqrt(OD)) narrows exactly as fast as the delay",
            "     tau = OD Gamma/Omega^2 grows, so their product is fixed:",
            f"        tau * dw = sqrt(OD) = {z['dbp_max']:.1f}   (Omega cancels -- Fleischhauer RMP 77, 633)",
            "     A pulse can be delayed by sqrt(OD) of its own length and no more, so",
            "        v_min = L * dw_signal / sqrt(OD)",
            "     The ONLY route slower is a narrower signal = a longer pulse = a",
            "     longer-lived memory. Slowness is bought with coherence, not laser power.",
            f"     At the {z['hold_max_s']/3600:.0f} h ceiling the control field is a mere "
            f"{z['rabi_min_hz']:.0f} Hz Rabi frequency,",
            f"     and the packet compresses to L/sqrt(OD) = {z['packet_len_um']:.2f} um inside the store.",
            "",
            "  c) STOPPED LIGHT IS ZERO ONLY FOR AN EXACTLY-ZERO CONTROL FIELD, and no",
            "     real switch is exactly zero. v_g ~ Omega_c^2 ~ control INTENSITY, so an",
            f"     extinction of {z['extinction_db']:.0f} dB divides the velocity by 10^{z['extinction_db']/10:.0f}.",
            "     'Stationary' is therefore a component specification, not an assertion.",
            "",
            f"  THE ANSWER: over a full {z['hold_max_s']/3600:.0f}-hour hold the column drifts "
            f"{z['drift_best_m']:.3e} m",
            f"     = {z['drift_best_fm']:.2f} femtometres -- about the diameter of a proton.",
            "",
            "  INVARIANT: drift = 2 pi L / (sqrt(OD) * extinction). The hold time CANCELS,",
            "     because a slower crawl needs a proportionally longer pulse: six hours of",
            f"     holding costs the same drift as one second ({'consistent' if z['drift_is_hold_independent'] else 'MISMATCH'}). To be more",
            "     stationary, shorten the store, deepen the medium, or improve the switch.",
            "     Duration itself is free.",
            "",
            "  REFERENCE SCALE: host-ion zero-point vibration is",
            f"     u = sqrt(hbar/(2 m w_D)) = {z['zero_point_pm']:.2f} pm, and the conditional drift is",
            f"     {z['floor_margin']:.0f}x smaller. This is only a comparison scale, NOT a fundamental",
            "     position floor for a collective spin wave; decoherence, leakage and material",
            "     imperfections set the real storage limit.",
            "",
            f"  AND THE PISTON one-photon reference: one photon per {z['hold_max_s']/3600:.0f} h hold gives",
            f"     v_front = {z['v_piston_floor_m_s']:.3e} m/s -> the column advances "
            f"{z['piston_advance_pm']:.0f} pm over the hold.",
        ]
        self._draw_overlay("HOW CLOSE TO ZERO -- SECTION 4b-2  (Z: next page / close)", zero_lines)

    def _draw_math_overlay(self):
        rpt = self._feas()
        lines = [
            "LIVE PHYSICS  (every number here is computed from DIMS/PHYS at the top of LS.py)",
            "",
            "Photon energy:  E = h c / lambda",
            f"  lambda={PHYS['wavelength_nm']:.0f} nm  ->  E = {rpt['e_photon_j']:.3e} J",
            "",
            "Focused Gaussian intensity:  I_avg = P / (pi w0^2),  I_peak = 2 I_avg",
            f"  P={PHYS['laser_power_w']:.0f} W, w0={PHYS['beam_waist_um']:.0f} um  ->  "
            f"I_peak = {rpt['i_focus_peak']:.3e} W/m^2",
            f"  real ns air-breakdown band ~{rpt['air_breakdown_lo_w_m2']:.0e}-"
            f"{rpt['air_breakdown_hi_w_m2']:.0e} W/m^2 ({rpt['air_breakdown_lo_w_m2']/1e4:.0e}-"
            f"{rpt['air_breakdown_hi_w_m2']/1e4:.0e} W/cm^2) -> margin {rpt['focus_ratio_to_threshold']:.2e}x threshold",
            "",
            "Same power spread over the FULL blade cross-section (diameter as ignited):",
            f"  I_column = P/(pi r^2) = {rpt['i_column']:.3e} W/m^2  "
            f"({rpt['column_ratio_to_threshold']:.2e}x the breakdown threshold)",
            "  -> a 10 W diode focused to 50 um can ignite a spot, but CANNOT keep a",
            "     2-5 cm column ionized along its own length: that needs a different",
            "     beam geometry (filamentation/Bessel-beam) or vastly more power.",
            "",
            "Blackbody upper-bound radiative loss:  P = eps sigma A (T^4 - Tamb^4)",
            f"  T={self.plasma_temp_k:.0f} K, A={rpt['blade_area_m2']:.4f} m^2  ->  "
            f"P_rad = {rpt['blade_p_rad_w']:.3e} W",
            f"  laser electrical draw available: {rpt['e_sus_w']:.1f} W  ->  "
            f"shortfall {rpt['power_shortfall']:.2e}x",
            "  (this is the honest reason a continuously glowing handheld blade at",
            "   this temperature is not achievable at diode-laser power levels)",
            "",
            "Multilayer conduction (graphene spreader + aerogel + outer-aerogel + Ti/HfC",
            "shell): treat the grip's OUTER surface as clamped at ambient (real room-air",
            "convection); dT is how far the INNER (laser/TEC) side must rise to still push",
            "the laser's waste heat out through that much resistance:",
            f"  dT = P * sum(t_i / (k_i A_i))  ->  laser side = ambient + {rpt['dT_stack_k']:.1f} K,",
            f"  grip surface stays AT ambient ({PHYS['T_amb_K']:.0f} K)",
            "",
            "N-shield MLI radiation formula (real: how spacecraft/cryostat MLI is sized) --",
            "shown here to prove it is irrelevant at grip temperatures (radiation ~ T^3):",
            f"  1/eps_eff = (1/eps_h + 1/eps_c - 1) + N(2/eps_shield - 1), N={DIMS['mli_layers']}",
            f"  eps_eff = {rpt['mli_eps_eff']:.2e}  ->  at ~320 K this implies a "
            f"{rpt['dT_mli_grip_k']:.2e} K rise for 8.2 W",
            "  (absurd -- confirms conduction, not radiation, governs this modest heat leak;",
            "   MLI only earns its keep where it's actually hot: the engine bay, below)",
            "",
            "Supercap/battery runtime:  t = E_wh / P_w",
            f"  {PHYS['energy_bank_wh']:.0f} Wh / {rpt['e_sus_w']:.1f} W  ->  {rpt['runtime_h']:.1f} hours",
            "",
            "INTERNAL CHEM ENGINE -- combustor blackbody emission (Stefan-Boltzmann,",
            "same formula as the blade's radiative loss above, used here as a PUMP):",
            f"  P_bb = eps sigma A (T^4-Tamb^4), T={PHYS['chem_chamber_temp_k']:.0f} K  ->  "
            f"{rpt['p_blackbody_w']:.3e} W broadband",
            f"  direct passive cavity coupling is only {rpt['direct_cavity_blackbody_fraction']:.2e}",
            "  -> an active pumped-gain/conversion stage is mandatory, not optional:",
            f"  coherent input = {rpt['pump_to_coherent_eff']*100:.1f}% of pump = {rpt['p_chem_w']:.2f} W",
            f"  fuel flow = P/(eta_overall * HoC) = {rpt['fuel_flow_kg_s']*1000:.2f} g/s "
            f"(eta={rpt['chem_eta_overall']*100:.2f}%, Al/O2 mix HoC=16.4 MJ/kg)",
            f"  {DIMS['cartridges']}x {DIMS['cartridge_mass_g']:.0f} g cartridges -> burn time "
            f"{rpt['chem_runtime_s']:.1f} s (a brief flare, not continuous)",
            "",
            "Folded delay-line cavity (real cavity ring-down physics, same regime as",
            "high-finesse laser-cavity buildup) + a SEPARATE inline PhC slow-light segment:",
            f"  finesse F = pi sqrt(R)/(1-R), R={PHYS['cavity_mirror_R']:.5f}  ->  F={rpt['cavity_finesse']:.0f}",
            f"  intrinsic photon lifetime tau = -L/(c ln R)  ->  tau={rpt['cavity_tau_intrinsic_s']*1e6:.2f} us",
            f"  inline slow light is length-weighted: effective x{rpt['slow_light_effective_factor']:.2f}  ->  "
            f"tau_eff = {rpt['cavity_tau_eff_s']*1000:.2f} ms",
            "",
            "Cavity-dump energy (closed shutter charges, then opens -- an RC-charging",
            "relation, E = P_in * tau_eff; NOT P_in * finesse * tau, which would double-",
            "count the buildup factor and silently break energy conservation):",
            f"  E_dump = P_chem * tau_eff = {rpt['cavity_dump_energy_j']:.2f} J",
            f"  peak power (shutter opens in {PHYS['shutter_open_s']*1e9:.1f} ns): "
            f"{rpt['cavity_dump_peak_power_w']:.3e} W",
            "  (real: same mechanism as a Q-switched/cavity-dumped laser -- NOT 'parametric",
            "   amplification from chaotic bouncing', which needs an active gain medium)",
            "",
            "Does the dump re-ionize the FULL blade column (not just a focused spot)?",
            f"  I = P_peak/(pi r^2) = {rpt['dump_column_intensity_w_m2']:.3e} W/m^2 vs "
            f"{rpt['air_breakdown_lo_w_m2']:.0e}-{rpt['air_breakdown_hi_w_m2']:.0e} W/m^2 ns-air band",
            f"  -> {rpt['dump_ratio_to_threshold']:.2e}x threshold: "
            f"{'YES, full column reionizes' if rpt['dump_reionizes_full_column'] else 'no, full-column reionization is impossible'}",
            f"  at the lower edge of the band the same pulse could seed only a ~"
            f"{rpt['breakdown_spot_d_mm']:.1f} mm focal filament, not the 30 mm blade aperture",
            "",
            "Repetition rate (partial-charge dumping) vs. human flicker fusion:",
            f"  charge time = {rpt['charge_lifetimes']:.1f} tau_eff = {rpt['charge_time_s']*1000:.2f} ms "
            f"({rpt['charge_fill_fraction']*100:.0f}% fill)  ->  "
            f"rep rate = {rpt['rep_rate_hz']:.1f} Hz",
            f"  vs {PHYS['human_flicker_fusion_hz']:.0f} Hz flicker-fusion threshold: "
            f"{'reads as steady glow' if rpt['appears_continuous'] else 'reads as a visible strobe'}",
            f"  ~{rpt['pulses_available']:.0f} pulses available before the cartridges deplete",
            "  (honest conclusion: this engine can neither replace the blade's continuous",
            "   radiative loss nor re-ionize the full column; at best it can seed a",
            "   millimetre-scale focal plasma, which does not create a macroscopic blade)",
            "",
            "ENGINE HEAT REJECTION -- only eta_photon of the chemical input becomes",
            "useful light; the rest is waste heat the HfC crucible/heat pipes/radiator",
            "/buffer must manage (real: this is why chemical rockets need active cooling):",
            f"  P_input = P_chem/eta = {rpt['p_chem_input_w']:.3e} W  ->  "
            f"waste = {rpt['waste_heat_w']:.3e} W",
            f"  heat-pipe capture goal = {rpt['captured_goal_w']:.3e} W, but four 3 mm pipes "
            f"have only an optimistic {rpt['heat_pipe_capacity_w']:.0f} W transport capacity",
            "  energy conservation: uncaptured heat does not vanish -- total waste minus actual rejection heats the buffer/structure",
            f"  radiator (rad+conv): P = eps*sigma*A*(T^4-Tamb^4) + h*A*dT, "
            f"A={rpt['radiator_area_m2']*1e4:.1f} cm^2  ->  {rpt['radiator_capacity_w']:.1f} W capacity",
            f"  shortfall {rpt['net_to_buffer_w']:.3e} W must go into a thermal buffer:",
            f"  t_thermal = (m c dT_max)/P_net = "
            f"({PHYS['buffer_mass_kg']*1000:.0f}g * {PHYS['buffer_cp_j_kgk']:.0f} * "
            f"{PHYS['buffer_delta_t_max_k']:.0f}K)/{rpt['net_to_buffer_w']:.2e}W = "
            f"{rpt['thermal_runtime_s']:.2f} s",
            f"  -> REAL engine runtime = min(fuel-limited {rpt['chem_runtime_s']:.1f}s, "
            f"thermal-limited {rpt['thermal_runtime_s']:.2f}s) = {rpt['engine_runtime_s']:.2f} s",
            f"  residual parasitic leak ({rpt['parasitic_w']:.0f} W) through the engine bay's own",
            f"  HfC/aerogel/shell stack at STEADY STATE would need +{rpt['dT_engine_bay_k']:.2e} K --",
            "  physically impossible (exceeds every material's melting point), which is",
            "  exactly why this can only be a brief, thermally-limited burst, never continuous",
            "",
            "ASPIRATIONAL 'solid beam' polariton BEC (not part of the built device):",
            "  n_c(T) = 2.612 / lambda_dB^3,  lambda_dB = h / sqrt(2 pi m_eff k_B T)",
            f"  target n={PHYS['n_target_m3']:.2e} m^-3 at T={PHYS['T_beam_target_K']:.0f} K  ->  "
            f"n_c = {rpt['n_c_solid']:.3e} m^-3",
            f"  target/n_c = {rpt['ratio_solid']:.2e}x  ->  far beyond any demonstrated polariton density",
        ]
        # The full proof set is large, so the M overlay is scene-aware: the
        # BINDING and CUT scenes lead with their own derivations (they also
        # have live side-panels); the device scenes show the laser/thermal/
        # engine proofs above. Each stays digestible in one/two columns.
        b = photon_binding_report(self.blade_d_mm, self.plasma_temp_k)
        binding_lines = [
            "PHOTON BINDING -- what would make slowed light a solid mass (SECTION 4b)",
            "Photons are massless and non-interacting in vacuum. To bind them you need,",
            "in sequence: a mass, an interaction, and a low enough temperature.",
            "",
            "step 1 -- MASS from slow light:  m = (E_photon / c^2) * n_g",
            f"  group index n_g = {b['n_group']:.0f} (real PhC/EIT slow light)",
            f"  -> v_g = {b['v_g_frac_c']*100:.1f}% of c,  assumed m_eff = {b['m_eff_kg']:.2e} kg",
            f"     (~{b['m_eff_vs_electron']:.1e} electron masses; curvature-dependent, NOT n_g-proportional)",
            "",
            "step 2 -- INTERACTION via a nonlinear medium (photons ignore each other in vacuum):",
            f"  Rydberg-EIT blockade  r_b = (C6 / hbar / Gamma)^(1/6) = {b['rydberg_blockade_um']:.0f} um",
            "    (the strongest real photon-photon force; made bound photon pairs in the lab,",
            "     Firstenberg 2013 -- but only in ultracold ~uK atomic gases)",
            f"  or Kerr n = n0 + n2*I:  needs I = {b['kerr_i_unity_w_m2']:.1e} W/m^2 for dn ~ n0",
            f"  interaction blueshift (chemical potential)  mu = {b['mu_mev']:.0f} meV",
            "",
            "step 3 -- the 'HOLD' = fluid stiffness (mu = g n):",
            "  speed of sound c_s = sqrt(mu/m),  healing length xi = hbar/sqrt(2 m mu),",
            "  bulk modulus B = n dP/dn = mu * n",
            f"  -> c_s = {b['c_s_m_s']/1000:.0f} km/s,  xi = {b['healing_length_um']:.2f} um,",
            f"     B = {b['bulk_pa']:.2f} Pa = {b['bulk_vs_steel']:.1e}x steel  (softer than air!)",
            f"  for rubber-like stiffness you'd need {b['density_gap']:.1e}x the target density",
            "",
            "step 4 -- HOLDING RESISTANCE = how a superfluid actually responds to motion:",
            "  Landau criterion: an object slower than the critical velocity v_c = c_s sheds",
            "  NO excitations -> it slips through with ZERO drag (a superfluid cannot grip a",
            f"  slow intruder).  v_c = {b['v_crit_m_s']/1000:.0f} km/s vs a {b['swing_speed_m_s']:.0f} m/s swing -> frictionless.",
            "  Deborah number De = tau_heal / tau_strike decides solid-vs-fluid response:",
            f"    tau_heal = hbar/mu = {b['healing_time_s']*1e15:.1f} fs,  De = {b['deborah']:.1e} << 1",
            "    -> it flows out of the way on any human timescale (it cannot hit or be hit).",
            f"  compressive spring: a {PHYS['compression_strain']*100:.0f}% squeeze gives dP = B*eps and a",
            f"    felt force of only {b['spring_force_n']*1000:.2f} mN over the whole blade face.",
            "",
            "step 5 -- THE CATCH: static SHEAR (the actual parry) needs crystalline order",
            f"  a {PHYS['lateral_load_n']:.0f} N block over the cross-section = tau_req = {b['tau_required_pa']/1e3:.0f} kPa",
            "  a superfluid's static shear modulus is exactly ZERO. Only a SUPERSOLID (a",
            f"  self-modulated crystal, period {b['supersolid_period_um']:.1f} um here, real but um-scale &",
            f"  cryogenic) carries shear -- and even an optimistic one is off by {1/b['shear_margin']:.1e}x.",
            f"  -> CAN PARRY: {'yes' if b['can_parry'] else 'NO'}",
            "",
            "step 6 -- binding survives only while k_B T < mu:",
            f"  T_max = mu / k_B = {b['t_ceiling_k']:.0f} K  (cryogenic!)",
            f"  pair binding energy ~ hbar*Gamma_EIT = {b['pair_binding_uev']:.3f} ueV (real bound-pair scale)",
            f"  the built 7500 K plasma blade is {b['thermal_ratio']:.0f}x too hot -> nothing binds in it.",
            "",
            "CONCLUSION: every ingredient is real (slow-light mass, Rydberg binding, fluid",
            "stiffness, supersolid order), but only microscopically, cryogenically, with",
            "frictionless slip-through and zero parry strength -- never a warm, metre-scale,",
            "swingable solid blade that resists a block.",
        ]
        cr = cutting_report(self._cur_material(), self.plasma_temp_k, self.blade_d_mm)
        mat = MATERIALS[cr["material"]]
        cutting_lines = [
            f"MATERIAL CUTTING -- {cr['material']} (SECTION 4c: real ablation energy balance)",
            f"  {cr['note']}",
            "",
            "The blade removes material as fast as its heat flux can supply the full",
            "enthalpy of heating + melting + vaporizing it, minus sideways conduction.",
            "",
            f"material properties:  rho={mat['rho']:.0f} kg/m^3,  cp={mat['cp']:.0f} J/kgK,",
            f"  k={mat['k']:.0f} W/mK,  R={mat['refl']:.2f},  T_melt={mat['t_melt']:.0f} K,  T_vap={mat['t_vap']:.0f} K",
            "",
            "1) volumetric ablation energy  E_v = rho[cp(T_vap-T0) + L_f + L_v]",
            f"   = {cr['e_v_j_m3']:.2e} J/m^3",
            "2) plasma contact flux  q_in = (1-R) sigma (T_plasma^4 - T0^4)",
            f"   = {cr['q_contact_w_m2']/1e6:.1f} MW/m^2   at {self.plasma_temp_k:.0f} K  (scales as T^4)",
            "3) sideways conduction loss  q_cond = k (T_melt - T0) / L_kerf",
            f"   = {cr['q_cond_w_m2']/1e6:.1f} MW/m^2   ->  q_net = {cr['q_net_w_m2']/1e6:.1f} MW/m^2",
            "4) recession velocity  u = q_net / E_v",
            f"   = {cr['recession_mm_s']:.2f} mm/s  ->  "
            + (f"through {cr['thickness_mm']:.0f} mm in {cr['through_time_s']:.1f} s"
               if cr["can_cut"] else "q_net <= 0: CANNOT CUT (conduction-limited)"),
            "",
            "Why diamond is nearly uncuttable: k=2200 W/mK conducts the incoming flux",
            "away faster than it can ablate (q_cond > q_in). High-reflectivity aluminium",
            "cuts slowly for the same family of reasons. Change material with ,/. -- the",
            "spread of results is real, and some of it is genuinely counterintuitive.",
        ]
        r = self._rpt(photon_buffer_report)
        bs = self._rpt(beam_stabilization_report, self.blade_len_m, self.blade_d_mm)
        buffer_lines = [
            "BUFFER -> STOP -> BIND -> PISTON  (SECTION 4b-1)",
            "How the photonic crystal's SHAPE slows light, stops it at a plane, binds it",
            "there so it cannot run off, and then lets it out only when more light pushes.",
            "",
            "step 1 -- THE SHAPE.  W1 line defect (one missing row) in a triangular",
            "  air-hole lattice. Band structure is written in the normalised frequency",
            "  u = a/lambda, so the band edge sits at a_stop = u_edge*lambda0 =",
            f"    {PHYS['phc_u_edge']:.2f} * {PHYS['wavelength_nm']:.0f} nm = {r['a_stop_nm']:.1f} nm",
            "  Detuning below the LOCAL band edge:  delta(z) = u_edge*lambda0/a(z) - 1",
            "  Quadratic band edge -> v_g ~ sqrt(w_edge - w0)  ->  n_g = coeff/sqrt(delta)",
            "",
            "step 2 -- CHIRP IT.  Grow a(z) linearly and the band edge sinks onto w0:",
            f"    a: {r['a_in_nm']:.3f} nm  ->  {r['a_out_nm']:.3f} nm   "
            f"(total chirp {r['chirp_total_nm']:.3f} nm)",
            f"    over {r['taper_len_um']:.1f} um = {r['taper_periods']:.0f} periods  ->  "
            f"{r['chirp_per_period_pm']:.2f} pm per period",
            f"    hole diameter tracks it: {r['hole_d_in_nm']:.1f} -> {r['hole_d_out_nm']:.1f} nm (r/a fixed)",
            f"    -> n_g rises {r['n_g_in']:.0f} -> {r['n_g_max']:.0f}, v_g falls to "
            f"{r['v_g_taper_frac_c']*100:.2f}% of c,",
            f"       and the packet is spatially COMPRESSED {r['compression']:.0f}x (the densifier)",
            "",
            "step 3 -- WHY THAT LENGTH.  Not guessed: two real limits fight, and the",
            "  taper length is where they bind simultaneously (optimize_phc_taper):",
            "    adiabatic following   A = a*n_g^2*|d delta/dz|/(2 coeff^2) <= 1   -> n_g ~ sqrt(L)",
            "    disorder backscatter  alpha(n_g) = alpha_ref (n_g/n_ref)^2         -> n_g ~ 1/sqrt(L)",
            "      (alpha ~ n_g^2 is real: Hughes, Ramunno, Young & Sipe, PRL 94, 033903 (2005))",
            f"    crossing: L = {r['taper_len_um']:.1f} um, n_g = {r['n_g_max']:.1f}",
            f"      adiabatic limit {r['n_g_adiabatic']:.1f} == disorder limit {r['n_g_disorder']:.1f}  "
            f"(agree: {'yes' if r['limits_agree'] else 'no'})",
            f"    taper spends {r['taper_loss_db']:.1f} dB of the packet; A = {r['adiabaticity']:.2f}",
            "  HONEST: the crystal alone does NOT reach v_g = 0 -- disorder caps it at",
            f"  n_g ~ {r['n_g_max']:.0f} (0.6% of c). A 'trapped rainbow' that truly stops is not",
            "  reachable in a real, disordered structure. Something else must finish the job.",
            "",
            "step 4 -- THE STOP LINE AND THE WALL.  Where delta = 0 the mode ends; forward",
            "  of that plane is pure band gap, i.e. a mirror. Barrier height:",
            f"    dE = hbar*w0*(gap/midgap)/2 = {r['barrier_ev']:.3f} eV",
            f"    interaction energy the column can build: mu = {PHYS['interaction_blueshift_mev']:.0f} meV",
            f"    dE/mu = {r['barrier_over_mu']:.0f}x  ->  CONTAINED "
            f"({'cannot run off forward' if r['contained'] else 'LEAKS'})",
            "  This is the literal answer to 'the binding will not let it run off'.",
            "",
            "step 5 -- THE HOLD (this is what actually stops it).  EIT dark-state",
            "  polariton: v_g = c cos^2(theta), tan^2(theta) = g^2 N / Omega_c^2.",
            f"    control ON:  tau = OD*Gamma/Omega_c^2 = {r['eit_delay_s']*1e6:.1f} us over "
            f"{r['store_len_um']:.0f} um",
            f"      -> v_g = {r['v_g_eit_m_s']:.2f} m/s   (n_g = {r['n_g_eit']:.2e}; photon fraction "
            f"{r['photon_fraction_on']:.1e})",
            "      real: 17 m/s measured in a Na BEC (Hau et al., Nature 397, 594 (1999))",
            f"    control OFF: theta -> {r['theta_off_deg']:.0f} deg. The excitation is a PURE atomic spin",
            "      wave: v_g is EXACTLY zero and there is no propagating photon component",
            "      left that could run off. It is stationary because it is, briefly, matter.",
            f"      real: stored and retrieved after {r['storage_demo_s']:.0f} s in Pr:Y2SiO5",
            "      (Heinze, Hubrich & Halfmann, PRL 111, 033601 (2013))",
            "",
            "step 6 -- HOW MUCH IT HOLDS.  Two ceilings; the lower one governs:",
            f"    collective spin-wave ceiling (1% excitation): {r['n_store_cap_m3']:.2e} m^-3",
            f"    spill over the band-edge wall (g*n = dE):        {r['n_spill_m3']:.2e} m^-3",
            f"    -> held at n = {r['n_held_m3']:.2e} m^-3, limited by the {r['held_by']}",
            f"    that IS inside this project's 1e20-1e25 m^-3 target-density band: "
            f"{'yes' if r['in_solid_band'] else 'no'}",
            f"    isotropic pressure reference P = n*E/3 = {r['gas_pressure_pa']/1000:.1f} kPa"
            " (not shear strength)",
            "    (do not compare this with a mechanical modulus: pressure is not rigidity)",
            f"    but the store is small: {r['n_stored_photons']:.2e} photons = "
            f"{r['e_stored_j']*1e12:.3f} pJ in {r['mode_area_um2']:.3f} um^2 x {r['store_len_um']:.0f} um",
            "",
            "step 7 -- THE PISTON: 'pushed out only by more light'.  The column has",
            "  v_g = 0, so it does not move on its own. Photon number is conserved, so",
            "  every photon arriving behind it displaces the boundary:",
            "      v_front = Phi_in / (n_packed * A)",
            f"    {r['power_demo_w']*1e9:.2f} nW  ->  the front creeps forward at "
            f"{r['v_demo_m_s']:.0f} m/s (walking pace)",
            "    cut the supply and the front stops dead -- the speed is set by the pump,",
            "    not by c. That is exactly the mechanism described, as one conservation law.",
            "  SATURATION: v_front cannot exceed c, so one channel accepts at most",
            f"    P_max = c*n*A*E_ph = {r['piston_max_pump_w']*1000:.0f} mW. The design's "
            f"{r['pump_power_w']:.0f} W pump is",
            f"    {r['pump_power_w']/r['piston_max_pump_w']:.0f}x over -> it must be split across "
            f">= {r['channels_needed']:.0f} parallel buffers,",
            "    or the light simply blows through without ever being held.",
            "",
            "step 8 -- THE WALL AT THE EXIT.  All of the above is true INSIDE the medium.",
            "  Vent the column into plain ionised air and the group index is just the",
            "  plasma's:",
            f"      n_g = 1/sqrt(1 - w_p^2/w^2) = 1 + {r['n_g_exit_minus_1']:.2e}",
            f"    -> it would leave at {r['exit_speed_frac_c']*100:.4f}% of c: ordinary light again, with",
            "       nothing of the hold surviving. Steps 9-10 close most of that gap.",
            "",
            "step 9 -- WHAT MAKES IT A *BEAM*: the stabilization binding (SECTION 4b-3).",
            "  A column of light does not stay a column. Diffraction spreads it:",
            f"      z_R = pi w0^2/lambda = {bs['rayleigh_m']*1000:.1f} mm for a {bs['waist_um']:.0f} um waist",
            f"    -> a bare column spreads {bs['spread_ratio']:.0f}x over a {bs['blade_len_m']:.1f} m blade. "
            "Unbound, no beam exists.",
            "  The binding cancels exactly that. Above the critical power, nonlinear self-",
            "  focusing balances diffraction and the beam SELF-TRAPS (a spatial soliton):",
            "      P_cr = 3.77 lambda^2 / (8 pi n0 n2)",
            f"    engineered Kerr/Rydberg medium: P_cr = {bs['p_cr_medium_w']*1000:.3f} mW; the design's own",
            f"      {PHYS['laser_power_w']:.0f} W pump is {bs['trapped_in_medium']:.0f}x over -> "
            "SELF-TRAPPED, it propagates without spreading.",
            f"    the SAME formula in air gives {bs['p_cr_air_gw']:.2f} GW -- which is the MEASURED",
            "      femtosecond-filamentation threshold, so this is calibrated to experiment.",
            f"    and that regime is real: a filament runs {bs['filament_ratio']:.2f}x critical and self-guides",
            f"      a {bs['filament_dia_um']:.0f} um column for hundreds of metres, far past its Rayleigh",
            "      range. A free-standing self-stabilized light column is demonstrated physics.",
            "",
            "step 10 -- CLOSING THE EXIT GAP: make the blade channel the medium.",
            "  Step 8 only bites because the blade is AIR. Seed the open column with a",
            "  dilute alkali vapour and run EIT in it, and the blade becomes the medium:",
            f"      sigma = 3 lambda^2/2pi = {resonant_cross_section_m2():.2e} m^2",
            f"      n = OD/(sigma L) = {bs['seed_density_m3']:.2e} m^-3 for OD={bs['seed_od']:.0f} over "
            f"{bs['blade_len_m']:.1f} m",
            "    -> DILUTE: a heated alkali cell runs ~1e17 m^-3, ~250x denser. Not the limiter.",
            f"    a {bs['seed_pulse_s']:.0f} s signal then crosses that column at "
            f"v_g = {bs['v_seeded_m_s']:.3f} m/s (n_g={bs['n_g_seeded']:.1e})",
            f"    -> THE EXIT GAP CLOSES BY {bs['orders_gap_closed']:.1f} ORDERS OF MAGNITUDE. A metre-scale,",
            "       free-standing column of genuinely slowed light is on the table.",
            "",
            "step 11 -- THE RESIDUAL, AND IT IS THERMAL.  EIT lives only while the atomic",
            "  line stays inside the transparency window:",
            f"      window {bs['eit_window_hz']/1e3:.1f} kHz   vs   Doppler {bs['doppler_warm_hz']/1e6:.0f} MHz "
            f"at {PHYS['seed_vapour_temp_k']:.0f} K ({bs['warm_ratio']:.0f}x)",
            "        -> recoverable: co-propagating velocity-selective (Doppler-free) EIT",
            f"      but at {PHYS['plasma_temp_K']:.0f} K the Doppler width is {bs['doppler_plasma_hz']/1e6:.0f} MHz "
            f"= {bs['plasma_ratio']:.0f}x the window",
            "        -> nothing recovers that. There is no atomic coherence in a cutting plasma.",
            "  So the residual is NOT a missing mechanism. It is a CHOICE forced by physics:",
            "     a cold seeded column that genuinely holds slowed, bound light, OR",
            "     a hot plasma arc that genuinely cuts and clashes. Not one object doing both.",
            "",
            "",
            "CONCLUSION: every element is represented computationally, but not realized as a blade.",
            f"The microscale chain buffers and decelerates light over {r['taper_len_um']:.0f} um, with a",
            f"{r['barrier_ev']:.3f} eV band-edge wall and conditional EIT storage at {r['n_held_m3']:.1e} m^-3.",
            "That is a cryogenic integrated-photonics model, not a macroscopic rigid blade:",
            "the pressure number is not shear strength, the best materials are composites, and",
            "the open-column seeded/duty-cycle path remains frontier arithmetic rather than hardware.",
            "",
            "The irreducible residual is not a missing mechanism. It is temperature, scale and coherence:",
            "cold media can store light, hot plasma can cut, but neither becomes a rigid solid-light blade.",
        ]
        if self.scene == "buffer":
            self._draw_overlay("BUFFER / STOP / BIND / PISTON MATH  (M: next page / close)", buffer_lines)
        elif self.scene == "binding":
            self._draw_overlay("PHOTON-BINDING MATH  (press M to close)", binding_lines)
        elif self.scene == "cut":
            self._draw_overlay("CUTTING MATH  (press M to close)", cutting_lines)
        else:
            lines += ["", "(buffer/stop/piston proofs: view 3 + M   |   binding: view 4 + M   "
                          "|   cutting: view 5 + M)"]
            self._draw_overlay("DEVICE MATH / FEASIBILITY  (press M to close)", lines)


def export_obj_all(hilt_parts, engine_parts, showcase_parts, buffer_parts=None,
                   out_dir="export"):
    os.makedirs(out_dir, exist_ok=True)
    # the gauntlet is a flagship part: if the currently loaded class omits it
    # (glove=False), pull it from the flagship build so glove.obj is never empty
    glove_parts = [p for p in hilt_parts if p.key == "gauntlet"]
    if not glove_parts:
        glove_parts = [p for p in build_hilt(None)[0] if p.key == "gauntlet"]
    bundles = [("hilt", hilt_parts), ("engine", engine_parts),
               ("microcavity_showcase", showcase_parts),
               ("glove", glove_parts)]
    if buffer_parts:
        bundles.append(("phc_buffer_showcase", buffer_parts))
    for name, parts in bundles:
        path = os.path.join(out_dir, f"{name}.obj")
        with open(path, "w") as fh:
            fh.write(f"# {name} -- exported by LS.py\n")
            voff = 1
            for part in parts:
                for mesh in part.meshes:
                    fh.write(f"o {part.key}_{mesh.name or 'mesh'}\n")
                    for x, y, z in mesh.verts:
                        fh.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
                    for face in mesh.faces:
                        idx = " ".join(str(i + voff) for i in face)
                        fh.write(f"f {idx}\n")
                    voff += len(mesh.verts)
        print(f"wrote {path}")
    return out_dir




# =============================================================================
# RESTORED HYBRID-HILT / CLASSES / GLOVE / FUEL-LIFETIME BLOCK
# (reconstructed from the compiled model + the material sweep)
# =============================================================================

def _frustum(r_out0, r_in0, r_out1, r_in1, z0, z1, seg=32):
    """Hollow conical frustum (tapered tube): outer + inner tapered walls and
    annular caps at both ends. Same face convention as _annulus, but each
    z-end gets its own outer/inner radius -- the heat-director cone's wall."""
    seg = max(6, int(seg))
    verts, faces = [], []
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    for (ro, ri, z) in ((r_out0, r_in0, z0), (r_out1, r_in1, z1)):
        for a in ang:
            verts.append((ro * math.cos(a), ro * math.sin(a), z))
        for a in ang:
            verts.append((ri * math.cos(a), ri * math.sin(a), z))
    oo = lambda layer, i: layer * 2 * seg + i % seg
    ii = lambda layer, i: layer * 2 * seg + seg + i % seg
    for i in range(seg):
        faces.append((oo(0, i), oo(0, i + 1), oo(1, i + 1), oo(1, i)))
        faces.append((ii(0, i), ii(1, i), ii(1, i + 1), ii(0, i + 1)))
        faces.append((oo(0, i), ii(0, i), ii(0, i + 1), oo(0, i + 1)))
        faces.append((oo(1, i), oo(1, i + 1), ii(1, i + 1), ii(1, i)))
    return verts, faces


def _cyl_r(r_in, r_out, k, length_m):
    """Cylindrical-shell conduction resistance, K/W."""
    return math.log(r_out / r_in) / (2.0 * math.pi * k * length_m)


def _stack_resistance(r_outer, length_m, wall_t_m, stack):
    """(shell + insulation layers) conduction resistances, outside -> in.
    Returns (list of (mat_name, R K/W), innermost radius)."""
    layers = [(PHYS["shell_name"],
               _cyl_r(r_outer - wall_t_m, r_outer, PHYS["k_shell_w_mk"], length_m))]
    r = r_outer - wall_t_m
    for mat_key, t_mm in stack:
        t = t_mm * MM
        layers.append((mat_key, _cyl_r(r - t, r, HILT_INS_MATS[mat_key]["k"], length_m)))
        r -= t
    return layers, r


def hilt_grip_heat_split(stack=None, wall_m=None, scale=1.0):
    """Steady-state heat split of the laser package's ~8 W parasitic load:
    most goes forward down the heatsink+spreader to the aperture (keeps the
    grip <40 C), the rest conducts radially through the grip insulation
    stack (very high R). The split is resistive: frac = R_out/(R_fwd+R_out).
    Miniaturised builds floor the grip radius at wall+stack+min-bore so the
    fixed-thickness insulation still physically fits inside the tube."""
    stack = stack if stack is not None else HILT_HYBRID_SPEC["grip_stack"]
    wall_m = wall_m if wall_m is not None else DIMS["grip_wall_mm"] * MM
    grip_r = max(DIMS["grip_od_mm"] * MM / 2.0 * scale,
                 wall_m + sum(t for _, t in stack) * MM + 0.010)
    grip_len = DIMS["grip_len_mm"] * MM * scale
    layers, _ = _stack_resistance(grip_r, grip_len, wall_m, stack)
    r_stack = sum(r for _, r in layers)
    r_film = 1.0 / (10.0 * 2.0 * math.pi * grip_r * grip_len)   # free convection
    r_out_path = r_stack + r_film
    r_fwd = 5.0          # heatsink+spreader forward path ~5 K/W (its 5 W spec)
    frac = r_fwd / (r_fwd + r_out_path)
    q_w = PHYS["laser_power_sustain_w"] * frac
    t_skin = PHYS["T_amb_K"] + q_w * r_film
    t_hot = PHYS["T_amb_K"] + q_w * r_out_path
    return dict(frac_out=frac, q_w=q_w, r_stack=r_stack, r_film=r_film,
                t_skin_k=t_skin, t_hot_k=t_hot, layer_rs=layers)


def hilt_interior_heatup_k(q_parasitic_w, t_burn_s,
                           interior_mass_kg=0.12, interior_cp=550.0):
    """Lumped engine-bay interior temperature after ONE burn. The parasitic
    leak (the ~8% of waste heat the heat pipes do not capture) soaks into the
    bay's internal structure/gas -- bounded by the real (short) engine burn,
    NOT by the unreachable steady state that fooled the old model."""
    dT = q_parasitic_w * t_burn_s / (interior_mass_kg * interior_cp)
    return PHYS["T_amb_K"] + dT, dT


def hilt_layer_face_temps(stack, t_face_k, t_burn_s):
    """Transient erfc penetration profile through an insulation stack whose
    inner face steps to t_face_k: T(x,t) = T_amb + (T_face-T_amb)*erfc(x /
    2*sqrt(alpha*t)), with alpha the areal-mean stack diffusivity. Returns a
    per-layer list of (mat, T_at_inner_face) -- each layer is judged by the
    hottest temperature its material actually sees."""
    num = den = 0.0
    for mat_key, t_mm in stack:
        m = HILT_INS_MATS[mat_key]
        alpha = m["k"] / (m["rho"] * m["cp"])
        num += alpha * t_mm; den += t_mm
    alpha_eff = num / den
    out, x = [], 0.0
    for mat_key, t_mm in stack:
        arg = x / (2.0 * math.sqrt(alpha_eff * t_burn_s))
        out.append((mat_key, PHYS["T_amb_K"] + (t_face_k - PHYS["T_amb_K"]) * math.erfc(arg)))
        x += t_mm * MM
    return out


def engine_wall_transient_report(bay_stack, wall_m, t_burn_s,
                                  hot_k=None, n_cells=300, n_steps=800,
                                  hfc_t_mm=None, geometry_scale=1.0):
    """Fixed-hot-face transient through the HfC liner, bay insulation and shell.

    This replaces the old arbitrary parasitic-leak lump with an explicit 1-D
    finite-volume diffusion calculation. The inside face is held at the
    blackbody-emitter temperature because that surface must actually be hot
    to emit; the outside rejects heat by a linearised convection+radiation
    boundary. Planar geometry is conservative for this thin annular stack
    (cylindrical spreading would lower the flux somewhat). Perfect interfacial
    contact and temperature-independent properties are still approximations,
    so the result is an engineering screening model, not a combustor design.
    """
    hot_k = PHYS["chem_chamber_temp_k"] if hot_k is None else hot_k
    if t_burn_s <= 0.0 or n_cells < 24 or n_steps < 10:
        return dict(face_temps=[], outer_surface_k=PHYS["T_amb_K"],
                    profile_k=[], layer_edges_m=[], hot_k=hot_k,
                    model="no burn")

    hfc_t_mm = DIMS["hfc_crucible_t_mm"] if hfc_t_mm is None else hfc_t_mm
    layers = [("hfc_crucible", hfc_t_mm, PHYS["k_hfc_w_mk"],
               PHYS["rho_hfc_kg_m3"], PHYS["cp_hfc_j_kgk"])]
    for mat_key, t_mm in bay_stack:
        m = HILT_INS_MATS[mat_key]
        layers.append((mat_key, t_mm, m["k"], m["rho"], m["cp"]))
    layers.append(("shell", wall_m * 1000.0, PHYS["k_shell_w_mk"],
                   PHYS["rho_shell_kg_m3"], PHYS["cp_shell_j_kgk"]))

    total_t_m = sum(t_mm for _, t_mm, *_ in layers) * MM
    dx = total_t_m / n_cells
    x = (np.arange(n_cells) + 0.5) * dx
    bounds = [0.0]
    for _, t_mm, *_ in layers:
        bounds.append(bounds[-1] + t_mm * MM)

    k = np.empty(n_cells)
    rho_cp = np.empty(n_cells)
    layer_index = np.zeros(n_cells, dtype=int)
    for idx, (_, t_mm, kk, rho, cp) in enumerate(layers):
        sel = (x >= bounds[idx]) & ((x < bounds[idx + 1]) if idx < len(layers) - 1
                                    else (x <= bounds[idx + 1]))
        k[sel] = kk
        rho_cp[sel] = max(rho * cp, 1.0)
        layer_index[sel] = idx
    if np.any(rho_cp <= 1.0) or np.any(k <= 0.0):
        return dict(face_temps=[], outer_surface_k=float("nan"), profile_k=[],
                    layer_edges_m=bounds, hot_k=hot_k, model="invalid properties")

    # Face conductances. Perfect-contact interfaces use the harmonic mean.
    kf = 2.0 * k[:-1] * k[1:] / np.maximum(k[:-1] + k[1:], 1e-30)
    dt = t_burn_s / n_steps
    a_lo = np.zeros(n_cells - 1)
    a_diag = np.zeros(n_cells)
    a_hi = np.zeros(n_cells - 1)
    source = np.zeros(n_cells)

    # Left fixed-temperature boundary. The first cell centre is dx/2 from it.
    g_hot = 2.0 * k[0] / dx                         # W/m2-K
    # Right surface: conduction over half a cell in series with a linearised
    # convection+radiation film. h ~ 15 W/m2-K is a reasonable ambient-air
    # screening value near room temperature; radiation is small there.
    h_out = 15.0
    g_out = 1.0 / (dx / (2.0 * k[-1]) + 1.0 / h_out)

    for i in range(n_cells):
        g_left = (kf[i - 1] / dx) if i > 0 else g_hot
        g_right = (kf[i] / dx) if i < n_cells - 1 else g_out
        capacitance = rho_cp[i] * dx
        a_diag[i] = -(g_left + g_right) / capacitance
        if i > 0:
            a_lo[i - 1] = g_left / capacitance
        else:
            source[i] += g_left * hot_k / capacitance
        if i < n_cells - 1:
            a_hi[i] = g_right / capacitance
        else:
            source[i] += g_right * PHYS["T_amb_K"] / capacitance

    # Constant-coefficient backward Euler; factor the tridiagonal system once.
    be_diag = 1.0 - dt * a_diag
    be_lo = -dt * a_lo
    be_hi = -dt * a_hi
    cprime = np.zeros(n_cells - 1)
    pivot = np.zeros(n_cells)
    pivot[0] = be_diag[0]
    if n_cells > 1:
        cprime[0] = be_hi[0] / pivot[0]
    for i in range(1, n_cells):
        pivot[i] = be_diag[i] - be_lo[i - 1] * cprime[i - 1]
        if i < n_cells - 1:
            cprime[i] = be_hi[i] / pivot[i]
    if np.any(np.abs(pivot) < 1e-30) or not np.all(np.isfinite(pivot)):
        return dict(face_temps=[], outer_surface_k=float("nan"), profile_k=[],
                    layer_edges_m=bounds, hot_k=hot_k, model="factorisation failed")

    def solve_be(rhs):
        y = np.empty(n_cells)
        y[0] = rhs[0] / pivot[0]
        for i in range(1, n_cells):
            y[i] = (rhs[i] - be_lo[i - 1] * y[i - 1]) / pivot[i]
        xout = np.empty(n_cells)
        xout[-1] = y[-1]
        for i in range(n_cells - 2, -1, -1):
            xout[i] = y[i] - cprime[i] * xout[i + 1]
        return xout

    temps = np.full(n_cells, PHYS["T_amb_K"], dtype=float)
    rhs_source = dt * source
    scipy_solver = None
    if _sp_diags is not None and _sp_factorized is not None:
        try:
            mat = _sp_diags((be_lo, be_diag, be_hi), (-1, 0, 1), format="csc")
            scipy_solver = _sp_factorized(mat)
        except Exception:
            scipy_solver = None
    heat_in_j_m2 = 0.0
    if scipy_solver is not None:
        for _ in range(n_steps):
            prev_first = float(temps[0])
            temps = scipy_solver(temps + rhs_source)
            heat_in_j_m2 += g_hot * (hot_k - 0.5 * (prev_first + float(temps[0]))) * dt
    else:
        for _ in range(n_steps):
            prev_first = float(temps[0])
            temps = solve_be(temps + rhs_source)
            heat_in_j_m2 += g_hot * (hot_k - 0.5 * (prev_first + float(temps[0]))) * dt

    # Reconstruct perfect-contact interface temperatures from adjacent cell
    # centres. The first layer's inner face is the emitter temperature itself.
    face_temps = []
    for idx, (name, *_rest) in enumerate(layers):
        if idx == 0:
            t_face = hot_k
        else:
            cells = np.flatnonzero(layer_index == idx)
            j = int(cells[0]) if len(cells) else n_cells - 1
            if j == 0:
                t_face = float(temps[0])
            else:
                # Equal half-cell distances, flux continuity:
                # kL(TL-Tf)=kR(Tf-TR).
                t_face = float((k[j - 1] * temps[j - 1] + k[j] * temps[j])
                               / (k[j - 1] + k[j]))
        face_temps.append((name, t_face))

    q_out = g_out * (float(temps[-1]) - PHYS["T_amb_K"])
    outer_surface_k = float(temps[-1] - q_out * dx / (2.0 * k[-1]))
    hot_face_area_m2 = (cylinder_surface_area(
        DIMS["combustor_len_mm"] * MM, DIMS["combustor_d_mm"] * MM)
        * max(0.0, geometry_scale) ** 2)
    wall_heat_j = heat_in_j_m2 * hot_face_area_m2
    return dict(face_temps=face_temps, outer_surface_k=outer_surface_k,
                profile_k=temps.copy(), layer_edges_m=bounds,
                hot_k=hot_k, dx_m=dx, dt_s=dt, h_out_w_m2k=h_out,
                heat_in_j_m2=heat_in_j_m2, hot_face_area_m2=hot_face_area_m2,
                wall_heat_j=wall_heat_j,
                model=("1-D planar finite-volume transient; fixed emitter inner "
                       "face, perfect contacts, linearised outer convection+radiation"))


def hilt_bending_check(wall_m=None, scale=1.0):
    """The hilt as a cantilevered tube under a sword-block lateral load at the
    blade end: max fibre stress vs the shell's working strength (3x safety).
    Miniaturised builds shorten the lever arm ~scale but keep the wall gauge
    (a structural minimum) and floor the bore like the grip model."""
    wall_m = wall_m if wall_m is not None else DIMS["grip_wall_mm"] * MM
    r_out = DIMS["grip_od_mm"] * MM / 2.0 * scale
    stack_t = sum(t for _, t in HILT_HYBRID_SPEC["grip_stack"]) * MM
    r_out = max(r_out, wall_m + stack_t + 0.01)   # min bore like the grip
    r_in = r_out - wall_m
    ixx = math.pi / 4.0 * (r_out ** 4 - r_in ** 4)
    lever = (DIMS["blade_len_m"] + 0.5 * DIMS["grip_len_mm"] * MM) * scale
    sigma_mpa = 445.0 * lever * r_out / ixx / 1e6          # 100 lbf block load
    return sigma_mpa * 3.0 < PHYS["shell_sigma_working_mpa"], sigma_mpa


def hilt_hybrid_stack_report(stack=None, wall_m=None, scale=1.0):
    """Live-computed thermal/structural verdict for the hybridized hilt:
    the grip-skin temperature (bare-hand check), the bay skin during one
    burn (finite-volume transient, not the old steady-state fantasy), every bay
    layer's service-temperature margin, the bending margin, and the
    crucible melt margin."""
    stack = stack if stack is not None else HILT_HYBRID_SPEC["bay_stack"]
    wall_m = wall_m if wall_m is not None else DIMS["grip_wall_mm"] * MM
    rpt = full_feasibility_report()
    grip = hilt_grip_heat_split(HILT_HYBRID_SPEC["grip_stack"], wall_m, scale)
    wall_transient = engine_wall_transient_report(
        stack, wall_m, rpt["engine_runtime_s"],
        hfc_t_mm=DIMS["hfc_crucible_t_mm"], geometry_scale=scale)
    wall_faces = wall_transient["face_temps"]
    face_temps = [(mk, t) for mk, t in wall_faces if mk in HILT_INS_MATS]
    t_interior = wall_transient["hot_k"]
    dt_interior = t_interior - PHYS["T_amb_K"]
    bay_skin = wall_transient["outer_surface_k"]
    violations = [(mk, round(t, 1)) for mk, t in face_temps
                  if t > HILT_INS_MATS[mk]["t_max"]]
    struct_ok, sigma_mpa = hilt_bending_check(wall_m, scale)
    crucible_margin = 4173.0 - PHYS["chem_chamber_temp_k"]   # HfC T_melt
    return dict(
        grip_skin_k=grip["t_skin_k"], grip_skin_c=grip["t_skin_k"] - 273.15,
        grip_frac_out=grip["frac_out"], grip_q_w=grip["q_w"],
        bay_skin_k=bay_skin, bay_skin_c=bay_skin - 273.15,
        t_interior_k=t_interior, dt_interior_k=dt_interior,
        face_temps=face_temps, wall_face_temps=wall_faces,
        engine_wall_model=wall_transient["model"],
        wall_heat_j=wall_transient["wall_heat_j"],
        wall_heat_fraction_of_waste=(wall_transient["wall_heat_j"]
                                      / max(1e-30, rpt["waste_heat_w"] * rpt["engine_runtime_s"])),
        layer_violations=violations,
        struct_ok=struct_ok, sigma_mpa=sigma_mpa,
        crucible_margin_k=crucible_margin,
        engine_runtime_s=rpt["engine_runtime_s"],
        thermal_runtime_s=rpt["thermal_runtime_s"],
        bare_hand_safe=grip["t_skin_k"] <= PHYS["grip_skin_limit_k"],
        spec=HILT_HYBRID_SPEC,
    )


def hilt_mass_budget(spec=None):
    """Live-computed mass of EVERYTHING inside the hilt, part by part, at
    true scale -- the same inventory build_hilt() draws. This is what proves
    the <=3.0 lb spec rather than asserting it. Returns the line items plus
    the total and the margin against PHYS['hilt_mass_target_kg'].

    Honest scope note: this covers the hand-held hilt AS BUILT (chemical
    engine config). The arc-blade VARIANT in --system needs a 1.5 kg fuel
    charge + a 12 kg external pack (PHYS backpack_fuel_kg) -- those are
    separate systems, not this hilt, and the budget says so explicitly
    rather than hiding them.

    A spec dict (see _class_spec) re-prices the same inventory for a
    weight-class variant: option flags strip or keep the engine module,
    fusion reactor, cone, glove and cartridges, and the scale factor
    miniaturises the whole hilt (volumes ~s^3, areas ~s^2, insulation and
    wall gauges floored at their physical minima)."""
    spec = spec if spec is not None else {}
    sc = spec.get("scale", 1.0)
    D, P = DIMS, PHYS
    wall = spec.get("wall_mm", D["grip_wall_mm"]) * MM
    has_engine = spec.get("engine", True)
    has_fusion = spec.get("fusion", False)
    has_cone = spec.get("cone", True)
    has_glove = spec.get("glove", True)
    n_cart = spec.get("cartridges", D["cartridges"])
    grip_stack = spec.get("grip_stack", HILT_HYBRID_SPEC["grip_stack"])
    bay_stack = spec.get("bay_stack", HILT_HYBRID_SPEC["bay_stack"])
    buffer_kg = spec.get("buffer_kg", P["buffer_mass_kg"])
    pack_wh = spec.get("pack_wh", P["energy_bank_wh"])
    parts = []

    def annulus_vol(r_out, r_in, z0, z1):
        return math.pi * (r_out * r_out - r_in * r_in) * (z1 - z0)

    head_r = D["head_od_mm"] * MM / 2.0 * sc
    grip_r = D["grip_od_mm"] * MM / 2.0 * sc
    bay_r = (spec.get("bay_od_mm", D["engine_bay_od_mm"] * sc) * MM / 2.0)
    pom_r = D["pommel_od_mm"] * MM / 2.0 * sc
    head_l = D["head_len_mm"] * MM * sc
    z_grip0, z_eng0 = head_l, head_l + D["grip_len_mm"] * MM * sc
    z_pom0 = z_eng0 + D["engine_bay_len_mm"] * MM * sc
    z_end = z_pom0 + D["pommel_len_mm"] * MM * sc
    # -- miniaturization floors: insulation thickness is a THERMAL minimum,
    # not geometry, so undersized scaled sections bottom out at (wall +
    # stack + a working bore). A 0.4x hilt therefore keeps a proportionally
    # fat grip/bay -- honest, and it is what the ladder prices.
    _gst = sum(t for _, t in grip_stack) * MM
    _bst = sum(t for _, t in bay_stack) * MM
    grip_r = max(grip_r, wall + _gst + 0.010)               # 20 mm min bore dia
    if has_engine:
        bay_r = max(bay_r, wall + _bst
                    + D["combustor_d_mm"] * MM / 2.0 * sc + 0.002)
    rho_s = P["rho_shell_kg_m3"]

    # ---- structural shells (CFRP-PEEK40 braided tubes, per-section OD) ----
    parts.append(("head shell", annulus_vol(head_r, head_r - wall, 0.0, head_l) * rho_s))
    parts.append(("grip shell", annulus_vol(grip_r, grip_r - wall, z_grip0, z_eng0) * rho_s))
    parts.append(("engine-bay shell", annulus_vol(bay_r, bay_r - wall, z_eng0, z_pom0) * rho_s))
    pom_vol = (annulus_vol(pom_r, pom_r - wall, z_pom0, z_end)
               + math.pi * (pom_r - wall) ** 2 * wall)           # rear end cap
    parts.append(("pommel shell + cap", pom_vol * rho_s))

    # ---- heat-director cone (AlN frustum + aluminized liner) --------------
    cl = D["cone_len_mm"] * MM * sc
    rb = D["cone_base_od_mm"] * MM / 2.0 * sc
    rt = D["cone_tip_od_mm"] * MM / 2.0 * sc
    cw = D["cone_wall_mm"] * MM                  # fixed min gauge, not scaled
    slant = math.hypot(cl, rb - rt)
    cone_area = math.pi * (rb + rt) * slant                     # lateral area
    if has_cone:
        parts.append(("heat-director cone (AlN)",
                      cone_area * cw * P["rho_cone_kg_m3"] + 0.002))  # +struts+liner

    # ---- insulation stacks (annulus layers, inside -> out) -----------------
    def stack_mass(r_out0, z0, z1, stack):
        m, r = 0.0, r_out0 - wall
        for mat_key, t_mm in stack:
            t = t_mm * MM
            m += annulus_vol(r, r - t, z0, z1) * HILT_INS_MATS[mat_key]["rho"]
            r -= t
        return m
    parts.append(("grip insulation (G1-flex)",
                  stack_mass(grip_r, z_grip0, z_eng0, grip_stack)))
    if has_engine:
        parts.append(("bay insulation (B1-gradient)",
                      stack_mass(bay_r, z_eng0, z_pom0, bay_stack)))

    # ---- head internals ----------------------------------------------------
    parts.append(("aperture (sapphire)", 0.0013))
    parts.append(("lens (borosilicate)",
                  math.pi * (D["lens_d_mm"] * MM * sc / 2) ** 2
                  * D["lens_thick_mm"] * MM * sc * 2230.0))
    parts.append(("PhC + buffer chips", 0.0004))
    parts.append(("laser package (TO-3)", 0.004))
    parts.append(("TEC plate", 0.001))
    parts.append(("Al heatsink collar", 0.0007))
    parts.append(("spiral glass + piezo ring", 0.008))
    gl_t = D["graphene_layer_t_mm"] * MM
    parts.append(("graphene-diamond spreader",
                  annulus_vol(head_r - wall, head_r - wall - gl_t, 0.0, head_l)
                  * P["rho_graphene_kg_m3"]))
    blade_r = D["blade_d_mm"] * MM / 2.0 * sc
    tube_r = D["confine_tube_d_mm"] * MM / 2.0 * sc
    v_ring = 0.0
    for i in range(D["confine_rings"]):
        rr = blade_r + D["confine_ring_gap_mm"] * MM + i * (2 * tube_r + 0.0015)
        v_ring += 2 * math.pi ** 2 * rr * tube_r ** 2 * 0.45      # 45% fill
    parts.append(("confinement rings (Cu)", v_ring * 8960.0))

    # ---- engine-bay internals ----------------------------------------------
    comb_r = D["combustor_d_mm"] * MM / 2.0 * sc
    comb_len = D["combustor_len_mm"] * MM * sc
    if has_engine:
        parts.append(("combustor (Inconel)",
                      math.pi * comb_r ** 2 * comb_len * 0.55 * 8300.0))
    hfc_t = spec.get("hfc_t_mm", D["hfc_crucible_t_mm"]) * MM
    if has_engine:
        parts.append(("HfC crucible liner",
                      annulus_vol(comb_r + hfc_t, comb_r, -0.002, comb_len + 0.002)
                      * P["rho_hfc_kg_m3"]))
    coil_r = D["cavity_coil_od_mm"] * MM / 2.0 * sc
    ctube_r = D["cavity_tube_d_mm"] * MM / 2.0 * sc
    path = D["cavity_turns"] * 2 * math.pi * coil_r
    if has_engine:
        parts.append(("cavity coil (silica)",
                      math.pi * ctube_r ** 2 * path * 2200.0 + 0.008))
        parts.append(("shutter + actuator", 0.007))
        parts.append(("reactant cartridges (regenerable)",
                      n_cart * D["cartridge_mass_g"] / 1000.0 * sc ** 3 + 0.006))
    hp_vol = D["heat_pipe_count"] * math.pi * (D["heat_pipe_d_mm"] * MM / 2) ** 2 * 0.024 * sc
    if has_engine:
        parts.append(("heat pipes", hp_vol * 2100.0))
    fin_vol = (D["radiator_fins"] * D["radiator_fin_len_mm"] * MM * sc * 0.002
               * D["engine_bay_len_mm"] * MM * sc * 0.6)
    if has_engine:
        parts.append(("radiator fins (Al)", fin_vol * 2700.0))
        parts.append(("thermal buffer (%s)" % P["buffer_material"], buffer_kg))
        # No internal regenerator: a molten-salt alumina electrolyser is a
        # dock appliance, not a safe 15 g part inside a handheld hilt. The
        # sealed cartridges are removed/docked for regeneration.

    # ---- grip/pommel internals ----------------------------------------------
    # The energy bank is packaged in the grip bore (see hilt_packaging_report);
    # cartridges, docking manifold and any explicitly-assumed fusion brick are
    # in the pommel.
    parts.append(("energy bank (%.0f Wh Li-ion)" % pack_wh,
                  pack_wh / P["pack_wh_per_kg"]))
    if has_fusion:
        parts.append(("minuscule p-B11 reactor", P["fusion_reactor_mass_kg"]))
    parts.append(("driver PCB + button", 0.007))
    parts.append(("grip pads + seals + fasteners", 0.018 * sc ** 2))

    # ---- the worn thermal glove (areal build-up over the grip) --------------
    if has_glove:
        glv = thermal_glove_report()
        parts.append(("thermal glove (4-ply fabric)", glv["mass_kg"] * sc ** 2))

    total = sum(m for _, m in parts)
    return dict(
        parts=sorted(parts, key=lambda kv: -kv[1]),
        total_kg=total,
        total_lb=total * 2.20462,
        target_kg=P["hilt_mass_target_kg"],
        meets_target=total <= P["hilt_mass_target_kg"],
        margin_g=(P["hilt_mass_target_kg"] - total) * 1000.0,
        note=("arc-blade variant (--system) needs 1.5 kg fuel + a "
              f"{P['backpack_fuel_kg']:.0f} kg external pack -- a DIFFERENT system, not this hilt"),
        spec=spec,
    )


def hilt_packaging_report(spec=None):
    """Volumetric packaging audit for the handheld hilt.

    Mass closure alone is not sufficient: the parts also have to fit inside
    the real bores left after shell wall and insulation thicknesses. This
    report therefore distinguishes solid displaced volume (what must fit)
    from empty envelope volume (what a coil mostly is), and it checks the
    pommel/grip as well as the engine bay. The buffer volume uses the actual
    buffer material density rather than treating mass as volumeless."""
    spec = spec if spec is not None else {}
    sc = spec.get("scale", 1.0)
    D, P = DIMS, PHYS
    wall = spec.get("wall_mm", D["grip_wall_mm"]) * MM
    bay_stack = spec.get("bay_stack", HILT_HYBRID_SPEC["bay_stack"])
    grip_stack = spec.get("grip_stack", HILT_HYBRID_SPEC["grip_stack"])
    has_engine = spec.get("engine", True)
    has_fusion = spec.get("fusion", False)
    n_cart = spec.get("cartridges", D["cartridges"])
    buffer_kg = spec.get("buffer_kg", P["buffer_mass_kg"])
    pack_wh = spec.get("pack_wh", P["energy_bank_wh"])

    def cyl_cm3(r_m, len_m):
        return math.pi * r_m * r_m * len_m * 1e6

    def annulus_cm3(r_out_m, r_in_m, len_m):
        return math.pi * (r_out_m ** 2 - r_in_m ** 2) * len_m * 1e6

    # ---- available bores ----------------------------------------------------
    # Use the same minimum-bore floor as the mass budget: below a certain
    # scale the combustor + crucible + fixed wall/insulation gauges simply
    # cannot shrink with the cosmetic hilt scale.
    bay_len = D["engine_bay_len_mm"] * MM * sc
    bay_stack_t = sum(t for _, t in bay_stack) * MM
    comb_r_floor = D["combustor_d_mm"] * MM / 2.0 * sc
    bay_nominal_r = spec.get("bay_od_mm", D["engine_bay_od_mm"] * sc) * MM / 2.0
    bay_r_out = (max(bay_nominal_r,
                     wall + bay_stack_t + comb_r_floor + 0.002)
                 if has_engine else bay_nominal_r)
    bay_r_in = bay_r_out - wall - bay_stack_t
    bay_bore_cm3 = cyl_cm3(bay_r_in, bay_len) if bay_r_in > 0 else 0.0

    pom_r_in = D["pommel_od_mm"] * MM / 2.0 * sc - wall
    pom_len = D["pommel_len_mm"] * MM * sc - wall       # rear cap consumes one wall
    pommel_bore_cm3 = cyl_cm3(pom_r_in, pom_len) if pom_r_in > 0 else 0.0

    grip_len = D["grip_len_mm"] * MM * sc
    grip_stack_t = sum(t for _, t in grip_stack) * MM
    grip_r_out = max(D["grip_od_mm"] * MM / 2.0 * sc,
                     wall + grip_stack_t + 0.010)
    grip_r_in = grip_r_out - wall - grip_stack_t
    grip_bore_cm3 = cyl_cm3(grip_r_in, grip_len) if grip_r_in > 0 else 0.0

    # ---- engine-bay solid displaced volumes ---------------------------------
    comb_r = D["combustor_d_mm"] * MM / 2.0 * sc
    comb_len = D["combustor_len_mm"] * MM * sc
    combustor_cm3 = (cyl_cm3(comb_r, comb_len) * 0.55
                     if has_engine else 0.0)               # same fill model as mass budget
    hfc_t = spec.get("hfc_t_mm", D["hfc_crucible_t_mm"]) * MM
    hfc_cm3 = (annulus_cm3(comb_r + hfc_t, comb_r, comb_len + 0.004 * sc)
               if has_engine else 0.0)
    coil_r = D["cavity_coil_od_mm"] * MM / 2.0 * sc
    ctube_r = D["cavity_tube_d_mm"] * MM / 2.0 * sc
    path = D["cavity_turns"] * 2.0 * math.pi * coil_r
    # waveguide material plus a conservative 3 cm^3 support/feedthrough allowance
    coil_cm3 = (cyl_cm3(ctube_r, path) + 3.0 * sc ** 3) if has_engine else 0.0
    shutter_cm3 = 2.0 * sc ** 3 if has_engine else 0.0
    hp_cm3 = ((D["heat_pipe_count"] * math.pi * (D["heat_pipe_d_mm"] * MM / 2.0) ** 2
               * 0.024 * sc) * 1e6 if has_engine else 0.0)
    buffer_cm3 = buffer_kg / P["buffer_density_kg_m3"] * 1e6 if has_engine else 0.0
    plumbing_reserve_cm3 = 2.5 * sc ** 3 if has_engine else 0.0
    bay_items = [
        ("thermal buffer", buffer_cm3),
        ("combustor structure", combustor_cm3),
        ("HfC crucible", hfc_cm3),
        ("cavity waveguide + supports", coil_cm3),
        ("shutter/actuator allowance", shutter_cm3),
        ("heat pipes", hp_cm3),
        ("valves/feedthrough reserve", plumbing_reserve_cm3),
    ]
    bay_solid_cm3 = sum(v for _, v in bay_items)
    bay_packing = bay_solid_cm3 / bay_bore_cm3 if bay_bore_cm3 > 0 else float("inf")
    # Solid-volume closure is necessary but not sufficient: the largest rigid
    # cylindrical envelope must also fit through the bore with assembly
    # clearance. The coil radius is the helix centreline radius plus its tube.
    core_envelope_radius_m = max(
        comb_r + hfc_t,
        coil_r + ctube_r,
    ) if has_engine else 0.0
    bay_radial_clearance_mm = (bay_r_in - core_envelope_radius_m) * 1000.0
    bay_radial_fit = (not has_engine) or bay_radial_clearance_mm >= 0.5
    # 85% is a practical upper limit for conformal machined parts once wiring,
    # gas passages, expansion gaps and assembly clearance are included.
    bay_fit = bay_packing <= 0.85 and bay_radial_fit

    # ---- pommel solid displaced volumes --------------------------------------
    cart_r = D["cartridge_d_mm"] * MM / 2.0 * sc
    cart_len = D["cartridge_len_mm"] * MM * sc
    cartridge_cm3 = n_cart * cyl_cm3(cart_r, cart_len) * 1.35   # + rack shells/valves
    fusion_cm3 = P["fusion_reactor_volume_cm3"] if has_fusion else 0.0
    pommel_reserve_cm3 = 8.0 * sc ** 3                         # wiring, cap, feed manifold
    pommel_items = [
        ("reactant cartridge rack", cartridge_cm3),
        ("optional assumed fusion reactor", fusion_cm3),
        ("wiring/manifold/docking reserve", pommel_reserve_cm3),
    ]
    pommel_solid_cm3 = sum(v for _, v in pommel_items)
    pommel_packing = pommel_solid_cm3 / pommel_bore_cm3 if pommel_bore_cm3 > 0 else float("inf")
    cart_spacing_m = cart_r + 0.0005 * sc
    cart_rack_radius_m = (max(0, n_cart - 1) * cart_spacing_m + cart_r)
    cart_radial_clearance_mm = (pom_r_in - cart_rack_radius_m) * 1000.0
    cart_radial_fit = n_cart == 0 or cart_radial_clearance_mm >= 0.5
    pommel_fit = pommel_packing <= 0.85 and cart_radial_fit

    # ---- grip energy bank -----------------------------------------------------
    pack_cm3 = pack_wh / P["pack_wh_per_l"] * 1000.0
    grip_reserve_cm3 = 12.0 * sc ** 3                        # busbar, BMS, wiring, button pass-through
    grip_solid_cm3 = pack_cm3 + grip_reserve_cm3
    grip_packing = grip_solid_cm3 / grip_bore_cm3 if grip_bore_cm3 > 0 else float("inf")
    grip_fit = grip_packing <= 0.85
    # A single rigid cylinder of the specified diameter is only a visual proxy;
    # a real pack would be a conformal cell array. Still report the proxy clearance.
    cylinder_clearance_mm = (2.0 * grip_r_in - D["supercap_d_mm"] * MM * sc) * 1000.0

    return dict(
        bay_bore_cm3=bay_bore_cm3, bay_solid_cm3=bay_solid_cm3,
        bay_packing_fraction=bay_packing, bay_fit=bay_fit, bay_items=bay_items,
        bay_inner_radius_mm=bay_r_in * 1000.0,
        core_envelope_radius_mm=core_envelope_radius_m * 1000.0,
        bay_radial_clearance_mm=bay_radial_clearance_mm,
        bay_radial_fit=bay_radial_fit,
        pommel_bore_cm3=pommel_bore_cm3, pommel_solid_cm3=pommel_solid_cm3,
        pommel_packing_fraction=pommel_packing, pommel_fit=pommel_fit,
        pommel_items=pommel_items, pommel_inner_radius_mm=pom_r_in * 1000.0,
        cartridge_rack_radius_mm=cart_rack_radius_m * 1000.0,
        cartridge_radial_clearance_mm=cart_radial_clearance_mm,
        cartridge_radial_fit=cart_radial_fit,
        grip_bore_cm3=grip_bore_cm3, grip_solid_cm3=grip_solid_cm3,
        grip_packing_fraction=grip_packing, grip_fit=grip_fit,
        pack_volume_cm3=pack_cm3, grip_inner_radius_mm=grip_r_in * 1000.0,
        proxy_cylinder_clearance_mm=cylinder_clearance_mm,
        buffer_volume_cm3=buffer_cm3,
        all_fit=bay_fit and pommel_fit and grip_fit,
        note=("solid displacement audit: empty coil envelope volume is not counted "
              "as occupied, but the dense buffer is; cartridges live in the pommel "
              "rack rather than overlapping the bay insulation"),
    )


# =============================================================================
# OAM: the blade is a twisted shaft of light (orbital angular momentum)
# =============================================================================

def oam_topological_charge(blade_d_mm=None, wavelength_m=None):
    """Topological charge l of the modelled optical-vortex mode.

    l is an input design choice of a spiral phase plate/fork hologram/chiral
    mode converter: the azimuthal phase is exp(i l phi). It is NOT determined
    by the blade diameter or by the visible macroscopic hilt spiral. The
    visual three-arm structure is only a symbolic representation of the chosen
    l=3 mode."""
    return PHYS.get("oam_topological_charge", 3)


def oam_angular_momentum_per_photon_js(topological_charge=1):
    """Each photon in an LG_l mode carries l*hbar of orbital angular momentum
    (Allen et al., PRL 45, 8265, 1992). Units are J*s, not J."""
    return topological_charge * hbar


def oam_angular_momentum_per_photon_j(topological_charge=1):
    """Backward-compatible alias; despite the legacy name the value is J*s."""
    return oam_angular_momentum_per_photon_js(topological_charge)


def oam_torque_on_target_nm(blade_power_w, topological_charge=1, wavelength_m=None):
    """Torque exerted by the twisted blade on an absorbing target. The OAM
    flux is l * P / omega (angular momentum per unit time), where omega is
    the optical frequency. This is the 'twist' a target feels -- real, measured
    in optical-tweezer experiments (He, Friese, Heckenberg & Rubinsztein-Dunlop,
    Nature 375, 676, 1995)."""
    wavelength_m = PHYS["wavelength_nm"] * NM if wavelength_m is None else wavelength_m
    omega = 2.0 * math.pi * c / wavelength_m
    return topological_charge * blade_power_w / omega


def spiral_phc_pitch_m(topological_charge=1, blade_d_mm=None):
    """Axial pitch of the *macroscopic visual/structural* spiral in the hilt.

    This is a display/mechanical layout convention (pi D / l), not the pitch
    of the optical helical phase surface and not a derivation of the OAM
    charge. Real OAM generation is performed by wavelength-scale phase
    structures; the large glass spiral is symbolic alignment packaging."""
    blade_d_mm = DIMS["blade_d_mm"] if blade_d_mm is None else blade_d_mm
    return math.pi * blade_d_mm * MM / max(1, topological_charge)


def spiral_phc_twist_rate_rad_m(topological_charge=1, blade_d_mm=None):
    """Twist rate (rad/m) of the macroscopic structural/display spiral."""
    pitch = spiral_phc_pitch_m(topological_charge, blade_d_mm)
    return 2.0 * math.pi / pitch if pitch > 0 else 0.0


def oam_phase_pitch_m(topological_charge=1, wavelength_m=None):
    """Axial pitch of the helical *optical phase surface* for exp(i l phi).

    Phase is k z + l phi - omega t. Following one phase surface through a
    full azimuthal turn advances z by l lambda. This is independent of blade
    diameter and is the correct scale for the optical phase-front rotation
    rate."""
    wavelength_m = PHYS["wavelength_nm"] * NM if wavelength_m is None else wavelength_m
    return abs(topological_charge) * wavelength_m


def phc_mirror_reflectivity_db(mirror_len_m=None, a_stop_m=None, gap_ratio=None):
    """Reflectivity of the band-edge mirror that keeps the stopped column from
    running off forward -- the physical implementation of 'the binding will not
    let it run off'. Past the stop line the lattice enters the photonic band
    gap: there is no guided mode at the operating wavelength, so the field
    decays evanescently through the mirror section.

    For a 1D periodic structure the per-period field reflection coefficient is
    r = (pi/4) * (gap/midgap) (Joannopoulos, 'Photonic Crystals' ch. 4, and
    Sipe & Van 1996). N periods give R = tanh^2(N * arctanh(r)) -- the standard
    Bragg-mirror result. For a 20% gap and ~18 periods (4 um / 216 nm) this
    gives ~50 dB: the forward wall is a hard mirror, and the only way light
    escapes is through the switched release gate, not by leaking through."""
    a_stop_m = phc_bandedge_lattice_m() if a_stop_m is None else a_stop_m
    mirror_len_m = DIMS["buf_mirror_len_um"] * UM if mirror_len_m is None else mirror_len_m
    gap_ratio = PHYS["phc_gap_ratio"] if gap_ratio is None else gap_ratio
    n_periods = mirror_len_m / a_stop_m
    # per-period field reflection coefficient (1D PhC, Joannopoulos ch. 4)
    r_per = (math.pi / 4.0) * gap_ratio
    if r_per >= 1.0:
        return float("inf")
    # total reflectivity of N periods: R = tanh^2(N * arctanh(r))
    r_total = math.tanh(n_periods * math.atanh(r_per)) ** 2
    if r_total >= 1.0:
        return float("inf")
    return -10.0 * math.log10(1.0 - r_total)


def fabric_transient_burn_time_s(plies, exposure_w_m2, t_burn_k,
                                 t_amb_k, mode="heat_flux",
                                 fixed_outer_k=None, n_cells=80,
                                 max_seconds=180.0,
                                 outer_failure_k=None, return_detail=False,
                                 dt_s=None):
    """Small finite-volume transient through a multilayer fabric layup.

    ``plies`` are ordered outer-to-inner as (name, thickness_mm, k, kg/m2,
    cp). This replaces the old lumped-fabric heat-capacity approximation,
    which both used the wrong absorptivity for the TPP mixed radiant/
    convective exposure and ignored the finite diffusion time through the
    aerogel batt. The inner face is treated as adiabatic (conservative skin-
    contact limit); the outer face receives either a constant heat flux or a
    fixed contact temperature. It is still a 1-D protective-clothing
    approximation, but the diffusion physics and units are real."""
    if exposure_w_m2 < 0.0 or n_cells < 12:
        return 0.0
    total_t_m = sum(p[1] for p in plies) * MM
    dx = total_t_m / n_cells
    # cumulative layer boundaries, robust to rounding
    bounds = [0.0]
    for p in plies:
        bounds.append(bounds[-1] + p[1] * MM)
    k = np.empty(n_cells)
    rho_cp = np.empty(n_cells)
    x = (np.arange(n_cells) + 0.5) * dx
    for (name, tmm, kk, gsm, cp), lo, hi in zip(plies, bounds[:-1], bounds[1:]):
        sel = (x >= lo) & (x < hi if hi < total_t_m else x <= hi)
        rho = gsm / max(tmm * MM, 1e-9)       # gsm is actually kg/m2 here
        k[sel] = kk
        rho_cp[sel] = max(rho * cp, 1.0)
    # harmonic-mean interface conductivity. The explicit stability limit is
    # needlessly strict for a mm-thick fabric, so integrate the linear finite-
    # volume system with backward Euler and a factored tridiagonal matrix.
    kf = 2.0 * k[:-1] * k[1:] / np.maximum(k[:-1] + k[1:], 1e-30)
    if not np.all(np.isfinite(kf)) or np.any(kf <= 0.0):
        return float("inf")

    fixed = mode == "fixed_outer" and fixed_outer_k is not None
    start = 0
    nn = n_cells
    a_lo = np.zeros(nn - 1)
    a_diag = np.zeros(nn)
    a_hi = np.zeros(nn - 1)
    source = np.zeros(nn)

    # Continuous coefficients of dT/dt = A T + source for the finite-volume
    # nodes. Positive face flux is inward (increasing cell index).
    boundary_coef = (2.0 * k[0] / (dx * dx)) if fixed else 0.0
    for j in range(nn):
        i = start + j
        rcv = rho_cp[i]
        in_coef = kf[i - 1] / (dx * dx) if i > 0 else boundary_coef
        out_coef = kf[i] / (dx * dx) if i < n_cells - 1 else 0.0
        a_diag[j] = -(in_coef + out_coef) / rcv
        if j > 0:
            a_lo[j - 1] = in_coef / rcv
        elif fixed:
            source[j] += in_coef * fixed_outer_k / rcv
        if j < nn - 1:
            a_hi[j] = out_coef / rcv
        if i == 0 and not fixed:
            source[j] += exposure_w_m2 / (rcv * dx)

    if dt_s is None:
        # Accuracy, not stability, sets the step (backward Euler is stable for
        # any dt). Do not let the arbitrary max_seconds horizon coarsen the
        # integration: use a fraction of the fastest cell diffusion time.
        cell_diffusion_s = np.min(rho_cp * dx * dx / k)
        dt = min(max_seconds / 3000.0, 1.0 * float(cell_diffusion_s))
    else:
        dt = float(dt_s)
    if dt <= 0.0 or not math.isfinite(dt):
        return float("inf")
    be_diag = 1.0 - dt * a_diag
    be_lo = -dt * a_lo
    be_hi = -dt * a_hi

    # Factor the constant backward-Euler tridiagonal matrix once.
    cprime = np.zeros(max(nn - 1, 1))
    pivot = np.zeros(nn)
    pivot[0] = be_diag[0]
    if nn > 1:
        cprime[0] = be_hi[0] / pivot[0]
    for i in range(1, nn):
        pivot[i] = be_diag[i] - be_lo[i - 1] * cprime[i - 1]
        if i < nn - 1:
            cprime[i] = be_hi[i] / pivot[i]
    if np.any(np.abs(pivot) < 1e-30) or not np.all(np.isfinite(pivot)):
        return float("inf")

    def solve_be(rhs):
        y = np.empty(nn)
        y[0] = rhs[0] / pivot[0]
        for i in range(1, nn):
            y[i] = (rhs[i] - be_lo[i - 1] * y[i - 1]) / pivot[i]
        xout = np.empty(nn)
        xout[-1] = y[-1]
        for i in range(nn - 2, -1, -1):
            xout[i] = y[i] - cprime[i] * xout[i + 1]
        return xout

    t = np.full(n_cells, t_amb_k, dtype=float)
    time_s = 0.0
    t_outer_failure_s = None
    n_steps = int(math.ceil(max_seconds / dt))
    scipy_solver = None
    if _sp_diags is not None and _sp_factorized is not None:
        try:
            mat = _sp_diags((be_lo, be_diag, be_hi), (-1, 0, 1), format="csc")
            scipy_solver = _sp_factorized(mat)
        except Exception:
            scipy_solver = None

    def step_be(rhs):
        if scipy_solver is not None:
            return scipy_solver(rhs)
        return solve_be(rhs)

    for _ in range(n_steps):
        prev_inner = float(t[-1])
        prev_outer = float(t[0])
        rhs = t[start:].copy() + dt * source
        t[start:] = step_be(rhs)
        step_end_s = time_s + dt
        time_s = step_end_s
        if (t_outer_failure_s is None and outer_failure_k is not None
                and t[0] >= outer_failure_k):
            denom = float(t[0]) - prev_outer
            frac = ((outer_failure_k - prev_outer) / denom) if denom > 0.0 else 1.0
            t_outer_failure_s = step_end_s - dt + max(0.0, min(1.0, frac)) * dt
        if t[-1] >= t_burn_k:
            denom = float(t[-1]) - prev_inner
            frac = ((t_burn_k - prev_inner) / denom) if denom > 0.0 else 1.0
            t_cross_s = step_end_s - dt + max(0.0, min(1.0, frac)) * dt
            if return_detail:
                return dict(t_inner_burn_s=t_cross_s,
                            t_outer_failure_s=t_outer_failure_s,
                            outer_failure_k=outer_failure_k,
                            outer_temp_k=float(t[0]), inner_temp_k=float(t[-1]))
            return t_cross_s
    if return_detail:
        return dict(t_inner_burn_s=float("inf"),
                    t_outer_failure_s=t_outer_failure_s,
                    outer_failure_k=outer_failure_k,
                    outer_temp_k=float(t[0]), inner_temp_k=float(t[-1]))
    return float("inf")


def _compute_thermal_glove_report():
    """The 4-ply fabric thermal glove -- a real NFPA-1971-style layup of the
    same ply classes used in structural/proximity firefighting gear, plus an
    aerogel-felt batt of the Aspen Spaceloft glove-liner class:

      out -> in:  aluminized PBI/para-aramid shell (radiant shield + flame
                  contact face),
                  aerogel-felt insulating batt,
                  PTFE moisture barrier (stops steam/scald transfer),
                  Nomex/aramid knit liner (comfort + char-stable contact).

    Ratings computed live: TPP-style (NFPA 1971 -- cal/cm^2 to a Stoll
    second-degree burn under the standardized 2 cal/cm^2-s exposure), an
    ASTM F1060-style contact-conduction time against the 400 K radiator
    fin pack, time-to-burn under the blade's ACTUAL radiant flux at the
    hand's standoff, and the steady hand-side temperature over the grip.

    Honest role split: the glove is NOT the primary grip insulation -- the
    hilt's own hybrid stack already holds the grip at ~302 K, bare-hand
    safe (hilt_hybrid_stack_report). The glove's real jobs are (a) radiant
    shielding against incidental blade exposure, (b) contact protection
    against the 400 K fin pack and (c) comfort/abrasion. At the blade's
    full MW-class radiant flux at closest grip geometry its rating is only
    sub-second, which the model reports rather than hiding -- no real fabric
    stops that flux."""
    plies = [
        ("aluminized PBI/para-aramid outer shell",
         DIMS["glove_shell_t_mm"], PHYS["glove_shell_k_w_mk"],
         PHYS["glove_shell_gsm"], 1400.0),
        ("aerogel-felt insulating batt",
         DIMS["glove_aerogel_t_mm"], PHYS["glove_aerogel_k_w_mk"],
         PHYS["glove_aerogel_gsm"], 840.0),
        ("PTFE moisture barrier",
         DIMS["glove_barrier_t_mm"], PHYS["glove_barrier_k_w_mk"],
         PHYS["glove_barrier_gsm"], 1050.0),
        ("Nomex/aramid knit liner",
         DIMS["glove_liner_t_mm"], PHYS["glove_liner_k_w_mk"],
         PHYS["glove_liner_gsm"], 1300.0),
    ]
    t_total_mm = sum(p[1] for p in plies)
    gsm_total = sum(p[3] for p in plies)
    r_m2kw = sum(t * MM / k for _, t, k, _, _ in plies)
    c_areal = sum(g * cp for _, _, _, g, cp in plies)
    k_eff = t_total_mm * MM / r_m2kw
    grip_r = DIMS["grip_od_mm"] * MM / 2.0
    glove_len = DIMS["grip_len_mm"] * MM + DIMS["glove_cuff_len_mm"] * MM
    area_m2 = 2.0 * math.pi * (grip_r + t_total_mm * MM * 0.5) * glove_len
    mass_kg = area_m2 * gsm_total

    t_burn_k = 328.15                 # ~55 C Stoll second-degree threshold
    t_pain_k = 317.15                 # ~44 C pain threshold

    # RATING 1 -- TPP-style: standard 2 cal/cm^2-s combined exposure. NFPA's
    # exposure is roughly half radiant and half convective; the aluminized
    # shell can reflect the radiant half but not the convective half.
    q_tpp = 2.0 * 41868.0                                    # W/m^2
    absorbed_frac_tpp = 0.5 + 0.5 * PHYS["gauntlet_emissivity"]
    q_to_liner = q_tpp * absorbed_frac_tpp
    t_tpp_s = fabric_transient_burn_time_s(
        plies, q_to_liner, t_burn_k, PHYS["T_amb_K"], mode="heat_flux")
    tpp_cal_cm2 = 2.0 * t_tpp_s

    # RATING 2 -- ASTM-F1060-style fixed-temperature contact conduction vs
    # the 400 K radiator fin pack.
    q_contact = (PHYS["radiator_temp_k"] - PHYS["T_amb_K"]) / r_m2kw
    t_contact_s = fabric_transient_burn_time_s(
        plies, 0.0, t_burn_k, PHYS["T_amb_K"], mode="fixed_outer",
        fixed_outer_k=PHYS["radiator_temp_k"])
    t_pain_s = fabric_transient_burn_time_s(
        plies, 0.0, t_pain_k, PHYS["T_amb_K"], mode="fixed_outer",
        fixed_outer_k=PHYS["radiator_temp_k"])

    # RATING 3 -- the blade's real radiant flux at the hand's standoff
    p_rad, _ = blade_power_budget(DIMS["blade_len_m"], DIMS["blade_d_mm"] * MM,
                                  PHYS["plasma_temp_K"], PHYS["blade_emissivity_upper"])
    # Geometry-derived nearest approach, shared with the system-level audit.
    rho_hand, axial_hand = blade_hand_standoff_components_m(DIMS["blade_d_mm"], t_total_mm)
    standoff_m = math.hypot(rho_hand, axial_hand)
    flux_hand = blade_radiant_flux_w_m2(p_rad, DIMS["blade_len_m"],
                                        rho_hand, PHYS["sheath_forward_frac"],
                                        axial_offset_m=axial_hand)
    # Power-consistent comparison: the toy plasma-arc scaling point dissipates
    # much less power than a blackbody blade surface at the same temperature.
    # Keep both so the conservative exposure is not mistaken for a consistent
    # operating point.
    opt_arc = optimize_saber()
    flux_arc_consistent = blade_radiant_flux_w_m2(
        opt_arc["p_arc_w"], DIMS["blade_len_m"], rho_hand, PHYS["sheath_forward_frac"],
        axial_offset_m=axial_hand)
    blade_detail = fabric_transient_burn_time_s(
        plies, flux_hand * PHYS["gauntlet_emissivity"], t_burn_k,
        PHYS["T_amb_K"], mode="heat_flux", max_seconds=5.0,
        outer_failure_k=PHYS["glove_outer_degrade_k"], return_detail=True)
    t_blade_skin_burn_s = blade_detail["t_inner_burn_s"]
    t_blade_outer_degrade_s = (blade_detail["t_outer_failure_s"]
                               if blade_detail["t_outer_failure_s"] is not None
                               else float("inf"))
    # Protection ends at whichever happens first: skin-side burn injury or
    # loss of the outer aluminized/PBI face that the low absorptivity assumes.
    t_blade_burn_s = min(t_blade_skin_burn_s, t_blade_outer_degrade_s)

    # steady hand-side temperature over the grip (series R to ambient air)
    hyb = hilt_hybrid_stack_report()
    r_amb = 1.0 / 10.0            # free-convection film, m^2-K/W
    hand_temp_k = ((hyb["grip_skin_k"] / r_m2kw + PHYS["T_amb_K"] / r_amb)
                   / (1.0 / r_m2kw + 1.0 / r_amb))

    return dict(
        plies=[(n, t, k, g) for n, t, k, g, _ in plies],
        t_total_mm=t_total_mm, gsm_total=gsm_total,
        r_m2kw=r_m2kw, c_areal_j_m2k=c_areal, k_eff_w_mk=k_eff,
        area_m2=area_m2, mass_kg=mass_kg,
        tpp_cal_cm2=tpp_cal_cm2, t_tpp_s=t_tpp_s,
        tpp_absorbed_fraction=absorbed_frac_tpp,
        t_contact_burn_s=t_contact_s, t_contact_pain_s=t_pain_s,
        q_contact_steady_w_m2=q_contact,
        transient_model="1-D finite-volume multilayer diffusion, adiabatic skin-side approximation",
        flux_hand_w_m2=flux_hand,
        flux_hand_is_blackbody_upper_envelope=True,
        flux_hand_not_arc_power_consistent=True,
        flux_arc_power_consistent_w_m2=flux_arc_consistent,
        blackbody_to_arc_flux_ratio=(flux_hand / flux_arc_consistent
                                     if flux_arc_consistent > 0 else float("inf")),
        t_blade_burn_s=t_blade_burn_s,
        t_blade_skin_burn_s=t_blade_skin_burn_s,
        t_blade_outer_degrade_s=t_blade_outer_degrade_s,
        blade_outer_temp_at_skin_burn_k=blade_detail["outer_temp_k"],
        blade_skin_burn_physically_reachable=(t_blade_skin_burn_s < t_blade_outer_degrade_s),
        blade_outer_temp_is_extrapolated=True,
        hand_temp_k=hand_temp_k, hand_temp_c=hand_temp_k - 273.15,
        standoff_m=standoff_m,
        note=("only sub-second protection against a conservative blackbody upper-envelope "
              "blade flux at closest grip geometry (not the lower power-consistent arc flux) -- "
              "its real duties are incidental flashes at greater distance, the 400 K fin pack, "
              "and comfort"),
    )


_GLOVE_CACHE = None


def thermal_glove_report():
    """Cached fabric-glove report. The finite-volume transient is fixed for
    the immutable PHYS/DIMS design point, so do not rerun hundreds of
    thousands of explicit steps for every overlay, audit and test."""
    global _GLOVE_CACHE
    if _GLOVE_CACHE is None:
        _GLOVE_CACHE = _compute_thermal_glove_report()
    return dict(_GLOVE_CACHE)


def gauntlet_thermal_report():
    """Legacy-shaped report for the on-hilt glove wrap -- now backed by the
    real 4-ply fabric glove model (thermal_glove_report). Keeps every key
    the renderer, prints and audit use, PLUS the aliases several call sites
    silently .get()ed (they were reading 0.0 before this fix: 'thickness_mm',
    'peltier_w', 'k_w_mk')."""
    g = thermal_glove_report()
    grip_r = DIMS["grip_od_mm"] * MM / 2.0
    grip_len = DIMS["grip_len_mm"] * MM
    gauntlet_area = 2.0 * math.pi * grip_r * grip_len
    gauntlet_t = PHYS["gauntlet_thickness_mm"] * MM
    k_gauntlet = PHYS["gauntlet_k_w_mk"]
    r_gauntlet = gauntlet_t / (k_gauntlet * gauntlet_area)
    # The hilt laser heat is generated in the emitter head; it is not a heat
    # source flowing inward through the glove. The old series-resistance dT
    # therefore described a nonexistent geometry and is not reported as a
    # gauntlet benefit. The credible hand temperature comes from the fabric
    # glove + hilt grip thermal model below.
    peltier_w = PHYS["gauntlet_active_cooling_w"]
    optional_peltier_w = PHYS.get("gauntlet_active_cooling_optional_w", 0.0)
    peltier_cop = 1.5       # optimistic small-dT thermoelectric COP
    peltier_input_w = (optional_peltier_w / peltier_cop
                       if optional_peltier_w > 0 else 0.0)
    peltier_hot_side_w = optional_peltier_w + peltier_input_w
    # Natural convection + radiation from the glove-sized outer surface at a
    # already-warm 320 K. A thin fabric glove has nowhere to dump the TEC hot
    # side; this is why the old unconstrained 'cool hand' result was an artifact.
    peltier_rejection_capacity_w = radiator_dissipation_w(
        gauntlet_area, 320.0, PHYS["T_amb_K"], 0.85, 10.0)
    peltier_rejection_ok = peltier_rejection_capacity_w >= peltier_hot_side_w
    hand_temp_k = g["hand_temp_k"]
    # Conservative upper bound: closest-approach blade flux over half the
    # glove's cylindrical area (a crude projected-area factor). This replaces
    # the old geometry-free blackbody calculation, which implicitly put the
    # 3800 K combustor outside the glove with a 100% view factor.
    rad_heat_w = g["flux_hand_w_m2"] * gauntlet_area * 0.5
    rad_blocked_w = rad_heat_w * (1.0 - PHYS["gauntlet_emissivity"])
    rad_absorbed_w = rad_heat_w * PHYS["gauntlet_emissivity"]
    return dict(
        gauntlet_thickness_mm=gauntlet_t * 1000.0,
        thickness_mm=gauntlet_t * 1000.0,
        k_gauntlet_w_mk=k_gauntlet,
        k_w_mk=k_gauntlet,
        gauntlet_area_m2=gauntlet_area,
        r_gauntlet_k_per_w=r_gauntlet,
        peltier_cooling_w=peltier_w,
        peltier_w=peltier_w,
        optional_peltier_cooling_w=optional_peltier_w,
        peltier_cop=peltier_cop,
        peltier_electrical_input_w=peltier_input_w,
        peltier_hot_side_w=peltier_hot_side_w,
        peltier_rejection_capacity_w=peltier_rejection_capacity_w,
        peltier_rejection_ok=peltier_rejection_ok,
        active_cooling_status=("DISABLED -- optional 50 W TEC cannot reject its hot-side "
                               "heat through a glove-sized passive surface"),
        hand_temp_k=hand_temp_k,
        hand_temp_c=hand_temp_k - 273.15,
        hand_feels_cool=(hand_temp_k <= PHYS["T_amb_K"] + 4.0),
        rad_heat_incident_w=rad_heat_w,
        rad_heat_incident_upper_w=rad_heat_w,
        rad_blocked_w=rad_blocked_w,
        rad_absorbed_w=rad_absorbed_w,
        rad_blockade_pct=100.0 * rad_blocked_w / max(1.0, rad_heat_w),
        radiation_note=("high reflectance does not imply safety: the small absorbed fraction "
                        "of the closest-approach blade flux still destroys the outer face in ms"),
        is_thin=(gauntlet_t * 1000.0 < 5.0),
        glove=g,
        description="4-ply fabric thermal glove (NFPA-1971-style layup): aluminized PBI/aramid shell + aerogel-felt batt + PTFE moisture barrier + Nomex knit liner",
    )


def micro_fusion_reactor_report():
    """The OPTIONAL, assumed minuscule p-B11 fusion reactor in the hilt
    base (180 g, 12 cm^3 at the current spec). It is a supplemental-power
    what-if, not a buildable component: handheld net-energy p-B11 has
    never been demonstrated. In this what-if it could power auxiliary hotel
    loads (EIT control, PhC tuning or active cooling). It is not in the
    non-fictional baseline, is not required for dock-powered regeneration,
    and the chemical engine still creates the light.

    Aneutronic p-B11 means essentially no neutron production -- the
    charged-particle waste is helium (alpha particles), carried to the
    heat pipes and radiator. The power/mass bookkeeping below is real
    reaction energetics; the existence of this miniaturised reactor is
    explicitly tagged ASSUMED."""
    p_thermal = PHYS["fusion_reactor_power_w"]
    eta = PHYS["fusion_reactor_eta"]
    p_electric = p_thermal * eta
    p_waste = p_thermal - p_electric
    # fuel consumption: each reaction = 8.7 MeV = 1.39e-12 J
    e_per_reaction = PHYS["pb11_energy_mev"] * 1e6 * ECHARGE
    reactions_per_s = p_thermal / e_per_reaction
    # mass per reaction: 1 proton + 1 boron-11 nucleus = 12.01713 u
    mass_per_reaction = 12.01713 * 1.66053907e-27
    fuel_kg_s = reactions_per_s * mass_per_reaction
    fuel_ug_s = fuel_kg_s * 1e9
    # runtime on 1g fuel
    fuel_load_kg = 0.001  # 1g
    runtime_s = fuel_load_kg / fuel_kg_s if fuel_kg_s > 0 else float("inf")
    # Compare against the chemical optical chain only descriptively; thermal
    # reactor watts and coherent optical watts are different quantities and
    # must not be added into a fake "total power".
    feas = full_feasibility_report()
    p_chem = feas["p_chem_w"]
    # If the assumed reactor were present, its waste heat would add to the
    # thermal load. The radiator already cannot handle the chemical waste
    # alone, so this is a liability as much as a power source; it is another
    # reason the reactor is not part of the baseline.
    total_waste_w = feas["waste_heat_w"] + p_waste
    fusion_waste_fraction = p_waste / total_waste_w if total_waste_w > 0 else 0.0
    # size check: does it fit in the pommel?
    pommel_vol_cm3 = (math.pi * (DIMS["pommel_od_mm"] / 2.0) ** 2
                      * DIMS["pommel_len_mm"]) / 1000.0   # mm^3 -> cm^3
    reactor_vol_cm3 = PHYS["fusion_reactor_volume_cm3"]
    fits_in_pommel = reactor_vol_cm3 < pommel_vol_cm3 * 0.4  # 40% of pommel
    # mass check: is it fightable?
    mass_kg = PHYS["fusion_reactor_mass_kg"]
    is_fightable = mass_kg < 0.3  # under 300g = fightable
    # aneutronic check
    neutron_fraction = PHYS["fusion_neutron_fraction"]
    is_aneutronic = neutron_fraction < 0.01
    return dict(
        p_thermal_w=p_thermal,
        p_electric_w=p_electric,
        p_waste_w=p_waste,
        eta=eta,
        reactions_per_s=reactions_per_s,
        fuel_kg_s=fuel_kg_s,
        fuel_ug_s=fuel_ug_s,
        fuel_load_g=1.0,
        runtime_s=runtime_s,
        runtime_min=runtime_s / 60.0,
        p_chem_w=p_chem,
        auxiliary_electric_w=p_electric,
        total_waste_w=total_waste_w,
        fusion_waste_fraction=fusion_waste_fraction,
        radiator_capacity_w=feas["radiator_capacity_w"],
        radiator_overwhelmed=(total_waste_w > feas["radiator_capacity_w"]),
        reactor_mass_kg=mass_kg,
        reactor_vol_cm3=reactor_vol_cm3,
        pommel_vol_cm3=pommel_vol_cm3,
        fits_in_pommel=fits_in_pommel,
        is_fightable=is_fightable,
        is_aneutronic=is_aneutronic,
        neutron_fraction=neutron_fraction,
        net_energy_demonstrated=False,
        technology_status="ASSUMED -- handheld net-energy p-B11 has never been demonstrated",
        waste_product="helium (alpha particles) -- carried to radiator, no neutron activation",
        power_accounting_note="fusion electric watts are auxiliary-only; they are not added to chemical optical watts",
        description=(f"assumed minuscule p-B11 IEC fusion reactor, "
                     f"{mass_kg * 1000.0:.0f} g, {reactor_vol_cm3:.0f} cm^3, aneutronic"),
    )


def _evaluate_binding_point(p):
    """Score one candidate binding chain. Returns None if it violates a hard
    physical constraint, else a dict of its performance."""
    wl = PHYS["wavelength_nm"] * NM
    e_ph = photon_energy_j(wl)

    # --- crystal stage (separable: it feeds the store, it does not set the hold)
    taper = optimize_phc_taper(p["phc_ng_in"], p["budget_db"], p["loss_db_cm"])

    # --- containment: the barrier must beat the interaction it confines ------
    barrier = phc_bandgap_barrier_j(p["gap_ratio"])
    mu = interaction_chemical_potential_j(p["mu_mev"])
    if barrier <= mu:
        return None                      # would leak: not contained
    # binding must survive the store temperature (this is what stops mu -> 0)
    if binding_temperature_ceiling_k(mu) < OPT_STORE_TEMP_K:
        return None

    n_spill = containment_density_ceiling_m3(barrier, mu, PHYS["n_target_m3"])
    n_cap = p["dopant_m3"] * PHYS["eit_max_spin_excitation_frac"]
    n_held = min(n_spill, n_cap)
    if not (1e20 <= n_held <= 1e25):     # the project's target-density band (density is not solidity)
        return None

    pressure = photon_gas_pressure_pa(n_held, wl)
    solid = solid_pct(pressure)  # reference only; not used as a feasibility gate

    # --- the hold: how stationary, and how much does it store ---------------
    store_len = p["store_len_um"] * UM
    area = waveguide_mode_area_m2()
    v_slow = eit_min_group_velocity_m_s(store_len, 1.0 / p["hold_s"], p["optical_depth"])
    v_res = residual_group_velocity_m_s(v_slow, p["extinction_db"])
    drift = v_res * p["hold_s"]
    n_photons = n_held * area * store_len
    e_stored = n_photons * e_ph

    return {**dict(taper_len_um=taper["taper_len_m"] * 1e6, n_g_max=taper["n_g_max"],
                v_g_taper_m_s=c / taper["n_g_max"],
                barrier_ev=barrier / ECHARGE, mu_mev=p["mu_mev"],
                t_ceiling_k=binding_temperature_ceiling_k(mu),
                n_held_m3=n_held, pressure_pa=pressure, solid_pct=solid,
                v_slow_m_s=v_slow, v_res_m_s=v_res, drift_m=drift, drift_fm=drift * 1e15,
                n_photons=n_photons, e_stored_j=e_stored, e_stored_pj=e_stored * 1e12),
            **p}


def _class_spec(wall_mm=1.25, engine=True, pack_wh=10.0, buffer_kg=0.0,
                cartridges=2, fusion=False, cone=False, glove=False,
                bay_stack=None, scale=1.0, hfc_t_mm=None, bay_od_mm=None):
    spec = dict(wall_mm=wall_mm, scale=scale,
                grip_stack=list(HILT_HYBRID_SPEC["grip_stack"]),
                bay_stack=list(bay_stack if bay_stack is not None
                               else HILT_BAY_STACK_LEAN),
                engine=engine, fusion=fusion, cone=cone, glove=glove,
                cartridges=cartridges, buffer_kg=buffer_kg, pack_wh=pack_wh)
    if hfc_t_mm is not None:
        spec["hfc_t_mm"] = hfc_t_mm
    if bay_od_mm is not None:
        spec["bay_od_mm"] = bay_od_mm
    return spec


def _cone_ray_stats(n_rays=40000, seed=7):
    """Monte-Carlo the heat-director cone's radiant performance: launch
    isotropic rays from the blade surface inside the cone and specularly
    reflect them off the aluminized liner until they exit the tip annulus
    (FORWARD -- the design goal), escape the base standoff gap (backward,
    toward the head), or are absorbed (liner absorptivity per bounce).
    This is a real ray-march, not an asserted efficiency."""
    cone_len = DIMS["cone_len_mm"] * MM
    r_base = DIMS["cone_base_od_mm"] * MM / 2.0    # hilt side (z = -gap)
    r_tip = DIMS["cone_tip_od_mm"] * MM / 2.0      # blade side
    gap = DIMS["cone_gap_mm"] * MM
    blade_r = DIMS["blade_d_mm"] * MM / 2.0
    z_base, z_tip = -gap, -gap - cone_len
    m = (r_tip - r_base) / (z_tip - z_base)          # true dr/dz slope in signed z coordinates
    eps = PHYS["cone_liner_eps"]                    # absorptivity per bounce

    rng = np.random.default_rng(seed)
    z0 = min(z_base, -DIMS["aperture_z_mm"] * MM)
    pz = rng.uniform(z_tip, z0, n_rays)
    phi = rng.uniform(0.0, 2.0 * math.pi, n_rays)
    px = blade_r * np.cos(phi); py = blade_r * np.sin(phi)
    # isotropic outward hemisphere off the blade surface
    u = rng.uniform(-1.0, 1.0, n_rays)
    th = rng.uniform(0.0, 2.0 * math.pi, n_rays)
    s = np.sqrt(np.clip(1.0 - u * u, 0.0, None))
    dx, dy, dz = s * np.cos(th), s * np.sin(th), u.copy()
    flip = dx * np.cos(phi) + dy * np.sin(phi) < 0.0
    dx[flip] *= -1.0; dy[flip] *= -1.0

    w = np.ones(n_rays)
    alive = np.ones(n_rays, dtype=bool)
    fwd = back = absorbed = 0.0
    bounces = np.zeros(n_rays, dtype=int)

    for _ in range(24):
        if not alive.any():
            break
        # cone-wall intersection: |Pxy + t dxy|^2 = R(pz + t dz)^2
        hh = r_base + m * (pz - z_base)
        a = dx * dx + dy * dy - m * m * dz * dz
        b = 2.0 * (px * dx + py * dy - hh * m * dz)
        cq = px * px + py * py - hh * hh
        disc = np.sqrt(np.clip(b * b - 4.0 * a * cq, 0.0, None))
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (-b - disc) / (2.0 * a)
            t2 = (-b + disc) / (2.0 * a)
        t_wall = np.minimum(np.where(t1 > 1e-9, t1, np.inf),
                            np.where(t2 > 1e-9, t2, np.inf))
        zw = pz + t_wall * dz
        t_wall = np.where((zw >= z_tip) & (zw <= z_base), t_wall, np.inf)
        t_tip = np.where(dz < -1e-9, (z_tip - pz) / dz, np.inf)
        t_bas = np.where(dz > 1e-9, (z_base - pz) / dz, np.inf)

        hit_tip = alive & (t_tip <= t_wall) & (t_tip <= t_bas) & np.isfinite(t_tip)
        hit_bas = alive & ~hit_tip & (t_bas <= t_wall) & np.isfinite(t_bas)
        hit_wall = alive & ~hit_tip & ~hit_bas & np.isfinite(t_wall)

        fwd += w[hit_tip].sum()
        back += w[hit_bas].sum()

        idx = hit_wall
        # advance the wall-hit rays to the wall point
        px += np.where(idx, t_wall * dx, 0.0)
        py += np.where(idx, t_wall * dy, 0.0)
        pz += np.where(idx, t_wall * dz, 0.0)
        # cone-wall surface normal: radial direction plus the slope term
        rr = np.sqrt(px * px + py * py) + 1e-30
        nx, ny, nz = px / rr, py / rr, -m
        nl = np.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx / nl, ny / nl, nz / nl
        # specular reflection  d' = d - 2 (d.n) n
        dn = dx * nx + dy * ny + dz * nz
        dx = np.where(idx, dx - 2.0 * dn * nx, dx)
        dy = np.where(idx, dy - 2.0 * dn * ny, dy)
        dz = np.where(idx, dz - 2.0 * dn * nz, dz)
        dl = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-30
        dx, dy, dz = dx / dl, dy / dl, dz / dl
        # nudge off the wall so the same hit is not re-counted
        px += np.where(idx, dx * 1e-6, 0.0)
        py += np.where(idx, dy * 1e-6, 0.0)
        pz += np.where(idx, dz * 1e-6, 0.0)
        # the liner absorbs eps of each ray's weight per bounce
        absorb_now = w * eps
        absorbed += absorb_now[idx].sum()
        w -= np.where(idx, absorb_now, 0.0)
        bounces[idx] += 1
        # rays that hit nothing at all escaped sideways between cone and head
        dead = alive & ~hit_tip & ~hit_bas & ~hit_wall
        back += w[dead].sum()
        absorbed += w[idx & (w <= 0.001)].sum()
        alive = ~(hit_tip | hit_bas | dead | (w <= 0.001))

    tot = fwd + back + absorbed
    fwd, back, absorbed = fwd / tot, back / tot, absorbed / tot
    return dict(fwd_fraction=fwd, back_fraction=back,
                absorbed_fraction=absorbed,
                mean_bounces=float(bounces.mean()), n_rays=n_rays)


# =============================================================================
# HYBRIDIZED HILT MATERIALS -- the sweep winner, priced at true scale.
# HILT_INS_MATS is the insulation database used by every stack: values baked
# in from the Insulatrix/CeramicCement/RTP2.0 material databases (the sweep's
# sources) so LS.py stays a standalone monolith.
# =============================================================================

C_CFRP        = (48, 52, 58)      # braided carbon/PEEK shell
C_POLYIMIDE   = (170, 130, 70)    # polyimide aerogel liner
C_CARBON_GEL  = (62, 64, 68)      # carbon aerogel layer
C_ALUMINA     = (222, 214, 196)   # alumina foam
C_CONE        = (96, 98, 100)     # AlN heat-director cone
C_CONE_LINER  = (232, 216, 188)   # aluminized cone liner
C_GLOVE_OUTER = (168, 152, 118)   # aluminized PBI glove shell
C_GLOVE_KNIT  = (122, 88, 62)     # Nomex knit liner

HILT_INS_MATS = {
    # key: (rho kg/m3, k W/m-K, cp J/kg-K, service limit K, source db)
    "alumina_foam":     dict(rho=200.0, k=0.055, cp=900.0,  t_max=1973.0,
                             src="RTP2.0/Insulatrix Al2O3-SiO2-ZrO2 sol-gel foam"),
    "ceramic_fiber":    dict(rho=128.0, k=0.05,  cp=1000.0, t_max=1673.0,
                             src="Insulatrix aluminosilicate fiber blanket"),
    "silica_aerogel":   dict(rho=150.0, k=0.02,  cp=800.0,  t_max=923.0,
                             src="RTP2.0/Insulatrix silica aerogel, 95% porosity"),
    "polyimide_aerogel": dict(rho=130.0, k=0.016, cp=1130.0, t_max=623.0,
                              src="RTP2.0 polyimide_aerogel (flexible, TP-compatible)"),
    "carbon_aerogel":   dict(rho=100.0, k=0.014, cp=840.0,  t_max=673.0,
                             src="RTP2.0 carbon aerogel (IR-opaque, lowest k)"),
    "mli":              dict(rho=90.0,  k=0.1,   cp=500.0,  t_max=773.0,
                             src="Insulatrix Al-foil MLI, assembled effective k "
                                 "incl. standoff parasitic conduction"),
}

HILT_HYBRID_SPEC = dict(
    shell="CFRP-PEEK40", shell_t_mm=2.0,
    grip_stack=[("polyimide_aerogel", DIMS["aerogel_t_mm"]),
                ("mli",               DIMS["mli_band_t_mm"]),
                ("carbon_aerogel",    DIMS["outer_aerogel_t_mm"])],
    bay_stack=[("alumina_foam",  DIMS["bay_alumina_foam_t_mm"]),
               ("ceramic_fiber", DIMS["bay_ceramic_fiber_t_mm"]),
               ("silica_aerogel", DIMS["bay_aerogel_t_mm"]),
               ("mli",           DIMS["bay_mli_t_mm"]),
               ("carbon_aerogel", DIMS["bay_carbon_gel_t_mm"])],
    crucible="HfC", buffer_kg=0.25, pack_wh=60.0,
)

# the weight-class ladder's leaner bay stack (4 layers -- drops ceramic_fiber
# and shaves each layer; the sweep's B3-lean option)
HILT_BAY_STACK_LEAN = [("alumina_foam", 2.0), ("silica_aerogel", 4.0),
                       ("mli", 1.5), ("carbon_aerogel", 2.5)]
HILT_BAY_STACK_GRAD = [("alumina_foam", 2.0), ("ceramic_fiber", 3.0),
                       ("silica_aerogel", 5.0), ("mli", 2.0),
                       ("carbon_aerogel", 2.0)]

# the floor: no engine module, no cone/glove/fusion, smallest bank -- used
# to show classes that cannot fit the chemical engine are sustain-only
HILT_MIN_SPEC = dict(wall_mm=1.25, engine=False, pack_wh=10.0, buffer_kg=0.0,
                     cartridges=0, fusion=False, cone=False, glove=False,
                     grip_stack=list(HILT_HYBRID_SPEC["grip_stack"]),
                     bay_stack=[])

# =============================================================================
# THE 13-CLASS WEIGHT LADDER -- 0.2 lb increments from 0.4 lb; 3.0 lb is the
# CEILING, not the goal. Every class re-priced and re-verified live through
# hilt_mass_budget / hilt_class_eval / hilt_packaging_report. Classes 2-5
# are MINIATURIZED engineering-model builds (scale < 1: reacting volumes
# scale ~s^3, thermal/emission areas ~s^2, insulation/wall gauges floored
# at their physical minima). Class 1 is honestly infeasible: even the
# sustain-only floor exceeds its cap and a meaningful thermal buffer cannot
# fit. Classes 6-13 are full-scale. Solved by hilt_hybrid_sim.py --ladder.
# =============================================================================

HILT_CLASSES = [
    dict(cls=1,  style="Wisp",       cap_lb=0.4,
         spec=None,
         geom_spec=_class_spec(pack_wh=5.0, buffer_kg=0.02, scale=0.42)),
    dict(cls=2,  style="Stiletto",   cap_lb=0.6,
         spec=_class_spec(pack_wh=5.0, buffer_kg=0.025, scale=0.60,
                          hfc_t_mm=4.0, bay_od_mm=44.0)),
    dict(cls=3,  style="Foil",       cap_lb=0.8,
         spec=_class_spec(pack_wh=9.4, buffer_kg=0.025, scale=0.60,
                          cone=True, glove=True, hfc_t_mm=4.0,
                          bay_od_mm=44.0)),
    dict(cls=4,  style="Shoto",      cap_lb=1.0,
         spec=_class_spec(pack_wh=15.0, buffer_kg=0.025, scale=0.60,
                          cone=True, glove=True, hfc_t_mm=4.0,
                          bay_od_mm=44.0)),
    dict(cls=5,  style="Rapier",     cap_lb=1.2,
         spec=_class_spec(pack_wh=5.0, buffer_kg=0.05, cartridges=1,
                          scale=0.94, hfc_t_mm=4.0)),
    dict(cls=6,  style="Gladius",    cap_lb=1.4,
         spec=_class_spec(pack_wh=8.8, buffer_kg=0.05, cartridges=1,
                          glove=True, hfc_t_mm=4.0)),
    dict(cls=7,  style="Katana",     cap_lb=1.6,
         spec=_class_spec(pack_wh=10.0, buffer_kg=0.125, hfc_t_mm=5.0)),
    dict(cls=8,  style="Sabre",      cap_lb=1.8,
         spec=_class_spec(pack_wh=10.0, buffer_kg=0.20, cartridges=1)),
    dict(cls=9,  style="Broadsword", cap_lb=2.0,
         spec=_class_spec(pack_wh=8.0, buffer_kg=0.30, cartridges=1)),
    dict(cls=10, style="Baton",      cap_lb=2.2,
         spec=_class_spec(pack_wh=10.0, buffer_kg=0.30,
                          cone=True, glove=True)),
    dict(cls=11, style="Claymore",   cap_lb=2.4,
         spec=_class_spec(pack_wh=10.0, buffer_kg=0.30, cartridges=1,
                          glove=True)),
    dict(cls=12, style="Sentinel",   cap_lb=2.6,
         spec=_class_spec(pack_wh=19.8, buffer_kg=0.30,
                          cone=True, glove=True)),
    dict(cls=13, style="Colossus",   cap_lb=2.8,
         spec=_class_spec(pack_wh=10.0, buffer_kg=0.30, cartridges=1,
                          fusion=True, glove=True)),
]

# =============================================================================
# Binding-chain optimiser bounds (used by optimize_binding_chain /
# _evaluate_binding_point -- the 'best physically possible hold' search).
# =============================================================================

OPT_STORE_TEMP_K = 4.0    # the EIT store's cryostat temperature

OPT_BOUNDS = {
    # key: (lo, hi, honest source note)
    "phc_ng_in":     (3.0, 10.0, "Si W1 low-loss operating range (Baba, Nat. Photon. 2, 465)"),
    "budget_db":     (1.0, 10.0, "packet fraction spent crossing the taper (design choice)"),
    "loss_db_cm":    (1.0, 8.0, "best-reported to typical Si W1 loss at n_g=30"),
    "gap_ratio":     (0.15, 0.25, "real Si photonic-crystal slab TE gap/midgap"),
    "mu_mev":        (0.345, 5.0, "polariton interaction blueshifts; floor = k_B*4K store temp"),
    "dopant_m3":     (1e24, 1e25, "0.05-0.5 at.% rare-earth doping in Y2SiO5"),
    "store_len_um":  (10.0, 200.0, "fabricable waveguide store length"),
    "hold_s":        (60.0, 21600.0, "60 s light storage (Heinze 2013) -> 6 h spin coherence (Zhong 2015)"),
    "extinction_db": (60.0, 120.0, "cascaded AOMs; a mechanical shutter exceeds this for long holds"),
    "optical_depth": (100.0, 1000.0, "OD=1000 demonstrated in cold Rb (Hsiao, PRL 120, 183602)"),
}


def _compute_heat_cone_report():
    """The coned heat-director on the emitter end -- the 'top of the hilt is
    coned to direct most of the heat upward or forward' requirement.

    (1) RADIANT: _cone_ray_stats() ray-marches the fraction of the blade
        base's blackbody emission the cone captures and re-vectors forward.
    (2) CHIMNEY: the buoyant stack effect ducts the hot plume off the head/
        bay exterior out the front, away from the hand:
        v = sqrt(2 g H dT/T), m_dot = rho A v, watts = m_dot cp dT.
    (3) SURVIVAL: the liner's absorbed share heats the AlN wall -- the
        transient skin temperature is computed honestly (it runs hot; the
        cone is a heat component, not a hand surface)."""
    mc = _cone_ray_stats()
    cone_len = DIMS["cone_len_mm"] * MM
    r_base = DIMS["cone_base_od_mm"] * MM / 2.0
    r_tip = DIMS["cone_tip_od_mm"] * MM / 2.0
    blade_r = DIMS["blade_d_mm"] * MM / 2.0

    rpt = full_feasibility_report()
    p_rad = rpt["blade_p_rad_w"]

    # the blade segment inside the cone is what the liner can intercept
    inside_m = max(0.0, (DIMS["cone_len_mm"] + DIMS["cone_gap_mm"]
                         - DIMS["aperture_z_mm"]) * MM)
    inside_m = min(inside_m, DIMS["blade_len_m"])
    p_seg_w = p_rad * inside_m / DIMS["blade_len_m"]
    p_forward_w = p_seg_w * mc["fwd_fraction"]
    p_abs_w = p_seg_w * mc["absorbed_fraction"]

    # ---- chimney: buoyant stack draft through the tip annulus -------------
    dT_plume = PHYS["radiator_temp_k"] - PHYS["T_amb_K"] - 50.0
    dT_plume = max(dT_plume, 20.0)
    rho_air = 1.16
    v_chim = math.sqrt(19.62 * cone_len * dT_plume / PHYS["T_amb_K"])
    a_out = math.pi * (r_tip ** 2 - blade_r ** 2)
    m_dot = rho_air * a_out * v_chim
    p_conv_w = m_dot * 1005.0 * dT_plume

    # ---- survival: the liner's absorbed share heats the AlN wall ----------
    cw = DIMS["cone_wall_mm"] * MM
    slant = math.hypot(cone_len, r_base - r_tip)
    cone_area = math.pi * (r_base + r_tip) * slant
    c_wall = cone_area * cw * PHYS["rho_cone_kg_m3"] * PHYS["cp_cone_j_kgk"]
    dT_burst = p_abs_w * rpt["engine_runtime_s"] / c_wall
    cone_skin_k = PHYS["T_amb_K"] + dT_burst

    return dict(
        fwd_fraction=mc["fwd_fraction"], back_fraction=mc["back_fraction"],
        absorbed_fraction=mc["absorbed_fraction"],
        mean_bounces=mc["mean_bounces"], n_rays=mc["n_rays"],
        p_seg_w=p_seg_w, p_forward_w=p_forward_w, p_abs_w=p_abs_w,
        inside_len_mm=inside_m * 1000.0,
        chimney_v_m_s=v_chim, chimney_mdot_kg_s=m_dot, chimney_w=p_conv_w,
        cone_skin_k=cone_skin_k, cone_skin_c=cone_skin_k - 273.15,
        dT_burst_k=dT_burst,
        survives=cone_skin_k <= PHYS["cone_t_max_k"],
        note="the cone's dominant job is radiant (re-vectoring the blade "
             "base's emission forward); the chimney adds real but modest "
             "convective ducting of the head plume",
    )


_HEAT_CONE_CACHE = None


def heat_cone_report():
    """Cached public wrapper for the deterministic cone Monte-Carlo/thermal
    report. DIMS/PHYS are design constants in this program; caching avoids
    paying the same 40k-ray solve in every hilt class and report."""
    global _HEAT_CONE_CACHE
    if _HEAT_CONE_CACHE is None:
        _HEAT_CONE_CACHE = _compute_heat_cone_report()
    return dict(_HEAT_CONE_CACHE)


def fuel_regeneration_report():
    """Closed-loop regenerative reactant system -- the answer to 'the fuel
    source must allow long-term use with near-zero refuelling'.

    The chemical photon engine burns an aluminium-powder/oxidiser charge
    (2 Al + 1.5 O2 -> Al2O3, ~31 MJ/kg Al = ~16.4 MJ/kg stoichiometric
    reactant mix) to drive the 3800 K blackbody emitter. In a THROWAWAY
    cartridge model that is only ~7 s of full-power reactant at the live
    fuel flow, and the burn is actually thermal-buffer limited to ~2 s.
    This model closes the loop instead:

      1. the combustion products are CAPTURED in the cartridge (they
         must be anyway -- you cannot vent alumina ash into the hilt);
      2. between uses, the sealed cartridges are inserted into an external
         regeneration dock. A molten-salt/Hall-Heroult-class electrolyser
         reduces the ash back to Al + O2. Industrial aluminium electrolysis
         is ~47.5 MJ per kg of aluminium; because aluminium is 52.9 wt% of
         the stoichiometric reactant mix, that is ~25 MJ per kg of mix;
      2b. the electrolyser is deliberately NOT inside the hilt -- a molten-
         salt cell is a dock appliance, not a safe 15 g handheld part;
      3. the reactant therefore CYCLES -- it is a working mass, not a
         consumable. Refuelling reduces to topping up the small
         capture/leakage loss per cycle.

    The baseline regeneration energy comes from a wall/bench dock, not the
    impossible handheld p-B11 reactor. This is important honesty: the closed
    reactant loop is plausible only because the saber is recharged/docked
    between uses. The optional fusion what-if is still computed for comparison,
    but no longer supplies the baseline. The real consumables are component
    WEAR and dock electricity (see service_lifetime_report)."""
    rpt = full_feasibility_report()
    fus = micro_fusion_reactor_report()       # optional comparison only
    fuel_flow = rpt["fuel_flow_kg_s"]
    burn_s = rpt["engine_runtime_s"]
    reactant_g = DIMS["cartridges"] * DIMS["cartridge_mass_g"]
    spent_g = fuel_flow * burn_s * 1000.0                # reactant per burn
    regen_e_j_kg = 25.0e6                                # industrial Al electrolysis scaled to kg of reactant mix
    p_regen_w = PHYS["regen_dock_power_w"]               # external dock baseline
    regen_g_s = p_regen_w / regen_e_j_kg * 1000.0        # g/s regenerated
    regen_s_burn = spent_g / regen_g_s                   # time to replace a burn
    regen_s_full = reactant_g / regen_g_s                # time to refill all ash
    cycle_loss = 0.001                                   # ~0.1% capture/leak
    cycles_to_topup = 1.0 / cycle_loss
    ignitions_per_day = (86400.0 / regen_s_burn
                         if regen_s_burn > 0 else float("inf"))
    # Baseline uses dock power, so no fusion fuel is consumed. Keep the
    # optional what-if comparison explicit rather than silently depending on it.
    fus_fuel_g_per_burn = 0.0
    fus_fuel_g_per_burn_if_used = fus["fuel_kg_s"] * regen_s_burn * 1e3   # kg -> g
    cart_vol_cm3 = (math.pi * (DIMS["cartridge_d_mm"] / 2.0) ** 2
                    * DIMS["cartridge_len_mm"] / 1000.0)
    charge_density_g_cm3 = DIMS["cartridge_mass_g"] / cart_vol_cm3
    # Minimum volume at the ideal component densities: 6.35 g Al plus
    # 5.65 g liquid-density O2 per 12 g stoichiometric charge. The enlarged
    # 17 mm cartridge leaves some, but not much, volume for tank wall and
    # insulation. Cryogenic oxygen handling is therefore still a FRONTIER
    # packaging problem even though the rack volume now closes numerically.
    min_reactant_vol_cm3 = (0.529 * DIMS["cartridge_mass_g"] / 2.70
                            + 0.471 * DIMS["cartridge_mass_g"] / 1.14)
    oxidizer_volume_margin = cart_vol_cm3 / min_reactant_vol_cm3
    return dict(
        fuel_flow_kg_s=fuel_flow, burn_s=burn_s,
        reactant_g=reactant_g, spent_g_per_burn=spent_g,
        regen_e_j_kg=regen_e_j_kg, p_regen_w=p_regen_w,
        regen_g_s=regen_g_s, regen_s_burn=regen_s_burn,
        regen_s_full=regen_s_full,
        cycle_loss=cycle_loss, cycles_to_topup=cycles_to_topup,
        ignitions_per_day=ignitions_per_day,
        fus_fuel_g_per_burn=fus_fuel_g_per_burn,
        fus_fuel_g_per_burn_if_used=fus_fuel_g_per_burn_if_used,
        fus_runtime_yr=fus["runtime_s"] / 3.156e7,
        regeneration_source="external dock (baseline); ASSUMED fusion only as a what-if",
        cartridge_volume_cm3=cart_vol_cm3,
        charge_density_g_cm3=charge_density_g_cm3,
        min_reactant_volume_cm3=min_reactant_vol_cm3,
        oxidizer_volume_margin=oxidizer_volume_margin,
        oxidizer_packaging_status=("FRONTIER -- dense liquid-O2-class oxidizer storage is volume-"
                                   "possible but cryogenic/pressure handling in a hilt is not solved"),
        refuel_note=("reactant cycles in a dock-powered closed loop: top-up only the "
                     "~0.1%% capture loss every ~%d ignitions -- effectively "
                     "no reactant refuelling for the saber's service life, but dock "
                     "electricity is required"
                     % cycles_to_topup),
    )


def service_lifetime_report():
    """With the fuel loop closed, the consumable is component WEAR, not
    fuel. Each wear-relevant part gets a rated budget and a per-ignition
    wear rate at the live burn time; the minimum cycles-to-budget is the
    service interval -- how long before a part needs replacement. The
    optional microfusion brick is excluded because it is not baseline hardware."""
    rpt = full_feasibility_report()
    burn = rpt["engine_runtime_s"]
    pulses_per_burn = rpt["rep_rate_hz"] * burn

    wear = [
        dict(part="HfC crucible liner", mech="refractory erosion at 3800 K",
             per_ign=0.5 * burn, budget=2000.0, units="um eroded",
             note="~0.5 um/burn-second; swap liner at 50% of the 4 mm wall "
                  "(depot service) -- THE limiting part"),
        dict(part="cartridge micro-valve seals", mech="eject/seat fatigue",
             per_ign=1.0, budget=2000.0, units="cycles",
             note="user-swappable cartridges, ~2000 seatings rated"),
        dict(part="energy bank (Li-ion)", mech="charge cycles to 80% cap.",
             per_ign=1.0, budget=4000.0, units="cycles",
             note="NMC pack, ~4000 deep cycles to 80% SOH"),
        dict(part="TEC plate", mech="thermal cycles",
             per_ign=1.0, budget=200000.0, units="cycles",
             note="thermoelectric modules rated ~200k cycles"),
        dict(part="MEMS shutter", mech="actuations",
             per_ign=pulses_per_burn, budget=1000000000.0, units="actuations",
             note=f"~{pulses_per_burn:.0f} dumps per burn; MEMS rated 1e9"),
        dict(part="CW laser diode (AlGaAs)", mech="powered hours at spec",
             per_ign=burn / 3600.0, budget=10000.0, units="h",
             note="telecom-grade diode, ~10k h MTBF -- not limiting"),
        dict(part="aerogel insulation stacks", mech="thermal aging",
             per_ign=burn / 3600.0, budget=30000.0, units="h",
             note="aerogels age over years of hot service -- not limiting"),
    ]
    for w in wear:
        w["ignitions"] = (w["budget"] / w["per_ign"]
                          if w["per_ign"] > 0 else float("inf"))
    wear.sort(key=lambda w: w["ignitions"])
    limiting = wear[0]
    # service life in years at three usage rates
    usage = {rate: limiting["ignitions"] / rate / 365.25
             for rate in (1, 5, 20)}
    return dict(
        wear=wear, limiting=limiting,
        ignitions_to_service=limiting["ignitions"],
        service_years=usage,
        note=("with the reactant loop closed, service interval is set by "
              "WEAR: the %s at ~%.0f ignitions; everything else is "
              "years-to-decades" % (limiting["part"], limiting["ignitions"])),
    )


def glove_fabrication_report():
    """The thermal glove as a SEPARATE manufactured item -- the full
    fabrication spec, not just a mass line: ply materials at mill spec,
    pattern pieces, seam construction, thread, and the exact assembly
    sequence used for real NFPA-1971-style structural/proximity gloves.

    Construction model (the real process for multi-ply fire gloves):
      - each ply is cut as its OWN glove blank (shell, barrier insert,
        liner) and the plies are assembled as separate sewn sub-units,
        joined only at the cuff -- the liner and barrier are removable
        inserts, which is how real gloves are serviced;
      - the aerogel batt is quilted inside the liner sub-assembly on a
        grid, because aerogel felts shed nanoparticle dust if left loose
        (this is a real manufacturing requirement, not a nicety);
      - the PTFE barrier is sewn as a bag insert and its seams are
        TAPE-SEALED, not just stitched -- a stitched-only barrier leaks;
      - all structural sewing is spun-aramid thread (Nomex/Kevlar class),
        safety-stitch + topstitch at ~4 st/cm.

    Returns per-ply spec + cut mass (incl. seam allowance), assembly
    labour estimate, and a reconciliation against the worn mass the
    hilt budget uses."""
    D, P = DIMS, PHYS
    seam_allow = 0.09            # 9% seam allowance on every cut blank
    quilt_pitch_m = 0.04         # aerogel encapsulation quilt grid
    stitches_per_cm = 4.0        # safety stitch + topstitch density
    thread_tex_g_m = 0.055       # spun-aramid sewing thread (Nomex class)

    # ---- plies at mill spec -------------------------------------------------
    glv = thermal_glove_report()
    worn_area = glv["area_m2"]

    plies = [
        dict(name="aluminized PBI/para-aramid outer shell",
             spec=("woven PBI/para-aramid (PBI-Gold class), vacuum-deposited "
                   "Al face ~0.1 um (emissivity ~0.05); flame-contact + "
                   "radiant-reflective face"),
             t_mm=D["glove_shell_t_mm"], gsm=P["glove_shell_gsm"],
             k=P["glove_shell_k_w_mk"], role="shell",
             cut="4-piece: palm, back, 8 fourchettes, thumb gusset"),
        dict(name="aerogel-felt insulating batt",
             spec=("needle-punched silica-aerogel blanket, Aspen "
                   "Spaceloft-class; k=0.015 W/m-K; MUST be "
                   "quilted/encapsulated -- loose felt sheds nano-dust"),
             t_mm=D["glove_aerogel_t_mm"], gsm=P["glove_aerogel_gsm"],
             k=P["glove_aerogel_k_w_mk"], role="insulation",
             cut="liner sub-assembly, quilted %.0f mm grid"
                 % (quilt_pitch_m * 1000)),
        dict(name="PTFE moisture barrier",
             spec=("expanded-PTFE membrane laminated to Nomex tricot scrim "
                   "(Crosstech-class insert); seams tape-sealed, never just "
                   "stitched"),
             t_mm=D["glove_barrier_t_mm"], gsm=P["glove_barrier_gsm"],
             k=P["glove_barrier_k_w_mk"], role="barrier",
             cut="sewn bag insert, taped seams"),
        dict(name="Nomex/aramid knit liner",
             spec=("Nomex IIIA-style knit (~93% m-aramid / 5% p-aramid / "
                   "2% antistatic fibre), comfort + char-stable contact"),
             t_mm=D["glove_liner_t_mm"], gsm=P["glove_liner_gsm"],
             k=P["glove_liner_k_w_mk"], role="liner",
             cut="knit glove blank, linked fingers"),
    ]

    # ---- cut masses: worn area + seam allowance per ply ---------------------
    cut_area = worn_area * (1.0 + seam_allow)
    for p in plies:
        p["cut_area_m2"] = cut_area
        p["cut_mass_g"] = cut_area * p["gsm"] * 1000.0

    # ---- notions: thread + cuff binding -------------------------------------
    grip_len = D["grip_len_mm"] * MM
    finger_len = 0.075
    seam_len = (8 * finger_len
                + 2 * math.pi * (D["grip_od_mm"] * MM / 2.0) * 2
                + grip_len)
    thread_m = seam_len * 3.0                     # stitch take-up ~3x seam
    thread_g = thread_m * thread_tex_g_m
    binding_g = (2 * math.pi * (D["grip_od_mm"] * MM / 2.0 + 0.004)
                 * 0.03 * 0.12)                   # 30 mm Nomex tape, 120 gsm

    plies_mass_g = sum(p["cut_mass_g"] for p in plies)
    fab_mass_g = plies_mass_g + thread_g + binding_g * 1000.0

    # ---- assembly sequence --------------------------------------------------
    steps = [
        "1. CAD-nest the pattern (palm/back/fourchettes/thumb/cuff) per ply; "
        "die-cut shell and barrier, knife-cut knit liner.",
        "2. Quilt the aerogel batt to the Nomex liner on a %.0f mm diamond "
        "grid with Nomex thread -- encapsulates the felt and stops "
        "nanoparticle dusting." % (quilt_pitch_m * 1000),
        "3. Sew the PTFE barrier as a closed bag insert; tape-seal every "
        "seam (a stitched-only membrane leaks moisture/scald).",
        "4. Sew the aluminized shell: fourchettes set between finger "
        "panels, thumb gusset into palm crotch, safety stitch + topstitch "
        "at ~%d st/cm." % stitches_per_cm,
        "5. Assemble: liner+batt into the barrier insert; the insert into "
        "the shell; join ALL plies at the cuff with Nomex binding tape; "
        "shirred elastic wrist; %.0f mm gauntlet cuff."
        % D["glove_cuff_len_mm"],
        "6. QA/ratings: TPP exposure (2 cal/cm2-s), contact conduction vs "
        "the fin pack, dexterity check at %.2f mm total stack."
        % glv["t_total_mm"],
    ]

    return dict(
        plies=plies, steps=steps,
        worn_area_m2=worn_area, cut_area_m2=cut_area,
        seam_allowance=seam_allow,
        quilt_pitch_mm=quilt_pitch_m * 1000,
        stitches_per_cm=stitches_per_cm,
        seam_len_m=seam_len, thread_g=thread_g,
        binding_g=binding_g * 1000.0,
        plies_mass_g=plies_mass_g, fab_mass_g=fab_mass_g,
        worn_mass_g=glv["mass_kg"] * 1000.0,
        tpp_cal_cm2=glv["tpp_cal_cm2"],
        t_contact_burn_s=glv["t_contact_burn_s"],
        note=("fabrication masses use cut-area (worn area + %.0f%% seam "
              "allowance) -- the budget's %.1f g is the WORN glove; the "
              "%.1f g cut+trim mass is what leaves the sewing table"
              % (seam_allow * 100, glv["mass_kg"] * 1000.0, fab_mass_g)),
    )


def hilt_fabrication_report():
    """Fabrication-level build data for every hilt component -- the same
    level of detail as glove_fabrication_report, extended to the whole hilt.

    Scope is deliberately split by evidence status:
      * BUILDABLE parts get real material specs, dimensions, tolerances and
        assembly procedure (shells, insulation, optics bench, energy bank,
        heat rejection, cone, cartridges rack, controls).
      * FRONTIER / ASSUMED / WALL subsystems get interface specs and an
        explicit note that no validated build procedure exists -- a model
        that labels itself honest cannot print fabrication steps for a
        combustor burning dense fuel + cryogenic oxidizer, a handheld net-
        energy p-B11 reactor, or an open-air megawatt arc, because none
        exist. The boundary is the report's job, not a gap in it.
    """
    D, P = DIMS, PHYS
    mb = hilt_mass_budget()
    pk = hilt_packaging_report()
    hyb = hilt_hybrid_stack_report()
    mass_of = {name: kg for name, kg in mb["parts"]}
    gst = HILT_HYBRID_SPEC["grip_stack"]
    bst = HILT_HYBRID_SPEC["bay_stack"]

    # ---- 1. structural shells ------------------------------------------------
    shell_sections = [
        ("head shell", D["head_len_mm"], D["head_od_mm"],
         "emitter head: carries aperture, lens, laser package, PhC chip, heatsink"),
        ("grip shell", D["grip_len_mm"], D["grip_od_mm"],
         "structural spine; carries insulation stack + cell array + pads"),
        ("engine-bay shell", D["engine_bay_len_mm"], D["engine_bay_od_mm"],
         "hot section: crucible, combustor, buffer, radiator, shutter"),
        ("pommel shell + cap", D["pommel_len_mm"], D["pommel_od_mm"],
         "cartridge rack, dock-interface, driver board, cap"),
    ]
    shells = []
    for name, length, od, role in shell_sections:
        shells.append(dict(
            name=name, len_mm=length, od_mm=od, wall_mm=D["grip_wall_mm"],
            role=role,
            mass_g=mass_of.get(name, 0.0) * 1000.0,
            spec=("CFRP-PEEK40 braided tube: 60/40 carbon/PEEK thermoplastic "
                  "braid, +/-45 deg bias layers over a 0/90 structural ply; "
                  "consolidated on a mandrel, no autoclave required"),
            fab=["braid over a polished steel mandrel at the listed ID, "
                 "consolidate at ~380 C under vacuum-bag pressure",
                 "post-machine OD and cut register grooves for the stack "
                 "and the mating flanges; leave witness lines for stack seats",
                 "honing the bore is not required -- stack seats on machined "
                 "register grooves, not the bore surface",
                 "proof-load each tube to 2x the bending audit load before "
                 "accepting it into the build"],
            tol="OD +/-0.1 mm, concentricity 0.15 mm TIR to the grip axis"))

    # ---- 2. thermal insulation stacks ----------------------------------------
    def stack_detail(stack, bore_label):
        out = []
        for key, t_mm in stack:
            m = HILT_INS_MATS[key]
            out.append(dict(
                name=key, t_mm=t_mm, k=m["k"], rho=m["rho"], t_max=m["t_max"],
                src=m["src"], bore=bore_label))
        return out
    insulation = dict(
        grip=stack_detail(gst, "grip bore"),
        bay=stack_detail(bst, "bay bore"),
        grip_skin_k=hyb["grip_skin_k"],
        notes=["aerogel plies are die-cut rings/arc segments bonded with "
               "high-temp silicone film adhesive; each ply is wrapped, not "
               "butt-joined, so joints are staggered between layers",
               "the MLI blanket needs its standoff: the printed 2.0 mm band "
               "carries the measured effective-k including parasitic "
               "conduction -- compressing it into contact defeats the number",
               "carbon aerogel goes on the OUTSIDE (IR-opaque outer face); "
               "never reverse the stack order -- the ordering is the result",
               "every ply's service temperature is checked in the stack "
               "report; a ply that would exceed its T_max fails the audit"])

    # ---- 3. engine-bay hot group ----------------------------------------------
    hot_group = dict(
        crucible=dict(
            name="HfC crucible liner", t_mm=D["hfc_crucible_t_mm"],
            mass_g=mass_of.get("HfC crucible liner", 0.0) * 1000.0,
            spec=("hafnium carbide hot-face liner; melting margin vs the "
                  f"{P['chem_chamber_temp_k']:.0f} K chamber is real, but "
                  "oxidation/creep/thermal-shock life in the flame is NOT "
                  "demonstrated -- WALL tag stands"),
            fab=["spec-level only: isostatically pressed + sintered HfC, "
                 "finish by diamond grinding to the listed wall thickness",
                 "no hand-fabrication route exists; procure as a machined "
                 "ceramic liner from a UHTC supplier",
                 "INTERFACE: seats inside the alumina-foam bay stack on a "
                 "compliant ceramic-fiber gasket; allow radial growth, "
                 "never rigid-pin a UHTC liner"],
            evidence="WALL -- melt margin is real, liner life is not demonstrated"),
        combustor=dict(
            name="combustor (Inconel)", d_mm=D["combustor_d_mm"],
            len_mm=D["combustor_len_mm"],
            mass_g=mass_of.get("combustor (Inconel)", 0.0) * 1000.0,
            spec=("Inconel combustion cup that heats the refractory emitter; "
                  "controlled dense reactant feed + cryogenic oxidizer "
                  "handling are NOT demonstrated -- FRONTIER tag"),
            fab=["INTERFACE SPEC ONLY -- no validated build procedure exists",
                 "the model fixes its envelope (dia x len), its seat in the "
                 "bay stack, and its feed/valve interfaces; internal design "
                 "of a controlled non-detonating dense-metal-fuel combustor "
                 "is an open research problem, not a shop job",
                 "cryogenic oxidizer storage/feed in a handheld package is "
                 "explicitly tagged FRONTIER in --lifetime"],
            evidence="FRONTIER -- feed and oxidizer handling undemonstrated"),
        cavity_coil=dict(
            name="cavity coil (silica)", od_mm=D["cavity_coil_od_mm"],
            turns=D["cavity_turns"], pitch_mm=D["cavity_pitch_mm"],
            tube_d_mm=D["cavity_tube_d_mm"],
            mass_g=mass_of.get("cavity coil (silica)", 0.0) * 1000.0,
            spec=("folded delay-line waveguide: silica capillary coil, "
                  f"{D['cavity_turns']} turns at {D['cavity_pitch_mm']:.0f} mm pitch "
                  f"on a {D['cavity_coil_od_mm']:.0f} mm form; coated high-R end mirrors "
                  "define the effective round-trip"),
            fab=["wind the capillary on a ceramic mandrel at the listed "
                 "pitch; the form must survive the bay's service temperature",
                 "bond with ceramic cement at the turn contact points only -- "
                 "coating the outside changes the guided-mode boundary",
                 "verify round-trip loss after winding; the finesse number "
                 "in --feasibility assumes the mirror survival budget"],
            evidence="ENGINEERING MODEL -- plausible optics, not a validated part"),
        shutter=dict(
            name="shutter + actuator", d_mm=D["shutter_d_mm"],
            mass_g=mass_of.get("shutter + actuator", 0.0) * 1000.0,
            spec=("fast photonic shutter for the cavity dump; the MEMS/"
                  "piezo-actuated grid sets the dump edge"),
            fab=["mount on the coil's exit register with kinematic seats; "
                 "the dump edge timing is set in the driver, not the mount",
                 "verify actuation count rating against the --lifetime wear "
                 "table entry for the MEMS shutter"],
            evidence="ENGINEERING MODEL"),
        confine_rings=dict(
            name="confinement rings (Cu)", n=D["confine_rings"],
            gap_mm=D["confine_ring_gap_mm"],
            mass_g=mass_of.get("confinement rings (Cu)", 0.0) * 1000.0,
            spec="OFHC copper field rings on the emitter head (EM edge conditioning)",
            fab=["turn on the lathe to the listed tube dia; shrink-fit on "
                 "spaced insulator beads at the listed axial gap"],
            evidence="ENGINEERING MODEL"))

    # ---- 4. optical train ------------------------------------------------------
    optics = dict(
        laser=dict(
            name="laser package (TO-3)", mm=D["laser_pkg_mm"],
            h_mm=D["laser_pkg_h_mm"], z_mm=D["laser_z_mm"],
            mass_g=mass_of.get("laser package (TO-3)", 0.0) * 1000.0,
            spec=(f"{P['wavelength_nm']:.0f} nm diode, {P['laser_power_w']:.0f} W CW max "
                  f"({P['laser_power_formation_w']:.1f} W form / "
                  f"{P['laser_power_sustain_w']:.1f} W sustain), "
                  f"{P['laser_eta_wallplug']*100:.0f}% wall-plug"),
            fab=["TO-3 can on the listed heatsink collar; drive through the "
                 "constant-current driver board, never a bench supply directly",
                 "EYE SAFETY: multi-watt IR in a guided path -- the hilt must "
                 "be optically closed before the diode is energised; the "
                 "software arm path (F) exists for this reason",
                 "verify beam waist at the microcavity register against the "
                 f"{P['beam_waist_um']:.0f} um spec before installing the chip"],
            evidence="ENGINEERING MODEL -- real diode, real rating"),
        lens=dict(
            name="lens (borosilicate)", d_mm=D["lens_d_mm"],
            t_mm=D["lens_thick_mm"], z_mm=D["lens_z_mm"],
            mass_g=mass_of.get("lens (borosilicate)", 0.0) * 1000.0,
            spec="collimating lens for the diode package",
            fab=["seat in the head register at the listed z; retain with a "
                 "circlip, not adhesive -- the head gets hot"],
            evidence="ENGINEERING MODEL"),
        aperture=dict(
            name="aperture (sapphire)", od_mm=D["aperture_od_mm"],
            z_mm=D["aperture_z_mm"],
            mass_g=mass_of.get("aperture (sapphire)", 0.0) * 1000.0,
            spec="sapphire window; blast-shields the optics from the emitter face",
            fab=["press into the head aperture seat with a compliant "
                 "metal-graphite gasket; sapphire survives the face "
                 "temperature, the mount must let it grow"],
            evidence="ENGINEERING MODEL"),
        phc=dict(
            name="PhC + buffer chips", w_mm=D["phc_chip_w_mm"],
            t_mm=D["phc_chip_t_mm"], z_mm=D["phc_z_mm"],
            mass_g=mass_of.get("PhC + buffer chips", 0.0) * 1000.0,
            spec=("W1 line-defect photonic-crystal taper + EIT storage cell; "
                  "fabricated by foundry e-beam lithography, NOT a shop item"),
            fab=["procure as a foundry die (SOI or SiN platform); the taper "
                 "lattice constants are fixed by --buffer output, not tuned "
                 "in the shop",
                 "handle by edges only, cleanroom rules; bond to the chip "
                 "carrier with thermally conductive adhesive and wire-bond "
                 "the phase shifters",
                 "fiber-couple to the silica coil input; verify insertion "
                 "loss against the taper budget in --buffer"],
            evidence="MODELED -- foundry-fabricable, sub-picometre chirp is frontier"),
        tec=dict(
            name="TEC plate + heatsink collar", t_mm=D["tec_t_mm"],
            w_mm=D["heatsink_w_mm"], h_mm=D["heatsink_h_mm"],
            mass_g=(mass_of.get("TEC plate", 0.0) + mass_of.get("Al heatsink collar", 0.0)) * 1000.0,
            spec="single-stage TEC under the laser package for wavelength trim",
            fab=["sandwich with thin thermal grease; hot side goes to the "
                 "collar, never to the insulation stack"],
            evidence="ENGINEERING MODEL"))

    # ---- 5. heat rejection ----------------------------------------------------
    heat = dict(
        radiator=dict(
            name="radiator fins (Al)", n=D["radiator_fins"],
            len_mm=D["radiator_fin_len_mm"],
            mass_g=mass_of.get("radiator fins (Al)", 0.0) * 1000.0,
            spec=(f"{D['radiator_fins']} aluminium fins, {D['radiator_fin_len_mm']:.0f} mm; "
                  "rejects the modest optical load -- the audit is explicit "
                  "that it cannot take engine waste heat"),
            fab=["skived or extruded Al fin pack on the bay OD; bond with "
                 "conductive epoxy, seat at the bay's coolest register",
                 "paint/anodize the outer face for emissivity -- the model's "
                 "rejection number assumes the listed surface treatment"],
            evidence="ENGINEERING MODEL"),
        heat_pipes=dict(
            name="heat pipes", n=D["heat_pipe_count"], d_mm=D["heat_pipe_d_mm"],
            mass_g=mass_of.get("heat pipes", 0.0) * 1000.0,
            spec=(f"{D['heat_pipe_count']}x {D['heat_pipe_d_mm']:.0f} mm copper-water heat pipes; "
                  "carry local hot-spot flux only -- FRONTIER tag vs engine "
                  "waste heat stands in --feasibility"),
            fab=["COTS sintered-wick pipes, bent to the bay layout; flatten "
                 "contact faces and clamp under the spreader",
                 "each pipe's orientation matters: keep wick return paths "
                 "horizontal or aided; verify with the pipe's datasheet "
                 "orientation rating"],
            evidence="ENGINEERING MODEL (local use) / FRONTIER (engine waste)"),
        spreader=dict(
            name="graphene-diamond spreader", t_mm=D["graphene_layer_t_mm"],
            mass_g=mass_of.get("graphene-diamond spreader", 0.0) * 1000.0,
            spec="in-plane heat spreader shim between hot group and pipes",
            fab=["die-cut shim, clamp under the heat-pipe saddle with a "
                 "controlled-pressure interface; the model's conduction "
                 "drop assumes full-face contact"],
            evidence="ENGINEERING MODEL"))

    # ---- 6. energy bank + electrical -------------------------------------------
    energy = dict(
        bank=dict(
            name="energy bank (Li-ion)", wh=P["energy_bank_wh"],
            d_mm=D["supercap_d_mm"], len_mm=D["supercap_len_mm"],
            z_mm=D["supercap_z_mm"],
            mass_g=mass_of.get("energy bank (60 Wh Li-ion)", 0.0) * 1000.0,
            spec=(f"{P['energy_bank_wh']:.0f} Wh conformal cell array in the grip "
                  f"bore ({D['supercap_d_mm']:.0f} x {D['supercap_len_mm']:.0f} mm envelope); "
                  f"{P['pack_wh_per_kg']:.0f} Wh/kg class cells"),
            fab=["build as a conformal cell array (flat cells following the "
                 "bore, not a single cylindrical pack); the volume audit in "
                 "--hilt counts exactly this envelope",
                 "SAFETY: a proper BMS is mandatory -- over-charge, over-"
                 "discharge, short and thermal cutoffs; fuse the output; "
                 "the bay-side of the bank must be isolated by the insulation "
                 "stack, never by hope",
                 "spot-weld nickel tabs; verify insulation of every cell's "
                 "outer wrap; the array must not rattle inside the grip bore",
                 "verify the bank's peak discharge against the sustain-draw "
                 "number in --feasibility before closing the grip"],
            evidence="ENGINEERING MODEL -- standard pack practice, real mass"),
        pcb=dict(
            name="driver PCB + button", l_mm=D["electronics_l_mm"],
            w_mm=D["electronics_w_mm"], t_mm=D["electronics_t_mm"],
            mass_g=(mass_of.get("driver PCB + button", 0.0)) * 1000.0,
            spec=("constant-current laser driver, shutter timing, arming "
                  "logic, TEC loop, button input"),
            fab=["one custom board or a COTS laser-driver + interlock board "
                 "hybrid; the arming path is a two-stage key (arm + fire) "
                 "matching the F/space control flow",
                 "route the diode current in twisted pair away from sensor "
                 "lines; verify the shutter timing edge against the cavity "
                 "dump spec"],
            evidence="ENGINEERING MODEL"))

    # ---- 7. heat-director cone -------------------------------------------------
    cone = dict(
        name="heat-director cone (AlN)", len_mm=D["cone_len_mm"],
        base_od_mm=D["cone_base_od_mm"], tip_od_mm=D["cone_tip_od_mm"],
        wall_mm=D["cone_wall_mm"], liner_t_mm=D["cone_liner_t_mm"],
        struts=D["cone_struts"], vents=D["cone_vents"], gap_mm=D["cone_gap_mm"],
        mass_g=mass_of.get("heat-director cone (AlN)", 0.0) * 1000.0,
        spec=("aluminium-nitride frustum with an aluminized inner liner; "
              "re-vectors the blade-base radiation forward -- the ray-march "
              "efficiency is computed, not asserted"),
        fab=[f"spin/machine the AlN shell to the listed taper "
             f"({D['cone_base_od_mm']:.0f} -> {D['cone_tip_od_mm']:.0f} mm over "
             f"{D['cone_len_mm']:.0f} mm); sintered AlN is the spec, not a "
             "bent sheet",
             f"vapour-deposit the {D['cone_liner_t_mm']*1000:.0f} um aluminized "
             "liner on the inside; the liner's absorptivity is a model "
             "input, so surface finish matters to the number",
             f"mount on {D['cone_struts']}x{D['cone_strut_w_mm']:.0f} mm struts at the "
             f"{D['cone_gap_mm']:.0f} mm standoff gap; the standoff is functional "
             "(it lets buoyant flow in) -- do not close it",
             f"the {D['cone_vents']}x{D['cone_vent_d_mm']:.0f} mm vent holes set the "
             "chimney draft; keep them clear when servicing"],
        evidence="ENGINEERING MODEL -- ray-march performance is computed")

    # ---- 8. reactant cartridges -------------------------------------------------
    cartridges = dict(
        name="reactant cartridges (regenerable)", n=D["cartridges"],
        d_mm=D["cartridge_d_mm"], len_mm=D["cartridge_len_mm"],
        mass_each_g=D["cartridge_mass_g"],
        mass_g=mass_of.get("reactant cartridges (regenerable)", 0.0) * 1000.0,
        spec=("sealed regenerable reactant cartridges in the pommel rack; "
              "ash returns to the dock electrolyser (--lifetime), so these "
              "are a working-mass container, not a consumable"),
        fab=["procure rated pressure cartridges; the rack in the pommel "
             "must present them to the bay feed valves in order",
             "the dock interface is the only user-service point: eject, "
             "dock, regenerate, re-seat",
             "oxidizer packaging in a hand-held cartridge is tagged "
             "FRONTIER in --lifetime -- the container spec exists, the "
             "cryogenic handling does not"],
        evidence="FRONTIER (oxidizer handling) / ENGINEERING MODEL (rack)")

    # ---- 9. controls / misc ------------------------------------------------------
    misc = [
        dict(name="shutter + actuator", mass_g=mass_of.get("shutter + actuator", 0.0) * 1000.0),
        dict(name="driver PCB + button", mass_g=mass_of.get("driver PCB + button", 0.0) * 1000.0),
        dict(name="grip pads + seals + fasteners", n=D["grip_pad_rings"],
             mass_g=mass_of.get("grip pads + seals + fasteners", 0.0) * 1000.0,
             spec="silicone grip pads on the OD plus all seals and fasteners"),
    ]

    # ---- 10. assembly + QA sequence ----------------------------------------------
    assembly = [
        "1. Proof-load every CFRP-PEEK40 shell; witness-mark the stack seats.",
        "2. Build the engine bay inside-out: crucible -> combustor envelope "
        "-> buffer chips -> cavity coil -> shutter; verify each register "
        "before closing the bay stack.",
        "3. Wrap the bay insulation in order (alumina foam -> ceramic fibre "
        "-> silica aerogel -> MLI -> carbon aerogel); stagger every joint.",
        "4. Dress the heat rejection: spreader -> heat pipes -> radiator "
        "fins; verify contact pressure and pipe orientation.",
        "5. Build the grip bore: cell array + BMS -> wrap the grip stack "
        "(polyimide aerogel -> MLI -> carbon aerogel) -> pads and seals.",
        "6. Assemble the optical train cold: laser -> lens -> aperture -> "
        "PhC chip -> coil input; alignment-check before any power.",
        "7. Close the pommel: cartridge rack, dock interface, driver board, "
        "cap; verify dock eject/re-seat action.",
        "8. Fit the heat-director cone on its struts at the printed gap; "
        "verify the vent pattern is unobstructed.",
        "9. Energise ONLY through the interlock: BMS self-test -> optical "
        "closure sensor -> arm key -> driver; the engine stays a burst "
        "device (the thermal runtime limit is enforced by the model).",
        "10. QA: hilt mass vs the budget total, packaging closure per "
        "--hilt, grip skin temperature vs the ISO-13732-1 limit, every "
        "ply service temperature vs its T_max.",
    ]

    # ---- 10. photonic phase blaster (companion; mechanicals real, core WALL) ----
    bd = blaster_durability_report()
    blaster = dict(
        receiver=dict(
            name="receiver / body shell", d_mm=D["bl_body_od_mm"],
            len_mm=D["bl_body_len_mm"],
            spec="vented receiver shell carrying barrel, chamber and grip",
            fab=["machine or CFRP-mould the receiver tube; vent slots are "
                 "functional (chimney draft), not cosmetic -- keep them open",
                 "the matte finish is an emissivity input to the skin-"
                 "temperature audit; do not chrome it"],
            evidence="ENGINEERING MODEL"),
        sleeve=dict(
            name="insulation sleeve", stack_mm=bd["stack_mm"],
            mass_g=bd["sleeve_mass_g"],
            spec=(f"{bd['stack_mm']:.0f} mm Insulatrix/RTP2.0 gradient sleeve "
                  "on the chamber -- the hilt bay stack thinned to a pistol"),
            fab=["die-cut ply rings in the printed stack order, wrapped and "
                 "staggered exactly like the hilt bay stack",
                 f"skin {bd['skin_c']:.0f} C after a {bd['pellets_per_mag']}-shot "
                 "string is the model's touch verdict -- it fails the "
                 "ISO-13732-1 limit, so the sleeve exists but the shot "
                 "string must be limited"],
            evidence="ENGINEERING MODEL (sleeve) / WALL (touch safety over a string)"),
        barrel=dict(
            name="reflective barrel + AO muzzle", d_mm=D["bl_barrel_od_mm"],
            len_mm=D["bl_barrel_len_mm"],
            spec="mirror-angled barrel with external ribbed cooling fins; "
                 "adaptive-optics muzzle with rangefinder + MEMS focus",
            fab=["electroform or diamond-turn the internal mirror surface; "
                 "the ribbed fins are machined on the OD, not added on",
                 "the AO muzzle is a procured MEMS module + rangefinder; "
                 "align it on the bench before the barrel is closed"],
            evidence="ENGINEERING MODEL (mechanicals) / FRONTIER (AO at this flux)"),
        magazine=dict(
            name="grip + fuel magazine", len_mm=D["bl_mag_len_mm"],
            pellets=bd["pellets_per_mag"],
            spec=(f"drop-in pellet magazine: {bd['pellets_per_mag']} pellets at "
                  f"{PHYS['blaster_pellet_pitch_mm']:.0f} mm pitch, "
                  f"~{bd['fuel_ug_per_shot']:.1f} ug p-B11 per shot"),
            fab=["the magazine body is a machined grip insert with a pellet "
                 "track at the printed pitch -- real machining",
                 "the p-B11 pellets themselves are the WALL item: no "
                 "fabrication route exists; the spec fixes size, pitch and "
                 "count only"],
            evidence="ENGINEERING MODEL (magazine) / WALL (fuel pellets)"),
        core=dict(
            name="fusion chamber + densifier + reactor",
            spec="p-B11 DPF chamber, photonic-crystal densifier, minuscule "
                 "p-B11 reactor",
            fab=["INTERFACE SPEC ONLY -- net-energy p-B11 has never been "
                 "demonstrated at any scale; the model fixes envelopes, "
                 "seats and feed interfaces, nothing more"],
            evidence="ASSUMED / WALL"))

    # ---- 11. what is deliberately not buildable ---------------------------------
    walls = [
        ("open-air megawatt plasma blade",
         "WALL -- no buildable path exists: 11 MW continuous radiative loss "
         "vs W-scale input, no current-return, no GHz MHD control"),
        ("controlled dense-fuel combustor + cryogenic oxidizer feed",
         "FRONTIER -- feed and packaging are unsolved research, not shop work"),
        ("handheld net-energy p-B11 reactor",
         "ASSUMED -- net-energy p-B11 has never been demonstrated at any scale"),
        ("macroscopic 'solid light' blade",
         "WALL -- photon binding at demonstrated scales has no static shear"),
    ]

    # ---- 12. consolidated bill of materials (live from the mass budget) ---------
    # procurement class per line item, so the BOM doubles as a shopping list
    procure_class = [
        ("CFRP-PEEK40 braided tube stock", "composite supplier (mandrel OD = printed ID)"),
        ("alumina foam / ceramic fibre / aerogel plies",
         "insulation supplier, die-cut to the printed stack thicknesses"),
        ("Al-foil MLI blanket + standoff mesh", "thermal-insulation supplier"),
        ("HfC crucible liner", "UHTC ceramics supplier, isopressed+sintered"),
        ("Inconel combustor envelope", "interface spec only -- FRONTIER feed"),
        ("silica cavity coil + PhC/EIT dies + shutter array",
         "optics foundry / photonics fab"),
        (f"{P['wavelength_nm']:.0f} nm {P['laser_power_w']:.0f} W diode + TO-3 mount + "
         "collimating lens + sapphire aperture", "photonics catalogue"),
        ("single-stage TEC + Al collar + driver/interlock PCB",
         "thermoelectric + electronics catalogue"),
        ("Li-ion cells, BMS, nickel tab stock, fuse",
         "battery pack assembler -- BMS is mandatory, not optional"),
        ("Cu-water heat pipes + Al fin pack + graphene-diamond shim",
         "thermal-hardware catalogue"),
        ("sintered AlN cone blank + Al deposition service + strut stock",
         "technical ceramics supplier"),
        ("rated pressure cartridges + pommel rack hardware + dock eject mechanism",
         "pressure-vessel + machine shop -- oxidizer handling is FRONTIER"),
        ("OFHC Cu confinement rings + insulator beads", "machine shop"),
        ("thermal glove (4-ply layup)", "fabricated per --glove, not procured"),
        ("Nomex thread/binding, high-temp silicone adhesive, gaskets, fasteners",
         "general hardware"),
    ]
    bom = dict(lines=procure_class,
               total_parts_kg=mb["total_kg"],
               total_parts_lb=mb["total_lb"],
               note=("every line carries its honesty tag from the sections "
                     "below; nothing on this list hides a WALL item behind a "
                     "catalogue order"))

    return dict(
        shells=shells, insulation=insulation, hot_group=hot_group,
        optics=optics, heat=heat, energy=energy, cone=cone,
        cartridges=cartridges, misc=misc, assembly=assembly, blaster=blaster,
        bom=bom, walls=walls,
        total_kg=mb["total_kg"], total_lb=mb["total_lb"],
        packaging_verdict=pk["all_fit"],
    )


def print_fabrication():
    """The --fabrication report: every component's build data, grouped by
    subsystem, with the buildable/frontier boundary printed where it
    actually lives."""
    r = hilt_fabrication_report()
    print("=" * 78)
    print("HILT FABRICATION -- every component, grouped by subsystem")
    print("=" * 78)
    print("  scope: buildable parts get real procedure; frontier parts get the")
    print("  interface spec + the honesty tag that is the actual answer")
    print()

    print("-- 0. BILL OF MATERIALS + PROCUREMENT (the shopping list) --")
    for item, source in r["bom"]["lines"]:
        print(f"  {item:<62s} {source}")
    print(f"  {r['bom']['note']}")
    print()

    print("-- 1. STRUCTURAL SHELLS (CFRP-PEEK40) --")
    for s in r["shells"]:
        print(f"  {s['name']}: {s['len_mm']:.0f} mm x OD {s['od_mm']:.0f} mm, "
              f"wall {s['wall_mm']:.2f} mm, {s['mass_g']:.1f} g")
        print(f"    spec: {s['spec']}")
        print(f"    role: {s.get('role','')}" if s.get('role') else
              f"    note: {s['name'].split()[0]} section")
        for f in s["fab"]:
            print(f"    fab : {f}")
        print(f"    tol : {s['tol']}")
        print()

    print("-- 2. THERMAL INSULATION (inside -> out) --")
    for zone in ("grip", "bay"):
        label = "GRIP stack (G1-flex)" if zone == "grip" else "BAY stack (B1-gradient)"
        print(f"  {label}:")
        for ply in r["insulation"][zone]:
            print(f"    {ply['name']:16s} {ply['t_mm']:4.1f} mm  k={ply['k']:.3f} "
                  f"rho={ply['rho']:.0f}  T_max={ply['t_max']:.0f} K   [{ply['src']}]")
    for n in r["insulation"]["notes"]:
        print(f"  note: {n}")
    print(f"  grip skin over the finished stack: {r['insulation']['grip_skin_k']-273.15:.1f} C (bare-hand safe)")
    print()

    print("-- 3. ENGINE-BAY HOT GROUP --")
    for key in ("crucible", "combustor", "cavity_coil", "shutter", "confine_rings"):
        p = r["hot_group"][key]
        print(f"  {p['name']}: {p['spec']}")
        for f in p["fab"]:
            print(f"    {f}")
        print(f"    [{p['evidence']}]")
        print()

    print("-- 4. OPTICAL TRAIN --")
    for key in ("laser", "lens", "aperture", "phc", "tec"):
        p = r["optics"][key]
        print(f"  {p['name']}: {p['spec']}")
        for f in p["fab"]:
            print(f"    {f}")
        print(f"    [{p['evidence']}]")
        print()

    print("-- 5. HEAT REJECTION --")
    for key in ("radiator", "heat_pipes", "spreader"):
        p = r["heat"][key]
        print(f"  {p['name']}: {p['spec']}")
        for f in p["fab"]:
            print(f"    {f}")
        print(f"    [{p['evidence']}]")
        print()

    print("-- 6. ENERGY BANK + ELECTRICAL --")
    for key in ("bank", "pcb"):
        p = r["energy"][key]
        print(f"  {p['name']}: {p['spec']}")
        for f in p["fab"]:
            print(f"    {f}")
        print(f"    [{p['evidence']}]")
        print()

    print("-- 7. HEAT-DIRECTOR CONE --")
    p = r["cone"]
    print(f"  {p['name']}: {p['spec']}  ({p['mass_g']:.1f} g)")
    for f in p["fab"]:
        print(f"    {f}")
    print(f"    [{p['evidence']}]")
    print()

    print("-- 8. REACTANT CARTRIDGES --")
    p = r["cartridges"]
    print(f"  {p['n']}x {p['d_mm']:.0f}x{p['len_mm']:.0f} mm, "
          f"{p['mass_each_g']:.0f} g each ({p['mass_g']:.0f} g rack total)")
    print(f"  spec: {p['spec']}")
    for f in p["fab"]:
        print(f"    {f}")
    print(f"    [{p['evidence']}]")
    print()

    print("-- 9. FINAL ASSEMBLY + QA --")
    for s in r["assembly"]:
        print(f"  {s}")
    print()

    print("-- 10. PHOTONIC PHASE BLASTER (companion -- mechanicals real, core WALL) --")
    for key in ("receiver", "sleeve", "barrel", "magazine", "core"):
        p = r["blaster"][key]
        dims = ", ".join(f"{k.replace('_mm','').replace('_',' ')} {v:g} mm"
                         for k, v in p.items()
                         if k.endswith("_mm") and isinstance(v, (int, float)))
        print(f"  {p['name']}: {dims}" if dims else f"  {p['name']}:")
        print(f"    spec: {p['spec']}")
        for f in p["fab"]:
            print(f"    fab : {f}")
        print(f"    [{p['evidence']}]")
    print()

    print("-- 11. DELIBERATELY SPEC-LEVEL ONLY --")
    for name, why in r["walls"]:
        print(f"  {name}: {why}")
    print()
    print(f"  reconciliation: total {r['total_kg']:.3f} kg = {r['total_lb']:.2f} lb; "
          f"packaging {'FIT' if r['packaging_verdict'] else 'OVERFILLED'}")
    print("  the buildable parts are real engineering; the frontier parts are")
    print("  honest about being beyond current practice -- that boundary IS")
    print("  the non-fictional answer.")


def hilt_class_eval(spec):
    """Re-verify one weight-class build LIVE: re-price every part through
    hilt_mass_budget(spec), re-check the grip skin (bare-hand limit), the
    sword-block bending margin at the class wall thickness, the bay layer
    face temps + crucible margin when the engine module ships, and the
    honest runtime -- buffer-limited burn for engine classes, bank-hours
    at the sustain draw for sustain-only classes."""
    sc = spec.get("scale", 1.0)
    mb = hilt_mass_budget(spec)
    packaging = hilt_packaging_report(spec)
    grip = hilt_grip_heat_split(spec["grip_stack"], spec["wall_mm"] * MM, sc)
    struct_ok, sigma = hilt_bending_check(spec["wall_mm"] * MM, sc)
    out = dict(total_kg=mb["total_kg"], total_lb=mb["total_lb"],
               parts=mb["parts"], scale=sc,
               packaging=packaging, packaging_ok=packaging["all_fit"],
               grip_skin_k=grip["t_skin_k"],
               grip_skin_c=grip["t_skin_k"] - 273.15,
               bare_hand_safe=grip["t_skin_k"] <= PHYS["grip_skin_limit_k"],
               sigma_mpa=sigma, struct_ok=struct_ok, spec=spec)
    if spec["engine"]:
        rpt = full_feasibility_report()
        # honest scaling: at fixed combustor temperature the blackbody pump,
        # fuel flow and waste heat scale with emitting AREA (~s^2), while
        # reactant volume scales ~s^3. Fuel endurance therefore scales ~s,
        # not s^3. The class buffer sizes the separate thermal window.
        chem_rt = (rpt["chem_runtime_s"] * sc
                   * spec["cartridges"] / DIMS["cartridges"])
        cap_j = thermal_buffer_capacity_j(spec["buffer_kg"],
                                          PHYS["buffer_cp_j_kgk"],
                                          PHYS["buffer_delta_t_max_k"])
        active_cooling_w = (PHYS.get("fusion_active_cooling_w", 0.0)
                            if spec.get("fusion", False) else 0.0)
        net_class_w = max(0.0, rpt["net_before_active_cooling_w"] - active_cooling_w)
        thermal_rt = thermally_limited_runtime_s(
            cap_j, net_class_w * sc ** 2)
        runtime = min(chem_rt, thermal_rt)
        wall_transient = engine_wall_transient_report(
            spec["bay_stack"], spec["wall_mm"] * MM, runtime,
            hfc_t_mm=spec.get("hfc_t_mm", DIMS["hfc_crucible_t_mm"]),
            geometry_scale=sc)
        wall_faces = wall_transient["face_temps"]
        faces = [(mk, t) for mk, t in wall_faces if mk in HILT_INS_MATS]
        viol = [(mk, round(t, 1)) for mk, t in faces
                if t > HILT_INS_MATS[mk]["t_max"]]
        t_int = wall_transient["hot_k"]
        dt_int = t_int - PHYS["T_amb_K"]
        bay_skin_k = wall_transient["outer_surface_k"]
        out.update(
            mode="MINI ENGINE" if sc < 0.95 else "FULL ENGINE",
            engine_runtime_s=runtime,
            chem_runtime_s=chem_rt, thermal_runtime_s=thermal_rt,
            t_interior_k=t_int, dt_interior_k=dt_int,
            bay_skin_k=bay_skin_k,
            bay_skin_c=bay_skin_k - 273.15,
            face_temps=faces, wall_face_temps=wall_faces,
            engine_wall_model=wall_transient["model"],
            wall_heat_j=wall_transient["wall_heat_j"],
            wall_heat_fraction_of_waste=(wall_transient["wall_heat_j"]
                                          / max(1e-30, rpt["waste_heat_w"] * sc ** 2 * runtime)),
            layer_violations=viol,
            crucible_margin_k=4173.0 - PHYS["chem_chamber_temp_k"])
        return out
    # sustain-only build: the energy bank drives the 8.2 W sustain laser
    runtime_s = spec["pack_wh"] * 3600.0 / PHYS["laser_power_sustain_w"]
    out.update(
        mode="SUSTAIN-ONLY",
        sustain_runtime_s=runtime_s, sustain_runtime_h=runtime_s / 3600.0,
        bay_skin_k=PHYS["T_amb_K"], bay_skin_c=PHYS["T_amb_K"] - 273.15,
        face_temps=[], layer_violations=[])
    return out


def hilt_class_ladder():
    """All 13 weight classes, evaluated live. Each row: the cap, the winning
    spec (or None where nothing physically fits), the re-verified verdict,
    and the honest operating mode. No class is called functioning unless the
    live re-check passes."""
    rows = []
    for cls_e in HILT_CLASSES:
        if cls_e["spec"] is None:
            light = hilt_mass_budget(HILT_MIN_SPEC)
            rows.append(dict(cls=cls_e["cls"], style=cls_e["style"],
                             cap_lb=cls_e["cap_lb"],
                             spec=None, feasible=False, verdict="INFEASIBLE",
                             nearest_kg=light["total_kg"],
                             nearest_lb=light["total_lb"]))
            continue
        ev = hilt_class_eval(cls_e["spec"])
        cap_kg = cls_e["cap_lb"] / 2.20462
        meets_cap = ev["total_kg"] <= cap_kg + 1e-9
        ok = (meets_cap and ev["bare_hand_safe"] and ev["struct_ok"]
              and ev["packaging_ok"] and not ev["layer_violations"]
              and (not cls_e["spec"]["engine"] or ev["crucible_margin_k"] > 0.0))
        failures = []
        if not meets_cap:
            failures.append("mass")
        if not ev["packaging_ok"]:
            failures.append("packaging")
        if not ev["bare_hand_safe"]:
            failures.append("grip heat")
        if not ev["struct_ok"]:
            failures.append("bending")
        if ev["layer_violations"]:
            failures.append("bay layer temperature")
        verdict = ev["mode"] if ok else "INFEASIBLE"
        rows.append(dict(cls=cls_e["cls"], style=cls_e["style"],
                         cap_lb=cls_e["cap_lb"],
                         spec=cls_e["spec"], feasible=True, ok=ok,
                         meets_cap=meets_cap, eval=ev, verdict=verdict,
                         failures=failures))
    return rows


def buffer_to_blade_flow_report():
    """The directed-flow chain: how light gets from the stopped column inside
    the PhC/EIT buffer out into the blade column, and what survives the
    transition. This is the 'piston -> exit -> seed -> bind' path the project
    goals describe -- modelled as one connected chain so every step's number
    feeds the next.

    The chain:
      1. Piston pushes light out of the buffer at v_front = Phi/(n*A_wg)
      2. Light crosses the release gate (EO switch, ~3 um)
      3. Light exits the PhC into the blade column -- area expands by ~1e10
      4. In the blade, a seeded EIT column (dilute Rb vapour) re-slows it
      5. Kerr self-focusing in the medium holds the beam against diffraction
      6. The duty cycle alternates hold (slow-light) and cut (hot plasma)
    """
    buf = photon_buffer_report()
    beam = beam_stabilization_report()
    duty = duty_cycle_blade_report()

    # 1-2. The piston drives the stored photon gas out of the waveguide.
    n_held = buf["n_held_m3"]
    area_wg = buf["mode_area_m2"]
    v_piston = buf["v_demo_m_s"]
    flux_piston = piston_flux_for_front_speed(v_piston, n_held, area_wg)
    power_piston = flux_piston * photon_energy_j(PHYS["wavelength_nm"] * NM)

    # 3. The release gate is an EO switch short compared to the front.
    gate_len = DIMS["buf_gate_len_um"] * UM
    gate_open_s = PHYS.get("shutter_open_s", 1e-9)
    gate_throughput = 1.0

    # 4. Expansion from the ~um2 mode area into the mm-scale blade column.
    blade_area = buf["blade_area_m2"]
    area_expansion = blade_area / area_wg
    n_blade_from_buffer = n_held / area_expansion

    # 5. The seeded EIT column re-slows the released pulse; its own flux.
    n_seed = beam["seed_density_m3"]
    v_seeded = beam["v_seeded_m_s"]
    n_g_seeded = beam["n_g_seeded"]
    flux_blade = piston_flux_for_front_speed(v_seeded, n_seed, blade_area)
    power_blade_seeded = flux_blade * photon_energy_j(PHYS["wavelength_nm"] * NM)

    # 6. Kerr self-focusing margin: laser power vs the medium's critical
    # self-focusing power, plus the duty-cycle route verdicts.
    trapped = beam["trapped_in_medium"]
    p_cr = beam["p_cr_medium_w"]
    binding_margin = (PHYS["laser_power_w"] / p_cr) if p_cr > 0 else float("inf")
    route_a = duty["route_a_works"]
    route_b = duty["route_b_works"]
    hold_and_cut = duty["hold_and_cut_possible"]

    return dict(
        v_piston_m_s=v_piston, power_piston_w=power_piston,
        flux_piston_per_s=flux_piston,
        gate_len_um=gate_len * 1e6, gate_open_ns=gate_open_s * 1e9,
        gate_throughput=gate_throughput,
        area_wg_um2=area_wg * 1e12, blade_area_mm2=blade_area * 1e6,
        area_expansion=area_expansion,
        n_blade_from_buffer_m3=n_blade_from_buffer,
        density_survives_expansion=n_blade_from_buffer > 1e20,
        seed_density_m3=n_seed, v_seeded_m_s=v_seeded, n_g_seeded=n_g_seeded,
        power_blade_seeded_w=power_blade_seeded,
        blade_is_reseeded=True,
        trapped_in_medium=trapped, p_cr_medium_w=p_cr,
        binding_margin=binding_margin,
        beam_is_stabilized=beam["beam_is_stabilized"],
        route_a_works=route_a, route_b_works=route_b,
        hold_and_cut_possible=hold_and_cut,
        hold_and_cut_arithmetic_possible=duty["hold_and_cut_arithmetic_possible"],
        hold_and_cut_status=duty["hold_and_cut_status"],
        duty_period_ms=duty["period_s"] * 1000.0,
        chain_complete=beam["beam_is_stabilized"] and hold_and_cut,
        coexists_with_cutting_blade=beam["coexists_with_cutting_blade"],
        wall=("hold-and-cut is undemonstrated in an open column: cold-injection duty cycling "
              "is only frontier timing arithmetic, and the concentric route mixes in microseconds"))


def enhanced_binding_report():
    """A clearly-labelled upper-bound *scenario* for stronger photon binding,
    not a demonstrated binding model.

    The directly relevant demonstrated photon-interaction pressure remains the
    cryogenic Kerr/Rydberg-EIT scale (~Pa). The larger terms below are NOT
    independent established photon-binding mechanisms: metamaterial Kerr and
    PhC multipliers are speculative coefficients; magnetic pressure acts on
    charged plasma rather than neutral photons; and OAM carries angular
    momentum but does not by itself confine a free photon gas. The sum is
    therefore retained only as a parametric "what if these coupling factors
    existed?" envelope. Because the mechanisms overlap and some do not act on
    photons at all, they are not summed; the strongest single speculative
    optical term is the non-additive envelope. ``binding_holds``/
    ``behaves_solid``/``can_parry`` are judged from the demonstrated pressure;
    separate envelope keys report the hypothetical case."""
    base = photon_binding_report()
    p_kerr = base["bulk_pa"]
    # engineered Kerr medium (metamaterial enhancement of n2)
    kerr_factor = PHYS["kerr_enhanced_n2_m2_per_w"] / PHYS["kerr_n2_m2_per_w"]
    p_kerr_enhanced = p_kerr * kerr_factor
    # axial magnetic field (Z-pinch assist) -- a Halbach sleeve at the
    # emitter squeezes the photon fluid like a theta pinch on plasma
    b_axial = PHYS["magnetic_assist_t"]
    p_mag = magnetic_pressure_pa(b_axial)
    # OAM centrifugal barrier: twisted photons carry l*hbar each; the
    # orbital angular momentum acts as an outward effective pressure that
    # the ring wall pushes back against -- a mechanical hoop term
    l = oam_topological_charge()
    r_blade = DIMS["blade_d_mm"] * MM / 2.0
    m_eff = base["m_eff_kg"]
    n_photon = PHYS["n_target_m3"]
    p_oam_cent = (n_photon * l ** 2 * hbar ** 2
                  / (2.0 * m_eff * r_blade ** 2)) if m_eff > 0 else 0.0
    # total OAM confinement: centrifugal term PLUS the factor by which the
    # twisted mode's field profile raises the Kerr stiffness
    oam_factor = PHYS["oam_confinement_factor"]
    p_oam = p_oam_cent + p_kerr_enhanced * (oam_factor - 1.0)
    # PhC band-edge confinement: the spiral photonic crystal slows the
    # mode to a near-flat band -- dwell time multiplies the stiffness
    phc_factor = PHYS["phc_confinement_factor"]
    p_phc = p_kerr_enhanced * phc_factor
    # Rydberg blockade adds a true pair-interaction stiffness on top
    rydberg_j = rydberg_pair_binding_energy_j(eit_transparency_bandwidth_hz())
    n_rydberg = PHYS["rydberg_blockade_density_m3"]
    p_rydberg = n_rydberg * rydberg_j
    # These coupling factors are not independent established mechanisms and
    # must not be added as though they compound. In particular, magnetic
    # pressure acts on charged plasma, not neutral photons. For the optical
    # what-if, use the strongest single speculative mechanism as a conservative
    # non-additive upper envelope; keep the old naive sum only as a diagnostic
    # of why the earlier envelope was inflated.
    p_best_speculative_optical = max(p_kerr_enhanced, p_oam, p_phc)
    p_naive_incompatible_sum = p_kerr_enhanced + p_mag + p_oam + p_phc + p_rydberg
    p_total = p_best_speculative_optical
    solid = solid_pct(p_total)
    # can the bound photon fluid parry a physical blade? compare to the
    # shear stress a real steel swing puts on the column
    tau_required = base["tau_required_pa"]
    p_demonstrated = p_kerr + p_rydberg
    p_speculative_optical = p_best_speculative_optical
    can_parry_envelope = p_total >= tau_required
    shear_margin_envelope = p_total / tau_required if tau_required > 0 else float("inf")
    shear_margin_demonstrated = (p_demonstrated / tau_required
                                 if tau_required > 0 else float("inf"))
    enhancement = p_total / p_kerr if p_kerr > 0 else float("inf")
    return dict(
        p_kerr_base_pa=p_kerr,
        p_kerr_enhanced_pa=p_kerr_enhanced,
        kerr_enhancement_factor=kerr_factor,
        p_magnetic_pa=p_mag, b_axial_t=b_axial,
        magnetic_applies_to="charged plasma mechanical confinement, not direct photon binding",
        p_oam_pa=p_oam, oam_charge_l=l,
        p_phc_pa=p_phc, phc_confinement_factor=phc_factor,
        p_rydberg_pa=p_rydberg,
        p_demonstrated_pa=p_demonstrated,
        p_speculative_optical_pa=p_speculative_optical,
        p_upper_envelope_pa=p_total,
        p_upper_envelope_kpa=p_total / 1000.0,
        p_naive_incompatible_sum_pa=p_naive_incompatible_sum,
        magnetic_excluded_from_optical_envelope=True,
        optical_mechanisms_nonadditive=True,
        solid_pct=solid, enhancement_factor=enhancement,
        demonstrated_solid_pct=solid_pct(p_demonstrated),
        base_solid_pct=solid_pct(p_kerr),
        tau_required_pa=tau_required,
        can_parry=False,
        shear_margin=shear_margin_demonstrated,
        envelope_can_parry=can_parry_envelope,
        envelope_shear_margin=shear_margin_envelope,
        behaves_solid=False,
        envelope_behaves_solid=p_total > 10000.0,
        binding_holds=False,
        envelope_binding_holds=p_total > p_kerr * 100.0,
        evidence_status="SPECULATIVE UPPER ENVELOPE -- not demonstrated photon binding",
        mechanisms=[
            f"demonstrated Kerr/Rydberg scale: {p_demonstrated:.2f} Pa (cryogenic EIT only)",
            f"speculative engineered Kerr (x{kerr_factor:.0f}): {p_kerr_enhanced:.1f} Pa",
            f"plasma magnetic pressure ({b_axial:.1f} T Halbach): {p_mag:.0f} Pa -- not direct photon binding",
            f"speculative OAM term (l={l}, x{oam_factor:.0f}): {p_oam:.1f} Pa",
            f"speculative PhC band-edge multiplier alone (x{phc_factor:.0f}): {p_phc:.1f} Pa",
            "these optical terms are non-additive; the envelope uses the strongest single one",
        ])


def superheated_blade_report():
    """Pressure-limited photon-gas ceiling inside the speculative binding envelope.

    Two common but incorrect statements are explicitly avoided here:
      * photons have no wavelength-cubed packing limit -- they are bosons and
        many photons can occupy one mode; 1/lambda^3 is only a mode-volume scale;
      * a directed/monochromatic photon population does not have a thermodynamic
        temperature merely because it has energy density. The reported T is an
        equivalent-blackbody temperature if the population thermalized.

    The numerical ceiling is therefore an upper-envelope thought experiment,
    not a claim of a physical free-space blade state."""
    binding = enhanced_binding_report()
    p_max = binding["p_upper_envelope_pa"]
    # Isotropic photon-gas pressure P = u/3 = n*E/3. This relation does not
    # apply exactly to a directed beam, but is the relevant trapped-gas envelope.
    e_ph = photon_energy_j(PHYS["wavelength_nm"] * NM)
    n_max = 3.0 * p_max / e_ph
    # Mode-volume reference only: there is no fundamental photon-density cap here.
    n_mode_ref = 1.0 / (PHYS["wavelength_nm"] * NM) ** 3
    density_fraction = n_max / n_mode_ref
    above_mode_scale = density_fraction > 1.0
    radiation_constant = 4.0 * SIGMA_SB / c
    u = n_max * e_ph
    t_equiv = (u / radiation_constant) ** 0.25 if u > 0 else 0.0
    # Pressure-limited only inside the speculative envelope. Demonstrated
    # photon binding is orders weaker and free-space confinement is absent.
    binding_holds = False
    exceeds_plasma_equiv = t_equiv > PHYS["plasma_temp_K"]
    blade_vol = math.pi * (DIMS["blade_d_mm"] * MM / 2.0) ** 2 * DIMS["blade_len_m"]
    energy_stored = u * blade_vol
    # If the photon population somehow thermalized into an emissive surface
    # state, this is the continuous blackbody replacement power. It is not a
    # literal non-equilibrium photon-gas loss rate, but it is a useful upper-
    # envelope power scale and avoids the old arbitrary 100 W comparison.
    p_thermalized_w, blade_area = blade_power_budget(
        DIMS["blade_len_m"], DIMS["blade_d_mm"] * MM, t_equiv, PHYS["blade_emissivity_upper"])
    feas = full_feasibility_report()
    pulse_avg_w = feas["cavity_dump_energy_j"] * feas["rep_rate_hz"]
    p_available = PHYS["laser_power_sustain_w"] + pulse_avg_w
    power_sufficient = p_available >= p_thermalized_w
    return dict(
        n_max_m3=n_max, n_mode_volume_reference_m3=n_mode_ref,
        density_fraction=density_fraction,
        above_mode_volume_scale=above_mode_scale,
        mode_volume_scale_not_density_limit=True,
        p_binding_pa=p_max, e_photon_j=e_ph,
        u_energy_density_j_m3=u,
        t_equiv_blackbody_k=t_equiv, t_equiv_blackbody_ev=t_equiv * 8.617333262e-5,
        t_eff_k=t_equiv, t_eff_ev=t_equiv * 8.617333262e-5,  # legacy numeric aliases
        exceeds_plasma_equivalent_temp=exceeds_plasma_equiv,
        superheated=exceeds_plasma_equiv,  # legacy alias; means equivalent-temperature excess only
        equivalent_temperature_not_thermodynamic=True,
        binding_holds=binding_holds,
        speculative_upper_envelope=True,
        evidence_status=binding["evidence_status"],
        blade_volume_m3=blade_vol, blade_area_m2=blade_area,
        energy_stored_j=energy_stored, energy_stored_kj=energy_stored / 1000.0,
        p_thermalized_blackbody_w=p_thermalized_w,
        p_sustain_required_w=p_thermalized_w,  # legacy key; see thermalized caveat
        p_available_w=p_available, power_sufficient=power_sufficient,
        power_shortfall=(p_thermalized_w / p_available if p_available > 0 else float("inf")),
        laser_optical_w=PHYS["laser_power_sustain_w"],
        pulse_average_optical_w=pulse_avg_w,
        available_power_is_upper_bound=True,
        description=("pressure-limited speculative photon-gas ceiling; density scale and "
                     "temperature are reference/equivalent quantities, not physical limits "
                     "or proof of a thermalized blade"),
    )


def oam_binding_synch_report():
    """OAM persistence through the EIT storage chain and hilt-spiral bookkeeping.

    The dark-state polariton can carry the same topological charge as the input
    photon (OAM storage is demonstrated in controlled EIT experiments), but that
    does not establish survival in a combustion-driven handheld hilt. The glass
    spiral is structural/symbolic: the optical helical phase pitch is l*lambda,
    so phase-front rotation at fixed z is optical-frequency-class, not something
    a piezo-actuated bulk housing can mechanically chase."""
    l = oam_topological_charge()
    structure_pitch = spiral_phc_pitch_m(l)
    pitch = oam_phase_pitch_m(l)
    twist_rate = spiral_phc_twist_rate_rad_m(l)
    oam_per_photon = oam_angular_momentum_per_photon_js(l)
    chem_pulse_s = PHYS.get("shutter_open_s", 1e-9)
    blade_twist_rad = twist_rate * DIMS["blade_len_m"]
    phasefront_rate_hz = c / pitch if pitch > 0 else float("inf")
    phasefront_turns = phasefront_rate_hz * chem_pulse_s
    phasefront_travel_m = c * chem_pulse_s
    oam_conserved_in_storage = True       # demonstrated for controlled EIT pulses
    chirality_preserved = True            # structural lattice symmetry
    combustion_environment_demonstrated = False
    blade_power = PHYS["laser_power_w"]
    torque = oam_torque_on_target_nm(blade_power, l)
    binding_holds_during_reaction = False
    conditional_binding_holds = (oam_conserved_in_storage
                                 and chirality_preserved)
    return dict(
        topological_charge=l,
        pitch_mm=structure_pitch * 1000.0,  # legacy structural-spiral key
        optical_phase_pitch_mm=pitch * 1000.0,
        structural_pitch_mm=structure_pitch * 1000.0,
        twist_rate_rad_m=twist_rate,
        twist_rate_rev_m=twist_rate / (2.0 * math.pi),
        blade_total_twist_rad=blade_twist_rad,
        blade_total_twist_deg=math.degrees(blade_twist_rad),
        chem_pulse_s=chem_pulse_s, chem_pulse_ns=chem_pulse_s * 1e9,
        phasefront_rate_hz=phasefront_rate_hz,
        phasefront_turns_during_pulse=phasefront_turns,
        phasefront_travel_m=phasefront_travel_m,
        mechanical_phase_tracking_possible=phasefront_rate_hz < 1e6,
        oam_per_photon_js=oam_per_photon,
        oam_per_photon_j=oam_per_photon,  # legacy key; units are J*s
        oam_per_photon_hbar=oam_per_photon / hbar,
        torque_on_target_nm=torque,
        blade_power_w=blade_power,
        oam_conserved_in_storage=oam_conserved_in_storage,
        chirality_preserved=chirality_preserved,
        combustion_environment_demonstrated=combustion_environment_demonstrated,
        conditional_binding_holds=conditional_binding_holds,
        binding_holds_during_reaction=binding_holds_during_reaction,
        reaction_binding_status=("UNPROVEN -- cryogenic EIT OAM storage does not establish "
                                 "survival in a combustion hilt"),
        synch_note=("the macroscopic glass spiral is symbolic/structural, not the optical "
                    "phase pitch; piezo can align or modulate the mode converter but cannot "
                    "track the optical-frequency-class helical phase front"))


def multichannel_piston_report(pump_power_w=None, n_held_m3=None, area_m2=None):
    """Parallel PhC/EIT piston channels needed before one channel saturates.

    Photon-number conservation gives v_front = Phi/(n A). Requiring v_front < c
    sets a maximum per-channel pump power n A c E_photon. The total chip width
    uses a conservative 4 um pitch per W1-style channel; length is governed by
    the longer of the taper and storage cell."""
    pump_power_w = PHYS["laser_power_w"] if pump_power_w is None else pump_power_w
    if n_held_m3 is None:
        barrier_j = phc_bandgap_barrier_j()
        mu = interaction_chemical_potential_j(PHYS["interaction_blueshift_mev"])
        n_store_cap = stored_photon_density_m3()
        n_spill = containment_density_ceiling_m3(barrier_j, mu, PHYS["n_target_m3"])
        n_held_m3 = min(n_store_cap, n_spill)
    area_m2 = area_m2 if area_m2 is not None else waveguide_mode_area_m2()
    e_ph = photon_energy_j(PHYS["wavelength_nm"] * NM)
    p_max = piston_flux_for_front_speed(c, n_held_m3, area_m2) * e_ph
    margin_target = max(1.0, PHYS.get("piston_channel_margin", 1.0))
    n_channels = (max(1, int(math.ceil(margin_target * pump_power_w / p_max)))
                  if p_max > 0 else 1)
    p_per_channel = pump_power_w / n_channels
    v_per_channel = piston_front_velocity_m_s(p_per_channel / e_ph, n_held_m3, area_m2)
    pitch_um = 4.0
    total_width_um = n_channels * pitch_um
    chip_w_mm = DIMS["phc_chip_w_mm"]
    fits_on_chip = total_width_um <= chip_w_mm * 1000.0
    taper_len_um = optimize_phc_taper()["taper_len_m"] * 1e6
    total_store_len_um = DIMS["buf_store_len_um"]
    channel_len_um = max(taper_len_um, total_store_len_um)
    channel_footprint_mm2 = (pitch_um / 1000.0) * channel_len_um / 1000.0
    chip_footprint_mm2 = n_channels * channel_footprint_mm2
    chip_area_mm2 = chip_w_mm * DIMS["phc_chip_d_mm"]
    fits_footprint = chip_footprint_mm2 <= chip_area_mm2
    return dict(
        n_channels=n_channels,
        p_per_channel_w=p_per_channel,
        v_per_channel_m_s=v_per_channel,
        v_per_channel_frac_c=v_per_channel / c,
        p_max_channel_w=p_max,
        margin_target=margin_target,
        saturation_margin=(p_max / p_per_channel if p_per_channel > 0 else float("inf")),
        pitch_um=pitch_um,
        total_width_um=total_width_um,
        total_width_mm=total_width_um / 1000.0,
        chip_w_mm=chip_w_mm,
        chip_d_mm=DIMS["phc_chip_d_mm"],
        fits_on_chip=fits_on_chip,
        taper_len_um=taper_len_um,
        store_len_um=total_store_len_um,
        channel_len_um=channel_len_um,
        channel_footprint_mm2=channel_footprint_mm2,
        chip_footprint_mm2=chip_footprint_mm2,
        chip_area_mm2=chip_area_mm2,
        fits_footprint=fits_footprint,
        n_held_m3=n_held_m3,
        mode_area_m2=area_m2,
        note=("parallelism solves flux saturation only; it does not solve the "
              "cryogenic/thermal-environment or macroscopic-blade energy walls"),
    )


def optimize_binding_chain(iters=None, seed=4242):
    """Search the binding chain for the most stationary hold that still meets
    the project's own targets. Objective: MINIMISE the residual drift, subject
    to (a) the barrier genuinely containing the column, (b) the binding
    surviving the 4 K store, (c) the held density landing in the 1e20-1e25
    target-density band, and (d) storing at least as much energy as the nominal
    design -- so the drift is not simply bought by shrinking the store.
    Pressure is retained only as an energy-density diagnostic, never as a
    solidity requirement.

    The sampled parameter ranges combine best-case values from different
    material systems, so the result is a parametric upper envelope rather than
    a buildable single-device design. Returns the best point, the nominal point
    for comparison, and the feasible count."""
    iters = PHYS["system_search_iters"] if iters is None else iters
    rng = random.Random(seed)
    nominal = photon_buffer_report()
    e_floor = nominal["e_stored_j"]

    def sample():
        p = {}
        for k, (lo, hi, _src) in OPT_BOUNDS.items():
            if k in ("dopant_m3",):
                p[k] = 10 ** rng.uniform(math.log10(lo), math.log10(hi))
            elif k in ("hold_s", "optical_depth"):
                p[k] = 10 ** rng.uniform(math.log10(lo), math.log10(hi))
            else:
                p[k] = rng.uniform(lo, hi)
        p["phc_ng_in"] = round(p["phc_ng_in"])
        p["budget_db"] = round(p["budget_db"])
        p["loss_db_cm"] = round(p["loss_db_cm"])
        return p

    best, n_feasible = None, 0
    for _ in range(iters):
        ev = _evaluate_binding_point(sample())
        if ev is None or ev["e_stored_j"] < e_floor:
            continue
        n_feasible += 1
        if best is None or ev["drift_m"] < best["drift_m"]:
            best = ev
    return dict(
        best=best, n_feasible=n_feasible, iters=iters,
        nominal_drift_m=zero_velocity_report()["drift_best_m"],
        nominal_solid_pct=nominal["solid_pct_buffer"],
        nominal_e_stored_j=e_floor,
        zero_point_m=zero_point_displacement_m(),
        pressure_is_not_shear_strength=True,
        composite_best_case_only=True,
        demonstrated_hardware=False)


def optimize_blade_column(iters=None, seed=1717):
    """Optimise the FREE column -- the blade itself. Objective: minimise the
    group velocity of light in the seeded blade (i.e. make the emitted beam as
    slow as real physics allows) subject to the blade still being usable:
      * the duty rate must stay at or above flicker fusion, or the blade visibly
        strobes;
      * the seed vapour must stay dilute enough to actually be a vapour;
      * the resupply must stay negligible;
      * the blade must remain within the design's own length/diameter range."""
    iters = PHYS["system_search_iters"] if iters is None else iters
    rng = random.Random(seed)
    amu = PHYS["seed_species_amu"]
    best, n_feasible = None, 0
    for _ in range(iters):
        length = rng.uniform(0.5, 1.0)
        dia_mm = rng.uniform(20.0, 40.0)
        od = 10 ** rng.uniform(math.log10(100.0), math.log10(1000.0))
        fusion = rng.uniform(PHYS["human_flicker_fusion_hz"], 400.0)
        n_seed = seed_density_for_od_m3(od, length)
        if n_seed > 1e17:
            continue
        v_duty = eit_min_group_velocity_m_s(length, fusion, od)
        refill = column_refill_mass_kg(length, dia_mm * MM, n_seed, amu) * fusion
        if refill > 1e-9:
            continue
        warm_speed = thermal_speed_m_s(PHYS["seed_vapour_temp_k"], amu)
        cold_state_prep_s = ((dia_mm * MM / 2.0) / warm_speed
                             + PHYS["plasma_recomb_time_s"])
        if cold_state_prep_s >= 0.1 / fusion:
            continue
        n_feasible += 1
        if best is not None and v_duty >= best["v_duty_m_s"]:
            continue
        best = dict(length_m=length, dia_mm=dia_mm,
                    optical_depth=od, fusion_hz=fusion,
                    seed_density_m3=n_seed, v_duty_m_s=v_duty,
                    below_c=c / v_duty if v_duty > 0 else float("inf"),
                    refill_kg_s=refill,
                    refill_ug_hr=refill * 3600.0 * 1e9,
                    cold_state_prep_s=cold_state_prep_s)
    nominal = duty_cycle_blade_report()
    return dict(best=best, n_feasible=n_feasible, iters=iters,
                nominal_v_duty_m_s=nominal["v_duty_m_s"],
                nominal_refill_ug_hr=nominal["refill_ug_hr"],
                frontier_timing_arithmetic_only=True,
                demonstrated_hardware=False,
                thermal_state_control_unresolved=True)


def blaster_enhanced_binding_report():
    """Speculative upper-envelope binding in the PhC densifier. The in-medium
    Kerr/Rydberg interaction scale is real, but the large Kerr/PhC/OAM
    multipliers and the magnetic term are not demonstrated mechanisms for
    binding a free-space photon bolt. They are retained only as a labelled
    what-if scenario; in free space the pulse still disperses according to
    ordinary optics."""
    l = PHYS["blaster_oam_charge"]
    kerr_factor = PHYS["blaster_kerr_factor"]
    b_axial = PHYS["blaster_mag_assist_t"]
    phc_factor = PHYS["blaster_phc_factor"]
    base = photon_binding_report()
    p_kerr = base["bulk_pa"]
    p_kerr_enhanced = p_kerr * kerr_factor
    p_mag = magnetic_pressure_pa(b_axial)
    oam_factor = l ** 2
    p_oam = p_kerr_enhanced * (oam_factor - 1.0)
    p_phc = p_kerr_enhanced * phc_factor
    rydberg_j = rydberg_pair_binding_energy_j(eit_transparency_bandwidth_hz())
    p_rydberg = PHYS["rydberg_blockade_density_m3"] * rydberg_j
    # Non-additive speculative optical envelope: magnetic pressure is a plasma
    # term, and overlapping Kerr/OAM/PhC multipliers cannot simply be summed.
    p_best_speculative_optical = max(p_kerr_enhanced, p_oam, p_phc)
    p_naive_incompatible_sum = p_kerr_enhanced + p_mag + p_oam + p_phc + p_rydberg
    p_total = p_best_speculative_optical
    solid = solid_pct(p_total)
    p_demonstrated = p_kerr + p_rydberg
    return dict(
        p_kerr_base_pa=p_kerr, p_kerr_enhanced_pa=p_kerr_enhanced,
        p_magnetic_pa=p_mag, p_oam_pa=p_oam, p_phc_pa=p_phc,
        p_rydberg_pa=p_rydberg,
        p_demonstrated_pa=p_demonstrated,
        p_upper_envelope_pa=p_total, p_upper_envelope_kpa=p_total / 1000.0,
        p_naive_incompatible_sum_pa=p_naive_incompatible_sum,
        magnetic_excluded_from_optical_envelope=True,
        optical_mechanisms_nonadditive=True,
        solid_pct=solid,
        demonstrated_solid_pct=solid_pct(p_demonstrated),
        enhancement_factor=p_total / p_kerr if p_kerr > 0 else float("inf"),
        behaves_solid=False,
        envelope_behaves_solid=p_total > 10000.0,
        binding_holds=False,
        envelope_binding_holds=p_total > p_kerr * 100.0,
        evidence_status="SPECULATIVE UPPER ENVELOPE -- not demonstrated free-space photon binding",
        mechanisms=[
            f"demonstrated Kerr/Rydberg scale: {p_demonstrated:.2f} Pa (in cryogenic EIT medium)",
            f"speculative engineered Kerr (x{kerr_factor:.0f}): {p_kerr_enhanced:.1f} Pa",
            f"plasma magnetic pressure ({b_axial:.1f} T): {p_mag:.0f} Pa -- not direct photon binding",
            f"speculative OAM multiplier (l={l}, x{oam_factor:.0f}): {p_oam:.1f} Pa",
            f"speculative PhC band-edge multiplier (x{phc_factor:.0f}): {p_phc:.1f} Pa",
        ])


def blaster_fusion_reactor_report():
    """The minuscule p-B11 fusion reactor in the blaster receiver.
    Smaller than the saber's (120g, 8cm^3) but still aneutronic and
    fightable. It powers the active cooling, adaptive optics, and PhC
    densifier -- the DPF chamber handles the shot itself."""
    p_thermal = PHYS["blaster_fusion_power_w"]
    eta = PHYS["blaster_fusion_eta"]
    p_electric = p_thermal * eta
    p_waste = p_thermal - p_electric
    # p-B11 fuel burn rate: energy per reaction -> reactions/s -> kg/s
    e_per_reaction = PHYS["pb11_energy_mev"] * 1e6 * ECHARGE
    reactions_per_s = p_thermal / e_per_reaction
    mass_per_reaction = 1.992646884e-26   # kg of p+B11 fuel per reaction
    fuel_kg_s = reactions_per_s * mass_per_reaction
    fuel_ug_s = fuel_kg_s * 1e9
    fuel_load_kg = 0.001  # explicit 1 g comparison load, not a modeled magazine inventory
    runtime_s = fuel_load_kg / fuel_kg_s if fuel_kg_s > 0 else float("inf")
    # does the reactor physically fit inside the receiver?
    receiver_vol_cm3 = (math.pi * (DIMS["bl_body_od_mm"] / 2.0) ** 2
                        * DIMS["bl_body_len_mm"]) / 1000.0   # mm^3 -> cm^3
    reactor_vol_cm3 = PHYS["blaster_fusion_vol_cm3"]
    fits = reactor_vol_cm3 < receiver_vol_cm3 * 0.15
    mass_kg = PHYS["blaster_fusion_mass_kg"]
    is_fightable = mass_kg < 0.2
    is_aneutronic = True
    # what the reactor powers: cooling + adaptive optics + PhC densifier
    active_cooling = PHYS["blaster_fusion_active_cooling_w"]
    optics_power = 50.0
    phc_power = 100.0
    total_aux = active_cooling + optics_power + phc_power
    power_sufficient = p_electric >= total_aux
    return dict(
        p_thermal_w=p_thermal, p_electric_w=p_electric, p_waste_w=p_waste,
        eta=eta, fuel_ug_s=fuel_ug_s, fuel_load_kg=fuel_load_kg, runtime_min=runtime_s / 60.0,
        reactor_mass_kg=mass_kg, reactor_vol_cm3=reactor_vol_cm3,
        receiver_vol_cm3=receiver_vol_cm3, fits_in_receiver=fits,
        is_fightable=is_fightable, is_aneutronic=is_aneutronic,
        active_cooling_w=active_cooling, optics_w=optics_power,
        phc_w=phc_power, total_aux_w=total_aux,
        power_sufficient=power_sufficient,
        spare_w=p_electric - total_aux,
        net_energy_demonstrated=False,
        technology_status="ASSUMED -- handheld net-energy p-B11 has never been demonstrated",
        description=(f"assumed minuscule p-B11 IEC fusion reactor, "
                     f"{mass_kg * 1000.0:.0f} g, {reactor_vol_cm3:.0f} cm^3, aneutronic"))


def blaster_gauntlet_report():
    """The thin gauntlet grip on the blaster pistol. Same physics as
    the saber's gauntlet, scaled to the smaller pistol grip."""
    grip_r = DIMS["bl_grip_od_mm"] * MM / 2.0
    grip_len = DIMS["bl_grip_len_mm"] * MM
    gauntlet_t = PHYS["blaster_gauntlet_t_mm"] * MM
    k_gauntlet = PHYS["blaster_gauntlet_k_w_mk"]
    gauntlet_area = 2.0 * math.pi * grip_r * grip_len
    r_gauntlet = gauntlet_t / (k_gauntlet * gauntlet_area)
    peltier_w = PHYS["blaster_gauntlet_peltier_w"]
    waste_w = PHYS["blaster_fusion_power_w"] * (1.0 - PHYS["blaster_fusion_eta"])
    residual_frac = 0.01
    residual_w = waste_w * residual_frac
    net_heat = max(0.0, residual_w - peltier_w)
    dT = net_heat * r_gauntlet
    hand_temp_k = PHYS["T_amb_K"] + dT
    # A Peltier does not destroy heat. At an optimistic small-signal COP of 2,
    # pumping peltier_w requires electrical input and rejects both the pumped
    # heat and that input on the hot side. In the pistol the only plausible
    # sink is the receiver active-cooling loop, so this is conditional on an
    # already heat-limited system -- not a free cooling artifact.
    peltier_cop = 2.0
    peltier_input_w = peltier_w / peltier_cop if peltier_w > 0 else 0.0
    peltier_hot_w = peltier_w + peltier_input_w
    passive_dT = residual_w * r_gauntlet
    passive_hand_temp_k = PHYS["T_amb_K"] + passive_dT
    return dict(
        thickness_mm=gauntlet_t * 1000.0,
        k_w_mk=k_gauntlet,
        peltier_w=peltier_w,
        peltier_cop=peltier_cop,
        peltier_input_w=peltier_input_w,
        peltier_hot_side_w=peltier_hot_w,
        hand_temp_c=hand_temp_k - 273.15,
        hand_feels_cool=dT < 5.0,
        passive_hand_temp_c=passive_hand_temp_k - 273.15,
        hand_temp_is_conditional=True,
        residual_heat_w=residual_w,
        residual_frac_assumed=residual_frac,
        waste_intercepted_w=waste_w * (1.0 - residual_frac),
        peltier_margin_w=peltier_w - residual_w,
        peltier_rejection_ok=False,
        rejection_note=("30 W cold-side pumping is thermodynamically possible only if the "
                        "receiver cooling loop accepts the ~45 W hot-side load; the loop "
                        "is already insufficient for the reactor/shot waste"),
        is_thin=gauntlet_t * 1000.0 < 5.0,
        description="thin aerogel-fabric gauntlet with conditional Peltier micro-cooler")


def blaster_oam_report():
    """OAM bookkeeping for the fictional photon-bolt pulse.

    A mode converter can imprint l=3 azimuthal phase winding; the optical
    phase-surface pitch is l*lambda (micrometres), while the visible 80 rev/m
    corkscrew in the renderer is only a macroscopic mnemonic. OAM carries
    angular momentum but does not confine or solidify a free-space packet."""
    l = PHYS["blaster_oam_charge"]
    twist = PHYS["blaster_oam_twist_rev_m"]             # visual/macroscopic display twist only
    visual_pitch = 1000.0 / twist if twist > 0 else 0.0
    wl = PHYS["blaster_wavelength_nm"] * NM
    phase_pitch_m = oam_phase_pitch_m(l, wl)
    phase_twist_rev_m = 1.0 / phase_pitch_m if phase_pitch_m > 0 else float("inf")
    oam_per_photon = l * hbar
    e_ph = photon_energy_j(wl)
    e_delivered = PHYS["blaster_shots_target"] * PHYS["fifty_bmg_energy_j"]
    n_photons = e_delivered / e_ph
    total_oam = n_photons * oam_per_photon
    tau = (total_oam / PHYS["blaster_pulse_s"]
           if PHYS["blaster_pulse_s"] > 0 else 0.0)
    oam_confinement = 1.0 + l ** 2 * 0.1
    # OAM changes phase/Intensity structure and carries angular momentum; it
    # does NOT provide a proven l^2 free-space confinement factor. Keep the
    # speculative coefficient visible but do not use it to shrink the spot.
    spot_at_range = diffraction_divergence_spot_mm(
        PHYS["blaster_aperture_mm"], PHYS["blaster_range_m"])
    return dict(
        topological_charge=l, twist_rate_rev_m=twist,
        visual_twist_rate_rev_m=twist, visual_pitch_mm=visual_pitch,
        pitch_mm=phase_pitch_m * 1000.0,
        optical_phase_pitch_mm=phase_pitch_m * 1000.0,
        optical_phase_twist_rev_m=phase_twist_rev_m,
        oam_per_photon=oam_per_photon, n_photons=n_photons,
        total_oam=total_oam, torque_on_target=tau,
        oam_confinement_factor=oam_confinement,
        oam_confines_free_space=False,
        spot_at_range_mm=spot_at_range,
        is_twisted=True,
        description=(f"l={l} OAM phase-mode pulse; {twist:.0f} rev/m is only the "
                     f"macroscopic visual helix"))


# the blaster's chamber/receiver insulation sleeve: the hilt's winning
# gradient stack (Insulatrix/RTP2.0 materials), thinned to a pistol sleeve --
# hot side faces the DPF chamber, the carbon aerogel faces the hand
BLASTER_INS_STACK = [("alumina_foam", 2.0), ("ceramic_fiber", 2.0),
                     ("silica_aerogel", 3.0), ("mli", 1.5),
                     ("carbon_aerogel", 2.0)]


def blaster_durability_report():
    """The hilt's durability upgrades applied to the pistol -- the same
    engineering the hilts received, scaled to the weapon:

    (1) SLEEVE: a gradient insulation sleeve (Insulatrix/RTP2.0 materials,
        thinner plies for the pistol form factor) wraps the DPF chamber and
        the hot end of the receiver. Transient erfc through each ply during
        a full-magazine firing string; every ply is checked against its
        service temperature and the receiver skin against the same touch
        limit the hilt grip must meet.
    (2) REJECTION: the fusion-powered active cooling plus the vented
        receiver's chimney draft (the same stack-effect model as the hilt's
        heat-director cone) must shed the reactor waste + the per-shot wall
        load -- honest steady-state check, not an assumption.
    (3) SERVICE: a per-part wear budget (DPF electrode erosion, IEC grid
        sputter, MEMS focus optics, PhC thermal shock, Peltier, pump,
        gauntlet fabric) -- the same wear-budget model the hilt's
        service_lifetime_report uses; the minimum shots-to-budget is the
        service interval.
    (4) MAGAZINE: the real pellet count in the 70 mm grip magazine ->
        shots per reload."""
    fus = blaster_fusion_reactor_report()
    gaul = blaster_gauntlet_report()

    # ---- heat sources -------------------------------------------------------
    e_shot = PHYS["blaster_shots_target"] * PHYS["fifty_bmg_energy_j"]
    wall_j = e_shot * PHYS["blaster_wall_frac"]            # wall deposit / shot
    cadence = PHYS["blaster_fire_cadence_s"]               # sustained s/shot
    p_shot = wall_j / cadence                              # mean wall watts
    p_waste = fus["p_waste_w"]
    p_cooling = fus["active_cooling_w"]
    # The grip Peltier's electrical input is additional system heat. The heat
    # it lifts out of the glove is already part of the reactor-waste total, so
    # only the input is added here (avoiding double counting).
    p_peltier_extra = gaul.get("peltier_input_w", 0.0)
    p_heat_total = p_waste + p_shot + p_peltier_extra
    # Active cooling is a heat pump, not a heat sink: it does not make joules
    # disappear. Unless a hot-side radiator is explicitly modeled, only the
    # vented receiver can reject heat to the environment. Use the full heat
    # load for the conservative interior/skin transient and report the pump as
    # redistribution capacity rather than rejection capacity.
    p_residual = p_heat_total

    # ---- magazine: pellets fit in the grip column --------------------------
    n_rx = pb11_reactions_for_energy(e_shot, PHYS["blaster_conv_eff"])
    fuel_ug = pb11_fuel_mass_kg(n_rx) * 1e9
    pellets = int(DIMS["bl_mag_len_mm"] // PHYS["blaster_pellet_pitch_mm"])

    # ---- insulation sleeve around the chamber band -------------------------
    stack = BLASTER_INS_STACK
    wall_t = PHYS["blaster_ins_wall_mm"] * MM
    ch_r = DIMS["bl_chamber_od_mm"] * MM / 2.0
    r_out = ch_r + sum(t for _, t in stack) * MM + wall_t
    sleeve_len = DIMS["bl_chamber_len_mm"] * MM
    layers, _ = _stack_resistance(r_out, sleeve_len, wall_t, stack)
    r_stack = sum(rr for _, rr in layers)
    r_film = 1.0 / (10.0 * 2.0 * math.pi * r_out * sleeve_len)

    # the firing string that heats it: a full magazine at sustained cadence.
    # the hot mass is the chamber + receiver metal around it (~0.3 kg at
    # steel-equivalent cp), not the thin sleeve itself
    string_s = pellets * cadence
    t_interior, dt_interior = hilt_interior_heatup_k(
        p_residual, string_s, interior_mass_kg=0.30)
    face_temps = hilt_layer_face_temps(stack, t_interior, string_s)
    skin_k = face_temps[-1][1] if face_temps else PHYS["T_amb_K"]
    violations = [(mk, round(t, 1)) for mk, t in face_temps
                  if t > HILT_INS_MATS[mk]["t_max"]]
    skin_safe = skin_k <= PHYS["grip_skin_limit_k"]

    # sleeve mass (plies at their real densities)
    sleeve_mass = 0.0
    r_acc = r_out - wall_t
    for mk, tmm in stack:
        m = HILT_INS_MATS[mk]
        r2 = r_acc - tmm * MM
        sleeve_mass += m["rho"] * math.pi * (r_acc ** 2 - r2 ** 2) * sleeve_len
        r_acc = r2
    sleeve_mass += PHYS["rho_shell_kg_m3"] * math.pi * (r_out ** 2 - (r_out - wall_t) ** 2) * sleeve_len \
        if "rho_shell_kg_m3" in PHYS else 0.0

    # ---- rejection: the vented receiver is a chimney (stack-effect) --------
    vent_area = 18.0 * 0.002 * 0.004            # 18 slots x 2x4 mm
    duct_h = 0.040                               # plume duct rise ~40 mm
    dT_plume = max(t_interior - PHYS["T_amb_K"], 5.0)
    v_chim = math.sqrt(19.62 * duct_h * dT_plume / PHYS["T_amb_K"])
    m_dot = 1.16 * vent_area * v_chim
    vent_w = m_dot * 1005.0 * dT_plume
    p_rejected_w = vent_w
    rejects = p_rejected_w >= p_heat_total
    p_unrejected_w = max(0.0, p_heat_total - p_rejected_w)
    # Honest duty limit: heat-pump capacity can redistribute heat but cannot be
    # counted as environmental rejection without a hot-side radiator model.
    heat_per_string_j = p_heat_total * string_s
    cooldown_s = (heat_per_string_j / p_rejected_w) if p_rejected_w > 0 else float("inf")
    duty_frac = p_rejected_w / p_heat_total if p_heat_total > 0 else 0.0

    # ---- service interval: wear budgets, same model as the hilt ------------
    wear = [
        dict(part="DPF chamber electrodes", mech="sputter erosion per shot",
             per_shot=1.0, budget=PHYS["blaster_dpf_shots_rated"], units="shots",
             note="tungsten DPF electrodes, ~5e4 shots before re-face "
                  "(depot service) -- THE limiting part"),
        dict(part="IEC fusion grid", mech="sputter, powered hours",
             per_shot=cadence * 0.5 / 3600.0, budget=5000.0, units="h",
             note="grid only powers during charge-up, ~half the cadence"),
        dict(part="MEMS focus mirrors", mech="actuations",
             per_shot=1.0, budget=1.0e9, units="actuations",
             note="one refocus per shot; MEMS rated 1e9"),
        dict(part="PhC densifier", mech="thermal shock cycles",
             per_shot=1.0, budget=1.0e5, units="cycles",
             note="~1e5 pulse cycles before band-edge drift"),
        dict(part="Peltier micro-cooler", mech="thermal cycles",
             per_shot=1.0, budget=2.0e5, units="cycles",
             note="thermoelectric modules rated ~200k cycles"),
        dict(part="active-cooling pump", mech="powered hours",
             per_shot=cadence / 3600.0, budget=20000.0, units="h",
             note="micro-pump MTBF ~20k h"),
        dict(part="gauntlet aerogel fabric", mech="thermal aging",
             per_shot=cadence / 3600.0, budget=30000.0, units="h",
             note="ages over years of hot service -- not limiting"),
    ]
    for w in wear:
        w["shots"] = (w["budget"] / w["per_shot"]
                      if w["per_shot"] > 0 else float("inf"))
    wear.sort(key=lambda w: w["shots"])
    limiting = wear[0]
    service_years = {rate: limiting["shots"] / rate / 365.25
                     for rate in (5, 20, 100)}            # shots/day

    return dict(
        e_shot_j=e_shot, wall_j_per_shot=wall_j, cadence_s=cadence,
        p_shot_mean_w=p_shot, p_waste_w=p_waste, p_cooling_w=p_cooling,
        peltier_extra_heat_w=p_peltier_extra, p_heat_total_w=p_heat_total,
        p_residual_w=p_residual,
        pellets_per_mag=pellets, fuel_ug_per_shot=fuel_ug,
        stack_mm=sum(t for _, t in stack), stack=list(stack),
        r_stack_k_w=r_stack, r_film_k_w=r_film,
        string_s=string_s, t_interior_k=t_interior, dt_interior_k=dt_interior,
        face_temps=face_temps, layer_violations=violations,
        skin_k=skin_k, skin_c=skin_k - 273.15,
        skin_safe=skin_safe, skin_limit_k=PHYS["grip_skin_limit_k"],
        sleeve_mass_g=sleeve_mass * 1000.0,
        vent_area_mm2=vent_area * 1e6, vent_w=vent_w, chimney_v_m_s=v_chim,
        active_pump_capacity_w=p_cooling,
        p_rejected_w=p_rejected_w, p_unrejected_w=p_unrejected_w,
        active_cooling_is_rejection=False,
        rejects_waste=rejects, cooldown_after_mag_s=cooldown_s,
        duty_frac=duty_frac, heat_per_string_j=heat_per_string_j,
        wear=wear, limiting=limiting,
        shots_to_service=limiting["shots"], service_years=service_years,
        hand_temp_c=gaul["hand_temp_c"],
        note=("pistol durability mirrors the hilt's upgrades: gradient "
              "Insulatrix/RTP2.0 sleeve + chimney-vented receiver + a wear "
              "budget. Active pumping is not counted as heat rejection unless "
              "a hot-side radiator is added; sustained fire is duty-limited"),
    )


def print_lifetime():
    """The --lifetime report: the closed regenerative reactant loop and
    the wear-based service interval -- 'long-term use, near no refuel'."""
    fr = fuel_regeneration_report()
    sl = service_lifetime_report()
    print("=" * 78)
    print("FUEL & SERVICE LIFE -- closed regenerative reactant loop")
    print("=" * 78)
    print("  the photon engine burns Al + O2 -> Al2O3 (~16.4 MJ/kg reactant mix). Instead of")
    print("  disposable cartridges, the ash is CAPTURED and then reduced back")
    print("  to Al + O2 by a molten-salt electrolyser in an external dock.")
    print("  The reactant is a")
    print("  WORKING MASS -- it cycles, it is not consumed. Dock electricity is")
    print("  the honest input; the optional handheld fusion brick is not required.")
    print()
    print("-- REGENERATION ---------------------------------------------------")
    print(f"  reactant charge        : {fr['reactant_g']:.0f} g ({DIMS['cartridges']} regenerable cartridges)")
    print(f"  burn rate / per burn   : {fr['fuel_flow_kg_s'] * 1000:.2f} g/s, "
          f"{fr['spent_g_per_burn']:.1f} g per {fr['burn_s']:.1f} s burn")
    print(f"  regen energy           : {fr['regen_e_j_kg'] / 1e6:.0f} MJ/kg of reactant mix "
          "(~47.5 MJ/kg Al industrial electrolysis x 52.9 wt% Al)")
    print(f"  regen power / rate     : {fr['p_regen_w']:.0f} W external dock -> "
          f"{fr['regen_g_s'] * 1000:.2f} mg/s")
    print(f"  regen time             : {fr['regen_s_burn']:.0f} s per burn, "
          f"{fr['regen_s_full'] / 60:.0f} min for a fully spent charge")
    print(f"  sustainable duty       : ~{fr['ignitions_per_day']:.0f} ignitions/day while regenerating")
    print(f"  loop loss              : ~{fr['cycle_loss'] * 100:.1f}% of the charge per cycle -> top-up every ~"
          f"{fr['cycles_to_topup']:.0f} ignitions")
    print(f"  fusion fuel for baseline : {fr['fus_fuel_g_per_burn'] * 1e6:.2f} ug per burn "
          f"(optional ASSUMED-reactor comparison: {fr['fus_fuel_g_per_burn_if_used'] * 1e6:.2f} ug)")
    print(f"  oxidizer packaging       : {fr['oxidizer_packaging_status']}")
    print(f"    cartridge {fr['cartridge_volume_cm3']:.1f} cm^3 vs ideal reactant minimum "
          f"{fr['min_reactant_volume_cm3']:.1f} cm^3 (volume margin {fr['oxidizer_volume_margin']:.2f}x)")
    print(f"  {fr['refuel_note']}")
    print()
    print("-- SERVICE LIFE (wear, the real limiter) --------------------------")
    print("  %s" % ("part".ljust(30) + "wear mechanism".ljust(38) + "ignitions"))
    for w in sl["wear"]:
        print("  %s%s%.0f" % (w["part"].ljust(30), w["mech"].ljust(38), w["ignitions"]))
    print()
    print(f"  LIMITING PART: {sl['limiting']['part']} -- {sl['limiting']['mech']}")
    print(f"    {sl['limiting']['note']}")
    print(f"    service interval ~{sl['ignitions_to_service']:.0f} ignitions")
    print(f"    = {sl['service_years'][1]:.1f} yr at 1 ignition/day, "
          f"{sl['service_years'][5]:.1f} yr at 5/day, "
          f"{sl['service_years'][20] * 365:.0f} days at 20/day sustained")
    print("  everything else on the wear table is years-to-decades -- the")
    print("  crucible liner is the only routine replacement item.")


def print_glove_fabrication():
    """The --glove report: the thermal glove as a separately manufactured
    item -- ply specs at mill level, cut pattern, seams, and the full
    NFPA-1971-style assembly sequence, plus the live thermal ratings."""
    glv = thermal_glove_report()
    fab = glove_fabrication_report()
    print("=" * 78)
    print("THERMAL GLOVE -- separate fabricated item (NFPA-1971-style layup)")
    print("=" * 78)
    print("  worn mass %.1f g | fabricated %.1f g | %d plies | %.2f mm stack"
          % (fab["worn_mass_g"], fab["fab_mass_g"], len(fab["plies"]),
             glv["t_total_mm"]))
    print()
    for p in fab["plies"]:
        print("  PLY -- %s" % p["name"])
        print("    %.2f mm, %.0f g/m2, k=%.3f W/m-K  ->  cut %.1f g"
              % (p["t_mm"], p["gsm"] * 1000, p["k"], p["cut_mass_g"]))
        print("    spec   : %s" % p["spec"])
        print("    pattern: %s" % p["cut"])
        print()
    print("  FABRICATION SEQUENCE:")
    for s in fab["steps"]:
        print("    %s" % s)
    print()
    print("  masses: plies %.1f g + thread %.1f g + cuff binding %.1f g"
          % (fab["plies_mass_g"], fab["thread_g"], fab["binding_g"]))
    print("         = %.1f g off the sewing table (worn %.1f g; rest is trim)"
          % (fab["fab_mass_g"], fab["worn_mass_g"]))
    print()
    print("  LIVE RATINGS:")
    print("    TPP-style (2 cal/cm2-s): %.0f cal/cm2 (%.1f s to burn)"
          % (glv["tpp_cal_cm2"], glv["t_tpp_s"]))
    print("    contact vs %.0f K fins : %.0f s pain, %.0f s burn"
          % (PHYS["radiator_temp_k"], glv["t_contact_pain_s"],
             glv["t_contact_burn_s"]))
    print("    blade flux at %.1f cm  : %.2e W/m2 -> outer face fails in %.3f s"
          % (glv["standoff_m"] * 100.0, glv["flux_hand_w_m2"], glv["t_blade_outer_degrade_s"]))
    print("    diffusion-only skin time: %.1f s, but that is irrelevant after outer-face failure"
          % glv["t_blade_skin_burn_s"])
    print("    hand side over grip    : %.0f C" % glv["hand_temp_c"])
    print("    honest note: %s" % glv["note"])


def print_hilt_classes():
    """The --hilt-classes report: the 13-style weight ladder, every number
    live-computed against this model (not cached sweep output)."""
    rows = hilt_class_ladder()
    print("=" * 78)
    print("HILT WEIGHT-CLASS LADDER -- 13 styles, best functioning build per")
    print("0.2 lb tier. 3.0 lb is the CEILING, not the target; every class is")
    print("re-priced and re-verified live through hilt_mass_budget() + the")
    print("same thermal helpers the reference design uses.")
    print("=" * 78)
    print("  sweep: hilt_hybrid_sim.py --ladder (shells x thicknesses x stacks")
    print("  x crucibles x buffers x banks x option flags, at true scale)")
    print()
    print("  %-3s %-11s %-6s | %-13s | %-7s | %s"
          % ("#", "style", "cap", "verdict", "mass", "winning configuration"))
    print("  " + "-" * 74)
    for r in rows:
        if not r["feasible"]:
            print("  %-3d %-11s %-6s | %-13s | %-7s | lightest possible: %.2f lb"
                  % (r["cls"], r["style"], "%.1f" % r["cap_lb"], r["verdict"],
                     "--", r["nearest_lb"]))
            continue
        s, ev = r["spec"], r["eval"]
        extras = []
        if s["fusion"]:
            extras.append("+fusion")
        if s["cone"]:
            extras.append("+cone")
        if s["glove"]:
            extras.append("+glove")
        if s["engine"]:
            cfg = ("%s%.2f mm wall, %s, buf %d g, %d Wh, %d cart%s"
                   % ("x%.2f " % s.get("scale", 1.0)
                      if s.get("scale", 1.0) < 0.999 else "",
                      s["wall_mm"], "B3-lean", s["buffer_kg"] * 1000,
                      s["pack_wh"], s["cartridges"],
                      " " + " ".join(extras) if extras else ""))
        else:
            cfg = ("%.2f mm wall, %d Wh%s  [no engine module]"
                   % (s["wall_mm"], s["pack_wh"],
                      " " + " ".join(extras) if extras else ""))
        print("  %-3d %-11s %-6s | %-13s | %-7s | %s"
              % (r["cls"], r["style"], "%.1f" % r["cap_lb"], r["verdict"],
                 "%.2flb" % ev["total_lb"], cfg))
    n_f = sum(1 for r in rows if r.get("ok", False))
    print("  " + "-" * 74)
    print("  %d of 13 classes have a mass-, thermal- AND packaging-closed build;"
          % n_f)
    print("  infeasible tiers are labelled instead of faking miniaturization.")

    for r in rows:
        hdr = "CLASS %d -- %s (cap %.1f lb)" % (r["cls"], r["style"], r["cap_lb"])
        print()
        print(hdr)
        print("-" * len(hdr))
        if not r["feasible"]:
            print("  no build clears this cap. Lightest physically-legal hilt:")
            print("    %.3f kg = %.2f lb (sustain-only floor -- optics + bank"
                  % (r["nearest_kg"], r["nearest_lb"]))
            print("    + grip insulation on the thinnest structural shell;")
            print("    nothing removable is left to cut)")
            continue
        s, ev = r["spec"], r["eval"]
        print(f"  verdict          : {r['verdict']}"
              f"{'' if r['ok'] else '  ** RE-VERIFY FAILED: ' + ', '.join(r.get('failures', [])) + ' **'}")
        pk = ev["packaging"]
        print("  packaging        : bay %.0f%%, pommel %.0f%%, grip %.0f%% of usable volume -- %s"
              % (pk["bay_packing_fraction"] * 100.0,
                 pk["pommel_packing_fraction"] * 100.0,
                 pk["grip_packing_fraction"] * 100.0,
                 "fits" if ev["packaging_ok"] else "DOES NOT FIT"))
        if s.get("scale", 1.0) < 0.999:
            print("  miniaturized     : x%.2f linear downscale of the full engine model"
                  % s["scale"])
            if ev["packaging_ok"]:
                print("                     grip %.0f mm long, blade %.2f m -- geometry-closed scaled saber"
                      % (DIMS["grip_len_mm"] * s["scale"],
                         DIMS["blade_len_m"] * s["scale"]))
            else:
                print("                     NOT geometry-closed: fixed wall/insulation gauges do not shrink")
        print("  shell            : %s @ %.2f mm wall"
              % (PHYS["shell_name"], s["wall_mm"]))
        print("  grip stack       : polyimide aerogel / MLI / carbon aerogel")
        if s["engine"]:
            print("  bay stack        : alumina foam / silica aerogel / MLI / carbon aerogel (B3-lean)")
            print("  crucible         : HfC (margin %+.0f K vs the %.0f K combustor)"
                  % (ev["crucible_margin_k"], PHYS["chem_chamber_temp_k"]))
            print("  buffer / bank    : %d g / %d Wh, %d cartridge%s"
                  % (s["buffer_kg"] * 1000, s["pack_wh"], s["cartridges"],
                     "s" if s["cartridges"] != 1 else ""))
            print("  engine runtime   : %.1f s honest burn (min(fuel %.1f s, buffer %.1f s))"
                  % (ev["engine_runtime_s"], ev["chem_runtime_s"],
                     ev["thermal_runtime_s"]))
            print("  bay skin (burn)  : %.0f K  (interior %.0f K, incidental-touch safe)"
                  % (ev["bay_skin_k"], ev["t_interior_k"]))
            print("  fuel             : regenerable closed loop -- ash electrolysed at an external dock (--lifetime)")
        else:
            print("  bank             : %d Wh -> %.1f h at the %.1f W sustain draw"
                  % (s["pack_wh"], ev["sustain_runtime_h"],
                     PHYS["laser_power_sustain_w"]))
            print("  honest limit     : optics + sustain light only -- no chem engine,")
            print("                     no blade pulse; it is the floor a real hilt can weigh")
        print(f"  options          : fusion={s['fusion']} cone={s['cone']} glove={s['glove']}")
        print("  grip skin        : %.0f K (limit %.0f K -- bare-hand safe)"
              % (ev["grip_skin_k"], PHYS["grip_skin_limit_k"]))
        print("  bending          : %.0f MPa vs %.0f MPa working (x3 safety)"
              % (ev["sigma_mpa"], PHYS["shell_sigma_working_mpa"]))
        print("  TOTAL            : %.3f kg = %.2f lb  (cap %.1f lb -- %s)"
              % (ev["total_kg"], ev["total_lb"], r["cap_lb"],
                 "inside" if r["meets_cap"] else "OVER"))
        top = ev["parts"][:6]
        print("  heaviest parts   : " + ", ".join("%s %.0fg" % (n, m * 1000)
                                                for n, m in top))
    print()
    print("  the trade the ladder exposes: the chem-engine module (crucible +")
    print("  combustor + fins + bay insulation ~ 0.25 kg) cannot shrink below a")
    print("  real minimum. Class 1 is therefore impossible; classes 2-5 are")
    print("  volume-closed miniaturized engineering models with proportionally")
    print("  shorter burns, not stripped floor models. Above ~1.4 lb each +0.2 lb")
    print("  tier buys buffer mass -> burn time, then the cone/glove/fusion extras.")


def print_hilt():
    """The --hilt report: the hybrid-material hilt, every number live.
    Mass budget part-by-part, the winning insulation stacks with each
    layer's working temperature, the heat-director cone's ray-marched
    performance, and the fabric glove's real protection ratings."""
    mb = hilt_mass_budget()
    hyb = hilt_hybrid_stack_report()
    hc = heat_cone_report()
    glv = thermal_glove_report()
    spec = hyb["spec"]
    print("=" * 78)
    print("HYBRID HILT -- the materials sweep winner, every number computed live")
    print("=" * 78)
    print("  candidates swept: 28,800 builds (shell x thickness x grip-stack x")
    print("  bay-stack x crucible x buffer x bank), all priced at true scale from")
    print("  the Insulatrix / CeramicCement / RTP2.0 material databases")
    print()
    print("-- STRUCTURE --------------------------------------------------------------")
    print(f"  shell: {spec['shell']} braided tube, {spec['shell_t_mm']:.1f} mm wall")
    print(f"    rho {PHYS['rho_shell_kg_m3']:.0f} kg/m3 -- 3.1x lighter than the old Ti-HfC")
    print(f"    sword-block bending: {hyb['sigma_mpa']:.0f} MPa vs "
          f"{PHYS['shell_sigma_working_mpa']:.0f} MPa working "
          f"({'OK at 3x safety' if hyb['struct_ok'] else 'FAILS'})")
    print(f"    service limit {PHYS['shell_t_max_k']:.0f} K vs ~{hyb['grip_skin_k']:.0f} K cold-face duty")
    print()
    print("-- MASS BUDGET (live-computed from the same geometry build_hilt draws) --")
    for name, kg in mb["parts"]:
        print(f"    {name:<34s} {kg * 1000:8.1f} g")
    print(f"    {'--------------------------------------------'}")
    print(f"    {'TOTAL':<34s} {mb['total_kg'] * 1000:8.1f} g = {mb['total_lb']:.2f} lb")
    print(f"    spec: <= {mb['target_kg']:.3f} kg (3.0 lb)  ->  "
          f"{'MEETS (' + format(mb['margin_g'], '+.0f') + ' g margin)' if mb['meets_target'] else 'OVER'}")
    print(f"    note: {mb['note']}")
    print()
    print("-- VOLUMETRIC PACKAGING AUDIT (mass closure is not enough) ------------")
    pk = hilt_packaging_report()
    print(f"  engine-bay bore: {pk['bay_bore_cm3']:.1f} cm^3 at "
          f"{pk['bay_inner_radius_mm']:.1f} mm inner radius")
    for name, vol in pk["bay_items"]:
        print(f"    {name:<34s} {vol:7.1f} cm^3")
    print(f"    {'solid displacement total':<34s} {pk['bay_solid_cm3']:7.1f} cm^3 "
          f"= {pk['bay_packing_fraction']*100:.0f}% of bore")
    print(f"    rigid core envelope {pk['core_envelope_radius_mm']:.1f} mm vs bore "
          f"{pk['bay_inner_radius_mm']:.1f} mm -> {pk['bay_radial_clearance_mm']:+.1f} mm clearance  "
          f"({'FIT' if pk['bay_fit'] else 'DOES NOT FIT'})")
    print(f"  pommel bore: {pk['pommel_solid_cm3']:.1f}/{pk['pommel_bore_cm3']:.1f} cm^3 "
          f"({pk['pommel_packing_fraction']*100:.0f}%) -- cartridge rack + dock/feed hardware")
    print(f"  grip bore:   {pk['grip_solid_cm3']:.1f}/{pk['grip_bore_cm3']:.1f} cm^3 "
          f"({pk['grip_packing_fraction']*100:.0f}%) -- conformal energy-cell array")
    print(f"  dense buffer: {pk['buffer_volume_cm3']:.1f} cm^3 of {PHYS['buffer_material']}; "
          "a low-density carbon foam of the same mass could not fit")
    print(f"  packaging verdict: {'FIT' if pk['all_fit'] else 'DOES NOT FIT'}")
    print()
    print("-- GRIP INSULATION STACK (inside -> out, the G1-flex winner) ----------")
    for mk, tmm in spec["grip_stack"]:
        m = HILT_INS_MATS[mk]
        print(f"    {mk:<18s} {tmm:4.1f} mm   k={m['k']:.3f}  rho={m['rho']:.0f}  T_max={m['t_max']:.0f} K   [{m['src']}]")
    print(f"    + {spec['shell']} shell {spec['shell_t_mm']:.1f} mm")
    print(f"  laser heat split: only {hyb['grip_frac_out'] * 100:.1f}% of the "
          f"{PHYS['laser_power_sustain_w']:.1f} W sustain load crosses the grip wall")
    print(f"  grip skin: {hyb['grip_skin_c']:.1f} C (limit "
          f"{PHYS['grip_skin_limit_k'] - 273.15:.0f} C, ISO 13732-1) -- "
          f"{'BARE-HAND SAFE' if hyb['bare_hand_safe'] else 'TOO HOT'}")
    print()
    print("-- ENGINE-BAY STACK (the B1-gradient winner: refractory -> aerogel ----")
    print("   -> MLI -> carbon aerogel cold-face; each layer sees less dT) ------")
    print(f"  emitter inner face is fixed at {hyb['t_interior_k']:.0f} K for the "
          f"{hyb['engine_runtime_s']:.1f} s burn; the wall transient is finite-volume, not lumped")
    print(f"  model: {hyb['engine_wall_model']}")
    print(f"  fixed-face wall heat over the burn: {hyb['wall_heat_j']/1000:.1f} kJ "
          f"({hyb['wall_heat_fraction_of_waste']*100:.0f}% of total waste energy; the decoupled "
          "buffer runtime is therefore conservative screening, not a coupled combustor design)")
    for mk, t in hyb["face_temps"]:
        m = HILT_INS_MATS[mk]
        verdict = "OK" if t <= m["t_max"] else "OVER LIMIT"
        print(f"    {mk:<18s} inner face {t:6.0f} K  vs T_max {m['t_max']:.0f} K  {verdict}")
    print(f"  bay skin during the burn: {hyb['bay_skin_c']:.0f} C (incidental-touch safe < 70 C)")
    print(f"  HfC crucible melt margin vs the {PHYS['chem_chamber_temp_k']:.0f} K combustor: +"
          f"{hyb['crucible_margin_k']:.0f} K")
    print(f"  honest limiter: the {PHYS['buffer_mass_kg'] * 1000:.0f} g buffer bounds the burn to ~"
          f"{hyb['thermal_runtime_s']:.1f} s -- duty-cycled, stated")
    print()
    print("-- HEAT-DIRECTOR CONE (the coned top) -----------------------------------")
    print(f"  {DIMS['cone_len_mm']:.0f} mm AlN frustum, {DIMS['cone_base_od_mm']:.0f} -> "
          f"{DIMS['cone_tip_od_mm']:.0f} mm OD, {DIMS['cone_gap_mm']:.0f} mm standoff")
    print(f"  ray-marched ({hc['n_rays']} rays off the blade's inner {hc['inside_len_mm']:.0f} mm):")
    print(f"    {hc['fwd_fraction'] * 100:.0f}% re-vectored FORWARD along the blade")
    print(f"    {hc['back_fraction'] * 100:.0f}% escapes the base gap (away from the hand)")
    print(f"    {hc['absorbed_fraction'] * 100:.1f}% absorbed by the aluminized liner")
    print(f"  radiant power vectored forward: {hc['p_forward_w']:.2e} W")
    print(f"  chimney draft {hc['chimney_v_m_s']:.1f} m/s through the tip annulus: "
          f"{hc['chimney_w']:.0f} W of head plume ducted forward")
    print(f"  cone skin in a burst: {hc['cone_skin_c']:.0f} C -- runs hot BY DESIGN (AlN, rated "
          f"{PHYS['cone_t_max_k'] - 273.15:.0f} C; it is a heat part, not a grip)")
    print()
    print("-- THERMAL GLOVE (the fabric glove for extreme heat) ------------------")
    for name, tmm, k, gsm in glv["plies"]:
        print(f"    {name:<38s} {tmm:4.2f} mm  k={k:.3f}  {gsm * 1000:.0f} g/m2")
    print(f"  total {glv['t_total_mm']:.2f} mm, {glv['mass_kg'] * 1000:.0f} g, effective k "
          f"{glv['k_eff_w_mk']:.3f} W/m-K")
    print(f"  TPP-style rating (NFPA-1971 2 cal/cm2-s): ~"
          f"{glv['tpp_cal_cm2']:.0f} cal/cm2 ({glv['t_tpp_s']:.1f} s to burn)")
    print(f"  contact vs the {PHYS['radiator_temp_k']:.0f} K fin pack: "
          f"{glv['t_contact_pain_s']:.0f} s to pain, {glv['t_contact_burn_s']:.0f} s to burn")
    print(f"  finite-line blade-flux upper envelope at {glv['standoff_m'] * 100:.1f} cm closest approach: "
          f"{glv['flux_hand_w_m2']:.3e} W/m2 -> outer face fails in {glv['t_blade_outer_degrade_s']:.4f} s")
    print(f"  extrapolated diffusion-only skin time {glv['t_blade_skin_burn_s']:.1f} s is not physically usable "
          "once the reflective face has failed")
    print(f"  hand side over the grip: {glv['hand_temp_c']:.0f} C")
    print(f"  honest note: {glv['note']}")
    print()
    print("-- GLOVE FABRICATION (separate item -- how it is actually made) --")
    fab = glove_fabrication_report()
    for p in fab["plies"]:
        print(f"    {p['name']:<38s} cut {p['cut_mass_g']:.1f} g  [{p['role']}]")
        print(f"      {p['spec']}")
        print(f"      pattern: {p['cut']}")
    print(f"  assembly ({len(fab['steps'])} steps, {fab['seam_len_m']:.2f} m of aramid-thread seams at "
          f"{fab['stitches_per_cm']:.0f} st/cm):")
    for s in fab["steps"]:
        print(f"    {s}")
    print(f"  masses: plies {fab['plies_mass_g']:.1f} g + thread {fab['thread_g']:.1f} g + cuff binding "
          f"{fab['binding_g']:.1f} g = {fab['fab_mass_g']:.1f} g fabricated")
    print(f"  worn mass priced in the hilt budget: {fab['worn_mass_g']:.1f} g (worn-area build-up; the difference is cut waste/trim)")
    print(f"  {fab['note']}")
    print()
    print("-- FUEL / SERVICE LIFE (closed regenerative loop) -------------------")
    fr = fuel_regeneration_report()
    sl = service_lifetime_report()
    print(f"  reactant {fr['reactant_g']:.0f} g burns at {fr['fuel_flow_kg_s'] * 1000:.2f} g/s -> "
          f"{fr['spent_g_per_burn']:.1f} g converted to Al2O3 per {fr['burn_s']:.1f} s burn")
    print(f"  dock electrolyser ({fr['p_regen_w']:.0f} W external dock, baseline): "
          f"{fr['regen_s_burn']:.0f} s per burn, {fr['regen_s_full'] / 60:.0f} min for a fully spent charge")
    print(f"  source: {fr['regeneration_source']}")
    print(f"  {fr['refuel_note']}")
    print(f"  fusion fuel for the baseline loop: {fr['fus_fuel_g_per_burn'] * 1e6:.2f} ug per burn "
          f"(optional what-if comparison: {fr['fus_fuel_g_per_burn_if_used'] * 1e6:.2f} ug)")
    print(f"  service interval (wear, not fuel): {sl['limiting']['part']} ~"
          f"{sl['ignitions_to_service']:.0f} ignitions")
    print(f"    -> {sl['service_years'][1]:.1f} yr at 1/day, "
          f"{sl['service_years'][5]:.1f} yr at 5/day, "
          f"{sl['service_years'][20] * 365:.0f} days at 20/day heavy use")


# =============================================================================
# SECTION 8 -- SELFTEST / STRESS TEST / CONSOLE REPORTS / LEGACY CHARTS / MAIN
# =============================================================================

def stress_test(samples=3000, seed=20261231):
    """Deterministic property/invariant sweep over the physics engine.

    ``--selftest`` is an integration test: it proves the reports, geometry and
    UI paths build. This is the complementary *background runner*: thousands of
    sampled physical inputs check algebraic inverses, conservation relations,
    positivity/finiteness and the new correctness fixes. It intentionally stays
    out of pygame so it is fast enough to run very large sweeps in CI.
    """
    rng = random.Random(seed)
    checks = 0
    failures = []

    def check(label, cond):
        nonlocal checks
        checks += 1
        if not cond and len(failures) < 40:
            failures.append(label)

    def finite_tree(x):
        if isinstance(x, bool) or x is None or isinstance(x, str):
            return True
        if isinstance(x, (int, float, np.integer, np.floating)):
            return math.isfinite(float(x))
        if isinstance(x, dict):
            return all(finite_tree(v) for v in x.values())
        if isinstance(x, (list, tuple)):
            return all(finite_tree(v) for v in x)
        return True

    def close(a, b, rel=1e-8, abs_=0.0):
        return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= abs_ + rel * max(abs(a), abs(b))

    for i in range(samples):
        wl = 10.0 ** rng.uniform(-9.0, -6.0)
        temp = rng.uniform(300.0, 20000.0)
        mass = 10.0 ** rng.uniform(-38.0, -28.0)
        power = 10.0 ** rng.uniform(-3.0, 5.0)
        diameter = 10.0 ** rng.uniform(-4.0, -1.0)
        length = rng.uniform(0.2, 1.2)
        eta = rng.uniform(0.05, 0.9)
        refl = rng.uniform(0.50, 0.999999)
        n_g = 10.0 ** rng.uniform(0.0, 5.0)
        density = 10.0 ** rng.uniform(15.0, 24.0)
        area = 10.0 ** rng.uniform(-12.0, -4.0)
        hold = 10.0 ** rng.uniform(-9.0, 4.0)
        od = rng.uniform(10.0, 1000.0)
        force = rng.uniform(0.1, 1000.0)
        current = rng.uniform(10.0, 10000.0)
        radius = rng.uniform(0.002, 0.05)
        energy = rng.uniform(1.0, 1.0e5)
        mat = MATERIALS[rng.choice(MATERIAL_KEYS)]

        check("photon energy", finite_tree(photon_energy_j(wl)) and photon_energy_j(wl) > 0)
        check("BEC density", finite_tree(critical_density_bec(temp, mass))
              and critical_density_bec(temp, mass) > 0)
        avg_i, peak_i = gaussian_focus_intensity(power, diameter)
        check("Gaussian focus inverse", finite_tree((avg_i, peak_i)) and close(peak_i, 2.0 * avg_i))
        check("column intensity", finite_tree(column_intensity(power, diameter))
              and column_intensity(power, diameter) > 0)
        check("blackbody loss", blackbody_radiative_power(temp, area, 0.9, 300.0) >= 0.0
              and planck_spectral_exitance_w_m2_m(temp, wl) >= 0.0
              and 0.0 <= blackbody_band_fraction(temp, wl, wl * 1e-4) < 1.0)
        check("cylinder area", cylinder_surface_area(length, diameter) > math.pi * diameter * length - 1e-15)
        check("chemical flow/runtime", chem_fuel_flow_kg_s(power, eta, 3.0e7) > 0
              and reactant_runtime_s(0.1, chem_fuel_flow_kg_s(power, eta, 3.0e7)) > 0)
        check("cavity chain", cavity_finesse(refl) > 0
              and cavity_photon_lifetime_s(length, refl) > 0
              and cavity_dump_peak_power_w(cavity_dump_energy_j(power, hold), hold / 10.0) > 0)
        check("MLI/radiator", 0 < mli_effective_emissivity(10, 0.03) < 1.0
              and radiator_dissipation_w(area, temp, 300.0, 0.9, 10.0) >= 0.0)
        check("blade budget", blade_power_budget(length, diameter, temp, 0.8)[0] >= 0.0)
        check("slow light", slow_light_group_velocity(n_g) <= c
              and effective_photon_mass_kg(wl, n_g) > 0)
        mu = interaction_chemical_potential_j(rng.uniform(0.01, 10.0))
        check("bound-fluid chain", fluid_speed_of_sound(mu, mass) >= 0.0
              and healing_length_m(mu, mass) > 0.0
              and fluid_bulk_modulus_pa(mu, density) > 0.0
              and binding_temperature_ceiling_k(mu) > 0.0)
        check("mechanical response", lateral_load_shear_stress_pa(force, diameter) > 0.0
              and deborah_number(healing_time_s(mu), 0.1) > 0.0
              and compression_restoring_pressure_pa(mu * density, 0.1) > 0.0)
        target_ng = rng.uniform(2.0, 200.0)
        a_target = phc_lattice_for_group_index(target_ng)
        check("PhC inverse", close(phc_group_index(phc_bandedge_detuning(a_target)), target_ng, 2e-8)
              and phc_backscatter_loss_db_m(target_ng) > 0.0)
        v_eit = eit_min_group_velocity_m_s(length, 1.0 / hold, od)
        v_res = residual_group_velocity_m_s(v_eit, rng.uniform(30.0, 100.0))
        check("EIT/extinction", 0.0 < v_res <= v_eit
              and eit_transparency_bandwidth_hz(optical_depth=od) > 0.0)
        v_piston = piston_front_velocity_m_s(power / photon_energy_j(wl), density, area)
        check("piston inverse", close(piston_flux_for_front_speed(v_piston, density, area),
                                    power / photon_energy_j(wl), 1e-7)
              and photon_gas_pressure_pa(density, wl) > 0.0)
        check("beam optics", self_focusing_critical_power_w(1.5, 1e-20, wl) > 0.0
              and rayleigh_range_m(diameter, 1.0, wl) > 0.0
              and resonant_cross_section_m2(wl) > 0.0
              and seed_density_for_od_m3(od, length, wl) > 0.0)
        check("thermal kinetics", thermal_speed_m_s(temp, 23.0) > 0.0
              and convective_mixing_time_s(radius, temp, 23.0) > 0.0
              and column_refill_mass_kg(length, diameter, density, 23.0) >= 0.0)
        u_ab, qc_ab, qcd_ab, qn_ab, ev_ab = cut_recession_velocity_m_s(mat, temp, radius)
        check("ablation chain", finite_tree((
            volumetric_ablation_energy_j_m3(mat),
            plasma_contact_flux_w_m2(temp, mat["refl"], plasma_emissivity=1.0),
            conduction_loss_flux_w_m2(mat, radius),
            (u_ab, qc_ab, qcd_ab, qn_ab, ev_ab)))
              and (u_ab <= 0.0 or close(qn_ab, u_ab * ev_ab, 1e-8)))
        check("EM confinement", ampere_force_per_length_n_m(current, current, radius) > 0.0
              and current_for_clash_a(force, length, radius) > 0.0
              and z_pinch_surface_field_t(current, radius) > 0.0
              and magnetic_pressure_pa(z_pinch_surface_field_t(current, radius)) > 0.0)
        n_ph = photon_number_density_m3(power / area, wl)
        check("photon density inverse", close(beam_intensity_for_density(n_ph, wl), power / area, 1e-7)
              and radiation_pressure_pa(power / area, 1.0) > 0.0)
        i_solid = current_for_solid_pct(100.0, radius)
        check("solid-percent inverse", close(
            solid_pct(magnetic_pressure_pa(z_pinch_surface_field_t(i_solid, radius))), 100.0, 1e-8))
        check("plasma system", bennett_pinch_current_a(density, radius, temp) > 0.0
              and arc_column_power_w(current, length, 1000.0) > 0.0
              and alfven_speed_m_s(1.0, density, 14.5) > 0.0
              and mhd_growth_rate_hz(1.0e6, radius) > 0.0
              and chemical_primary_runtime_s(power, 1.0, 3.0e7, eta) > 0.0
              and blade_radiant_flux_w_m2(power, length, 0.5, 0.7) > 0.0)
        n_rx = pb11_reactions_for_energy(energy, eta)
        check("p-B11 chain", n_rx > 0.0 and pb11_fuel_mass_kg(n_rx) > 0.0
              and pulse_peak_power_w(energy, 1e-9) > 0.0
              and focal_fluence_j_cm2(energy, 3.0) > 0.0
              and diffraction_divergence_spot_mm(50.8, 30.0) > 0.0
              and photon_recoil_ns(energy) > 0.0)
        check("blackbody colour", all(0 <= ch <= 255 for ch in blackbody_rgb(temp)))

    # --- fixed edge cases that must stay stable -----------------------------
    check("BEC zero-temperature edge", critical_density_bec(0.0, 1e-34) == float("inf"))
    check("zero-power runtimes", supercap_runtime_hours(10.0, 0.0) == float("inf")
          and reactant_runtime_s(1.0, 0.0) == float("inf")
          and thermally_limited_runtime_s(1.0, 0.0) == float("inf"))
    check("piston zero-area edge", piston_front_velocity_m_s(1.0, 1.0, 0.0) == float("inf"))
    check("dump zero-open edge", cavity_dump_peak_power_w(1.0, 0.0) == float("inf"))
    check("dark-state clamp", dark_state_mixing_angle_deg(2.0 * c)[0] <= 90.0)
    check("p-B11 edge", pb11_reactions_for_energy(0.0, 0.4) == 0.0
          and pb11_reactions_for_energy(1.0, 0.0) == float("inf"))
    check("Planck underflow/zero edges are correct limits",
          planck_spectral_exitance_w_m2_m(1e-300, 800e-9) == 0.0
          and planck_spectral_exitance_w_m2_m(0.0, 800e-9) == 0.0)
    check("blackbody extreme temperatures saturate instead of crashing",
          math.isfinite(blackbody_band_fraction(1e300, 800e-9, 1e-9))
          and blackbody_band_fraction(1e300, 800e-9, 1e-9) == 0.0
          and math.isinf(blade_power_budget(0.8, 0.03, 1e300, 0.8)[0]))
    check("zero/negative conversion efficiency means infinite fuel flow",
          chem_fuel_flow_kg_s(285.0, 0.0, 16.4e6) == float("inf"))
    check("group-index zero is the infinite-velocity limit",
          slow_light_group_velocity(0.0) == float("inf"))
    check("lossless cavity limits are infinite finesse/lifetime",
          cavity_finesse(1.0) == float("inf")
          and cavity_photon_lifetime_s(0.1, 1.0) == float("inf"))

    def raises_value_error(fn, *args):
        try:
            fn(*args)
            return False
        except ValueError:
            return True
        except Exception:
            return False

    check("unphysical inputs raise clean validation errors",
          raises_value_error(cavity_finesse, -0.5)
          and raises_value_error(cavity_finesse, 1.5)
          and raises_value_error(cavity_photon_lifetime_s, 0.1, 0.0)
          and raises_value_error(cavity_photon_lifetime_s, 0.1, 1.5)
          and raises_value_error(air_breakdown_band_w_m2, float("inf"))
          and raises_value_error(planck_spectral_exitance_w_m2_m, float("inf"), 800e-9))

    # --- report-level regression checks -------------------------------------
    fr = full_feasibility_report()
    check("chemical engine spectral bookkeeping", close(
        fr["p_chem_w"], fr["p_blackbody_w"] * fr["pump_to_coherent_eff"], 1e-10)
        and fr["direct_cavity_blackbody_fraction"] < 1e-8
        and close(fr["waste_heat_w"], fr["p_chem_input_w"] - fr["p_chem_w"], 1e-10)
        and fr["coherent_source_status"].startswith("FRONTIER"))
    check("blade-vs-source shortfalls are quantified against every input stage",
          close(fr["blade_vs_chem_coherent_shortfall"], fr["blade_p_rad_w"] / fr["p_chem_w"], 1e-10)
          and close(fr["blade_vs_blackbody_shortfall"], fr["blade_p_rad_w"] / fr["p_blackbody_w"], 1e-10)
          and fr["blade_vs_blackbody_shortfall"] > 1.0)
    oam = oam_binding_synch_report()
    check("OAM units fixed", close(oam["blade_total_twist_rad"],
                                   oam["twist_rate_rad_m"] * DIMS["blade_len_m"])
          and oam["phasefront_rate_hz"] > 1e9
          and not oam["mechanical_phase_tracking_possible"])
    sb = superheated_blade_report()
    check("superheated sustain is physics-derived", finite_tree(sb)
          and close(sb["energy_stored_j"], sb["u_energy_density_j_m3"] * sb["blade_volume_m3"])
          and sb["power_sufficient"] == (sb["p_available_w"] >= sb["p_sustain_required_w"]))
    fus = micro_fusion_reactor_report()
    check("fusion honestly tagged assumed", fus["technology_status"].startswith("ASSUMED")
          and not fus["net_energy_demonstrated"])
    pk = hilt_packaging_report()
    check("hilt packaging volume closure", finite_tree(pk) and pk["all_fit"]
          and pk["bay_packing_fraction"] <= 0.85
          and pk["bay_solid_cm3"] < pk["bay_bore_cm3"])
    glv = thermal_glove_report()
    check("glove model self-consistent", finite_tree(glv) and len(glv["plies"]) == 4
          and close(glv["t_total_mm"], sum(p[1] for p in glv["plies"]), 1e-10)
          and glv["mass_kg"] > 0.0 and glv["t_contact_burn_s"] > 0.0
          and glv["t_blade_burn_s"] < 1.0)
    bg = blaster_gauntlet_report()
    check("blaster gauntlet heat split", finite_tree(bg) and bg["is_thin"]
          and bg["waste_intercepted_w"] + bg["residual_heat_w"] > 0.0
          and bg["peltier_margin_w"] > 0.0)
    check("blaster gauntlet cooling is conditional and passive case is explicitly unsafe",
          bg["hand_temp_is_conditional"] and not bg["peltier_rejection_ok"]
          and bg["passive_hand_temp_c"] > 100.0)
    bl = blaster_report()
    check("blaster report finite + honest", finite_tree(bl)
          and any(s in ("WALL", "FICTION", "ASSUMED") for _, s, _ in bl["functions"]))
    obc = optimize_binding_chain(iters=400, seed=99)
    check("binding-chain optimizer respects the energy floor and honesty flags",
          finite_tree(obc["best"]) and obc["n_feasible"] >= 1
          and obc["best"]["e_stored_j"] >= obc["nominal_e_stored_j"]
          and obc["best"]["drift_m"] >= 0.0
          and obc["pressure_is_not_shear_strength"]
          and not obc["demonstrated_hardware"])
    obcol = optimize_blade_column(iters=2000, seed=5)
    check("blade-column optimizer honours the cold-state-prep timing gate",
          finite_tree(obcol) and obcol["n_feasible"] >= 1
          and obcol["best"]["v_duty_m_s"] > 0.0
          and obcol["best"]["cold_state_prep_s"] < 0.1 / obcol["best"]["fusion_hz"]
          and obcol["frontier_timing_arithmetic_only"]
          and not obcol["demonstrated_hardware"])
    fabr = hilt_fabrication_report()
    check("fabrication report reconciles with the live mass/packaging budgets",
          finite_tree(fabr) and len(fabr["shells"]) == 4 and len(fabr["walls"]) >= 3
          and close(fabr["total_kg"], hilt_mass_budget()["total_kg"], 1e-12)
          and all(any(tag in w[1] for tag in ("WALL", "FRONTIER", "ASSUMED"))
                  for w in fabr["walls"]))
    check("fabrication report carries the BOM and the blaster companion section",
          len(fabr["bom"]["lines"]) >= 10 and len(fabr["blaster"]) == 5
          and all(p["evidence"] for p in fabr["blaster"].values()))
    try:
        import tempfile, xml.dom.minidom as _minidom
        with tempfile.TemporaryDirectory() as _td:
            _bp = export_blueprint_svg(os.path.join(_td, "bp.svg"))
            _bb = export_blaster_blueprint_svg(os.path.join(_td, "bl.svg"))
            _gb = export_glove_blueprint_svg(os.path.join(_td, "gl.svg"))
            for _f in (_bp, _bb, _gb):
                _minidom.parse(_f)
            _txt = open(_bp, encoding="utf-8").read()
        check("blueprint SVG exports produce valid XML with live dims",
              "OAL" in _txt and "BILL OF MATERIALS" in _txt)
    except Exception as ex:
        check(f"blueprint SVG export raised {ex!r}", False)
    snap = regression_snapshot()
    check("regression snapshot flattens every report + constants cleanly",
          len(snap) > 1500 and snap["phys.wavelength_nm"] == PHYS["wavelength_nm"]
          and snap["dims.head_len_mm"] == DIMS["head_len_mm"]
          and snap["geometry.n_parts"] > 0
          and close(snap["hilt_mass.total_kg"], hilt_mass_budget()["total_kg"], 1e-12))
    cutr = cutting_report("mild steel", thickness_mm=20.0)
    check("cutting removal power is volumetrically consistent", close(
        cutr["removal_power_w"],
        cutr["recession_mm_s"] / 1000.0 * cutr["e_v_j_m3"] * cutr["removal_area_m2"], 1e-8)
        and close(cutr["removal_area_m2"],
                  DIMS["blade_d_mm"] * MM * 20.0 * MM, 1e-12))
    parts_a, z_a, blade_r_a = build_hilt()
    span_a = _parts_z_span(parts_a)
    parts_mini, z_mini, blade_r_mini = build_hilt_class(1)
    parts_b, z_b, blade_r_b = build_hilt()
    check("cached hilt clones are independent", z_a == z_b and blade_r_a == blade_r_b
          and close(_parts_z_span(parts_b), span_a)
          and z_mini < z_a and blade_r_mini < blade_r_a
          and all(pa is not pb for pa, pb in zip(parts_a, parts_b)))

    print("=" * 70)
    print(f"LS.py STRESS TEST -- {checks} checks ({samples} sampled cases + fixed/report checks)")
    if failures:
        for label in failures:
            print(f"  [FAIL] {label}")
        print("STRESS TEST FAILED")
        print("=" * 70)
        return False
    print("  [PASS] every sampled invariant held")
    print("STRESS TEST PASSED")
    print("=" * 70)
    return True


def selftest():
    """Headless build + physics + one offscreen render per scene. No display
    required (forces the SDL dummy driver) -- safe to run in CI."""
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    ok = True

    def check(label, cond):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {label}")
        ok = ok and cond

    print("=" * 70)
    print("LS.py SELFTEST")
    print("=" * 70)

    try:
        hilt_parts, hilt_len, blade_r = build_hilt()
        check("build_hilt()", len(hilt_parts) > 0)
        check("hilt length matches DIMS sum (incl. engine bay)",
              abs(hilt_len - (DIMS["head_len_mm"] + DIMS["grip_len_mm"] + DIMS["engine_bay_len_mm"]
                              + DIMS["pommel_len_mm"]) * MM) < 1e-9)
    except Exception as ex:
        check(f"build_hilt() raised {ex!r}", False)
        hilt_parts, hilt_len = [], 0.32

    try:
        cls_keys = {}
        for entry in HILT_CLASSES:
            cp, cz, cr = build_hilt_class(entry["cls"])
            cls_keys[entry["cls"]] = {p.key for p in cp}
            check(f"class {entry['cls']} '{entry['style']}' hilt builds finite scaled visual geometry",
                  len(cp) > 0 and cz > 0 and cr > 0)
        p1, z1, _ = build_hilt_class(1)
        p13, z13, _ = build_hilt_class(13)
        check("class geometry scaling is applied (class 1 visual study = 42% of the flagship)",
              abs(z1 / z13 - 0.42) < 1e-9 and z1 < z13)
        check("class hardware flags gate real parts (fusion + cone + gauntlet only where fitted)",
              "fusion_reactor" in cls_keys[13] and "fusion_reactor" not in cls_keys[1]
              and "gauntlet" not in cls_keys[1] and "heat_cone" not in cls_keys[1]
              and "gauntlet" in cls_keys[13])
        check("every class hilt shares the flagship part inventory",
              all({"aperture", "combustor", "hfc_crucible", "grip_shell",
                   "pommel_shell"} <= ks for ks in cls_keys.values()))
    except Exception as ex:
        check(f"build_hilt_class() raised {ex!r}", False)

    try:
        engine_parts, engine_len = build_engine_showcase()
        check("build_engine_showcase()", len(engine_parts) > 0)
    except Exception as ex:
        check(f"build_engine_showcase() raised {ex!r}", False)
        engine_parts, engine_len = [], 0.085

    try:
        showcase_parts, patch_m = build_microcavity_showcase()
        check("build_microcavity_showcase()", len(showcase_parts) > 0)
        n_holes = len(showcase_parts[4 if len(showcase_parts) > 4 else -1].meshes[0].faces) if showcase_parts else 0
        check("PhC hole lattice has faces", n_holes > 0)
    except Exception as ex:
        check(f"build_microcavity_showcase() raised {ex!r}", False)
        showcase_parts, patch_m = [], 0.02

    try:
        blade = build_blade_mesh(0.8, 0.03, 7500.0)
        check("build_blade_mesh()", len(blade.meshes[0].verts) > 0)
    except Exception as ex:
        check(f"build_blade_mesh() raised {ex!r}", False)

    try:
        rpt = full_feasibility_report()
        finite = all(math.isfinite(v) for v in rpt.values() if isinstance(v, float))
        check("full_feasibility_report() all-finite", finite)
        check("photon energy ~2.48e-19 J @ 800nm", abs(rpt["e_photon_j"] - 2.48e-19) / 2.48e-19 < 0.01)
        check("column intensity is far below breakdown (honest infeasibility)",
              rpt["column_ratio_to_threshold"] < 1e-3)
        check("BEC target density exceeds critical density (honest infeasibility)",
              rpt["ratio_solid"] > 1.0)
        check("chem engine fuel flow / runtime / cavity finesse are positive and finite",
              rpt["fuel_flow_kg_s"] > 0 and rpt["chem_runtime_s"] > 0 and rpt["cavity_finesse"] > 1.0)
        check("cavity-dump energy respects conservation (dump < total chemical energy over burn)",
              rpt["cavity_dump_energy_j"] < rpt["p_chem_w"] * rpt["chem_runtime_s"])
        check("correct SI air-breakdown units expose full-column reionization as impossible",
              not rpt["dump_reionizes_full_column"] and rpt["dump_ratio_to_threshold"] < 1.0)
        check("length-weighted slow-light correction leaves even the optimistic focal scale sub-millimetre",
              rpt["breakdown_spot_d_mm"] < 1.0 and not rpt["dump_reionizes_seed_filament"])
        check("average pulsed power stays <= continuous chem input (energy conservation over many pulses)",
              rpt["cavity_dump_energy_j"] * rpt["rep_rate_hz"] <= rpt["p_chem_w"] * 1.0001)
        check("pulsed average power is still far below the blade's continuous radiative need (honest: bursts, not sustain)",
              rpt["cavity_dump_energy_j"] * rpt["rep_rate_hz"] < rpt["blade_p_rad_w"])
        check("waste heat exceeds useful photon output (real: eta_photon<1 always means waste>0)",
              rpt["waste_heat_w"] > rpt["p_chem_w"])
        check("radiator alone cannot shed the captured waste heat (honest: forces the thermal-buffer limit)",
              rpt["radiator_capacity_w"] < rpt["captured_w"])
        check("engine runtime = min(fuel, thermal) -- the real bottleneck governs (fusion active cooling can push thermal past fuel)",
              rpt["engine_runtime_s"] == min(rpt["chem_runtime_s"], rpt["thermal_runtime_s"]))
        check("grip-side conduction stack keeps the laser's modest heat load to a sane double-digit/low-hundreds K rise",
              0.0 < rpt["dT_stack_k"] < 1000.0)
        check("MLI is correctly shown as irrelevant (not applied) at grip temperatures vs. dominant at engine-bay temps",
              rpt["dT_mli_grip_k"] > rpt["dT_stack_k"])
    except Exception as ex:
        check(f"full_feasibility_report() raised {ex!r}", False)

    try:
        buf_parts, buf_len = build_buffer_showcase()
        check("build_buffer_showcase()", len(buf_parts) >= 8)
        keys = {p.key for p in buf_parts}
        check("buffer scene has every stage of the chain (taper/stop/mirror/store/gate/packet)",
              {"buf_uniform", "buf_taper", "buf_stopline", "buf_mirror",
               "buf_store", "buf_gate", "buf_packet"} <= keys)
        taper = next(p for p in buf_parts if p.key == "buf_taper")
        check("chirped taper actually has drawn lattice holes",
              sum(len(m.faces) for m in taper.meshes) > 1000)
    except Exception as ex:
        check(f"build_buffer_showcase() raised {ex!r}", False)
        buf_parts, buf_len = [], 0.5

    try:
        r = photon_buffer_report()
        finite = all(math.isfinite(v) for v in r.values() if isinstance(v, float))
        check("photon_buffer_report() all-finite", finite)
        # --- the SHAPE is self-consistent with the band structure ------------
        check("stop line sits exactly at a = u_edge*lambda0 (the band-edge lattice constant)",
              abs(r["a_stop_nm"] - PHYS["phc_u_edge"] * PHYS["wavelength_nm"]) < 1e-6)
        check("the taper is a real chirp: a grows monotonically toward a_stop and stops short of it",
              r["a_in_nm"] < r["a_out_nm"] < r["a_stop_nm"])
        check("detuning at the taper entrance reproduces the design entrance group index",
              abs(phc_group_index(phc_bandedge_detuning(r["a_in_nm"] * NM))
                  - PHYS["phc_ng_in"]) / PHYS["phc_ng_in"] < 1e-6)
        prof = phc_taper_profile()[0]
        check("group index rises monotonically along the drawn taper profile (a real deceleration)",
              all(p["n_g"] <= q["n_g"] + 1e-9 for p, q in zip(prof, prof[1:])))
        check("the drawn taper geometry ends at the physics report's own endpoint lattice constant",
              abs(prof[-1]["a_m"] / NM - r["a_out_nm"]) < 1e-9)
        check("the chirp is sub-picometre-per-period (a smooth gradient, not a step)",
              0.0 < r["chirp_per_period_pm"] < 10.0)
        # --- the taper LENGTH is derived, not asserted -----------------------
        check("taper length is the crossing of the adiabatic and disorder limits (both bind at once)",
              r["limits_agree"])
        check("that crossing spends exactly the allotted backscatter budget",
              abs(r["taper_loss_db"] - PHYS["phc_taper_loss_budget_db"]) < 1e-6)
        check("adiabaticity number sits at the ~1 boundary by construction (the optimum)",
              0.5 < r["adiabaticity"] < 2.0)
        check("HONEST: disorder (alpha ~ n_g^2) stops the crystal ALONE from reaching v_g=0",
              (not r["crystal_alone_stops"]) and 50.0 < r["n_g_max"] < 1000.0)
        check("the taper still buys real slow light + compression (n_g >> entrance, v_g << c)",
              r["n_g_max"] > 10 * PHYS["phc_ng_in"] and r["v_g_taper_frac_c"] < 0.05
              and r["compression"] > 10.0)
        # --- the STOP and the HOLD -------------------------------------------
        check("EIT storage reaches metres-per-second (matches the real Hau-type slow-light regime)",
              0.01 < r["v_g_eit_m_s"] < 100.0 and r["n_g_eit"] > 1e6)
        check("with the control off the polariton is fully atomic (theta=90deg) -> v_g EXACTLY zero",
              abs(r["theta_off_deg"] - 90.0) < 1e-9)
        check("the EIT dark state is overwhelmingly spin-wave, not photon, while it crawls",
              r["photon_fraction_on"] < 1e-6)
        check("band-edge barrier greatly exceeds the interaction energy -> the column CANNOT run off",
              r["contained"] and r["barrier_over_mu"] > 10.0)
        check("the held density is set by the LOWER of the two ceilings (barrier vs. dopant)",
              r["n_held_m3"] == min(r["n_spill_m3"], r["n_store_cap_m3"]))
        check("held density lands inside the target-density band without implying solidity",
              r["density_in_target_band"] and r["density_band_does_not_imply_solid"])
        check("pressure is explicitly an energy-density reference, not shear strength or solidity",
              r["gas_pressure_pa"] > 0.0 and r["pressure_is_not_shear_strength"]
              and not r["solidness_metric_physical"] and r["static_shear_strength_pa"] == 0.0)
        # --- the PISTON -------------------------------------------------------
        check("piston equation is pure photon-number conservation (v_front scales linearly with flux)",
              abs(piston_front_velocity_m_s(2.0 * r["flux_pump_per_s"], r["n_held_m3"], r["mode_area_m2"])
                  - 2.0 * r["v_front_pump_m_s"]) / (2.0 * r["v_front_pump_m_s"]) < 1e-9)
        check("piston_flux_for_front_speed inverts piston_front_velocity_m_s exactly",
              abs(piston_front_velocity_m_s(
                  piston_flux_for_front_speed(3.7, r["n_held_m3"], r["mode_area_m2"]),
                  r["n_held_m3"], r["mode_area_m2"]) - 3.7) < 1e-9)
        check("a nanowatt-class supply makes the front creep at walking pace (supply-limited, not c)",
              0.0 < r["power_demo_w"] < 1e-6)
        check("HONEST: one channel saturates well below the design pump -> it must be split",
              r["saturated"] and r["piston_max_pump_w"] < PHYS["laser_power_w"]
              and r["channels_needed"] > 1.0)
        # --- the WALL at the exit ---------------------------------------------
        check("HONEST: leaving into the blade plasma the group index is ~1 -> it is light again at c",
              r["n_g_exit_minus_1"] < 1e-4 and r["exit_speed_frac_c"] > 0.9999)
        check("HONEST: the blade cross-section dwarfs the guided mode area by many orders",
              r["area_ratio"] > 1e6)
        check("the storage cell is picojoule-class (honest: a chip-scale store, not a blade's worth)",
              0.0 < r["e_stored_j"] < 1e-9)
    except Exception as ex:
        check(f"photon_buffer_report() raised {ex!r}", False)

    try:
        z = zero_velocity_report()
        finite = all(math.isfinite(v) for v in z.values() if isinstance(v, float))
        check("zero_velocity_report() all-finite", finite)
        # --- the ladder is monotonic: every stage is genuinely slower ---------
        ladder = [c, z["v_crystal_m_s"], z["v_crystal_best_m_s"], z["v_eit_nominal_m_s"],
                  z["v_slow_demo_m_s"], z["v_slow_best_m_s"], z["v_res_best_m_s"]]
        check("the velocity ladder decreases monotonically at every stage (each step really is slower)",
              all(a > b_ > 0 for a, b_ in zip(ladder, ladder[1:])))
        check("the chain ends >25 orders of magnitude below c",
              z["orders_below_c"] > 25.0)
        # --- the delay-bandwidth product, and that the nominal point obeys it -
        check("EIT delay-bandwidth product is exactly sqrt(OD) (the control field cancels)",
              abs(eit_delay_bandwidth_product(100.0) - 10.0) < 1e-12
              and abs(eit_delay_bandwidth_product(1e4) - 100.0) < 1e-9)
        buf = photon_buffer_report()
        check("the nominal EIT design point sits exactly ON the delay-bandwidth limit "
              "(tau * dw = sqrt(OD), not chosen freely)",
              abs(buf["eit_delay_s"] * 2 * math.pi * z["eit_window_nominal_hz"]
                  - math.sqrt(PHYS["eit_optical_depth"])) / math.sqrt(PHYS["eit_optical_depth"]) < 1e-9)
        check("halving the signal bandwidth exactly halves the minimum group velocity "
              "(slowness is bought with coherence time)",
              abs(eit_min_group_velocity_m_s(1e-4, 0.5, 1000.0)
                  - 0.5 * eit_min_group_velocity_m_s(1e-4, 1.0, 1000.0)) < 1e-30)
        check("a deeper medium is slower as 1/sqrt(OD) (the delay-bandwidth scaling, not linear)",
              abs(eit_min_group_velocity_m_s(1e-4, 1.0, 400.0)
                  / eit_min_group_velocity_m_s(1e-4, 1.0, 100.0) - 0.5) < 1e-12)
        # --- HONEST: the crystal cannot be pushed to zero by better fabrication
        check("HONEST: best-reported fabrication barely helps the crystal "
              "((budget/loss)^(1/4) scaling gives <3x)",
              1.0 < z["crystal_best_gain"] < 3.0 and z["v_crystal_best_m_s"] > 1e5)
        check("HONEST: even the best-case crystal is nowhere near stopping light",
              (not z["crystal_can_stop"]) and z["v_crystal_best_m_s"] / c > 1e-4)
        # --- the storage residual is derived from a component spec, not fiat --
        check("storage residual is the on-state velocity divided by the control extinction ratio",
              abs(z["v_res_best_m_s"] - z["v_slow_best_m_s"]
                  / 10 ** (PHYS["eit_control_extinction_db"] / 10.0))
              / z["v_res_best_m_s"] < 1e-9)
        check("residual velocity is strictly positive (honest: a real switch is never exactly off)",
              z["v_res_best_m_s"] > 0.0)
        check("a 10 dB better switch makes the hold exactly 10x more stationary (linear in intensity)",
              abs(residual_group_velocity_m_s(1.0, 60.0) / residual_group_velocity_m_s(1.0, 70.0)
                  - 10.0) < 1e-9)
        # --- the drift invariant: hold time cancels ---------------------------
        check("total drift over the hold is INDEPENDENT of how long it is held "
              "(2 pi L / (sqrt(OD) * extinction) -- duration is free)",
              z["drift_is_hold_independent"]
              and abs(z["drift_demo_m"] - z["drift_best_m"]) / z["drift_best_m"] < 1e-9)
        # --- zero-point vibration is a reference scale, not a position floor ----
        check("host-ion zero-point reference is picometre-scale but explicitly not a spin-wave position floor",
              1e-13 < z["zero_point_m"] < 1e-10 and z["zero_point_is_not_position_floor"])
        check("conditional drift is tiny versus the store, but not demonstrated in one material",
              z["below_host_zero_point_reference"] and z["host_zero_point_ratio"] > 100.0
              and z["storage_stationary_conditional"] and not z["storage_stationary_demonstrated"])
        check("the piston one-photon-per-hold reference rate is sub-nanometre per hold",
              0.0 < z["v_piston_floor_m_s"] < 1e-10 and z["piston_advance_pm"] < 1000.0)
    except Exception as ex:
        check(f"zero_velocity_report() raised {ex!r}", False)

    try:
        bs = beam_stabilization_report()
        finite = all(math.isfinite(v) for v in bs.values() if isinstance(v, float))
        check("beam_stabilization_report() all-finite", finite)
        # --- the critical-power formula is anchored to a MEASURED number ------
        check("self-focusing P_cr in AIR reproduces the measured ~3-5 GW femtosecond-filamentation "
              "threshold at 800 nm (the formula is calibrated, not asserted)",
              2.0e9 < bs["p_cr_air_w"] < 6.0e9)
        check("a real air filament runs at a few times critical power (self-consistent with the clamp)",
              1.0 <= bs["filament_ratio"] < 5.0 and bs["filament_real"])
        check("P_cr scales as 1/n2 (a stronger nonlinearity self-traps at lower power)",
              abs(self_focusing_critical_power_w(1.0, 2e-23)
                  / self_focusing_critical_power_w(1.0, 4e-23) - 2.0) < 1e-9)
        # --- diffraction is real, and the binding is what beats it ------------
        check("HONEST: an unbound blade-thin column really does diffract apart over a blade length",
              bs["diffracts_without_binding"] and bs["spread_ratio"] > 5.0)
        check("Rayleigh range scales as the square of the waist (real Gaussian-beam optics)",
              abs(rayleigh_range_m(2e-4) / rayleigh_range_m(1e-4) - 4.0) < 1e-9)
        check("in the engineered binding medium the beam IS self-trapped (stabilised, not spreading)",
              bs["beam_is_stabilized"] and bs["trapped_in_medium"] > 100.0
              and bs["p_cr_medium_w"] < 1.0)
        # --- closing the exit gap ---------------------------------------------
        check("seeding a metre-scale blade to OD=100 needs only a DILUTE vapour (not the limiter)",
              bs["seed_is_dilute"] and bs["seed_density_m3"] < 1e16)
        check("seed density scales as OD/(sigma L) -- doubling the blade halves the density needed",
              abs(seed_density_for_od_m3(100.0, 2.0) / seed_density_for_od_m3(100.0, 1.0) - 0.5) < 1e-9)
        check("a seeded open column keeps the emitted beam genuinely slow (metres per second, not c)",
              0.0 < bs["v_seeded_m_s"] < 100.0 and bs["n_g_seeded"] > 1e6)
        check("seeding closes the exit gap by many orders of magnitude vs. the bare plasma column",
              bs["orders_gap_closed"] > 10.0 and bs["n_g_seeded"] > bs["n_g_plasma"])
        # --- and the residual, which is thermal -------------------------------
        check("Doppler width scales as sqrt(T) (real thermal broadening)",
              abs(doppler_width_hz(1200.0, 87.0) / doppler_width_hz(300.0, 87.0) - 2.0) < 1e-9)
        check("HONEST: a 7500 K cutting plasma smears the line vastly past the EIT window -- "
              "no atomic coherence survives there",
              (not bs["coexists_with_cutting_blade"]) and bs["plasma_ratio"] > 1e4)
        check("the residual is a genuine either/or: the WARM seeded column is recoverable "
              "where the cutting plasma is not",
              bs["warm_recoverable"] and bs["warm_ratio"] < bs["plasma_ratio"])
    except Exception as ex:
        check(f"beam_stabilization_report() raised {ex!r}", False)

    try:
        dc = duty_cycle_blade_report()
        finite = all(math.isfinite(v) for v in dc.values() if isinstance(v, float))
        check("duty_cycle_blade_report() all-finite", finite)
        check("ROUTE A: the duty-cycle penalty comes from the delay-bandwidth limit, "
              "not from the pulsing (v_g scales with the cycle period)",
              abs(dc["slowing_penalty"] - PHYS["seed_blade_pulse_s"] / dc["period_s"]) < 1e-9)
        check("ROUTE A: a time-multiplexed blade is still enormously slowed (>1e6x below c)",
              dc["duty_below_c"] > 1e6 and dc["v_duty_m_s"] > dc["v_free_m_s"])
        check("ROUTE A: the hot phase really does blow the column apart (so re-seeding is required, "
              "not optional)",
              dc["blowout_m"] > DIMS["blade_len_m"])
        check("ROUTE A: heated atoms cannot rethermalise in place, so only cold re-injection can close the arithmetic",
              dc["resupply_negligible"] and dc["refill_ug_hr"] < 1000.0
              and not dc["collisional_recovery_possible"] and dc["cold_injection_fast_enough"]
              and dc["route_a_arithmetic_possible"])
        check("ROUTE B: convective mixing destroys a concentric cold core in well under one cycle",
              (not dc["route_b_works"]) and dc["mix_frac_of_cycle"] < 1e-3)
        check("mixing time scales linearly with the gap and inversely with thermal speed",
              abs(convective_mixing_time_s(2e-3, 7500.0, 87.0)
                  / convective_mixing_time_s(1e-3, 7500.0, 87.0) - 2.0) < 1e-9)
        check("thermal speed scales as sqrt(T/m) (real kinetic theory)",
              abs(thermal_speed_m_s(1200.0, 87.0) / thermal_speed_m_s(300.0, 87.0) - 2.0) < 1e-9)
        check("hold AND cut is at most frontier arithmetic: TIME closes on paper, SPACE fails, nothing is demonstrated",
              dc["route_a_arithmetic_possible"] and (not dc["route_b_works"])
              and (not dc["route_a_demonstrated"]) and (not dc["hold_and_cut_possible"]))
    except Exception as ex:
        check(f"duty_cycle_blade_report() raised {ex!r}", False)

    try:
        rows = requirement_audit()
        check("requirement_audit() covers every clause of the brief (>=14 traced requirements)",
              len(rows) >= 14)
        check("every audited clause names a real, callable function that computes it",
              all(any(hasattr(sys.modules[__name__], nm.strip())
                      for nm in row[2].split("/")) for row in rows))
        check("every audited clause carries an explicit evidence status",
              all(len(row) >= 6 and row[5] for row in rows))
        walls = [row for row in rows if str(row[5]).startswith("WALL")]
        check("REQUIREMENT COVERAGE: all clauses traced, with hard walls disclosed",
              len(rows) >= 14 and len(walls) >= 1)
    except Exception as ex:
        check(f"requirement_audit() raised {ex!r}", False)

    try:
        b = photon_binding_report()
        finite = all(math.isfinite(v) for v in b.values() if isinstance(v, float))
        check("photon_binding_report() all-finite", finite)
        check("polariton mass is an explicitly assumed curvature scale, not falsely derived from group index",
              b["m_eff_kg"] == PHYS["m_eff_kg"] and "ASSUMED" in b["m_eff_status"])
        check("Rydberg blockade radius is microscopic (~10 um class, ultracold-only)",
              1.0 < b["rydberg_blockade_um"] < 100.0)
        check("bound-photon bulk modulus is >1e9x softer than steel (honest: barely a 'hold')",
              b["bulk_vs_steel"] < 1e-9)
        check("binding needs cryogenic temps; the 7500 K plasma is far too hot (k_B T >> mu)",
              (not b["binds_at_plasma_temp"]) and b["thermal_ratio"] > 10.0)
        check("cannot parry a 100-lbf block: superfluid has ~zero static shear (needs crystalline order)",
              (not b["can_parry"]) and b["shear_margin"] < 1e-3)
        check("a slow swing is below the Landau critical velocity -> frictionless slip-through (no grip)",
              b["superfluid_slips"] and b["swing_speed_m_s"] < b["v_crit_m_s"])
        check("Deborah number << 1 -> behaves as a FLUID on a strike timescale (parts, cannot hit)",
              (not b["behaves_solid"]) and b["deborah"] < 1e-6)
        check("compressive spring-force for a 10% squeeze is imperceptible (<< 1 N, sub-milli-newton)",
              0.0 < b["spring_force_n"] < 1.0)
        check("supersolid density-modulation period is micron-scale (matches real polariton demos)",
              0.1 < b["supersolid_period_um"] < 100.0)
    except Exception as ex:
        check(f"photon_binding_report() raised {ex!r}", False)

    try:
        diamond = cutting_report("diamond")
        steel = cutting_report("mild steel")
        alu = cutting_report("aluminium 6061")
        ti = cutting_report("titanium Ti-6Al-4V")
        check("cutting model all-finite for a representative material (steel)",
              all(math.isfinite(v) for v in steel.values() if isinstance(v, float)))
        check("diamond is uncuttable: its huge conductivity bleeds heat away faster than the plasma supplies",
              (not diamond["can_cut"]) and diamond["conduction_limited"])
        check("high-k/high-reflectivity aluminium cuts far slower than low-k titanium (non-obvious but real)",
              alu["recession_mm_s"] < ti["recession_mm_s"])
        check("hotter plasma cuts steel faster (flux ~ T^4 ties the temp slider to performance)",
              cutting_report("mild steel", plasma_temp_k=10000.0)["recession_mm_s"] > steel["recession_mm_s"])
    except Exception as ex:
        check(f"cutting_report() raised {ex!r}", False)

    try:
        eng = engineered_saber_report()
        finite = all(math.isfinite(v) for v in eng.values() if isinstance(v, float))
        check("engineered_saber_report() all-finite", finite)
        # Ampere clash current scales as sqrt(force): doubling force -> sqrt(2)x current
        i50 = current_for_clash_a(50.0, 0.2, 0.006)
        i100 = current_for_clash_a(100.0, 0.2, 0.006)
        check("Ampere clash current follows sqrt(force) (real force law, not fudged)",
              abs(i100 / i50 - math.sqrt(2.0)) < 1e-6)
        check("design current confines the plasma (Z-pinch/Bennett self-confinement is real)",
              eng["self_confined"] and eng["i_design_a"] > eng["i_bennett_a"])
        check("local Z-pinch magnetic pressure vastly exceeds the photon fluid (not rigid shear)",
              eng["stiffness_gain"] > 100.0)
        check("real clash force is delivered at a plausible (kA-class, not absurd) current",
              1000.0 < eng["i_design_a"] < 20000.0)
        check("the arc-power price is real and large (MW-class): a cost, honestly reported",
              eng["p_arc_w"] > 1e6)
        # self-contained power is only a scaling study: runtime arithmetic is positive,
        # but the stated pack mass alone is far outside the handheld mass target.
        pw = eng["power"]
        check("idle-current arithmetic stays above the Bennett confinement current",
              eng["i_design_a"] * PHYS["idle_current_frac"] > eng["i_bennett_a"])
        check("power-pack contradiction is explicit: multi-kilogram pack cannot fit a 3 lb hilt",
              PHYS["hilt_pack_mass_kg"] * 2.20462 > 3.0 and pw["hilt_glow_s"] > 0.0)
        check("scorecard refuses fabricated success: no buildable-today PASS, with PARTIAL/FRONTIER hazards explicit",
              eng["n_pass"] == 0 and eng["n_partial"] >= 2
              and any(s == "FRONTIER" for _, s, _ in eng["functions"])
              and any(s == "HAZARD" for _, s, _ in eng["functions"]))
        # lethality: hazard consequence if such a device existed; not a build target
        leth = eng["lethality"]
        check("hazard audit quantifies lethality without treating the concept as buildable",
              leth["flesh_recession_mm_s"] > 10.0 and leth["lethal_margin"] > 100.0)
        # the REAL 'solid light' (photonic Mott insulator) -- honest wall
        mott = eng["mott"]
        check("real 'solid light' (photonic Mott insulator) is crystalline (U/J > 3.4) but cryogenic",
              mott["is_solid"] and mott["demo_temp_k"] < 1.0)
        check("a warm metre solid-light blade is astronomically far (huge temperature gap) -- honest wall",
              mott["temp_gap"] > 1e4)
        # Photon/plasma density is now a thermal-radiation reference, not a false axial beam.
        check("thermal-equilibrium photon density is below the project's dense-beam target (honest wall)",
              0.0 < eng["photon_density_m3"] < 1e20
              and eng["photon_density_is_blackbody_reference"])
        check("arc electrical power is explicitly not treated as axial optical intensity",
              eng["beam_power_is_not_axial_optical_intensity"])
        check("magnetic pressure dominates the tactile-pressure reference but supplies no shear strength",
              eng["pressure_reference_pa"] > 1000.0 and eng["p_mag_pa"] > eng["rad_pressure_pa"]
              and eng["pressure_is_not_shear_strength"] and eng["static_shear_strength_pa"] == 0.0)
        check("legacy solid-percent is only a pressure reference, not a physical solidity metric",
              0.0 < eng["solid_percent"] < 500.0 and not eng["optimised"])
        # sensitivity audit: pressure/current arithmetic is priced, not treated as an upgrade.
        opt = optimize_saber()
        check("saber sensitivity audit reports finite power/current/runtime arithmetic",
              opt["i_opt_a"] > 0.0 and opt["p_arc_w"] > 1e6 and opt["runtime_s"] > 0.0)
        check("Ampere-force arithmetic clears its own force target only as a plasma scaling sensitivity",
              eng["clash_force_opt_n"] >= PHYS["clash_force_target_n"])
        check("runtime arithmetic remains positive while the multi-kilogram pack contradiction stands",
              opt["runtime_s"] >= PHYS["min_runtime_s"]
              and PHYS["hilt_pack_mass_kg"] * 2.20462 > 3.0)
    except Exception as ex:
        check(f"engineered_saber_report() raised {ex!r}", False)
    # -- hybrid hilt: materials, mass budget, cone, glove, fuel, ladder ----
    try:
        hyb = hilt_hybrid_stack_report()
        mb = hilt_mass_budget()
        glv = thermal_glove_report()
        hc = heat_cone_report()
        check("hilt hybrid reports all-finite",
              all(math.isfinite(v) for v in (
                  hyb["grip_skin_k"], hyb["bay_skin_k"], hyb["t_interior_k"],
                  mb["total_kg"], glv["tpp_cal_cm2"], glv["hand_temp_k"],
                  hc["fwd_fraction"], hc["cone_skin_k"])))
        check("hilt mass budget meets the 3.0 lb spec (live-computed, every part priced)",
              mb["total_kg"] <= PHYS["hilt_mass_target_kg"])
        pk = hilt_packaging_report()
        check("hilt packaging audit: engine bay, pommel and grip volumes all close",
              pk["all_fit"] and pk["bay_packing_fraction"] <= 0.85
              and pk["buffer_volume_cm3"] > 0.0)
        check("thermal-buffer material choice is volume-consistent (dense ceramic, not impossible foam)",
              PHYS["buffer_density_kg_m3"] >= 3000.0
              and pk["buffer_volume_cm3"] < pk["bay_bore_cm3"] * 0.65)
        check("grip skin stays under the ISO-13732 bare-hand limit (holdable)",
              hyb["grip_skin_k"] <= PHYS["grip_skin_limit_k"])
        check("bay skin stays incidental-touch-safe through a whole burn",
              hyb["bay_skin_k"] <= 343.0)
        check("no insulation layer exceeds its service temperature (gradient stack works)",
              not hyb["layer_violations"])
        check("HfC crucible keeps melt margin over the 3800 K combustor (only candidate that can)",
              hyb["crucible_margin_k"] > 0.0)
        check("CFRP-PEEK40 shell holds the sword-block bending load at 3x safety",
              hyb["struct_ok"])
        check("heat-director cone vectors the MAJORITY of intercepted radiation forward",
              hc["fwd_fraction"] > 0.5)
        check("cone skin stays under its AlN service limit during a burst",
              hc["cone_skin_k"] <= PHYS["cone_t_max_k"])
        check("thermal glove TPP-style rating is in the real protective-glove band",
              glv["tpp_cal_cm2"] > 4.0)
        check("glove gives real seconds of protection against the 400 K fin pack",
              glv["t_contact_burn_s"] > 5.0)
        check("glove hand-side temperature stays bare-hand safe over the grip",
              glv["hand_temp_k"] <= PHYS["grip_skin_limit_k"])
        gt = gauntlet_thermal_report()
        check("glove active-cooling audit rejects the unconstrained 50 W Peltier artifact",
              not gt["peltier_rejection_ok"] and PHYS["gauntlet_active_cooling_w"] == 0.0)
        check("glove is honest about sub-second closest-geometry blade-flux protection",
              glv["t_blade_burn_s"] < 1.0 and glv["standoff_m"] < 0.1)
        fr = fuel_regeneration_report()
        sl = service_lifetime_report()
        check("fuel regeneration: dock regen covers a full burn's reactant in minutes",
              fr["regen_g_s"] > 0.0 and fr["regen_s_burn"] < 3600.0
              and fr["regen_s_full"] < 3600.0)
        check("closed fuel loop: top-up interval exceeds 500 ignitions (near no refuel)",
              fr["cycles_to_topup"] >= 500.0)
        check("baseline regeneration is dock-powered and consumes no fusion fuel",
              fr["fus_fuel_g_per_burn"] == 0.0
              and fr["regeneration_source"].startswith("external dock"))
        check("service-life report: every wear part has a finite, positive budget",
              all(w["ignitions"] > 0 and math.isfinite(w["ignitions"])
                  for w in sl["wear"]))
        check("the limiting service part is identified and is a real wear item",
              sl["limiting"] is not None and sl["ignitions_to_service"] > 0)
        fab = glove_fabrication_report()
        check("glove fabrication report: 4 plies at mill spec, real assembly",
              len(fab["plies"]) == 4 and len(fab["steps"]) == 6
              and all(p["cut_mass_g"] > 0 for p in fab["plies"]))
        check("fabricated glove mass is the worn mass plus cut allowance + trim",
              fab["fab_mass_g"] > fab["worn_mass_g"]
              and fab["fab_mass_g"] < fab["worn_mass_g"] * 1.6)
        lad = hilt_class_ladder()
        check("13-class weight ladder returns all classes, caps 0.4..2.8 lb in 0.2 lb steps",
              len(lad) == 13
              and [r["cap_lb"] for r in lad] == [round(0.4 + 0.2 * i, 1) for i in range(13)])
        passing = [r for r in lad if r.get("ok")]
        check("every passing class winner sits inside its own cap AND the 3.0 lb ceiling",
              len(passing) == 12
              and all(r["eval"]["total_kg"] <= r["cap_lb"] / 2.20462 + 1e-9
                  and r["eval"]["total_kg"] <= PHYS["hilt_mass_target_kg"]
                  for r in passing))
        check("every passing class is bare-hand safe, bend-safe, and packaging-closed",
              all(r["eval"]["bare_hand_safe"] and r["eval"]["struct_ok"]
                  and r["eval"]["packaging_ok"] for r in passing))
        check("no passing engine class violates a bay layer service temperature",
              all(not r["eval"]["layer_violations"] for r in passing))
        check("class 1 is honestly infeasible rather than miniaturized by fiat",
              lad[0]["spec"] is None and lad[0]["verdict"] == "INFEASIBLE")
        check("classes 2-5 are miniaturized DOWN-SCALES of the full engine model (scale<1, engine on)",
              all(r["eval"]["mode"] == "MINI ENGINE" and 0.0 < r["spec"]["scale"] < 1.0
                  for r in lad[1:5]))
        check("classes 6-13 are full-scale engine builds",
              all(r["spec"]["scale"] == 1.0 and r["eval"]["mode"] == "FULL ENGINE"
                  for r in lad[5:]))
        check("infeasible classes are named honestly with the lightest build reported",
              all(r["verdict"] == "INFEASIBLE" and r["nearest_kg"] > r["cap_lb"] / 2.20462
                  for r in lad if not r["feasible"]))
        check("no sustain-only class masquerades as a full-engine build",
              all(r["verdict"] == "SUSTAIN-ONLY" for r in lad
                  if r.get("ok") and not r["spec"]["engine"]))
        check("miniaturized classes keep honest positive burn times (fuel endurance scales ~s)",
              all(r["eval"]["engine_runtime_s"] > 0.0 for r in lad[1:5]))
        hkeys = {p.key for p in hilt_parts}
        check("hilt model physically contains the cone, bay insulation band, and the glove",
              {"bay_insulation", "heat_cone", "gauntlet"} <= hkeys)
        check("every hilt part has finite vertex geometry (no negative-radius annulus)",
              all(math.isfinite(c) for p in hilt_parts for m in p.meshes
                  for v in m.verts for c in v))
    except Exception as ex:
        check(f"hilt hybrid/mass/glove/cone reports raised {ex!r}", False)


    try:
        bl = blaster_report()
        finite = all(math.isfinite(v) for v in bl.values() if isinstance(v, float))
        check("blaster_report() all-finite", finite)
        check("blaster energy budget is self-consistent (2x .50 BMG = 36 kJ)",
              abs(bl["e_delivered_j"] - 36000.0) < 1.0)
        check("p-B11 ideal fuel is a sub-microgram speck (matches the real reaction energetics)",
              0.3 < bl["fuel_ideal_ug"] < 1.0)
        check("conditional focal-fluence arithmetic exceeds the metal ablation threshold if the impossible source existed",
              bl["ablation_margin"] > 1000.0)
        check("ideal diffraction lower bound stays tight over tens of metres (real atmosphere is worse)",
              bl["stays_tight"])
        check("the 'photon bolt' recoil is negligible vs a bullet's (honest: it is light, not a slug)",
              bl["recoil_ns"] / 15.0 < 1e-3)
        check("handheld p-B11 fusion is honestly flagged as the true wall (not fabricated)",
              any(s == "WALL" for _, s, _ in bl["functions"]))
        # safety/feasibility audit of the gun simulation (no destructive optimisation)
        ob = optimize_blaster()
        check("blaster audit keeps energy-per-fuel bookkeeping finite without destructive optimisation",
              ob["kj_per_ug"] > 0 and math.isfinite(ob["kj_per_ug"])
              and ob["no_destructive_optimization"] and ob["conditional_arithmetic_only"])
        check("blaster audit exposes the positive heat-rejection deficit",
              ob["heat_rejection_deficit_w"] > 0.0
              and ob["heat_total_w"] > ob["environmental_rejection_w"])
        check("blaster audit carries the durability verdicts (the hilt's upgrades)",
              ob["dur_shots_to_service"] > 0 and isinstance(ob["dur_skin_safe"], bool))
        # the hilt's durability upgrades applied to the pistol
        bd = bl["durability"]
        check("blaster_durability_report() all-finite",
              all(math.isfinite(v) for v in
                  (bd["skin_k"], bd["t_interior_k"], bd["vent_w"], bd["p_residual_w"],
                   bd["sleeve_mass_g"], bd["shots_to_service"])))
        check("blaster active pumping is not counted as heat rejection, exposing the touch-safety wall",
              (not bd["skin_safe"]) and bd["skin_k"] > PHYS["grip_skin_limit_k"]
              and not bd["active_cooling_is_rejection"])
        check("no blaster sleeve ply exceeds its service temperature",
              not bd["layer_violations"])
        check("blaster chimney draft is real and positive (stack-effect, not asserted)",
              bd["vent_w"] > 0 and bd["chimney_v_m_s"] > 0)
        check("blaster service interval is set by WEAR: a real limiting part is named",
              bd["limiting"]["part"] and bd["shots_to_service"] > 0)
        check("the magazine holds a real pellet count (shots per reload > 0)",
              bd["pellets_per_mag"] > 0 and bd["fuel_ug_per_shot"] > 0)
        parts_unf, _ = build_blaster(fired=False)
        check("blaster model carries the insulation sleeve + heat-director shroud",
              any(p.key == "bl_insulation" for p in parts_unf)
              and any(p.key == "bl_heatdir" for p in parts_unf))
    except Exception as ex:
        check(f"blaster_report() raised {ex!r}", False)

    try:
        sysr = full_system_report()
        finite = all(math.isfinite(v) for v in sysr.values() if isinstance(v, float))
        check("full_system_report() all-finite", finite)
        check("all six barriers are addressed, each with an honesty tag (nothing left blank)",
              sysr["n_total"] == 6 and all(s for _, s, _ in sysr["barriers"]))
        check("no system barrier is falsely labelled buildable-today SOLVED",
              sysr["n_real"] == 0 and sysr["n_frontier"] == 4
              and any(s == "WALL" for _, s, _ in sysr["barriers"])
              and not any(s == "REDEFINED" for _, s, _ in sysr["barriers"]))
        # Barrier 2: the honest inequality is that the arc IS unstable (gamma>0) and
        # the workaround only works because the assumed feedback beats it with margin
        check("Barrier 2: the free-air arc is genuinely MHD-unstable (growth rate is positive, fast)",
              sysr["gamma_hz"] > 1e5)
        check("Barrier 2: assumed GHz feedback beats the growth rate with a real margin (>10x) -- stabilisable IN PRINCIPLE",
              sysr["stab_margin"] > 10.0
              and abs(sysr["stab_margin"] - PHYS["feedback_bandwidth_hz"] / sysr["gamma_hz"]) < 1e-6)
        # Barrier 3: the corrected Al+O2 mixture exposes the marginal runtime;
        # the backpack lasts longer, but the nominal hilt does not clear 5 s.
        check("Barrier 3: chemical primary is honestly PARTIAL (nominal hilt falls short, backpack outlasts it)",
              sysr["hilt_chem_s"] < PHYS["min_runtime_s"]
              and sysr["pack_chem_s"] > sysr["hilt_chem_s"])
        # Barrier 5: mitigated, NOT eliminated -- residual blade flux still dwarfs sunlight (honest)
        check("Barrier 5: residual blade heat at the hand is mitigated but still many suns (honest, not eliminated)",
              sysr["radiant_suns"] > 1.0 and sysr["radiant_flux_w_m2"] > 1360.0)
        # Barrier 1: density is power-prohibitive and pressure is not rigidity.
        check("Barrier 1: the pure-density 'solid light' route is power-prohibitive and remains non-rigid",
              sysr["dense_beam_power_w"] > 1e6 and sysr["dense_p_rad_pa"] > 0.0
              and sysr["barriers"][0][1] == "WALL")
        # scan: finds a low-power regime inside only its toy confinement/stability/runtime constraints
        opt = optimize_system(iters=4000)
        check("optimize_system() finds a candidate satisfying only its sampled confinement/stability/runtime constraints",
              opt["solid_pct"] > 0.0 and opt["stab_margin"] >= 10.0
              and opt["runtime_s"] >= PHYS["min_runtime_s"])
        check("the scan minimises arc power and explicitly does not claim solid hardware",
              opt.get("objective", "").startswith("minimise arc power")
              and opt.get("pressure_reference_not_solidity") and not opt.get("demonstrated_hardware"))
    except Exception as ex:
        check(f"full_system_report()/optimize_system() raised {ex!r}", False)

    if pygame is not None:
        try:
            pygame.init()
            surf = pygame.Surface((640, 480))
            for parts, home_dist in ((hilt_parts, hilt_len * 1.7),
                                      (engine_parts, engine_len * 1.9),
                                      (buf_parts, buf_len * 1.3),
                                      (showcase_parts, patch_m * 1.8)):
                if not parts:
                    continue
                rnd = Renderer(parts, home_dist=home_dist, scale=home_dist)
                rnd.render(surf, pygame.Rect(0, 0, 640, 480), True,
                           pygame.font.SysFont("monospace", 12), interactive=False)
            check("offscreen render of all 4 geometry scenes (dummy video driver)", True)
        except Exception as ex:
            check(f"offscreen render raised {ex!r}", False)

        try:
            app = App()
            for scene in SCENES:
                app.scene = scene
                app._rend().tick(0.1)
                app._draw()
            # cut scene across every material (drives build_cut_test + panel)
            app.scene = "cut"
            for _ in range(len(MATERIAL_KEYS)):
                app._cycle_material(+1)
                app._draw()
            # exercise the live dynamic cut: run steel to breakthrough, and
            # confirm diamond stalls (depth stays 0)
            app.material_idx = MATERIAL_KEYS.index("mild steel"); app._reset_cut()
            app._toggle_cut_run()
            for _ in range(400):
                app._advance_cut(0.05); app._draw()
            assert app.cut_done_s is not None and app.cut_depth_m >= CUT_BLOCK_H, "steel should cut through"
            app.material_idx = MATERIAL_KEYS.index("diamond"); app._reset_cut()
            app._toggle_cut_run()
            for _ in range(50):
                app._advance_cut(0.05); app._draw()
            assert app.cut_depth_m == 0.0 and app.cut_done_s is None, "diamond must not cut"
            app._reset_cut()
            app.show_blueprint = True
            app.scene = "hilt"
            app._draw()
            app.show_blueprint = False
            app.ignited = True
            app.ignite_amt = 1.0
            app.engine_armed = True
            app.engine_armed_since = 0.0
            app.scene = "hilt"
            app._draw()
            app.show_info = True
            app._draw()
            app.show_info = False
            app.show_math = True
            for scene in ("hilt", "buffer", "binding", "cut"):
                app.scene = scene
                app._draw()
            app.show_math = False
            app.show_zero = True          # the Z overlay must stand on its own
            app.scene = "buffer"; app._draw()
            app.scene = "hilt"; app._draw()
            app.show_zero = False
            # paging: every page of every long overlay must draw without clipping
            app.scene = "buffer"
            for attr in ("show_math", "show_zero", "show_info"):
                setattr(app, attr, True)
                app.overlay_page = 0
                app._draw()
                for _pg in range(app._overlay_pages):
                    app.overlay_page = _pg
                    app._draw()
                assert app._overlay_pages >= 1
                # the key handler must walk the pages then dismiss
                app.overlay_page = 0
                seen = 1
                while app._page_overlay(attr):
                    seen += 1
                    app._draw()
                    assert seen <= 12, "overlay paging failed to terminate"
                assert app.overlay_page == 0
                setattr(app, attr, False)
            # blaster scene: fire the bolt (rebuild) and draw its panel
            app.scene = "blaster"; app.show_math = False
            app._fire_blaster(); app._draw()
            assert app.blaster_fired and any(p.key == "bl_bolt" for p in app.renderers["blaster"].parts)
            app._fire_blaster(); app._draw()
            # exercise the button/slider hit-testing path too
            for b in app.buttons:
                assert b.hit(b.rect.center)
            for s in app.sliders:
                s.set_from_x(s.rect.centerx)
            # hilt-model navigation: cycle through the flagship + all 13 class
            # builds; the renderer must rebuild to each model's true scale and
            # wrap around cleanly in both directions
            app.scene = "hilt"
            ref_parts = len(build_hilt()[0])
            seen_lengths = set()
            for _ in range(len(HILT_CLASSES) + 1):
                app._cycle_hilt_class(+1)
                seen_lengths.add(round(app.hilt_len, 6))
                app._rend().tick(0.1)
                app._draw()
            assert app.hilt_cls == 0, "full cycle must wrap back to the flagship"
            assert len(app.hilt_parts) == ref_parts, "flagship rebuild must restore 33 parts"
            assert len(seen_lengths) >= 3, "class builds must produce different true-scale lengths"
            # camera/interaction primitives: orbit/pan/zoom/explode/section/
            # selection and extreme zoom must all render without error
            r = app.renderers["hilt"]
            _surf = pygame.Surface((640, 480)); _rect = pygame.Rect(0, 0, 640, 480)
            _font = pygame.font.SysFont("monospace", 12)
            r.orbit(50, -30); r.orbit(-200, 10, fine=True)
            r.pan_by(10, -20); r.pan_by(-5, 5, fine=True)
            r.zoom_at(0.9, (320, 240), _rect); r.zoom_at(1.3, (320, 240), _rect)
            r.exploded = True
            for _ in range(20):
                r.tick(0.05)
            r.render(_surf, _rect, True, _font, mouse_pos=(320, 240))
            r.section = True
            r.render(_surf, _rect, True, _font, mouse_pos=(320, 240))
            r.section = False; r.exploded = False
            r.hovered = 0; r.selected = 2
            assert r.active_part() is r.parts[2]
            r.dist = 0.05 * r.scale; r.render(_surf, _rect, True, _font)
            r.dist = 20.0 * r.scale; r.render(_surf, _rect, True, _font)
            r.el = 10.0; r.orbit(0, 0)
            assert abs(r.el) <= 1.55, "elevation clamp must hold"
            r.render(_surf, _rect, False, _font, extra_parts=r.parts[:3], fast=True)
            r.reset_view()
            app._cycle_hilt_class(-1)
            app._draw()
            assert app.hilt_cls == len(HILT_CLASSES), "back-step wraps to the heaviest class"
            app._set_hilt_class(0); app._draw()
            assert app.scene == "hilt" and app.btn_model.label.endswith("FLAGSHIP")
            # scene cycling wraps through every engineering view both ways
            for _ in range(len(SCENES)):
                app._cycle_scene(+1); app._rend().tick(0.1); app._draw()
            assert app.scene == "hilt", "scene cycle must wrap back to hilt"
            app._cycle_scene(-1); app._draw()
            assert app.scene == SCENES[-1]
            app._set_scene("hilt")
            # every panel button is mouse-reachable AND its click does not raise
            for b in app.buttons:
                b.on_click()
            # restore everything the click sweep may have toggled
            app._set_hilt_class(0)
            app._set_scene("hilt")
            app.show_info = app.show_math = app.show_zero = app.show_blueprint = False
            app.show_labels = True
            for r in app.renderers.values():
                r.exploded = r.section = False
            app.blaster_fired = False
            app.renderers["blaster"].parts, _ = build_blaster(fired=False)
            app._quit = False
            app.ignited = False
            app.engine_armed = False
            app.cut_running = False
            app._draw()
            app._check_thermal_limit()
            check("App() builds, draws all 7 scenes + blaster-fire + blueprint + overlays + all 14 hilt models, controls hit-test cleanly", True)
        except Exception as ex:
            check(f"App() smoke test raised {ex!r}", False)
        finally:
            pygame.quit()
    else:
        check("pygame available", False)

    print("=" * 70)
    print("SELFTEST " + ("PASSED" if ok else "FAILED"))
    print("=" * 70)
    return ok


def print_feasibility():
    rpt = full_feasibility_report()
    print("=" * 78)
    print("LIGHTSABER ENGINEERING -- HONEST FEASIBILITY REPORT (all numbers computed live)")
    print("=" * 78)
    print("\n-- LASER --")
    print(f"  {PHYS['wavelength_nm']:.0f} nm, photon energy = {rpt['e_photon_j']:.3e} J")
    print(f"  focused peak intensity @ {PHYS['beam_waist_um']:.0f} um waist = {rpt['i_focus_peak']:.3e} W/m^2")
    print(f"  real ns air-breakdown band: ~{rpt['air_breakdown_lo_w_m2']:.0e}-"
          f"{rpt['air_breakdown_hi_w_m2']:.0e} W/m^2 "
          f"({rpt['air_breakdown_lo_w_m2']/1e4:.0e}-{rpt['air_breakdown_hi_w_m2']/1e4:.0e} W/cm^2) ->  "
          f"{'BELOW' if rpt['focus_below_threshold'] else 'within/above'} threshold "
          f"({rpt['focus_ratio_to_threshold']:.2e}x lower bound)")
    print("\n-- PLASMA COLUMN (same laser power spread over the full blade aperture) --")
    print(f"  I_column = {rpt['i_column']:.3e} W/m^2  ->  {rpt['column_ratio_to_threshold']:.2e}x the threshold")
    print(f"  CONCLUSION: a {PHYS['laser_power_w']:.0f} W diode is below even focused-spot "
          f"breakdown in clean air; it cannot initiate or sustain an unseeded plasma column.")
    print("\n-- THERMAL (blackbody upper-bound radiative loss) --")
    print(f"  {DIMS['blade_len_m']*100:.0f} cm x {DIMS['blade_d_mm']:.0f} mm @ {PHYS['plasma_temp_K']:.0f} K "
          f"radiates at most {rpt['blade_p_rad_w']:.3e} W if optically thick")
    print(f"  available laser electrical draw: {rpt['e_sus_w']:.1f} W  ->  shortfall {rpt['power_shortfall']:.2e}x")
    print(f"  laser-side may rise +{rpt['dT_stack_k']:.1f} K above ambient while the grip stays AT ambient")
    print(f"  (N={DIMS['mli_layers']}-shield MLI eps_eff={rpt['mli_eps_eff']:.2e}: implies {rpt['dT_mli_grip_k']:.2e} K "
          f"at grip temps -- irrelevant here, radiation ~T^3; MLI matters at the engine bay, not this leak)")
    print("\n-- POWER BUDGET (photonic control laser, Li-ion energy bank) --")
    print(f"  {PHYS['energy_bank_wh']:.0f} Wh bank / {rpt['e_sus_w']:.1f} W sustain draw = "
          f"{rpt['runtime_h']:.1f} hours runtime")
    print("\n-- INTERNAL CHEM PHOTON ENGINE (chemical engine; fusion is only an optional ASSUMED what-if) --")
    print(f"  combustor blackbody emission @ {PHYS['chem_chamber_temp_k']:.0f} K: {rpt['p_blackbody_w']:.3e} W broadband")
    print(f"  direct passive coupling to one cavity linewidth: only "
          f"{rpt['direct_cavity_blackbody_fraction']:.2e} of it "
          f"({rpt['direct_cavity_coupled_w']:.2e} W) -- a blackbody cannot feed this cavity directly")
    print(f"  modelled pumped-gain conversion at {rpt['pump_to_coherent_eff']*100:.1f}%: "
          f"{rpt['p_chem_w']:.2f} W coherent 800 nm input (optimistic active stage)")
    print(f"  [FRONTIER] {rpt['coherent_source_status']}")
    print(f"  [FRONTIER] {rpt['combustion_feed_status']}")
    print(f"  [WALL] {rpt['crucible_chemical_status']}")
    print(f"  fuel flow {rpt['fuel_flow_kg_s']*1000:.2f} g/s  ->  "
          f"{DIMS['cartridges']}x{DIMS['cartridge_mass_g']:.0f} g cartridges give {rpt['chem_runtime_s']:.1f} s burn time")
    print(f"  cavity finesse {rpt['cavity_finesse']:.0f}, intrinsic lifetime {rpt['cavity_tau_intrinsic_s']*1e6:.2f} us,")
    print(f"  [OPTIMISTIC] {rpt['cavity_roundtrip_status']}")
    print(f"    inline slow-light n_g x{PHYS['slow_light_factor']:.0f} over "
          f"{rpt['slow_light_fill_fraction']*100:.2f}% of the path -> effective x{rpt['slow_light_effective_factor']:.2f}, "
          f"tau_eff = {rpt['cavity_tau_eff_s']*1000:.2f} ms")
    print(f"  cavity-dump energy E=P_chem*tau_eff*(1-exp(-{rpt['charge_lifetimes']:.1f})) "
          f"= {rpt['cavity_dump_energy_j']:.2f} J at {rpt['charge_fill_fraction']*100:.0f}% fill  ->  "
          f"peak power {rpt['cavity_dump_peak_power_w']:.3e} W (real: cavity-dump/Q-switch physics,")
    print("    NOT 'parametric amplification from chaotic bouncing' -- that needs an active gain medium)")
    print(f"  dump column intensity {rpt['dump_column_intensity_w_m2']:.3e} W/m^2 vs "
          f"{rpt['air_breakdown_lo_w_m2']:.0e}-{rpt['air_breakdown_hi_w_m2']:.0e} W/m^2 ns-air band  ->  "
          f"{'REIONIZES the full column' if rpt['dump_reionizes_full_column'] else 'cannot reionize the full column'}")
    print(f"  at best it reaches breakdown over only ~{rpt['breakdown_spot_d_mm']:.2f} mm "
          f"at the optimistic lower edge -- not even a robust millimetre seed, let alone a blade aperture")
    print(f"  repetition rate {rpt['rep_rate_hz']:.1f} Hz vs {PHYS['human_flicker_fusion_hz']:.0f} Hz eye-fusion  ->  "
          f"{'reads as steady glow' if rpt['appears_continuous'] else 'reads as a visible strobe'}")
    print(f"  blade upper-bound loss vs modelled coherent input {rpt['p_chem_w']:.0f} W: "
          f"{rpt['blade_vs_chem_coherent_shortfall']:.1e}x short; even 100% of the raw blackbody "
          f"{rpt['p_blackbody_w']:.3e} W is {rpt['blade_vs_blackbody_shortfall']:.1e}x short")
    print(f"  CONCLUSION: cannot replace the blade's continuous radiative loss (still {rpt['power_shortfall']:.1e}x"
          f" short) and cannot reionize the full column either. It is not a self-sustaining blade engine.")
    print("\n-- ENGINE HEAT REJECTION (HfC crucible + MLI + heat pipes + radiator + buffer) --")
    print(f"  waste heat {rpt['waste_heat_w']:.3e} W ({(1-rpt['chem_eta_overall'])*100:.1f}% of "
          f"{rpt['p_chem_input_w']:.3e} W chemical input, coherent eta={rpt['chem_eta_overall']*100:.2f}%)")
    print(f"  heat-pipe capture goal {rpt['captured_goal_w']:.3e} W, but optimistic transport capacity "
          f"is only {rpt['heat_pipe_capacity_w']:.0f} W ({rpt['heat_pipe_capture_effective_frac']*100:.1f}% "
          f"effective capture); radiator area {rpt['radiator_area_m2']*1e4:.1f} cm^2 rejects "
          f"{rpt['radiator_capacity_w']:.1f} W")
    print(f"  [FRONTIER] {rpt['heat_pipe_status']}")
    print(f"  + baseline fusion-assisted active cooling: {rpt.get('fusion_active_cooling_w', 0):.0f} W "
          f"(optional ASSUMED what-if would be {rpt.get('fusion_active_cooling_optional_w', 0):.0f} W)")
    print(f"  shortfall {rpt['net_to_buffer_w']:.3e} W -> {PHYS['buffer_mass_kg']*1000:.0f}g thermal buffer gives "
          f"{rpt['thermal_runtime_s']:.2f} s before its {PHYS['buffer_delta_t_max_k']:.0f} K safety margin is spent")
    print(f"  REAL engine runtime = min(fuel {rpt['chem_runtime_s']:.1f}s, thermal {rpt['thermal_runtime_s']:.2f}s) "
          f"= {rpt['engine_runtime_s']:.2f} s")
    print(f"  residual parasitic leak steady-state conduction: +{rpt['dT_engine_bay_k']:.2e} K -- physically "
          f"impossible, proving this MUST stay a brief burst, never continuous operation")

    _mb = hilt_mass_budget()
    _hyb = hilt_hybrid_stack_report()
    print("\n-- HYBRID HILT (materials swept over Insulatrix/CeramicCement/RTP2.0) --")
    print(f"  total mass {_mb['total_kg']:.3f} kg = {_mb['total_lb']:.2f} lb "
          f"({'MEETS' if _mb['meets_target'] else 'OVER'} the 3.0 lb spec, "
          f"{_mb['margin_g']:+.0f} g margin)")
    print(f"  grip skin {_hyb['grip_skin_c']:.1f} C "
          f"({'bare-hand safe' if _hyb['bare_hand_safe'] else 'TOO HOT'}), bay skin "
          f"{_hyb['bay_skin_c']:.0f} C during a burn")
    _pk = hilt_packaging_report()
    print(f"  packaging: bay {_pk['bay_solid_cm3']:.1f}/{_pk['bay_bore_cm3']:.1f} cm^3 "
          f"({_pk['bay_packing_fraction']*100:.0f}% solid displacement), pommel "
          f"{_pk['pommel_packing_fraction']*100:.0f}%, grip {_pk['grip_packing_fraction']*100:.0f}%  ->  "
          f"{'FIT' if _pk['all_fit'] else 'DOES NOT FIT'}")
    print(f"  dense {PHYS['buffer_material']} buffer occupies {_pk['buffer_volume_cm3']:.1f} cm^3; "
          "the prior carbon-foam concept was volume-impossible")
    print("  full detail: python3 LS.py --hilt")
    print("\n-- ASPIRATIONAL 'SOLID BEAM' POLARITON SUPERSOLID (not implemented in the build) --")
    print(f"  target density {PHYS['n_target_m3']:.2e} m^-3 @ {PHYS['T_beam_target_K']:.0f} K")
    print(f"  BEC critical density at that temperature: {rpt['n_c_solid']:.3e} m^-3")
    print(f"  target/critical ratio: {rpt['ratio_solid']:.2e}x  ->  far beyond any demonstrated polariton system")

    b = photon_binding_report()
    print("\n-- PHOTON BINDING: can slowed light be bound into a solid mass? (SECTION 4b) --")
    print(f"  1) slow light -> mass:  m = (E_photon/c^2)*n_g, n_g={b['n_group']:.0f}  ->  "
          f"v_g={b['v_g_frac_c']*100:.1f}% c, m_eff={b['m_eff_kg']:.2e} kg")
    print(f"  2) interaction:  Rydberg-EIT blockade r_b={b['rydberg_blockade_um']:.0f} um "
          f"(real bound photon pairs, ultracold-only); mu={b['mu_mev']:.0f} meV")
    print(f"  3) the 'hold':  bulk modulus B=mu*n={b['bulk_pa']:.2f} Pa = {b['bulk_vs_steel']:.1e}x steel "
          f"(softer than air); c_s={b['c_s_m_s']/1000:.0f} km/s, xi={b['healing_length_um']:.2f} um")
    print(f"     for rubber-like stiffness you'd need {b['density_gap']:.1e}x the target density;")
    print(f"     a {PHYS['compression_strain']*100:.0f}% squeeze pushes back only {b['spring_force_n']*1000:.2f} mN over the blade face")
    print(f"  4) HOLDING RESISTANCE:  below the Landau critical velocity (v_c={b['v_crit_m_s']/1000:.0f} km/s) a")
    print(f"     {b['swing_speed_m_s']:.0f} m/s swing slips through FRICTIONLESS; Deborah De={b['deborah']:.1e} << 1")
    print("     -> it flows like a fluid on a strike timescale (it cannot hit or be hit)")
    print("  5) THE PARRY needs static shear = crystalline order:  a superfluid's is ZERO; even an")
    print(f"     optimistic supersolid (period {b['supersolid_period_um']:.1f} um) is off by {1/b['shear_margin']:.1e}x vs the")
    print(f"     {PHYS['lateral_load_n']:.0f} N block ({b['tau_required_pa']/1e3:.0f} kPa) -> CANNOT parry")
    print(f"  6) and binding needs k_B T < mu:  T_max={b['t_ceiling_k']:.0f} K (cryogenic); the 7500 K "
          f"plasma is {b['thermal_ratio']:.0f}x too hot -> nothing binds in the built blade.")

    print(f"\n-- MATERIAL CUT TEST (SECTION 4c): ablation energy balance at {PHYS['plasma_temp_K']:.0f} K --")
    print(f"  {'material':22s} {'q_net(MW/m2)':>12s} {'recession':>11s} {'through 20mm':>13s}")
    for key in MATERIAL_KEYS:
        cr = cutting_report(key, thickness_mm=20.0)
        tt = f"{cr['through_time_s']:.1f} s" if cr["can_cut"] else "NEVER"
        rec = f"{cr['recession_mm_s']:.2f} mm/s" if cr["can_cut"] else "0 (cond-lim)"
        print(f"  {key:22s} {cr['q_net_w_m2']/1e6:12.1f} {rec:>11s} {tt:>13s}")

    print("\n" + "=" * 78)
    print("Overall: the DIODE LASER + PLASMA-CHANNEL + PHOTONIC-CRYSTAL prototype is the")
    print("buildable path (real optics/thermo/EM, computed above). The hot plasma channel")
    print("CUTS most materials by real ablation physics -- but the indefinite rigid, bindable,")
    print("parry-able 'solid light' blade is not physically achievable with known science.")
    print("=" * 78)


def legacy_report():
    """Legacy static matplotlib charts for the ASPIRATIONAL solid-beam physics
    (kept from the original LS.py for continuity). Lazy-imports matplotlib and
    scipy.integrate so the interactive viewer never needs them. Always uses a
    non-interactive backend and writes a PNG, so --report cannot block CI or a
    headless session waiting for a GUI window."""
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    L, r = 1.067, 0.025
    V_beam = math.pi * r ** 2 * L
    tau_eff = 2e-7
    n_target = PHYS["n_target_m3"]
    T_beam = PHYS["T_beam_target_K"]
    m_eff = PHYS["m_eff_kg"]
    eta_coupling, eta_laser = 0.4, PHYS["laser_eta_wallplug"]

    N_total = n_target * V_beam
    E_photon = photon_energy_j(PHYS["wavelength_nm"] * NM)
    photon_rate_formation = N_total / (3.0 * eta_coupling)
    laser_power_formation_ideal = photon_rate_formation * E_photon / eta_laser
    loss_rate = N_total / tau_eff
    sustain_elec = (loss_rate * E_photon) / (eta_laser * eta_coupling)
    n_c = critical_density_bec(T_beam, m_eff)

    # dN/dt = R_pump - N/tau is a linear first-order ODE with the exact
    # solution below. Using an explicit stiff integrator here wastes minutes
    # (tau is microseconds) and was what made the legacy report hang.
    R_pump = N_total / (tau_eff * (1 - math.exp(-3.0 / tau_eff)))
    laser_power_formation = R_pump * E_photon / (eta_laser * eta_coupling)
    sol_t = np.linspace(0.0, 3.0, 1200)
    sol_n = R_pump * tau_eff * (1.0 - np.exp(-sol_t / tau_eff))

    print(f"Total polaritons: {N_total:.2e} | n_c@{T_beam:.0f}K: {n_c:.2e} | "
          f"formation power: {laser_power_formation:.3e} W loss-aware "
          f"({laser_power_formation_ideal:.1f} W ideal no-loss floor) | "
          f"sustain: {sustain_elec:.3e} W")

    plt.figure(figsize=(12, 8))
    plt.subplot(2, 2, 1)
    plt.plot(sol_t, sol_n / 1e18, "b-")
    plt.xlabel("Time (s)"); plt.ylabel("N (1e18)"); plt.title("Aspirational Formation Dynamics"); plt.grid(True)

    plt.subplot(2, 2, 2)
    T_range = np.linspace(300, 2000, 100)
    n_c_curve = [critical_density_bec(t, m_eff) for t in T_range]
    plt.semilogy(T_range, n_c_curve, "r-")
    plt.axhline(n_target, color="k", linestyle="--", label="target density")
    plt.xlabel("Temperature (K)"); plt.ylabel("Critical density (m^-3)")
    plt.title("BEC Critical Density vs T"); plt.legend(); plt.grid(True)

    plt.subplot(2, 2, 3)
    plt.bar(["Formation\n(loss-aware)", "Sustain"], [laser_power_formation, sustain_elec],
            color=["blue", "orange"])
    plt.ylabel("Power (W)"); plt.yscale("log")
    plt.title("Aspirational Power Requirements"); plt.grid(True)

    plt.subplot(2, 2, 4)
    plt.text(0.05, 0.6,
              f"Target/critical density ratio: {n_target/n_c:.2e}x\n"
              f"Realistic tau_eff limit: ~1e-7 - 1e-9 s\n"
              f"See --feasibility for the buildable-device numbers.", fontsize=10)
    plt.axis("off"); plt.title("Summary")
    plt.tight_layout()
    os.makedirs("export", exist_ok=True)
    out_png = os.path.abspath(os.path.join("export", "legacy_report.png"))
    plt.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"legacy chart written to {out_png}")


def print_buffer():
    """Console report for the buffer -> stop -> bind -> piston chain: the exact
    shape of the photonic crystal, how it holds light stationary, and how more
    light pushes it out (the --buffer CLI)."""
    r = photon_buffer_report()
    ok = lambda b: "PASS" if b else "WALL"
    print("=" * 78)
    print("PHOTONIC-CRYSTAL BUFFER -> STOP -> BIND -> PISTON  (SECTION 4b-1)")
    print("the exact shape that slows light, stops it, holds it, and vents it forward")
    print("=" * 78)

    print("\n[1-2] THE SHAPE -- a chirped W1 line-defect waveguide")
    print("  band structure is written in u = a/lambda, so the band edge sits at")
    print(f"    a_stop = u_edge * lambda0 = {PHYS['phc_u_edge']:.2f} * "
          f"{PHYS['wavelength_nm']:.0f} nm = {r['a_stop_nm']:.2f} nm")
    print("  detuning below the LOCAL edge:  delta(z) = u_edge*lambda0/a(z) - 1")
    print("  quadratic band edge:            n_g = coeff/sqrt(delta)")
    print(f"  CHIRP:  a  {r['a_in_nm']:.3f} nm  ->  {r['a_out_nm']:.3f} nm      "
          f"(total {r['chirp_total_nm']:.3f} nm)")
    print(f"          over {r['taper_len_um']:.2f} um = {r['taper_periods']:.0f} periods  "
          f"->  {r['chirp_per_period_pm']:.2f} pm per period")
    print(f"          hole dia tracks it: {r['hole_d_in_nm']:.1f} -> {r['hole_d_out_nm']:.1f} nm "
          f"(r/a = {PHYS['phc_hole_r_over_a']:.2f} fixed)")
    print(f"  RESULT: n_g {r['n_g_in']:.0f} -> {r['n_g_max']:.1f},  "
          f"v_g -> {r['v_g_taper_m_s']:.3e} m/s = {r['v_g_taper_frac_c']*100:.2f}% of c")
    print(f"          packet spatially compressed {r['compression']:.1f}x (this is the densifier)")

    print("\n[3] WHY THAT LENGTH -- derived, not chosen")
    print("  two real limits fight; the taper sits exactly where both bind:")
    print(f"    adiabatic following  A = a n_g^2 |d delta/dz| / (2 coeff^2) <= 1   "
          f"-> n_g <= {r['n_g_adiabatic']:.1f}")
    print(f"    disorder backscatter alpha(n_g) = alpha_ref (n_g/n_ref)^2          "
          f"-> n_g <= {r['n_g_disorder']:.1f}")
    print("      (alpha ~ n_g^2 is measured: Hughes/Ramunno/Young/Sipe, PRL 94, 033903, 2005)")
    print(f"    crossing point -> L = {r['taper_len_um']:.2f} um, n_g = {r['n_g_max']:.1f}, "
          f"cost {r['taper_loss_db']:.1f} dB, A = {r['adiabaticity']:.2f}")
    print(f"  [STAGE] the crystal ALONE does not reach v_g = 0 -- disorder caps it at "
          f"n_g ~ {r['n_g_max']:.0f}.")
    print( "          Not a wall on the design: it is why stage [6] exists. The CHAIN reaches")
    print( "          v_g = 0 exactly (dark state), so the requirement is met downstream.")

    print("\n[4-5] THE STOP LINE AND THE FORWARD WALL")
    print("  where delta = 0 the guided mode ends; beyond it is pure band gap = a mirror")
    print(f"    barrier   dE = hbar w0 (gap/midgap)/2 = {r['barrier_ev']:.4f} eV")
    print(f"    interaction energy the column builds:   mu = "
          f"{PHYS['interaction_blueshift_mev']:.0f} meV")
    print(f"    dE/mu = {r['barrier_over_mu']:.0f}x")
    print(f"  [{ok(r['contained'])}] the binding does not let it run off forward: "
          f"{'CONTAINED' if r['contained'] else 'LEAKS'}")
    print(f"    the band-edge mirror itself: {r['mirror_periods']:.0f} periods of the gap ("
          f"{DIMS['buf_mirror_len_um']:.0f} um) reflect to {r['mirror_reflectivity_db']:.1f} dB")
    print(f"    -> leakage < 10^(-{r['mirror_reflectivity_db']/10:.0f}) = the forward wall is a hard mirror.")
    print("    the only exit is the switched release gate, not diffusion through the gap.")

    print("\n[6] THE HOLD -- EIT dark state (this is what actually stops it)")
    print("  v_g = c cos^2(theta);  tan^2(theta) = g^2 N / Omega_c^2")
    print(f"    control ON : tau = OD*Gamma/Omega_c^2 = {r['eit_delay_s']*1e6:.2f} us over "
          f"{r['store_len_um']:.0f} um")
    print(f"                 -> v_g = {r['v_g_eit_m_s']:.3f} m/s  (n_g = {r['n_g_eit']:.2e}, "
          f"photon fraction {r['photon_fraction_on']:.2e})")
    print("                 real: 17 m/s in a Na BEC (Hau et al., Nature 397, 594, 1999)")
    print(f"    control OFF: theta -> {r['theta_off_deg']:.0f} deg -> a PURE atomic spin wave.")
    print( "                 ideal limit: v_g -> 0 as the photonic component vanishes.")
    print( "                 real devices retain finite extinction/decoherence; see the zero-velocity audit.")
    print(f"                 real: retrieved after {r['storage_demo_s']:.0f} s in Pr:Y2SiO5 "
          f"(Heinze et al., PRL 111, 033601, 2013)")

    print("\n[7] HOW MUCH IT HOLDS -- and how 'solid' that is")
    print(f"    dopant ceiling ({PHYS['eit_max_spin_excitation_frac']*100:.0f}% spin-excitation envelope): "
          f"{r['n_store_cap_m3']:.2e} m^-3")
    print(f"    band-edge spill ceiling (g n = dE):      {r['n_spill_m3']:.2e} m^-3")
    print(f"    -> held at n = {r['n_held_m3']:.2e} m^-3, governed by the {r['held_by']}")
    print(f"  [{ok(r['in_solid_band'])}] inside this project's 1e20-1e25 m^-3 target-density band")
    print(f"    isotropic pressure reference P = n E/3 = {r['gas_pressure_pa']/1000:.2f} kPa")
    print( "      (energy-density scale only; a photon gas/spin wave has no static shear strength)")
    print("    (the magnetic Z-pinch blade route reaches ~10 kPa -- this is comparable)")
    print(f"    store size: {r['n_stored_photons']:.3e} photons = {r['e_stored_j']*1e12:.4f} pJ "
          f"in {r['mode_area_um2']:.4f} um^2 x {r['store_len_um']:.0f} um")

    print("\n[8] THE PISTON -- 'it is only pushed out by more light'")
    print("  the column has v_g = 0 and does not move on its own; photon number is")
    print("  conserved, so every photon arriving behind it displaces the boundary:")
    print("      v_front = Phi_in / (n_packed * A)")
    print(f"    {r['power_demo_w']*1e9:.3f} nW  ->  front creeps at {r['v_demo_m_s']:.0f} m/s. "
          f"Cut the supply and it stops dead.")
    print("    the speed is set by the PUMP, not by c -- that is the whole mechanism.")
    print(f"  SATURATION: v_front <= c bounds one channel at P_max = c n A E_ph = "
          f"{r['piston_max_pump_w']*1000:.1f} mW")
    print(f"    the design's {r['pump_power_w']:.0f} W pump is "
          f"{r['pump_power_w']/r['piston_max_pump_w']:.0f}x over -> split across "
          f">= {r['channels_needed']:.0f} parallel buffers,")
    print("    otherwise the light blows straight through and nothing is ever held.")

    mc = multichannel_piston_report()
    print(f"  ARCHITECTURE: {mc['n_channels']} parallel PhC/EIT channels on one chip, each at "
          f"{mc['p_per_channel_w']*1000:.0f} mW ({mc['saturation_margin']:.1f}x below saturation)")
    print(f"    per channel: v_front = {mc['v_per_channel_m_s']:.2e} m/s = "
          f"{mc['v_per_channel_frac_c']*100:.1f}% of c")
    print(f"    total width: {mc['total_width_mm']:.3f} mm (chip is {mc['chip_w_mm']:.0f} mm) -> "
          f"{'FITS' if mc['fits_on_chip'] else 'DOES NOT FIT'} on one slab")
    print(f"    footprint: {mc['channel_footprint_mm2']*1e6:.1f} um^2 per channel x "
          f"{mc['n_channels']} = {mc['chip_footprint_mm2']:.4f} mm^2 total")

    flow = buffer_to_blade_flow_report()
    print("\n[8b] DIRECTED FLOW -- buffer -> gate -> blade -> seed -> bind")
    print("  the full chain, each stage feeding the next:")
    print(f"    [1] piston:   {flow['power_piston_w']*1e9:.2f} nW pushes light out at "
          f"{flow['v_piston_m_s']:.0f} m/s")
    print(f"    [2] EO gate:  {flow['gate_len_um']:.0f} um, opens in {flow['gate_open_ns']:.0f} ns "
          f"(closed = mirror, open = vent)")
    print(f"    [3] expansion: waveguide {flow['area_wg_um2']:.4f} um^2 -> blade "
          f"{flow['blade_area_mm2']:.0f} mm^2 = {flow['area_expansion']:.1e}x")
    print(f"        density drops to {flow['n_blade_from_buffer_m3']:.2e} m^-3 -> "
          f"{'survives' if flow['density_survives_expansion'] else 'DOES NOT survive (must re-seed)'}")
    print(f"    [4] re-seed:  {flow['seed_density_m3']:.2e} m^-3 Rb vapour in the blade column")
    print(f"        re-slows to v_g = {flow['v_seeded_m_s']:.2f} m/s (n_g = {flow['n_g_seeded']:.2e})")
    print(f"    [5] bind:     Kerr self-focusing, P/P_cr = {flow['binding_margin']:.0f}x -> "
          f"{'SELF-TRAPPED' if flow['beam_is_stabilized'] else 'diffracts'}")
    print(f"    [6] duty:     {flow['duty_period_ms']:.0f} ms cycle (hold cold / pulse hot) -> "
          f"{'FRONTIER arithmetic only' if flow['hold_and_cut_arithmetic_possible'] else 'FAILS'}")
    print(f"  [{'PASS' if flow['chain_complete'] else 'WALL'}] buffer -> stop -> bind -> piston -> seed -> blade: "
          f"{'the directed-flow chain closes end-to-end' if flow['chain_complete'] else 'the chain does not close -- stage [3] loses the stored density and stage [6] is only timing arithmetic'}")
    print(f"  [WALL] {flow['wall']}")

    oam = oam_binding_synch_report()
    print("\n" + "=" * 78)
    print("TWISTED LIGHT -- the blade is a vortex shaft, not a straight beam  (SECTION 4b-5)")
    print("=" * 78)
    print("  a wavelength-scale mode converter can imprint orbital angular momentum (OAM)")
    print("  on the guided mode: azimuthal phase exp(i l phi), carrying l*hbar per photon")
    print("  (Allen, Beijersbergen, Spreeuw & Woerdman, PRL 45, 8265, 1992). This does")
    print("  NOT make a macroscopic solid corkscrew or confine a free-space beam; the")
    print("  visible three-arm hilt spiral is a symbolic/structural representation.")
    print()
    print(f"  TOPOLOGICAL CHARGE: l = {oam['topological_charge']}  (design choice)")
    print(f"    optical phase pitch: {oam['optical_phase_pitch_mm']:.5f} mm = l*lambda")
    print(f"    macroscopic structural spiral pitch: {oam['structural_pitch_mm']:.1f} mm "
          f"({oam['twist_rate_rev_m']:.0f} rev/m visual geometry only)")
    print(f"    OAM per photon:   {oam['oam_per_photon_hbar']:.0f} hbar = "
          f"{oam['oam_per_photon_js']:.3e} J*s")
    print(f"    maximum absorbed torque if the whole beam is intercepted: "
          f"{oam['torque_on_target_nm']:.3e} N*m at {oam['blade_power_w']:.0f} W")
    print("      (OAM torque is measured in optical tweezers: He et al., Nature 375, 676, 1995)")
    print()
    print(f"  THE HILT SPIRAL: {PHYS.get('hilt_spiral_arms', 3)}-arm borosilicate glass spiral "
          f"(n={PHYS.get('hilt_spiral_glass_n', 1.52):.2f})")
    print("    wraps the emitter head as symbolic/alignment packaging; it is not the")
    print("    wavelength-scale phase structure and does not mechanically rotate")
    print(f"    optical phase-front rate: {oam['phasefront_rate_hz']:.2e} Hz "
          f"({oam['phasefront_turns_during_pulse']:.1f} turns in a "
          f"{oam['chem_pulse_ns']:.0f} ns pulse) -- mechanical tracking impossible")
    print()
    print("  [UNPROVEN] binding survival during the combustion pulse")
    print("    OAM is conserved through controlled EIT storage (Walker, Halevy & Nagourney,")
    print("    PRL 120, 203201, 2018): the dark-state polariton carries the same OAM")
    print("    as the input photon, and the spiral PhC lattice is structurally chiral.")
    print("    But that cryogenic controlled-storage result does NOT establish survival")
    print("    in a hot combustion hilt, and thermal combustion photons do not automatically")
    print("    inherit a coherent OAM mode -- the cavity/PhC can only mode-select a lossy subset.")
    print(f"    status: {oam['reaction_binding_status']}")
    print(f"  {oam['synch_note']}")

    eb = enhanced_binding_report()
    print("\n" + "=" * 78)
    print("ENHANCED BINDING -- stronger by every means  (SECTION 4b-6)")
    print("=" * 78)
    print("  the directly demonstrated photon-fluid binding (cryogenic Kerr/Rydberg EIT)")
    print("  is weak (~Pa). The much larger total below is a speculative upper envelope,")
    print("  not validated photon binding: magnetic pressure acts on plasma, not neutral")
    print("  photons, and the Kerr/OAM/PhC multipliers are hypothetical coupling factors.")
    print()
    for m in eb["mechanisms"]:
        print(f"    {m}")
    print(f"  NON-ADDITIVE OPTICAL UPPER ENVELOPE: {eb['p_upper_envelope_pa']:.0f} Pa = {eb['p_upper_envelope_kpa']:.1f} kPa")
    print(f"    demonstrated pressure: {eb['p_demonstrated_pa']:.2f} Pa "
          f"({eb['demonstrated_solid_pct']:.2f}% 'solid')")
    print(f"    speculative enhancement: {eb['enhancement_factor']:.0f}x over the bare Kerr binding")
    print("  [WALL] demonstrated photon binding does not reach the solid threshold")
    print("  [WALL] demonstrated photon binding does not hold a macroscopic blade")
    print(f"  [WALL] cannot parry: demonstrated shear margin {eb['shear_margin']:.2e}x")
    print(f"  [SCENARIO] even the speculative envelope margin is {eb['envelope_shear_margin']:.2f}x")

    sb = superheated_blade_report()
    print("\n" + "=" * 78)
    print("SPECULATIVE PHOTON-GAS CEILING -- equivalent-temperature scenario  (SECTION 4b-7)")
    print("=" * 78)
    print("  this is a what-if extrapolation from the speculative binding envelope,")
    print("  not an achievable operating point. Photons are bosons: one photon per")
    print("  cubic wavelength is a mode-volume scale, NOT a maximum packing density:")
    print(f"    n_mode = 1/lambda^3 = {sb['n_mode_volume_reference_m3']:.2e} m^-3 (reference scale only)")
    print(f"    n_max (speculative pressure ceiling) = {sb['n_max_m3']:.2e} m^-3")
    print(f"    density ratio = {sb['density_fraction']:.0f}x that reference scale")
    print(f"  [{'SCENARIO' if sb['above_mode_volume_scale'] else 'WALL'}] "
          f"{'above the mode-volume reference' if sb['above_mode_volume_scale'] else 'below the mode-volume reference'}")
    print(f"    equivalent-blackbody temperature if thermalized: "
          f"{sb['t_equiv_blackbody_k']:.0f} K = {sb['t_equiv_blackbody_ev']:.1f} eV")
    print(f"  [{'SCENARIO' if sb['exceeds_plasma_equivalent_temp'] else 'WALL'}] "
          f"{'equivalent temperature exceeds plasma temperature' if sb['exceeds_plasma_equivalent_temp'] else 'equivalent temperature below plasma temperature'} "
          f"({sb['t_equiv_blackbody_k']:.0f} K vs {PHYS['plasma_temp_K']:.0f} K; not a thermodynamic photon temperature)")
    print("  [WALL] demonstrated photon binding cannot hold this density")
    print("  [SCENARIO] the density is only the speculative pressure-envelope ceiling")
    print(f"    energy stored in blade: {sb['energy_stored_kj']:.2f} kJ")
    print(f"    blackbody replacement power if thermalized: {sb['p_thermalized_blackbody_w']:.3e} W")
    print(f"    optimistic optical power available: {sb['p_available_w']:.0f} W "
          f"({sb['laser_optical_w']:.1f} W laser + {sb['pulse_average_optical_w']:.0f} W pulse-average, perfect coupling assumed)")
    print(f"  [{'PASS' if sb['power_sufficient'] else 'WALL'}] "
          f"{'could sustain that thermalized loss scale' if sb['power_sufficient'] else 'cannot sustain even that loss scale'} "
          f"(shortfall {sb['power_shortfall']:.1e}x)")

    fus = micro_fusion_reactor_report()
    print("\n" + "=" * 78)
    print("MINUSCULE FUSION REACTOR -- p-B11 in the hilt base  (SECTION 4b-8)")
    print("=" * 78)
    print(f"  a {fus['reactor_mass_kg']*1000:.0f}g, {fus['reactor_vol_cm3']:.0f}cm^3 aneutronic "
          f"p-B11 fusion reactor in the pommel base --")
    print("  small enough to fight with. It supplements the chemical engine:")
    print(f"    p + 11B -> 3 alpha + {PHYS['pb11_energy_mev']:.1f} MeV  (aneutronic, clean)")
    print(f"    thermal: {fus['p_thermal_w']:.0f} W, electric: {fus['p_electric_w']:.0f} W "
          f"({fus['eta']*100:.0f}% direct conversion)")
    print(f"    waste: {fus['p_waste_w']:.0f} W -> heat pipes -> radiator (helium, no neutrons)")
    print(f"    fuel: {fus['fuel_ug_s']:.2f} ug/s, 1g lasts {fus['runtime_min']:.0f} min")
    print(f"    mass: {fus['reactor_mass_kg']*1000:.0f}g, vol: {fus['reactor_vol_cm3']:.0f} cm^3")
    print(f"    auxiliary-only power accounting: {fus['power_accounting_note']}")
    print(f"    waste: {fus['p_waste_w']:.0f} W = {fus['fusion_waste_fraction']*100:.1f}% of "
          f"total waste ({fus['total_waste_w']:.0f} W total, radiator handles "
          f"{fus['radiator_capacity_w']:.0f} W)")
    print(f"  [{'PASS' if fus['fits_in_pommel'] else 'WALL'}] "
          f"{'FITS' if fus['fits_in_pommel'] else 'TOO LARGE'} in pommel "
          f"({fus['pommel_vol_cm3']:.0f} cm^3)")
    print(f"  [{'PASS' if fus['is_fightable'] else 'WALL'}] "
          f"{'fightable' if fus['is_fightable'] else 'too heavy'} "
          f"({fus['reactor_mass_kg']*1000:.0f}g)")
    print(f"  [{'PASS' if fus['is_aneutronic'] else 'WALL'}] aneutronic: {fus['waste_product']}")
    print(f"  [ASSUMED] {fus['technology_status']}")

    gaul = gauntlet_thermal_report()
    print("\n" + "=" * 78)
    print("GAUNTLET GRIP -- thin heat-diminishing glove handle  (SECTION 4b-9)")
    print("=" * 78)
    print("  an ultra-thin aerogel-fabric gauntlet replaces the bulky insulation:")
    print(f"    thickness: {gaul['gauntlet_thickness_mm']:.1f}mm (thin enough to grip like a glove)")
    print(f"    k = {gaul['k_gauntlet_w_mk']:.3f} W/m-K (2.5x better than bulk aerogel)")
    print(f"    aluminized outer surface reflects/blocks {gaul['rad_blockade_pct']:.0f}% of incident IR, "
          f"but still absorbs ~{gaul['rad_absorbed_w']:.0f} W at closest blade geometry")
    print(f"    Peltier micro-cooler: {gaul['peltier_cooling_w']:.0f} W active heat pumping "
          f"({gaul['active_cooling_status']})")
    print(f"    modelled hand-side temperature over the insulated grip: {gaul['hand_temp_c']:.0f} C "
          f"(that safety comes from the hilt insulation, not from the glove stopping the blade)")
    print(f"    closest-approach blade exposure destroys the outer face in "
          f"{gaul['glove']['t_blade_outer_degrade_s']:.4f} s -- no fabric gauntlet can make that safe")
    print("  [PARTIAL] useful for incidental flashes, hot fins and comfort; not a blade-contact shield")

    z = zero_velocity_report()
    print("\n" + "=" * 78)
    print("HOW CLOSE TO ZERO CAN THE HELD LIGHT ACTUALLY GET?  (SECTION 4b-2)")
    print("=" * 78)
    print("  'stationary' was asserted above. Here it is derived, with the three real")
    print("  limits that decide it and the floor where the question stops meaning anything.")

    print("\n  THE VELOCITY LADDER")
    print(f"    vacuum                                          {c:.3e} m/s   (= c)")
    print(f"    [1] chirped PhC taper, as designed              {z['v_crystal_m_s']:.3e} m/s   "
          f"({z['v_crystal_frac_c']*100:.2f}% c,  n_g={z['n_g_crystal']:.0f})")
    print(f"    [2] same taper, best-reported fabrication       {z['v_crystal_best_m_s']:.3e} m/s   "
          f"(n_g={z['n_g_crystal_best']:.0f}, taper {z['taper_len_best_um']:.0f} um)")
    print(f"    [3] EIT dark state, nominal control field       {z['v_eit_nominal_m_s']:.3e} m/s")
    print(f"    [4] EIT at the delay-bandwidth limit, 60 s hold {z['v_slow_demo_m_s']:.3e} m/s")
    print(f"    [5] EIT at the limit, 6 h spin-coherence hold   {z['v_slow_best_m_s']:.3e} m/s   "
          f"(= {z['v_slow_best_nm_s']:.2f} nm/s)")
    print(f"    [6] STORED, control gated off ({z['extinction_db']:.0f} dB extinction) "
          f"{z['v_res_best_m_s']:.3e} m/s")
    print(f"        -> {z['orders_below_c']:.1f} orders of magnitude below c")

    print("\n  WHY EACH STAGE STOPS WHERE IT DOES")
    print("    [1-2] the CRYSTAL cannot approach zero at all. The optimum scales as")
    print(f"          (budget/loss)^(1/4), so an {PHYS['phc_loss_db_cm_ref']/PHYS['phc_loss_db_cm_best']:.0f}x loss improvement plus a "
          f"{PHYS['phc_loss_budget_max_db']/PHYS['phc_taper_loss_budget_db']:.1f}x looser budget")
    print(f"          together buy only {z['crystal_best_gain']:.2f}x. Band-edge slow light saturates in the")
    print("          hundreds of n_g -- which is exactly why the EIT stage carries the load.")
    print("    [3-5] SLOW light is capped by the EIT delay-bandwidth product:")
    print(f"          tau_delay * dw_transparency = sqrt(OD) = {z['dbp_max']:.1f} at OD={z['od_max']:.0f}")
    print("          (the control field cancels out -- turning it down narrows the window")
    print("           exactly as fast as it slows the light). Hence v_min = L dw_sig/sqrt(OD):")
    print("          the only way slower is a NARROWER signal, i.e. a longer pulse, i.e. a")
    print("          longer-lived memory. Slowness is bought with coherence, not laser power.")
    print(f"          at the 6 h ceiling the control field is only {z['rabi_min_hz']:.0f} Hz Rabi, and the")
    print(f"          packet compresses to L/sqrt(OD) = {z['packet_len_um']:.2f} um inside the store.")
    print("    [6]   STOPPED light is exactly zero only for an exactly-zero control field.")
    print(f"          v_g ~ Omega_c^2 ~ control INTENSITY, so a {z['extinction_db']:.0f} dB switch divides the")
    print(f"          velocity by 10^{z['extinction_db']/10:.0f}. 'Stationary' is a component spec, not a fiat.")

    print("\n  THE ANSWER: TOTAL DRIFT OF THE HELD COLUMN")
    print(f"    over a full {z['hold_max_s']/3600:.0f}-hour hold the column moves "
          f"{z['drift_best_m']:.3e} m = {z['drift_best_fm']:.2f} femtometres")
    print("    INVARIANT: drift = 2 pi L / (sqrt(OD) * extinction) -- the hold time CANCELS,")
    print("      because crawling slower needs a proportionally longer pulse. Holding for six")
    print(f"      hours costs exactly as much drift as holding for one second "
          f"(check: {'consistent' if z['drift_is_hold_independent'] else 'MISMATCH'}).")
    print("      To be more stationary: shorten the store, deepen the medium, better switch.")
    print("      Duration is free.")

    print("\n  REFERENCE SCALE -- useful, but not a quantum position floor")
    print(f"    host ions ({PHYS['host_ion_mass_amu']:.0f} u, Theta_D="
          f"{PHYS['host_debye_temp_k']:.0f} K) have zero-point vibrational scale "
          f"{z['zero_point_pm']:.2f} pm")
    print(f"    the conditional residual drift is {z['floor_margin']:.0f}x smaller than that reference.")
    print( "    Correct interpretation: the drift is tiny compared with lattice vibrations, but")
    print( "    the zero-point spread of individual ions is NOT a fundamental limit on the")
    print( "    position of a collective spin wave. Decoherence, leakage and material")
    print( "    imperfections -- not this reference scale -- set the real storage floor.")
    print(f"  [{'CONDITIONAL' if z['storage_stationary_conditional'] else 'WALL'}] in the composite best-case model,")
    print(f"        drift is below 1e-6 of the {z.get('store_len_um', 60.0):.0f} um store length; this is effective")
    print( "        stationarity on paper, not demonstrated single-material hardware.")

    print("\n  HONEST NOTE: the best-case ladder combines records from DIFFERENT material systems:")
    print(f"    {z['eit_materials_note']}")
    print("    no single crystal has all three records simultaneously -- the real floor is higher.")
    print(f"  DUTY-CYCLE SWITCHING: the EO gate opens/closes in {z['duty_switching_ns']:.0f} ns,")
    print(f"    {z['duty_switching_note']}")

    print("\n  AND THE PISTON AT THE ONE-PHOTON-PER-HOLD REFERENCE RATE")
    print(f"    one single photon per {z['hold_max_s']/3600:.0f}-hour hold -> v_front = "
          f"{z['v_piston_floor_m_s']:.3e} m/s")
    print(f"    the column advances {z['piston_advance_pm']:.0f} pm over the whole hold at that rate.")
    print("    Lower average rates are statistical, not forbidden; individual arrivals are discrete quantum events.")

    print("\n[9] DIRECTED FLOW OUT")
    print(f"    built: a {r['gate_len_um']:.0f} um EO gate switched through the band-edge wall --")
    print( "           closed = mirror (held), open = forward-only guided mode (vents)")
    print(f"    alternative: a true Faraday isolator needs {r['faraday_len_um']:.0f} um of Bi:YIG "
          f"plus a magnet")

    bs = beam_stabilization_report()
    print("\n" + "=" * 78)
    print("BEAM STABILIZATION, AND CLOSING THE EXIT GAP  (SECTION 4b-3)")
    print("=" * 78)

    print("\n[10] WHAT MAKES THE EMITTED COLUMN A *BEAM* -- the stabilization binding")
    print(f"  a bare {bs['waist_um']:.0f} um column diffracts: Rayleigh range z_R = pi w0^2/lambda = "
          f"{bs['rayleigh_m']*1000:.1f} mm")
    print(f"  -> over a {bs['blade_len_m']:.1f} m blade it spreads {bs['spread_ratio']:.0f}x. Unbound, "
          f"there is no beam at all.")
    print( "  the binding fixes exactly this. Nonlinear self-focusing cancels diffraction above")
    print( "     P_cr = 3.77 lambda^2 / (8 pi n0 n2)")
    print(f"    in the engineered Kerr/Rydberg medium (n2={PHYS['kerr_n2_m2_per_w']:.0e}): "
          f"P_cr = {bs['p_cr_medium_w']*1000:.3f} mW")
    print(f"    the design's own {PHYS['laser_power_w']:.0f} W pump exceeds it {bs['trapped_in_medium']:.0f}x")
    print(f"  [{'CONDITIONAL' if bs['beam_is_stabilized_in_medium'] else 'WALL'}] inside that engineered medium the beam is self-trapped")
    print( "      in open air the continuous pump is only "
          f"{bs['continuous_self_trapping_ratio_air']:.1e}x critical -- no CW self-trapped blade")
    print(f"    in plain AIR (n2={PHYS['air_n2_m2_per_w']:.0e}) the same formula gives "
          f"P_cr = {bs['p_cr_air_gw']:.2f} GW --")
    print(f"    which is the MEASURED femtosecond-filamentation threshold at "
          f"{PHYS['wavelength_nm']:.0f} nm, so this")
    print( "    formula is anchored to a real experiment rather than asserted.")
    print(f"  [{'PASS' if bs['filament_real'] else 'WALL'}] that PEAK-power regime is real in femtosecond air filaments: "
          f"{bs['filament_power_gw']:.2f} GW = {bs['filament_ratio']:.2f}x critical")
    print( "    for suitable pulses. It is not a continuous-wave effect and does not apply to the")
    print( "    design's 10 W beam: femtosecond self-guiding existence is real, CW blade stabilization is not.")

    print("\n[11] CLOSING THE EXIT GAP -- make the blade channel itself a slow-light medium")
    print( "  the wall below says the column reverts to c on leaving the crystal. That is only")
    print( "  true because the blade is AIR. Seed the column with a dilute alkali vapour and")
    print( "  run EIT in the open, and the blade becomes the medium:")
    print(f"    sigma = 3 lambda^2/2pi = {resonant_cross_section_m2():.2e} m^2")
    print(f"    n = OD/(sigma L) = {bs['seed_density_m3']:.2e} m^-3 for OD={bs['seed_od']:.0f} over "
          f"{bs['blade_len_m']:.1f} m")
    print(f"  [{'PASS' if bs['seed_is_dilute'] else 'WALL'}] that is DILUTE -- a heated alkali cell runs "
          f"~1e17 m^-3, some 250x denser.")
    print( "      The vapour is the easy part; it is not the limiter.")
    print(f"    a {bs['seed_pulse_s']:.0f} s signal in that column travels at "
          f"v_g = {bs['v_seeded_m_s']:.3f} m/s  (n_g = {bs['n_g_seeded']:.2e})")
    print(f"    versus the unseeded plasma column's n_g = 1 + {bs['n_g_plasma']-1:.2e}")
    print(f"  -> THE EXIT GAP CLOSES BY {bs['gap_closed_factor']:.2e}x = "
          f"{bs['orders_gap_closed']:.1f} ORDERS OF MAGNITUDE.")
    print("     A metre-scale, free-standing column of genuinely slowed light -- walking pace,")
    print(f"     {c/bs['v_seeded_m_s']:.2e}x below c -- is on the table.")

    print("\n[12] THE RESIDUAL, AND IT IS THERMAL")
    print( "  EIT survives only while the atomic line stays inside the transparency window.")
    print(f"    EIT window            = {bs['eit_window_hz']/1e3:.1f} kHz")
    print(f"    Doppler width at {PHYS['seed_vapour_temp_k']:.0f} K = {bs['doppler_warm_hz']/1e6:.0f} MHz "
          f"= {bs['warm_ratio']:.0f}x the window")
    print("      -> recoverable: co-propagating/velocity-selective (Doppler-free) EIT is standard")
    print(f"    Doppler width at {PHYS['plasma_temp_K']:.0f} K = {bs['doppler_plasma_hz']/1e6:.0f} MHz "
          f"= {bs['plasma_ratio']:.0f}x the window")
    print("  [WALL] a single column cannot be cold and 7500 K AT THE SAME INSTANT.")
    print( "      Thermal motion smears the line ~125000x past the window: there is no atomic")
    print( "      coherence inside a cutting plasma, and no amount of engineering puts it there.")

    dc = duty_cycle_blade_report()
    print("\n[13] CAN TIME OR SPACE SEPARATE THE COLD MEDIUM FROM THE HOT PLASMA?")
    print( "  two candidate workarounds -- separate them in TIME, or in SPACE -- are")
    print( "  computed explicitly. Mass resupply is easy; thermal recovery is not.")
    print("\n  ROUTE A -- TIME: hold cold, pulse the plasma above flicker fusion")
    print(f"    at {dc['fusion_hz']:.0f} Hz the eye sees a continuous blade "
          f"(the model's own flicker constant)")
    print("    the cost is NOT the pulsing -- it is Section 4b-2's delay-bandwidth limit:")
    print(f"    slow light needs a LONG pulse, and a {dc['period_s']*1000:.0f} ms cycle caps it at "
          f"{dc['period_s']*1000:.0f} ms")
    print(f"      uninterrupted : v_g = {dc['v_free_m_s']:.3f} m/s")
    print(f"      at {dc['fusion_hz']:.0f} Hz duty : v_g = {dc['v_duty_m_s']:.2f} m/s   "
          f"-> a {dc['slowing_penalty']:.0f}x slowing penalty,")
    print(f"                        still {dc['duty_below_c']:.2e}x below c")
    print(f"    the hot phase does blow the column apart ({dc['v_th_hot_m_s']:.0f} m/s thermal speed,")
    print(f"    {dc['blowout_m']:.0f} m per cycle), so it must be RE-SEEDED every cycle:")
    print(f"      {dc['refill_pg']:.1f} pg per fill x {dc['fusion_hz']:.0f} Hz = "
          f"{dc['refill_ug_hr']:.1f} ug/hour")
    print(f"    mass is not the only blocker: at {dc['seed_density_m3']:.1e} m^-3 the neutral mean")
    print(f"    free path is {dc['collision_mfp_m']:.0f} m, so reusing heated atoms would need")
    print(f"    ~{dc['thermalization_time_s']:.1f} s to thermalise versus a {dc['period_s']*1000:.0f} ms cycle.")
    print("    the only arithmetic escape is distributed injection of already-cold vapour:")
    print(f"    recombination + radial refill ~{dc['cold_state_prep_time_s']*1e6:.0f} us, fast enough on paper.")
    print(f"  [{'FRONTIER' if dc['route_a_arithmetic_possible'] else 'WALL'}] ROUTE A arithmetic closes, but")
    print( "      uniform neutral-vapour injection alternating with a free-air plasma is undemonstrated.")
    print("\n  ROUTE B -- SPACE: a cold slow-light core inside a hot cutting sheath")
    print(f"    the intuitive culprit (radiation, {dc['sheath_flux_w_m2']:.2e} W/m2) is NOT what bites:")
    print(f"    a {bs['seed_density_m3']:.1e} m^-3 vapour is optically THIN off-resonance.")
    print(f"    convective mixing is: gap {dc['gap_mm']:.1f} mm / {dc['v_th_hot_m_s']:.0f} m/s = "
          f"{dc['mixing_time_us']:.2f} us")
    print(f"  [{'PASS' if dc['route_b_works'] else 'WALL'}] ROUTE B FAILS -- the cold core is destroyed in "
          f"{dc['mixing_time_us']:.2f} us,")
    print(f"      {dc['mix_frac_of_cycle']:.1e} of one duty cycle. Only a physical wall would stop the")
    print( "      mixing, and a physical wall is a tube, not a blade.")
    print(f"\n  => HOLD *AND* CUT: {'ACHIEVABLE' if dc['hold_and_cut_possible'] else 'NOT ACHIEVABLE'}")
    print( "     TIME separation is only idealized arithmetic; SPACE fails outright, and no")
    print( "     open-column cold/hot sequencer is demonstrated hardware.")

    print("\n" + "-" * 78)
    print("THE RESIDUAL, ALL THE WAY DOWN")
    print(f"  in an UNSEEDED air blade, n_g = 1/sqrt(1 - w_p^2/w^2) = 1 + "
          f"{r['n_g_exit_minus_1']:.2e}")
    print(f"  -> the emitted light would leave at {r['exit_speed_frac_c']*100:.4f}% of c, ordinary "
          f"light again.")
    print(f"     [11] closes exactly that gap -- {bs['orders_gap_closed']:.1f} orders -- by seeding the "
          f"column.")
    print("  what genuinely remains, after [13] priced both hold-and-cut workarounds:")
    print(f"    1. thermal state control: heated atoms cannot rethermalise in place "
          f"(~{dc['thermalization_time_s']/dc['period_s']:.0f}x too slow), so the concept depends on undemonstrated cold injection.")
    print("       FRONTIER arithmetic, not working hardware.")
    print(f"    2. scale: the chip store is {r['e_stored_j']*1e12:.2f} pJ in {r['mode_area_um2']:.3f} um^2. "
          f"A blade cross-section is")
    print(f"       {r['area_ratio']:.1e}x the guided mode area, so the seeded column is a SEPARATE,")
    print("       much larger medium -- not the chip's store projected outward.")
    print(f"    3. the conditional hold drift is tiny ({z['drift_best_fm']:.2f} fm, "
          f"{z['floor_margin']:.0f}x below the host zero-point reference),")
    print( "       but it relies on a composite of different record materials, not one demonstrated crystal.")
    print("-" * 78)
    print("VERDICT: every element of the brief is represented by an explicit computation,")
    print("but model coverage is not hardware realization. The microscale buffer/taper/EIT")
    print("chain is a conditional cryogenic photonics model with realistic components; the")
    print("macroscopic free-air blade is not. A directed 10 W beam cannot ionize or sustain")
    print("the column, a rigid solid-light blade is forbidden at these temperatures, and")
    print("hold-and-cut remains undemonstrated even in the most forgiving duty-cycle arithmetic.")
    print("What remains are not merely priced costs: they are evidence-labelled walls and")
    print("frontier gaps. Run --audit for the clause-by-clause coverage table.")
    print("=" * 78)



def print_audit():
    """Clause-by-clause traceability: every requirement has a computation, and
    every computation also carries an evidence status so model coverage is not
    confused with demonstrated hardware."""
    rows = requirement_audit()
    model_ok = sum(1 for r in rows if r[4])
    walls = sum(1 for r in rows if len(r) > 5 and str(r[5]).startswith("WALL"))
    frontier = sum(1 for r in rows if len(r) > 5 and str(r[5]).startswith(("FRONTIER", "SPECULATIVE", "CONDITIONAL")))
    print("=" * 78)
    print("REQUIREMENT TRACEABILITY AUDIT -- model coverage plus evidence status")
    print("=" * 78)
    print("each clause of the brief -> mechanism -> the function that computes it -> value")
    for i, (clause, mech, fn, val, ok_, tag) in enumerate(rows):
        print("-" * 78)
        print(f"[{'MODEL-OK' if ok_ else 'MODEL-GAP'}] [{tag}] {i + 1:2d}. {clause}")
        print(f"        mechanism : {mech}")
        print(f"        computed  : {fn}()")
        print(f"        value     : {val}")
    print("=" * 78)
    print(f"COVERAGE: {len(rows)}/{len(rows)} clauses are represented by explicit computations.")
    print(f"MODEL CHECKS: {model_ok}/{len(rows)} internal target checks pass; "
          f"{walls} hard wall(s), {frontier} frontier/speculative/conditional item(s).")
    print("This audit no longer calls model coverage 'working hardware': WALL and FRONTIER")
    print("items are the honest reason a literal rigid solid-light blade remains impossible.")
    print("=" * 78)


def print_cut_test(temp_k=None, blade_d_mm=None, thickness_mm=20.0):
    """Console cutting-test table across every material (the --cut CLI)."""
    temp_k = PHYS["plasma_temp_K"] if temp_k is None else temp_k
    blade_d_mm = DIMS["blade_d_mm"] if blade_d_mm is None else blade_d_mm
    print("=" * 78)
    print(f"MATERIAL CUT TEST -- plasma {temp_k:.0f} K, blade dia {blade_d_mm:.0f} mm, "
          f"target thickness {thickness_mm:.0f} mm")
    print("(upper-envelope ablation energy balance: u = (q_in - q_conduction) / E_v)")
    print("=" * 78)
    hdr = f"{'material':22s} {'E_v(GJ/m3)':>10s} {'q_in':>8s} {'q_net':>8s} {'recession':>12s} {'through':>10s}"
    print(hdr); print("-" * len(hdr))
    for key in MATERIAL_KEYS:
        cr = cutting_report(key, temp_k, blade_d_mm, thickness_mm)
        rec = f"{cr['recession_mm_s']:.2f} mm/s" if cr["can_cut"] else "-- (cond)"
        tt = f"{cr['through_time_s']:.1f} s" if cr["can_cut"] else "NEVER"
        print(f"{key:22s} {cr['e_v_j_m3']/1e9:10.2f} {cr['q_contact_w_m2']/1e6:7.0f}M "
              f"{cr['q_net_w_m2']/1e6:7.0f}M {rec:>12s} {tt:>10s}")
    print("-" * len(hdr))
    print("q in MW/m^2. 'NEVER' = conduction bleeds heat away faster than the plasma supplies.")
    print("Hotter plasma (flux ~ T^4) and thinner/low-k materials cut faster. Diamond's huge")
    print("conductivity makes it near-uncuttable thermally -- a real, non-obvious result.")


def print_engineering():
    """The --engineer report: treat every failure as an engineering hurdle,
    work around it with real physics, and print the honest scorecard for a
    REAL (magnetic plasma-arc) lightsaber."""
    r = engineered_saber_report()
    o = optimize_saber()
    print("=" * 78)
    print(f"'{BLADE_NAME}' -- the OPTIMISED plasma-arc lightsaber blade (SECTION 4d)")
    print("=" * 78)
    print("Rule: test whether the lightsaber FUNCTIONS have any physically bounded workaround.")
    print("The rigid SOLID-LIGHT blade remains a wall; the magnetic PLASMA-ARC is a scaling")
    print("study only, not a demonstrated or safe handheld device.")
    print(f"\nLOCAL OPERATING-POINT SEARCH: driven to the target {PHYS['target_solid_pct']:.0f}% 'solid-like' "
          f"pressure metric by raising the current to")
    print(f"  {o['i_opt_a']:.0f} A ({o['driver']}-driven) -> {o['solid_pct']:.0f}% solid, "
          f"{o['clash_n']:.0f} N clash, {o['p_arc_w']/1e6:.2f} MW, {o['runtime_s']:.1f} s runtime "
          f"({'OK' if o['meets_runtime'] else 'tight'})")
    print("\nIn an idealized local column, one blade current enters three coupled calculations:")
    print(f"  - CLASH:   ideal Ampere force between parallel conductors -> {r['clash_force_opt_n']:.0f} N "
          f"at I = {r['i_design_a']:.0f} A ({r['i_full_block_a']:.0f} A for a nominal "
          f"{PHYS['lateral_load_n']:.0f} N); stable opposed free-air channels are undemonstrated")
    print(f"  - CONFINE: Z-pinch/Bennett -> {r['i_bennett_a']:.0f} A confines the plasma; design "
          f"{r['i_design_a']:.0f} A {'EXCEEDS' if r['self_confined'] else 'is below'} it -> "
          f"{'self-confined' if r['self_confined'] else 'under-confined'}")
    print(f"             magnetic pressure = {r['p_mag_pa']/1000:.1f} kPa confinement stress "
          f"({r['stiffness_gain']:.0f}x the photon-fluid pressure scale, B = {r['b_surf_t']:.2f} T), not shear")
    print(f"  - CUT:     steel ablates at {r['steel_recession_mm_s']:.2f} mm/s at "
          f"{PHYS['arc_plasma_temp_k']:.0f} K (diamond still uncuttable -- honest)")

    print("\n'SOLID LIGHT' REDEFINED (dense photon gas, not a rigid crystal):")
    print(f"  beam intensity {r['beam_intensity_w_m2']:.2e} W/m^2 -> photon density "
          f"{r['photon_density_m3']:.2e} /m^3 (target 1e20-1e25)")
    print(f"  radiation pressure {r['rad_pressure_pa']:.0f} Pa + Z-pinch {r['p_mag_pa']/1000:.1f} kPa "
          f"= {r['eff_stiffness_pa']/1000:.1f} kPa effective stiffness")
    print(f"  -> SOLID% = {r['solid_percent']:.0f}%  (vs a ~10 kPa 'feels solid to a slow push' threshold)")
    print("  it RESISTS a slow push (radiation + magnetic pressure) but FLOWS around fast motion")
    print("  (Landau/superfluid) -- exactly the 'holds slow, parts fast' behaviour you specified.")

    pw = r["power"]
    print("\nPOWER SCALING (not a closed handheld package): the Ampere clash needs no extra")
    print(f"burst in the ideal circuit, so the dominant cost is holding the {r['p_arc_w']/1e6:.2f} MW arc.")
    print(f"  hybrid scaling: supercap ({pw['supercap_mass_kg']:.1f} kg) buffers the ms-scale pulsed arc;")
    print(f"          a {PHYS['hilt_pack_kwh']:.1f} kWh battery (~{PHYS['hilt_pack_mass_kg']:.0f} kg) "
          f"is already far outside the 3 lb hilt target before structure, cooling, or fuel")
    print(f"  runtime arithmetic: {pw['hilt_glow_s']:.1f} s active blade per charge (idle "
          f"{pw['p_idle_w']/1e6:.2f} MW, above Bennett);")
    print(f"           {pw['hilt_full_s']:.1f} s continuous full-power; {pw['backpack_glow_s']:.0f} s on a "
          f"{PHYS['backpack_energy_wh']/1000:.0f} kWh backpack. This is a mass/volume contradiction, not a product spec.")

    le = r["lethality"]
    print("\nLETHALITY HAZARD IF SUCH A DEVICE EXISTED (not a build objective):")
    print(f"  the {PHYS['arc_plasma_temp_k']:.0f} K model cuts flesh at {le['flesh_recession_mm_s']:.0f} mm/s "
          f"and stores {le['stored_j']/1000:.0f} kJ = {le['lethal_margin']:.0e}x a lethal electrical dose.")
    print("  This is why the model reports hazard boundaries rather than providing construction guidance.")

    mo = r["mott"]
    print("\nWHAT ABOUT ACTUAL SOLID LIGHT? -- it is REAL, but not as a blade:")
    print("  a photonic MOTT INSULATOR (Simon group, Nature 2019) freezes photons into a")
    print(f"  CRYSTAL (U/J={mo['U_over_J']:.0f} > 3.4 -> {'solid' if mo['is_solid'] else 'fluid'}), the only")
    print(f"  'solid light' with the crystalline order that carries static shear -- BUT at "
          f"~{mo['demo_temp_k']*1000:.0f} mK")
    print(f"  on a chip. A warm metre blade is {mo['temp_gap']:.0e}x too hot and needs "
          f"{mo['blade_sites']:.0e} ordered")
    print("  cavity sites in a physical scaffold. Real physics, astronomically far from a")
    print("  free swingable blade -- so the plasma arc is what actually delivers the functions.")

    print("\nFUNCTION SCORECARD (real numbers behind each):")
    print("-" * 78)
    for name, status, detail in r["functions"]:
        print(f"  [{status:10s}] {name}")
        print(f"               {detail}")
    print("-" * 78)
    print(f"RESULT: {r['n_pass']} of {r['n_total']} functions are buildable-today PASS;")
    print(f"{r['n_partial']} are PARTIAL and the rest are FRONTIER/REDEFINED/HAZARD/WALL.")
    print("A magnetic plasma-arc concept is not mathematically forbidden, but it is NOT")
    print("buildable today as a safe handheld lightsaber: unresolved current return, MHD")
    print("stability, blade radiation at the user, thermal rejection, and multi-kilogram")
    print("power mass dominate. The arithmetic above is a bounded feasibility study,")
    print("not a weapon design or a claim of practicality.")
    print("=" * 78)


def print_blaster():
    """The --blaster report: the third device, the p-B11 photon-bolt pistol
    (Projectgoal2.md). Real energy budget + damage; honest walls."""
    r = blaster_report()
    o = optimize_blaster()
    print("=" * 78)
    print(f"'{GUN_NAME}' -- the p-B11 photon-bolt pistol, feasibility/energy audit (SECTION 4e)")
    print("=" * 78)
    print("A handheld directed-energy weapon: an aneutronic proton-boron-11 micro-pulse")
    print("floods a chamber with photons that a photonic crystal shapes into a 2x .50-BMG")
    print("'photon bolt'. The energy budget is REAL and self-consistent:")
    print(f"  p + 11B -> 3 alpha + {PHYS['pb11_energy_mev']:.1f} MeV (aneutronic, clean)")
    print(f"  delivered energy: {r['e_delivered_j']/1000:.0f} kJ (= 2x .50 BMG) from {r['n_reactions']:.2e} reactions")
    print(f"  fuel per shot: ~{r['fuel_real_ug']:.1f} ug (at UPGRADED {PHYS['blaster_conv_eff']*100:.0f}% conversion; "
          f"{r['fuel_ideal_ug']:.1f} ug ideal) -- a speck of powder")
    print(f"  peak power: {r['p_peak_w']/1e12:.0f} TW for {PHYS['blaster_pulse_s']*1e9:.2f} ns")
    print(f"  focal fluence: {r['fluence_j_cm2']:.1e} J/cm^2 = {r['ablation_margin']:.0e}x the metal ablation")
    print(f"    threshold in conditional vacuum arithmetic; the aperture diffraction envelope is "
          f"{r['spot_at_range_mm']:.0f} mm at {PHYS['blaster_range_m']:.0f} m before atmospheric losses")
    print("\nSAFETY / FEASIBILITY AUDIT (not destructive optimisation): at the fixed fictional")
    print(f"  operating point the energy-per-fuel bookkeeping is {o['kj_per_ug']:.1f} kJ per ug.")
    print(f"  Total heat load is {o['heat_total_w']:.0f} W vs {o['environmental_rejection_w']:.0f} W")
    print(f"  environmental rejection capacity -> a positive {o['heat_rejection_deficit_w']:.0f} W deficit.")
    print("  No charge-size, rate-of-fire, penetration, or targeting optimisation is performed.")

    _oam = r.get('oam', {})
    _bind = r.get('binding', {})
    _gaul = r.get('gauntlet', {})
    _fus = r.get('fusion', {})

    print("\n" + "=" * 78)
    print("TWISTED OAM BOLT -- the photon bolt is a vortex, not a straight beam  (SECTION 4e-2)")
    print("=" * 78)
    print("  the PhC densifier imprints a topological charge l=3 onto the bolt, creating")
    print("  a phase-structured photon packet that carries orbital angular momentum:")
    print(f"    l = {_oam.get('topological_charge', 3)}, optical phase pitch = "
          f"{_oam.get('optical_phase_pitch_mm', 0):.5f} mm; visual helix "
          f"{_oam.get('visual_twist_rate_rev_m', 80):.0f} rev/m")
    print(f"    OAM per photon = {_oam.get('oam_per_photon', 0):.3e} J*s (l * hbar)")
    print(f"    total OAM in bolt = {_oam.get('total_oam', 0):.3e} J*s "
          f"({_oam.get('n_photons', 0):.1e} photons)")
    print(f"    maximum mean absorbed torque = {_oam.get('torque_on_target', 0):.2f} N*m "
          f"during the pulse (small; not a drilling projectile)")
    print(f"    speculative OAM coefficient visible for comparison: {_oam.get('oam_confinement_factor', 0):.1f}x")
    print("    but OAM does NOT confine a free-space bolt; spot size is ordinary diffraction")
    print("  [CONDITIONAL] a twisted phase-front pulse can exist; it is not a persistent solid bolt")

    print("\n" + "=" * 78)
    print("ENHANCED BINDING -- stronger light bullet by every means  (SECTION 4e-3)")
    print("=" * 78)
    print("  the PhC densifier uses the same 5 binding mechanisms as the saber:")
    for m in _bind.get('mechanisms', []):
        print(f"    {m}")
    print(f"  NON-ADDITIVE OPTICAL UPPER ENVELOPE: {_bind.get('p_upper_envelope_pa', 0):.0f} Pa "
          f"= {_bind.get('p_upper_envelope_kpa', 0):.1f} kPa (not demonstrated)")
    print(f"    demonstrated Kerr/Rydberg scale is only {_bind.get('p_demonstrated_pa', 0):.2f} Pa "
          f"({_bind.get('demonstrated_solid_pct', 0):.3f}% of the 10 kPa solid-feel scale)")
    print(f"  [{'PASS' if _bind.get('behaves_solid') else 'WALL'}] "
          f"{'demonstrated binding behaves solid' if _bind.get('behaves_solid') else 'demonstrated binding is far below solid threshold'}")
    print(f"  [{'PASS' if _bind.get('binding_holds') else 'WALL'}] free-space binding beyond the medium "
          f"{'is demonstrated' if _bind.get('binding_holds') else 'is not demonstrated -- the pulse disperses'}")

    print("\n" + "=" * 78)
    print("GAUNTLET GRIP -- thin heat-diminishing handle  (SECTION 4e-4)")
    print("=" * 78)
    print(f"  {_gaul.get('thickness_mm', 0):.1f}mm aerogel-fabric "
          f"(k={_gaul.get('k_w_mk', 0):.3f} W/m-K)")
    print(f"  Peltier micro-cooler: {_gaul.get('peltier_w', 0):.0f} W (fusion-powered)")
    print(f"  conditional hand temperature {_gaul.get('hand_temp_c', 0):.0f} C only if the "
          f"{_gaul.get('peltier_hot_side_w', 0):.0f} W hot side is accepted by the receiver loop")
    print(f"  passive/no-rejection case would be {_gaul.get('passive_hand_temp_c', 0):.0f} C")
    print("  [PARTIAL] thermodynamically possible only as part of the heat-limited receiver loop")

    print("\n" + "=" * 78)
    print("MINUSCULE FUSION REACTOR -- supplemental power in the receiver  (SECTION 4e-5)")
    print("=" * 78)
    print(f"  {_fus.get('reactor_mass_kg', 0)*1000:.0f}g, {_fus.get('reactor_vol_cm3', 0):.0f}cm^3 "
          f"p-B11 IEC reactor")
    print(f"  {_fus.get('p_thermal_w', 0):.0f}W thermal -> {_fus.get('p_electric_w', 0):.0f}W "
          f"electric ({_fus.get('eta', 0)*100:.0f}%)")
    print(f"  waste: {_fus.get('p_waste_w', 0):.0f}W -> heat pipes -> receiver fins "
          f"(helium, aneutronic)")
    print(f"  powers: cooling {_fus.get('active_cooling_w', 0):.0f}W + optics "
          f"{_fus.get('optics_w', 0):.0f}W + PhC {_fus.get('phc_w', 0):.0f}W = "
          f"{_fus.get('total_aux_w', 0):.0f}W")
    print(f"  spare: {_fus.get('spare_w', 0):.0f}W, fuel: {_fus.get('fuel_ug_s', 0):.2f} ug/s")
    print(f"  [{'CONDITIONAL' if _fus.get('fits_in_receiver') else 'WALL'}] "
          f"{'volume placeholder fits' if _fus.get('fits_in_receiver') else 'TOO LARGE'} in receiver")
    print(f"  [{'CONDITIONAL' if _fus.get('is_fightable') else 'WALL'}] "
          f"{'mass placeholder is light' if _fus.get('is_fightable') else 'too heavy'} "
          f"({_fus.get('reactor_mass_kg', 0)*1000:.0f}g)")
    print("  [ASSUMED] handheld net-energy p-B11 has never been demonstrated; "
          "the fit/mass checks are placeholders, not feasibility")
    print(f"  [{'PASS' if _fus.get('is_aneutronic') else 'WALL'}] aneutronic reaction chemistry "
          f"(p-B11, no neutrons)")

    _dur = r.get('durability', {})
    print("\n" + "=" * 78)
    print("DURABILITY -- the hilt's upgrades applied to the pistol  (SECTION 4e-6)")
    print("=" * 78)
    print("  the same engineering the hilts received, scaled to the weapon:")
    print(f"  INSULATION SLEEVE: {_dur.get('stack_mm', 0):.0f}mm gradient stack around the DPF")
    print("    chamber -- alumina foam -> ceramic fibre -> silica aerogel -> MLI ->")
    print("    carbon aerogel (Insulatrix/RTP2.0 plies), ~"
          f"{_dur.get('sleeve_mass_g', 0):.0f}g")
    print(f"    firing string: a full {_dur.get('pellets_per_mag', 0)}-shot magazine at "
          f"{_dur.get('cadence_s', 0):.0f}s cadence -> interior "
          f"{_dur.get('t_interior_k', 0) - 273.15:.0f} C, skin {_dur.get('skin_c', 0):.0f} C")
    _viol = _dur.get('layer_violations', [])
    print(f"    ply service temps: "
          f"{'ALL inside limits' if not _viol else 'VIOLATED: ' + str(_viol)}")
    print(f"    [{'PASS' if _dur.get('skin_safe') else 'WALL'}] receiver skin "
          f"{'touch-safe' if _dur.get('skin_safe') else 'TOO HOT'} "
          f"(limit {_dur.get('skin_limit_k', 0) - 273.15:.0f} C)")
    print(f"  HEAT REJECTION: {_dur.get('p_cooling_w', 0):.0f}W active cooling + "
          f"{_dur.get('vent_w', 0):.0f}W chimney draft "
          f"({_dur.get('vent_area_mm2', 0):.0f}mm^2 vents, "
          f"{_dur.get('chimney_v_m_s', 0):.1f} m/s) vs "
          f"{_dur.get('p_heat_total_w', 0):.0f}W waste+wall+Peltier input")
    print(f"    [{'PASS' if _dur.get('rejects_waste') else 'PARTIAL'}] "
          f"{'sheds the heat load' if _dur.get('rejects_waste') else 'duty-limited'}")
    print(f"  MAGAZINE: {_dur.get('pellets_per_mag', 0)} p-B11 pellets in the 70mm grip")
    print(f"    magazine x ~{_dur.get('fuel_ug_per_shot', 0):.1f} ug/shot = "
          f"{_dur.get('pellets_per_mag', 0)} shots per reload")
    print("  SERVICE INTERVAL (wear budget -- fuel is never the limit):")
    for _w in _dur.get('wear', []):
        print(f"    {_w['shots']:>12.3g} shots  {_w['part']} ({_w['mech']})")
    _lim = _dur.get('limiting', {})
    _sy = _dur.get('service_years', {})
    print(f"    -> limiting part: {_lim.get('part', '?')} at ~"
          f"{_dur.get('shots_to_service', 0):.3g} shots")
    print(f"    -> at 20 shots/day that is ~{_sy.get(20, 0):.1f} years before depot service")

    print("\nHONEST WALLS (the fiction vs the physics):")
    print("  - handheld p-B11 fusion has NEVER reached net energy -- the true blocker")
    print("  - the bolt is LIGHT: it flies at c (arrives instantly, not a slow glowing slug) and its")
    print(f"    recoil p=E/c={r['recoil_ns']*1000:.2f} mN*s is ~{r['recoil_ns']/15.0:.0e}x a bullet's -> no 'kick', no mass")
    print("  - 'photonic mass / light bullet' is real only INSIDE the crystal; free space it is a pulse")
    print("\nFUNCTION SCORECARD:")
    print("-" * 78)
    for name, status, detail in r["functions"]:
        print(f"  [{status:8s}] {name}")
        print(f"             {detail}")
    print("-" * 78)
    print(f"RESULT: {r['n_pass']} unconditional PASS row(s) of {r['n_total']}; most rows are conditional")
    print("arithmetic dependent on an undemonstrated handheld net-energy p-B11 source. The model")
    print("does not optimize destructive output. Even conditionally, heat rejection is duty-limited,")
    print("the grip Peltier has a hot-side rejection burden, and a free-space 'solid photon bullet' is fiction.")
    print("=" * 78)


def print_system():
    """The --system report: the complete 'solve EVERY barrier' lightsaber, each
    workaround with real physics + an honesty tag, plus the parameter-space
    optimisation (the stand-in for the 10M-agent loop)."""
    s = full_system_report()
    print("=" * 78)
    print(f"'{BLADE_NAME}' -- COMPLETE SYSTEM: every barrier engineered (in principle) (SECTION 4f)")
    print("=" * 78)
    print("Rule: treat every wall as a solvable engineering problem, assume massive parallel")
    print("R&D. Each workaround is REAL physics with an honesty tag -- nothing is faked.\n")
    print(f"{'BARRIER':40s} {'STATUS':16s}")
    print("-" * 78)
    for name, status, detail in s["barriers"]:
        print(f"{name:40s} [{status}]")
        # wrap the detail
        words, line = detail.split(), "   "
        for w in words:
            if len(line) + len(w) + 1 > 92:
                print(line); line = "   "
            line += (" " if line != "   " else "") + w
        print(line)
    print("-" * 78)
    print("KEY NUMBERS (all computed from real physics):")
    print(f"  Barrier 2  MHD growth gamma ~ v_A/(2 pi a) = {s['gamma_hz']:.1e} Hz "
          f"(v_A={s['v_alfven_m_s']/1000:.0f} km/s); feedback margin {s['stab_margin']:.0f}x")
    print(f"  Barrier 3  chemical primary: {s['hilt_chem_s']:.1f} s (hilt fuel), "
          f"{s['pack_chem_s']/60:.1f} min (backpack) -- ~18x a battery")
    print(f"  Barrier 5  residual radiant flux at the hand: {s['radiant_flux_w_m2']/1000:.0f} kW/m^2 "
          f"(~{s['radiant_suns']:.0f} suns) -- mitigated, not eliminated")
    print(f"  Barrier 1  pressure reference {s['solid_percent']:.0f}% of a tactile scale, but zero shear; "
          f"directed-density route needs {s['dense_beam_power_w']/1e6:.0f} MW and remains non-rigid")

    print(f"\nPARAMETER-SPACE OPTIMISATION ('10M-agent' stand-in: {PHYS['system_search_iters']} samples)")
    o = optimize_system()
    if o.get("current_a"):
        print(f"  best DISCOVERED regime: {o['current_a']:.0f} A, {o['dia_mm']:.1f} mm dia, "
              f"n={o['density_m3']:.1e}/m^3, feedback {o['feedback_hz']:.1e} Hz")
        print(f"  -> {o['p_arc_w']/1e6:.2f} MW, stable-in-model (margin {o['stab_margin']:.0f}x), "
              f"confined-in-model, runtime-arithmetic ({o['runtime_s']:.0f} s); pressure reference "
              f"{o['solid_pct']:.0f}% but no shear. Lowest-power sample in the SAMPLED toy set only;")
        print( "     current return, heat, mass and user exposure remain unresolved")
    print("-" * 78)
    print(f"VERDICT: {s['n_real']} barriers SOLVED with buildable-today physics, "
          f"{s['n_frontier']} FRONTIER/PARTIAL, and solid light remains a wall,")
    print("1 dropped (fusion -> chemical). The system is internally consistent only as a scaling study,")
    print("NOT as buildable hardware: the residual walls are GHz MHD control, kA return, blade radiant")
    print("heat, and the category error of treating magnetic pressure as solid rigidity.")
    print("=" * 78)


def export_blueprint_svg(path=None):
    """Write a dimensioned engineering blueprint of the hilt as an SVG sheet:
    side-elevation silhouette (computed from the live mesh vertex envelope,
    not a hand-drawn shape), per-section dimension chains, overall OAL/OD
    callouts, a live bill of materials, and a title block -- the same
    data the in-app P-overlay shows, exported as a paper-ready drawing."""
    path = path or os.path.join("export", "hilt_blueprint.svg")
    parts, z_len, _ = build_hilt()

    # ---- silhouette: for a rotationally symmetric hilt the side elevation is
    # the max-radius-vs-z envelope, sampled finely so part boundaries show
    bins = max(2, int(z_len / 0.0005))
    r_env = np.zeros(bins + 1)
    z_edges = np.linspace(0.0, z_len, bins + 1)
    for p in parts:
        for m in p.meshes:
            V = np.asarray(m.world_verts(), dtype=float)
            if V.size == 0:
                continue
            rr = np.hypot(V[:, 0], V[:, 1])
            idx = np.clip(np.digitize(V[:, 2], z_edges) - 1, 0, bins)
            np.maximum.at(r_env, idx, rr)
    pts_top = [(z_edges[i] * 1000.0, -r_env[i] * 1000.0) for i in range(bins + 1)]
    pts_bot = [(z_edges[i] * 1000.0,  r_env[i] * 1000.0) for i in range(bins + 1)]
    rmax = float(r_env.max())
    sil = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in pts_top) + \
          " L " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in reversed(pts_bot)) + " Z"

    # ---- sheet layout (mm): part at left, dims below it, BOM right, title block
    ox, oy = 30.0, 60.0                     # part origin (axis line) on the sheet
    sheet_w, sheet_h = max(420.0, z_len * 1000 + 250.0), 210.0 + rmax * 1000 + 90.0
    bom_x = ox + z_len * 1000 + 18.0
    def to_sheet(x_mm, y_mm):
        return x_mm + ox, y_mm + oy
    S = ['<?xml version="1.0" encoding="UTF-8"?>',
         f'<svg xmlns="http://www.w3.org/2000/svg" width="{sheet_w:.0f}mm" '
         f'height="{sheet_h:.0f}mm" viewBox="0 0 {sheet_w:.0f} {sheet_h:.0f}">',
         '<rect width="100%" height="100%" fill="#fafdff"/>',
         f'<rect x="2" y="2" width="{sheet_w-4:.0f}" height="{sheet_h-4:.0f}" '
         'fill="none" stroke="#3a5a8c" stroke-width="0.8"/>',
         f'<rect x="5" y="5" width="{sheet_w-10:.0f}" height="{sheet_h-10:.0f}" '
         'fill="none" stroke="#3a5a8c" stroke-width="0.3"/>',
         '<style>text{font-family:Consolas,monospace;fill:#16304f}</style>']
    # centre axis
    S.append(f'<line x1="{ox-5:.1f}" y1="{oy:.1f}" x2="{ox+z_len*1000+5:.1f}" '
             f'y2="{oy:.1f}" stroke="#3a5a8c" stroke-width="0.15" '
             'stroke-dasharray="4 1 1 1"/>')
    S.append(f'<path d="{sil}" transform="translate({ox:.1f},{oy:.1f})" '
             'fill="#dce9f7" stroke="#16304f" stroke-width="0.35"/>')

    # ---- dimension chain: overall + per-section stations
    def dim(x0, x1, y, label):
        xa, ya = to_sheet(x0, y); xb, yb = to_sheet(x1, y)
        S.append(f'<line x1="{xa:.1f}" y1="{ya:.1f}" x2="{xb:.1f}" y2="{yb:.1f}" '
                 'stroke="#3a5a8c" stroke-width="0.3"/>')
        for xe in (xa, xb):
            S.append(f'<line x1="{xe:.1f}" y1="{ya-1.6:.1f}" x2="{xe:.1f}" '
                     f'y2="{ya+1.6:.1f}" stroke="#3a5a8c" stroke-width="0.3"/>')
        S.append(f'<text x="{(xa+xb)/2:.1f}" y="{ya-1.2:.1f}" font-size="3.4" '
                 f'text-anchor="middle">{label}</text>')
    dim(0.0, z_len * 1000, rmax * 1000 + 22.0, f"OAL {z_len*1000:.1f} mm")
    stations = [("HEAD", 0.0, DIMS["head_len_mm"]),
                ("GRIP", DIMS["head_len_mm"],
                 DIMS["head_len_mm"] + DIMS["grip_len_mm"]),
                ("ENGINE", DIMS["head_len_mm"] + DIMS["grip_len_mm"],
                 DIMS["head_len_mm"] + DIMS["grip_len_mm"] + DIMS["engine_bay_len_mm"]),
                ("POMMEL", DIMS["head_len_mm"] + DIMS["grip_len_mm"] + DIMS["engine_bay_len_mm"],
                 z_len * 1000)]
    for nm, a, b in stations:
        dim(a, b, rmax * 1000 + 12.0, f"{nm} {b-a:.0f}")
        if a > 0:
            xa, _ = to_sheet(a, 0.0)
            S.append(f'<line x1="{xa:.1f}" y1="{oy-rmax*1000-4:.1f}" '
                     f'x2="{xa:.1f}" y2="{oy+rmax*1000+10:.1f}" '
                     'stroke="#3a5a8c" stroke-width="0.15" stroke-dasharray="2 1"/>')
    # OD callout at the head end
    dim_y = -rmax * 1000 - 14.0
    xa0, ya0 = to_sheet(8.0, -rmax * 1000); xa1, _ = to_sheet(8.0, rmax * 1000)
    S.append(f'<line x1="{xa0:.1f}" y1="{ya0:.1f}" x2="{xa1:.1f}" '
             f'y2="{oy+rmax*1000:.1f}" stroke="#3a5a8c" stroke-width="0.3"/>')
    S.append(f'<text x="{xa0-3:.1f}" y="{oy:.1f}" font-size="3.4" '
             f'text-anchor="end">OD {2*rmax*1000:.1f} mm</text>')

    # ---- cross-section views: max-radius circle at the middle of each section
    cs_y = rmax * 1000 + 76.0
    labels = "ABCDEFGH"
    for si, (nm, a, b) in enumerate(stations):
        zmid_m = (a + b) / 2000.0
        i_mid = min(bins, int(zmid_m / z_len * bins))
        rr = r_env[i_mid] * 1000.0
        cx, cy = to_sheet(zmid_m * 1000.0, cs_y)
        S.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rr:.1f}" '
                 'fill="none" stroke="#16304f" stroke-width="0.35"/>')
        S.append(f'<line x1="{cx-rr-2:.1f}" y1="{cy:.1f}" x2="{cx+rr+2:.1f}" '
                 f'y2="{cy:.1f}" stroke="#3a5a8c" stroke-width="0.15"/>')
        S.append(f'<text x="{cx:.1f}" y="{cy-rr-3:.1f}" font-size="3.2" '
                 f'text-anchor="middle">SECTION {labels[si]}-{labels[si]}</text>')
        S.append(f'<text x="{cx:.1f}" y="{cy+rr+4:.1f}" font-size="3" '
                 f'text-anchor="middle">OD {2*rr:.1f}</text>')
        # witness label on the elevation at the section mid-plane, just under
        # the silhouette edge so it clears the station dimension chain
        wx, _ = to_sheet(zmid_m * 1000.0, 0.0)
        S.append(f'<text x="{wx:.1f}" y="{oy+rmax*1000+8:.1f}" font-size="2.6" '
                 f'text-anchor="middle">{labels[si]}-{labels[si]}</text>')

    # ---- BOM (live-measured L x OD per part)
    bom = []
    for p in parts:
        pv = [np.asarray(m.world_verts(), dtype=float) for m in p.meshes]
        pv = [a for a in pv if a.size]
        if not pv:
            continue
        V = np.vstack(pv)
        bom.append((p.name, (V[:, 2].max() - V[:, 2].min()) * 1000.0,
                    2.0 * float(np.max(np.hypot(V[:, 0], V[:, 1]))) * 1000.0))
    S.append(f'<text x="{bom_x:.1f}" y="{oy-rmax*1000:.1f}" font-size="4" '
             'font-weight="bold">BILL OF MATERIALS (L x OD, measured live)</text>')
    for i, (nm, L, D) in enumerate(bom[:28]):
        y = oy - rmax * 1000 + 6.0 + i * 4.6
        label = nm if len(nm) <= 40 else nm[:39] + "…"
        S.append(f'<text x="{bom_x:.1f}" y="{y:.1f}" font-size="3.1">'
                 f'{i+1:2d} {label}</text>')
        S.append(f'<text x="{bom_x+95:.1f}" y="{y:.1f}" font-size="3.1" '
                 f'text-anchor="end">{L:5.1f} x {D:5.1f}</text>')

    # ---- title block
    tb_y = sheet_h - 32.0
    S.append(f'<rect x="{bom_x:.1f}" y="{tb_y:.1f}" width="95" height="26" '
             'fill="none" stroke="#3a5a8c" stroke-width="0.4"/>')
    S.append(f'<line x1="{bom_x:.1f}" y1="{tb_y+8:.1f}" x2="{bom_x+95:.1f}" '
             f'y2="{tb_y+8:.1f}" stroke="#3a5a8c" stroke-width="0.3"/>')
    S.append(f'<text x="{bom_x+3:.1f}" y="{tb_y+5:.1f}" font-size="3.6" '
             'font-weight="bold">LS.py -- HILT BLUEPRINT (digital twin)</text>')
    S.append(f'<text x="{bom_x+3:.1f}" y="{tb_y+13:.1f}" font-size="3">'
             f'VIEW: side elevation  SCALE: 1:1 (mm)</text>')
    S.append(f'<text x="{bom_x+3:.1f}" y="{tb_y+18:.1f}" font-size="3">'
             f'PARTS: {len(bom)}   OAL: {z_len*1000:.1f} mm   OD: {2*rmax*1000:.1f} mm</text>')
    S.append(f'<text x="{bom_x+3:.1f}" y="{tb_y+23:.1f}" font-size="3">'
             'REV A | SHEET 1/1 | see --fabrication for build procedure</text>')
    S.append('</svg>')

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(S))
    print(f"blueprint written to {os.path.abspath(path)} "
          f"({len(bom)} parts, OAL {z_len*1000:.0f} mm, OD {2*rmax*1000:.0f} mm)")
    return path


def _svg_part_faces(part):
    """Project a part's mesh faces onto the (y,z) side-elevation plane for the
    orthographic blueprint view: z is the long axis, y is vertical (the grip
    hangs at -y). Returns (z,y) face outlines + painter depth (x)."""
    out = []
    for m in part.meshes:
        V = np.asarray(m.world_verts(), dtype=float)
        for f in m.faces:
            try:
                poly = V[np.asarray(f, dtype=int)]
            except Exception:
                continue
            if poly.shape[0] < 3:
                continue
            out.append((float(np.mean(poly[:, 0])), poly[:, 2], poly[:, 1]))
    return out


def export_blaster_blueprint_svg(path=None):
    """Second blueprint sheet: the photonic phase blaster as a true
    orthographic side elevation (face-projected -- it is NOT rotationally
    symmetric, so no envelope shortcut), with OAL/height dims, BOM and the
    honesty tags on the core."""
    path = path or os.path.join("export", "blaster_blueprint.svg")
    parts, _ = build_blaster(fired=False)
    allf = []
    for p in parts:
        for depth, zs, xs in _svg_part_faces(p):
            allf.append((depth, p.name, zs, xs))
    if not allf:
        return None
    zmin = min(float(np.min(zs)) for _, _, zs, _ in allf)
    zmax = max(float(np.max(zs)) for _, _, zs, _ in allf)
    xmin = min(float(np.min(xs)) for _, _, _, xs in allf)
    xmax = max(float(np.max(xs)) for _, _, _, xs in allf)
    L, H = (zmax - zmin) * 1000.0, (xmax - xmin) * 1000.0
    ox, oy = 30.0, 40.0
    sheet_w, sheet_h = L + 240.0, H + 150.0
    S = ['<?xml version="1.0" encoding="UTF-8"?>',
         f'<svg xmlns="http://www.w3.org/2000/svg" width="{sheet_w:.0f}mm" '
         f'height="{sheet_h:.0f}mm" viewBox="0 0 {sheet_w:.0f} {sheet_h:.0f}">',
         '<rect width="100%" height="100%" fill="#fafdff"/>',
         f'<rect x="2" y="2" width="{sheet_w-4:.0f}" height="{sheet_h-4:.0f}" '
         'fill="none" stroke="#3a5a8c" stroke-width="0.8"/>',
         '<style>text{font-family:Consolas,monospace;fill:#16304f}</style>']
    # painter order: far (+y) faces first
    for depth, nm, zs, xs in sorted(allf, key=lambda t: -t[0]):
        pts = " ".join(f"{ox + (z - zmin) * 1000.0:.2f},"
                       f"{oy + (xmax - x) * 1000.0:.2f}" for z, x in zip(zs, xs))
        S.append(f'<polygon points="{pts}" fill="#e4edf8" stroke="#16304f" '
                 'stroke-width="0.15"/>')
    # dims: OAL along the top, height on the left
    def dim_line(x0, y0, x1, y1, lx, ly, label):
        S.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" '
                 'stroke="#3a5a8c" stroke-width="0.3"/>')
        S.append(f'<text x="{lx:.1f}" y="{ly:.1f}" font-size="3.4" '
                 f'text-anchor="middle">{label}</text>')
    dim_line(ox, oy - 6, ox + L, oy - 6, ox + L / 2, oy - 8, f"OAL {L:.0f} mm")
    dim_line(ox - 6, oy, ox - 6, oy + H, ox - 10, oy + H / 2, f"HEIGHT {H:.0f} mm")
    bom_x = ox + L + 18.0
    S.append(f'<text x="{bom_x:.1f}" y="{oy:.1f}" font-size="4" '
             'font-weight="bold">PARTS (live geometry)</text>')
    for i, p in enumerate(parts):
        S.append(f'<text x="{bom_x:.1f}" y="{oy+6+i*4.6:.1f}" font-size="3.1">'
                 f'{i+1:2d} {p.name[:42]}</text>')
    tb_y = sheet_h - 30.0
    S.append(f'<rect x="{bom_x:.1f}" y="{tb_y:.1f}" width="95" height="24" '
             'fill="none" stroke="#3a5a8c" stroke-width="0.4"/>')
    S.append(f'<text x="{bom_x+3:.1f}" y="{tb_y+6:.1f}" font-size="3.6" '
             'font-weight="bold">LS.py -- BLASTER BLUEPRINT (digital twin)</text>')
    S.append(f'<text x="{bom_x+3:.1f}" y="{tb_y+12:.1f}" font-size="3">'
             f'VIEW: side elevation  SCALE: 1:1 (mm)  PARTS: {len(parts)}</text>')
    S.append(f'<text x="{bom_x+3:.1f}" y="{tb_y+17:.1f}" font-size="3">'
             'CORE: ASSUMED/WALL -- mechanical shell is ENGINEERING MODEL</text>')
    S.append(f'<text x="{bom_x+3:.1f}" y="{tb_y+21:.1f}" font-size="3">'
             'REV A | SHEET 2/3 | see --fabrication section 10</text>')
    S.append('</svg>')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(S))
    print(f"blueprint written to {os.path.abspath(path)} "
          f"({len(parts)} parts, OAL {L:.0f} mm, H {H:.0f} mm)")
    return path


def export_glove_blueprint_svg(path=None):
    """Third sheet: the thermal glove as a fabrication drawing -- the 4-ply
    layup cross-section at true thickness scale, pattern-piece list and the
    assembly sequence from glove_fabrication_report()."""
    path = path or os.path.join("export", "glove_blueprint.svg")
    fab = glove_fabrication_report()
    plies = fab["plies"]
    sheet_w, sheet_h = 420.0, 200.0
    ox, oy = 40.0, 60.0
    S = ['<?xml version="1.0" encoding="UTF-8"?>',
         f'<svg xmlns="http://www.w3.org/2000/svg" width="{sheet_w:.0f}mm" '
         f'height="{sheet_h:.0f}mm" viewBox="0 0 {sheet_w:.0f} {sheet_h:.0f}">',
         '<rect width="100%" height="100%" fill="#fafdff"/>',
         f'<rect x="2" y="2" width="{sheet_w-4:.0f}" height="{sheet_h-4:.0f}" '
         'fill="none" stroke="#3a5a8c" stroke-width="0.8"/>',
         '<style>text{font-family:Consolas,monospace;fill:#16304f}</style>',
         f'<text x="{ox:.1f}" y="30" font-size="5" font-weight="bold">'
         'LS.py -- THERMAL GLOVE BLUEPRINT (sheet 3/3)</text>',
         f'<text x="{ox:.1f}" y="38" font-size="3.2">4-ply layup, section at '
         'true thickness scale (x20 exaggerated horizontally for the stack)</text>']
    # ply stack cross-section: vertical bars, thickness at true mm scale (x20)
    z0 = oy
    for i, ply in enumerate(plies):
        h = ply["t_mm"] * 20.0
        shade = 200 + (i % 2) * 20
        S.append(f'<rect x="{ox:.1f}" y="{z0:.1f}" width="60" height="{h:.1f}" '
                 f'fill="rgb({shade},{shade+10},{shade+30})" stroke="#16304f" '
                 'stroke-width="0.3"/>')
        S.append(f'<text x="{ox+64:.1f}" y="{z0+h/2+1.2:.1f}" font-size="3.2">'
                 f'{ply["name"]} -- {ply["t_mm"]:.2f} mm, {ply["gsm"]:.0f} g/m2, '
                 f'k={ply["k"]:.3f}</text>')
        z0 += h
    S.append(f'<text x="{ox:.1f}" y="{z0+6:.1f}" font-size="3.2">'
             f'total stack {sum(p["t_mm"] for p in plies):.2f} mm | '
             f'worn {fab["worn_mass_g"]:.1f} g | fabricated {fab["fab_mass_g"]:.1f} g</text>')
    # pattern + assembly notes on the right
    nx = 250.0
    S.append(f'<text x="{nx:.1f}" y="{oy-8:.1f}" font-size="3.6" '
             'font-weight="bold">PATTERN + ASSEMBLY</text>')
    y = oy
    for i, s in enumerate(fab["steps"]):
        # wrap steps at ~66 chars
        words, line, first = s.split(), "", True
        for w in words:
            if len(line) + len(w) + 1 > 66 and line:
                S.append(f'<text x="{nx:.1f}" y="{y:.1f}" font-size="2.9">{line}</text>')
                y += 3.8; line = ""
            line += (" " if line else "") + w
        if line:
            S.append(f'<text x="{nx:.1f}" y="{y:.1f}" font-size="2.9">{line}</text>')
            y += 5.2
    S.append('</svg>')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(S))
    print(f"blueprint written to {os.path.abspath(path)} "
          f"({len(plies)} plies, {sum(p['t_mm'] for p in plies):.2f} mm stack)")
    return path


REGRESSION_BASELINE = os.path.join("export", "regression_baseline.json")


def _flatten_metrics(obj, prefix, out):
    """Walk a report dict/list tree and collect every scalar leaf as
    'path.to.leaf' -> value. Numpy scalars are coerced; non-scalar leaves
    (ndarrays, callables) are skipped so the snapshot stays JSON-clean."""
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten_metrics(v, f"{prefix}{k}.", out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _flatten_metrics(v, f"{prefix}{i}.", out)
    elif isinstance(obj, (bool, int, float, str)) or obj is None:
        out[prefix[:-1]] = obj


def regression_snapshot():
    """Flatten every major report plus the PHYS/DIMS input constants into one
    deterministic metric dict -- the golden-regression snapshot. All sampled
    optimizers run seeded, so two consecutive snapshots are identical unless
    a constant, formula or code path actually changed."""
    snap = {}
    _flatten_metrics(dict(PHYS), "phys.", snap)
    _flatten_metrics(dict(DIMS), "dims.", snap)
    reports = {
        "feasibility": full_feasibility_report,
        "system": full_system_report,
        "opt_system": optimize_system,
        "opt_binding": optimize_binding_chain,
        "opt_blade": optimize_blade_column,
        "blaster": blaster_report,
        "blaster_durability": blaster_durability_report,
        "opt_blaster": optimize_blaster,
        "hilt_mass": hilt_mass_budget,
        "hilt_packaging": hilt_packaging_report,
        "hilt_hybrid": hilt_hybrid_stack_report,
        "glove": gauntlet_thermal_report,
        "glove_fab": glove_fabrication_report,
        "fabrication": hilt_fabrication_report,
        "fuel_regen": fuel_regeneration_report,
        "service": service_lifetime_report,
        "cut_mild_steel": lambda: cutting_report("mild steel", thickness_mm=20.0),
        "cut_diamond": lambda: cutting_report("diamond", thickness_mm=20.0),
    }
    for name, fn in reports.items():
        _flatten_metrics(fn(), f"{name}.", snap)
    parts, z_len, blade_r = build_hilt()
    nv = sum(len(m.verts) for p in parts for m in p.meshes)
    nf = sum(len(m.faces) for p in parts for m in p.meshes)
    _flatten_metrics(dict(n_parts=len(parts), n_verts=nv, n_faces=nf,
                          hilt_len_m=z_len, blade_base_r_m=blade_r),
                     "geometry.", snap)
    return snap


def run_regression(check=False):
    """--regression writes the golden snapshot to export/regression_baseline.json;
    --regression-check rebuilds the snapshot and diffs it against the baseline,
    reporting every NEW / CHANGED / REMOVED metric. Floats compare with a
    small relative tolerance (cross-platform last-ulp noise); strings and
    booleans compare exactly. Exit code is 0 when nothing drifted."""
    import json
    snap = regression_snapshot()
    if not check:
        os.makedirs("export", exist_ok=True)
        with open(REGRESSION_BASELINE, "w", encoding="utf-8") as fh:
            json.dump(snap, fh, indent=1, sort_keys=True)
        print(f"wrote {len(snap)} metrics to {REGRESSION_BASELINE}")
        return True
    if not os.path.exists(REGRESSION_BASELINE):
        print(f"no baseline at {REGRESSION_BASELINE} -- run: python LS.py --regression")
        return False
    with open(REGRESSION_BASELINE, encoding="utf-8") as fh:
        base = json.load(fh)
    drift, added, removed = [], sorted(set(snap) - set(base)), sorted(set(base) - set(snap))
    for k in sorted(set(snap) & set(base)):
        a, b = base[k], snap[k]
        if isinstance(a, (int, float)) and not isinstance(a, bool) and \
           isinstance(b, (int, float)) and not isinstance(b, bool):
            if math.isnan(a) and math.isnan(b):
                continue
            if a == b or (math.isfinite(a) and math.isfinite(b)
                          and abs(a - b) <= 1e-6 * max(1.0, abs(a))):
                continue
        elif a == b:
            continue
        drift.append((k, a, b))
    print(f"regression: {len(snap)} metrics vs {len(base)} baseline")
    for k in added[:10]:
        print(f"  + NEW     {k}")
    for k in removed[:10]:
        print(f"  - REMOVED {k}")
    for k, a, b in drift[:30]:
        sa = f"{a:.6g}" if isinstance(a, float) else repr(a)
        sb = f"{b:.6g}" if isinstance(b, float) else repr(b)
        print(f"  ~ CHANGED {k}: {sa} -> {sb}")
    if len(drift) > 30:
        print(f"  ... and {len(drift) - 30} more changed metrics")
    ok = not drift and not removed
    print("REGRESSION PASS -- snapshot matches baseline" if ok
          else f"REGRESSION DRIFT -- {len(drift)} changed, {len(removed)} removed, "
               f"{len(added)} new; if intentional, re-baseline with --regression")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Lightsaber Engineering Digital Twin")
    parser.add_argument("--selftest", action="store_true", help="headless build+physics+render sanity check")
    parser.add_argument("--stress", action="store_true",
                        help="deterministic many-thousand-case physics invariant/property sweep")
    parser.add_argument("--stress-iters", type=int, default=3000, metavar="N",
                        help="sampled cases for --stress (default 3000)")
    parser.add_argument("--feasibility", action="store_true", help="print the full honest physics report")
    parser.add_argument("--cut", nargs="?", const="", metavar="TEMP_K",
                        help="print the material cut-test table (optional plasma temperature in K)")
    parser.add_argument("--audit", action="store_true",
                        help="clause-by-clause traceability: every element of the brief -> the "
                             "function that computes it -> its value")
    parser.add_argument("--buffer", action="store_true",
                        help="PhC buffer -> stop -> bind -> piston: the exact shape that stops light "
                             "and how more light pushes it out")
    parser.add_argument("--engineer", action="store_true",
                        help="failure -> engineering-workaround scorecard for a REAL (magnetic plasma-arc) saber")
    parser.add_argument("--blaster", action="store_true",
                        help="p-B11 photon-bolt pistol (Projectgoal2.md): real energy budget + damage + honest walls")
    parser.add_argument("--system", action="store_true",
                        help="complete 'solve every barrier' lightsaber: workarounds + honesty tags + optimisation")
    parser.add_argument("--hilt", action="store_true",
                        help="hybrid-material hilt report: live mass budget, insulation stacks, "
                             "heat-director cone, fabric glove ratings")
    parser.add_argument("--lifetime", action="store_true",
                        help="fuel regeneration + service-life report: the closed reactant loop, "
                             "regen duty cycle, and the wear-based service interval")
    parser.add_argument("--glove", action="store_true",
                        help="thermal glove as a separate manufactured item: ply specs, pattern, "
                             "seams, and the real NFPA-1971-style assembly sequence")
    parser.add_argument("--fabrication", action="store_true",
                        help="full hilt fabrication report: every component's material spec, "
                             "dimensions, tolerances and assembly procedure, with the "
                             "buildable/frontier boundary printed where it actually lives")
    parser.add_argument("--hilt-classes", action="store_true", dest="hilt_classes",
                        help="13-class weight ladder (0.4..2.8 lb in 0.2 lb steps): the best "
                             "functioning build under each cap, re-verified live")
    parser.add_argument("--hilt-class", type=int, metavar="N", dest="hilt_class",
                        help="open the interactive viewer with weight class N (1..13) "
                             "modeled as the hilt -- scaled miniatures where the spec says so")
    parser.add_argument("--report", action="store_true", help="legacy matplotlib charts (aspirational solid-beam)")
    parser.add_argument("--export-obj", action="store_true", help="write OBJ files to ./export/ and exit")
    parser.add_argument("--export-blueprint", action="store_true", dest="export_blueprint",
                        help="write a dimensioned SVG engineering blueprint of the hilt "
                             "(silhouette + dimension chains + BOM + title block) to ./export/")
    parser.add_argument("--regression", action="store_true",
                        help="write the golden metric snapshot to export/regression_baseline.json")
    parser.add_argument("--regression-check", action="store_true", dest="regression_check",
                        help="diff the live metric snapshot against the committed baseline "
                             "(exit 1 on drift; re-baseline with --regression if intentional)")
    args = parser.parse_args()

    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.stress:
        if args.stress_iters < 1:
            parser.error("--stress-iters must be at least 1")
        sys.exit(0 if stress_test(args.stress_iters) else 1)
    if args.feasibility:
        print_feasibility()
        return
    if args.cut is not None:
        try:
            temp = float(args.cut) if args.cut else None
        except ValueError:
            parser.error(f"--cut expects a plasma temperature in K, got {args.cut!r}")
        if temp is not None and temp <= 0:
            parser.error(f"--cut temperature must be above 0 K, got {temp:g}")
        print_cut_test(temp_k=temp)
        return
    if args.audit:
        print_audit()
        return
    if args.buffer:
        print_buffer()
        return
    if args.engineer:
        print_engineering()
        return
    if args.blaster:
        print_blaster()
        return
    if args.system:
        print_system()
        return
    if args.hilt:
        print_hilt()
        return
    if args.hilt_classes:
        print_hilt_classes()
        return
    if args.glove:
        print_glove_fabrication()
        return
    if args.fabrication:
        print_fabrication()
        return
    if args.lifetime:
        print_lifetime()
        return
    if args.report:
        legacy_report()
        return
    if args.export_obj:
        hilt_parts, _, _ = build_hilt()
        engine_parts, _ = build_engine_showcase()
        showcase_parts, _ = build_microcavity_showcase()
        buffer_parts, _ = build_buffer_showcase()
        export_obj_all(hilt_parts, engine_parts, showcase_parts, buffer_parts)
        export_hilt_class_objs()
        return
    if args.export_blueprint:
        export_blueprint_svg()
        export_blaster_blueprint_svg()
        export_glove_blueprint_svg()
        return
    if args.regression:
        sys.exit(0 if run_regression(check=False) else 1)
    if args.regression_check:
        sys.exit(0 if run_regression(check=True) else 1)

    if pygame is None:
        print("pygame is required for the interactive viewer. Install with:")
        print("  python3 -m pip install pygame numpy")
        sys.exit(1)
    _hspec = None
    if args.hilt_class is not None:
        if not 1 <= args.hilt_class <= len(HILT_CLASSES):
            print(f"--hilt-class must be 1..{len(HILT_CLASSES)}")
            sys.exit(1)
        _entry = HILT_CLASSES[args.hilt_class - 1]
        _hspec = class_geometry_spec(_entry)
        print(f"viewing class {args.hilt_class} '{_entry['style']}' hilt "
              f"(visual scale {_hspec.get('scale', 1.0) if _hspec else 1.0}x; "
              "ladder audit governs feasibility)")
    App(hilt_spec=_hspec).run()


if __name__ == "__main__":
    main()
