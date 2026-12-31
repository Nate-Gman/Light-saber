# LS.py — Overview, Architecture & Physics

This document explains how `LS.py` is built and the real science behind every
number it computes. For how to run it, see [`README.md`](README.md).

---

## 1. Design philosophy: honest engineering, not a movie prop

`LS.py` is a **digital twin** in the engineering sense — a to-scale, physically
grounded model of a real device — applied to a fictional one. Its guiding rule:

> Every dimension is real (SI units). Every number on screen is *computed* from a
> real equation, never hard-coded. Every result is followed to its honest
> conclusion, **including the conclusions that prove a subsystem cannot work.**

The original brief ([`Projectgoal.md`](Projectgoal.md)) asked for a working
lightsaber. Rather than pretend, the twin separates the request into what real
physics **can** build (a diode-laser / photonic-crystal / plasma-channel cutting
tool with an internal chemical photon engine) and what it **cannot** (an
indefinitely rigid, swingable "solid-light" blade) — and it *quantifies the gap*
rather than assuming it away.

The architecture follows the two reference programs in `ReferenceCode/`
(`Main.py`, `GmansRunV1.17.py`): a single self-contained file with a `DIMS`/`PHYS`
spec at the top, a pure-Python software renderer, and a live physics engine.

---

## 2. File structure

`LS.py` is one file, organised into labelled sections:

| Section | Contents |
|---|---|
| **1 — Engineering spec** | `DIMS` (all geometry, mm) and `PHYS` (all material/physical constants). The single source of truth. |
| **1b — Materials** | `MATERIALS`: 9 real materials with looked-up thermophysical properties for the cut test. |
| **2 — Colours & theme** | Palette, plus `blackbody_rgb()` (real blackbody colour vs temperature). |
| **3 — Mini 3D engine** | Software renderer: `Mesh`, `Part`, primitive builders (`_solid_cylinder`, `_annulus`, `_box`, `_sphere`, `_torus`, `_helix_tube`, `_half_annulus`…), NumPy-vectorised painter's-algorithm rasteriser with manifold-aware backface culling and flat shading (§8). |
| **4 — Physics** | Optics, thermal, plasma, engine, and feasibility functions. |
| **4b — Photon-binding physics** | The "solid light" analysis (see §4). |
| **4b-1 — Buffer → stop → bind → piston** | The *exact shape* of the buffering photonic crystal and how it holds light stationary — `photon_buffer_report()` (see §4a). |
| **4b-2 — Driving the velocity to zero** | EIT delay-bandwidth product, minimum group velocity, control-extinction residual, drift invariant, zero-point floor — `zero_velocity_report()` (see §4b). |
| **4b-3 — Beam stabilization + closing the exit gap** | Self-focusing critical power vs. diffraction; seeding the blade channel — `beam_stabilization_report()` (see §4c). |
| **4b-4 — Hold *and* cut** | Time-multiplexing (works, 50× slowing cost) vs. concentric cold-core/hot-sheath (fails, 0.68 µs mixing) — `duty_cycle_blade_report()`. |
| **4b-5 — Requirement audit** | Clause-by-clause traceability — `requirement_audit()` / `--audit` (17/17 met). |
| **4c — Material-cutting physics** | The ablation energy-balance model (see §5). |
| **4d — Engineering around the walls** | Ampère clash, Z-pinch/Bennett confinement, arc power, `engineered_saber_report()` (see §6). |
| **4e — Photon-bolt pistol** | p-B11 fusion energy budget, focal fluence, diffraction, honest walls, `blaster_report()` (see §6b). |
| **4e-6 — Blaster durability** | The hilt-grade insulation sleeve, stack-effect chimney, duty limit, wear budgets, magazine — `blaster_durability_report()` (see §6d). |
| **4f — Solve every barrier** | Alfvén speed, MHD growth rate, stabilisation margin, chemical-primary runtime, residual flux, `full_system_report()`, `optimize_system()` (see §6c). |
| **Hybrid-hilt block** | The real hilt engineering: `HILT_HYBRID_SPEC` insulation stacks (Insulatrix/RTP2.0/CeramicCement databases), `hilt_grip_heat_split`, `hilt_bay_heat_split`, `hilt_bending_check`, `hilt_mass_budget`, `heat_cone_report()` (Monte-Carlo ray-march + stack-effect chimney), `service_lifetime_report`, `glove_fabrication_report`, `fuel_regeneration_report`, `hilt_class_eval`, `hilt_class_ladder`, `HILT_CLASSES` (see §3b). |
| **5 — Geometry** | `build_hilt(spec)` (flagship + all 13 scaled classes), `build_engine_parts()`, `build_buffer_showcase()`, `build_binding_showcase()`, `build_cut_test()`, `build_microcavity_showcase()`, `build_blade_mesh()`, `build_blaster()`. Plus `_parts_z_bounds()` measured-extent helper used for honest labels and camera framing. |
| **6 — Renderer** | `Renderer`: orbit/pan/zoom camera, section cut, exploded view, hover-pick, part labels, `project()` overlay helper, fast preview mode. |
| **7 — Application** | `App`: pygame event loop, 7 scenes × 14 hilt models, fully mouse-operable control panel (buttons + sliders + cyclers), live memoised HUD panels, scene-aware math overlay, blueprint overlay, model navigation, cut-test live sim, thermal watchdog. |
| **8 — Selftest / reports / main** | `selftest()` (**216 checks**), `stress_test()` (invariant sweep + report-level checks incl. fabrication/BOM/SVG/regression), all `print_*` console reports, `export_obj_all()`, `export_hilt_class_objs()`, `export_blueprint_svg()` + `export_blaster_blueprint_svg()` + `export_glove_blueprint_svg()` (3-sheet SVG drawing set), `regression_snapshot()` / `run_regression()` (golden metric diff), `main()` with the CLI. |

The `DIMS`/`PHYS`/`MATERIALS` dicts at the top are the only place numbers are
authored; everything downstream is derived, so changing a spec value updates the
geometry, the physics, and the on-screen readouts consistently.

---

## 3. The device (what is buildable)

Built to scale in the hilt and inspectable in the viewer — the flagship spans
**~440 mm** front-to-back (390 mm body plus the forward heat-director cone and
emitter hardware; the measured z-span is what the labels report):

- **Emitter head** — collimating lens (f = 5 mm), the ~80 µm WS₂/CsPbBr₃
  **photonic-crystal microcavity** (shown at true scale in the hilt and at 2000×
  in the showcase scene), the 800 nm AlGaAs diode laser, TEC, and a radial
  heatsink.
- **Coned heat director** — a flared cone shroud at the top of the hilt that
  routes the hot exhaust plume **up and away from the hand** (forward, not
  back toward the grip). `heat_cone_report()` validates it two ways: a
  Monte-Carlo ray-march of plume rays off the cone (deflection fraction toward
  the forward hemisphere) and a real **stack-effect chimney draft** through it —
  buoyancy-driven flow velocity ∝ sqrt(2·g·H·ΔT/T) — which also cools the
  sleeve. It is the same rejection mechanism the blaster's shroud uses.
- **Thermal-isolation stack** — HfC/ZrC crucible around the hot zone, a graphene
  spreader, primary + outer aerogel, a 30-layer MLI radiation barrier, the
  Ti-HfC shell, and ceramic/silicone grip pads. The materials come from the
  project's three databases — **Insulatrix.py** (aerogels, MLI, ceramic
  fibres), **RTP2.0.py** (refractory/thermal-protection), and
  **CeramicCement.py** (shell candidates) — and the *optimum* multi-ply
  hybrid was found by sweeping ~29 000 candidate stacks in
  `hilt_hybrid_sim.py`. Modelled with real conduction
  (`multilayer_conduction_drop_k`) and the real N-shield MLI radiation formula
  (`mli_effective_emissivity`) — which the tool itself shows is negligible at
  grip temperatures and dominant only in the hot engine bay.
- **Heat-resistant safety-glove gauntlet** — a **5 mm** insulated glove shell
  over the grip (3 mm on the blaster), with a flared cuff and a Peltier
  micro-cooler band, holding the hand at **27 °C** while the engine bay runs
  hot. The gauntlet extends 3 mm ahead of the grip and 2 mm past the pommel for
  full coverage — and it has its own independent engineering model
  (`glove_fabrication_report()`, `--glove`): 4 material plies at mill spec with
  the cut allowance, trim, and fabrication steps all computed, not just
  asserted.
- **Internal chemical photon engine** — a combustion-heated blackbody emitter
  pumps a folded high-finesse slow-light delay-line cavity, cavity-dumped
  through a fast photonic-crystal shutter (the same mechanism as a Q-switched
  laser). Includes reactant cartridges, heat pipes, and a hilt-mounted radiator.
  The chemical primary carries ~31 MJ/kg (~8.6 kWh/kg), and the device is
  thermally limited to ~1.8 s full-power bursts.
- **Plasma channel (blade)** — a ~7500 K ionized-air column, coloured by its
  real blackbody spectrum, formed on ignition.

### 3b. The 13-class weight ladder — miniaturisation done honestly

The brief's "3 lb" is a **ceiling, not a target** — lighter is better. So the
program doesn't ship one hilt: it solves **13 weight classes** (0.4 lb → 2.8 lb
in 0.2 lb steps, under the 3.0 lb cap) plus the flagship — **14 true-scale
models**, all built by `build_hilt(spec)` and verified live by
`hilt_class_eval` through `hilt_mass_budget`.

- **Classes 1–5 are real miniaturised engines** (`mode = MINI ENGINE`, scale
  0.42×–0.94×), not gutted props. The whole hilt scales uniformly —
  `verts`, pivots, explode offsets, `z_end`, blade radius all `×s`, verified
  `z_end(class)/z_end(flagship) = s` exactly. Then the *physics is re-priced*:
  volumes scale ~s³, surface items ~s², and wall/insulation gauges are floored
  at their physical minima, so a 0.42× Wisp is a re-derived engineering build
  with an honest (small, positive) burn time — not a fantasy scaling.
- **Classes 6–13 are full-scale** (1.0×), trading cap budget for hardware —
  buffer packs, extra cartridges, the fusion reactor, gauntlet, cone.
- **Hardware flags gate real geometry.** `spec["cone"]`, `spec["gauntlet"]`,
  `spec["fusion_reactor"]`, etc. genuinely add/remove parts — a glove-less
  class has no gauntlet in its mesh (and `glove.obj` falls back to the flagship
  gauntlet on export, so the glove always exists as an independent model).
- **Every feasible class is re-verified**: inside its cap and the ceiling,
  bare-hand grip skin under ISO-13732, ≥3× bending margin, no bay layer over
  its service temperature — all asserted in `--selftest` and listed by
  `--hilt-classes`.

**Scale fidelity is measured, not assumed.** `_parts_z_bounds()` measures the
true vertex extents of every built model; labels report that span (440 mm
incl. cone, ~170 mm for Wisp), each scaled part's spec appends its *true
measured envelope* (a 0.42× aperture reads "8.4 mm", not the flagship's
"20 mm"), and the camera/blade-standoff track the class scale. Zoomed showcase
scenes print their zoom factor on screen (2000×, 20 000×, 4×) — enlargement is
documented, never smuggled.

---

## 4a. Buffer → stop → bind → piston — the exact shape (Section 4b-1)

The brief specifies a mechanism, not just an outcome: a photonic crystal whose
**shape** buffers light and directs it into a binding effect that **holds it at
a slowed speed, stationary, after stopping at the end of the crystal**, where it
is **pushed out only by more light** because the binding will not let it run
off. Section 4b-1 implements that chain stage by stage. `phc_taper_profile()`
generates both the drawn geometry (scene 3) and the reported numbers, so the
shape on screen and the physics in the HUD are the same object.

**The shape.** A W1 line-defect waveguide — one row omitted from a triangular
air-hole lattice in a 180 nm slab. Band structure lives in the normalised
frequency `u = a/λ`, so the band edge sits at `a_stop = u_edge·λ₀ = 216.0 nm`,
and the detuning below the *local* edge is `δ(z) = u_edge·λ₀/a(z) − 1`. Near a
quadratic band edge `v_g ∝ √(ω_edge − ω)`, hence `n_g = coeff/√δ`. **Chirping**
`a(z)` therefore decelerates the light continuously:

```
a:  214.923 nm  →  215.999 nm     (1.076 nm total chirp)
    over 120.4 µm = 557 periods   →  1.93 pm per period
    n_g: 5 → 167     v_g → 0.60 % of c     packet compressed 33×
```

The full on-chip buffer (coupler 2.5 µm + uniform 3 µm + taper 120.4 µm +
mirror 4 µm + EIT store 60 µm + EO gate 2 µm) totals **~192 µm** — a compact
35 % shorter than the first layout, without losing the 19.5 dB mirror
reflectivity or the 167 group-index taper.

**The length is derived, not chosen.** Two real limits pull opposite ways:
adiabatic following needs a gentle chirp (`n_g ∝ √L`), while disorder
backscattering grows as `n_g²` (Hughes *et al.*, PRL 94, 033903) and needs a
short one (`n_g ∝ 1/√L`). `optimize_phc_taper()` bisects for the crossing:
**L = 120.4 µm, n_g = 167.4**, with the two limits agreeing to <0.1 % and the
taper spending exactly its 3 dB budget.

**The wall.** Where `δ = 0` the guided mode ends and the lattice beyond is pure
band gap — a mirror. Its barrier `ΔE = ħω₀(gap/midgap)/2 = 0.155 eV` is **52×**
the interaction energy `μ` the column can accumulate, so the packet is
**contained**: it cannot run off forward. This is the literal computed form of
"the binding will not let it run off".

**The hold.** An EIT-doped core straddling the stop line finishes the job. The
dark-state polariton has `v_g = c·cos²θ`; with the control field on this is
**1.26 m/s** (real: 17 m/s in a Na BEC, Hau 1999), and ramping it off rotates
`θ → 90°` so the excitation becomes a **pure atomic spin wave** — `v_g` exactly
zero, with no propagating photon component that *could* leave. Real: light
stopped and retrieved after **60 s** in Pr:Y₂SiO₅ (Heinze, PRL 111, 033601).

**How solid.** The held density is the lower of two ceilings — one excitation per
dopant ion (4.7×10²⁴ m⁻³) or spill over the band-edge wall when `g·n = ΔE`
(2.58×10²³ m⁻³). The barrier governs, and **2.58×10²³ m⁻³ lands inside this
project's 10²⁰–10²⁵ m⁻³ "solid light" band**, giving a photon-gas pressure of
**21.4 kPa = 214 % "solid"** — comparable to the Z-pinch blade's ~10 kPa.

**The piston.** The column has `v_g = 0` and does not move on its own. Photon
number is conserved, so every photon arriving behind it displaces the boundary:

```
v_front = Φ_in / (n_packed · A)
```

**2.71 nW** makes the front creep at **1 m/s**; cut the supply and it stops dead.
The speed is set by the pump, not by *c* — the described mechanism, as one
conservation law.

**Three honest results fall out of the same math:**

| Finding | Number |
|---|---|
| The crystal **alone** cannot reach `v_g = 0` — disorder ∝ `n_g²` caps it | `n_g ≈ 167` (0.6 % c), which is *why* the EIT dark state is load-bearing |
| One channel **saturates** (`v_front ≤ c` bounds the pump) | 814 mW → the 10 W design must split across ≥ 12 parallel buffers |
| **Nothing survives the exit** — in the blade plasma the group index is ~1 | `n_g − 1 = 2.9×10⁻⁶` → emitted light leaves at 99.9997 % of *c* |

Plus the scale check: the store holds 1.09×10⁶ photons ≈ **0.27 pJ** in a mode
area **1.7×10¹⁰×** smaller than the blade cross-section. The chain is real and it
works — *on a chip*. It is not a metre of free-standing solid light, which is why
the blade itself uses the magnetic plasma-arc route (§6).

Run `python3 LS.py --buffer`, or scene 3 + **M**.

---

## 4b. Driving the velocity to zero (Section 4b-2)

Section 4b-1 gets light to metres per second and then *asserts* that switching
the control field off makes `v_g = 0`. That assertion is where the honesty ran
out, so this section derives it instead. Press **Z**, or run `--buffer`.

**The ladder:** `c` → `1.791×10⁶ m/s` (chirped taper) → `7.881×10⁵` (same taper,
best-reported fabrication) → `1.257 m/s` (EIT, nominal) → `3.312×10⁻⁷` (EIT at
its limit, 60 s hold) → `9.199×10⁻¹⁰ m/s` = 0.92 nm/s (6 h hold) →
**`9.199×10⁻²⁰ m/s` stored** — 27.5 orders of magnitude below *c*.

**Three limits decide it:**

1. **The crystal cannot approach zero.** The taper optimum scales as
   `(budget/loss)^(1/4)`; an 8× loss improvement plus a 3.3× looser budget buy
   only 2.27×. Band-edge slow light saturates in the hundreds of `n_g`, which is
   why the EIT stage is load-bearing.
2. **Slow light is capped by the delay–bandwidth product.** `Δω = Ω²/(Γ√OD)`
   narrows exactly as fast as `τ = OD·Γ/Ω²` grows, so `τ·Δω = √OD` with the
   control field cancelling out. Hence `v_min = L·Δω_signal/√OD`: the only way
   slower is a longer pulse, i.e. a longer-lived memory. **Slowness is bought
   with coherence time, not laser power.** At the 6 h ceiling the control field
   is a mere 86 Hz Rabi frequency and the packet compresses to `L/√OD` = 3.16 µm.
3. **Stopped light is zero only for an exactly-zero control field.** Since
   `v_g ∝ Ω_c² ∝ intensity`, a 100 dB switch divides it by 10¹⁰. "Stationary" is
   a component spec, not an assertion.

**The answer:** the column drifts **1.99 fm** over a full six-hour hold.

**The invariant:** `drift = 2πL/(√OD·extinction)` — the hold time cancels,
because crawling slower needs a proportionally longer pulse. Six hours costs the
same drift as one second; to be more stationary, shorten the store, deepen the
medium, or improve the switch. Duration is free. (Asserted in `--selftest`.)

**The floor:** host ions' zero-point spread is `u = √(ħ/2mω_D) = 2.61 pm`, and
the residual drift is 1314× smaller. Below that, "more stationary" is not a
physical statement — so this is as close to zero as the question can be taken.

---

## 4c. Beam stabilization, and closing the exit gap (Section 4b-3)

**Stabilization.** A 100 µm column has a Rayleigh range of 39 mm and spreads 20×
over a 0.8 m blade — unbound, there is no beam. Above
`P_cr = 3.77λ²/(8πn₀n₂)` nonlinear self-focusing cancels diffraction and the
beam self-traps. In the engineered medium `P_cr = 0.686 mW` (the 10 W pump is
14 583× over → self-trapped); in air the same formula gives **3.20 GW**, which is
the *measured* femtosecond-filamentation threshold — so it is calibrated against
experiment. Air filaments run at 1.23× critical and self-guide for hundreds of
metres, so a free-standing self-stabilized light column is demonstrated physics.

**The exit gap.** It only exists because the blade is air. Seeding the open
column with alkali vapour at just **4.09×10¹⁴ m⁻³** (250× *thinner* than a heated
cell) gives OD = 100 over 0.8 m, and a 1 s signal then crosses it at **0.50 m/s**
(n_g = 5.96×10⁸) against the bare plasma's 1 + 2.87×10⁻⁶. **The gap closes by
14.3 orders of magnitude.**

**The residual is thermal.** The EIT window is 20 kHz; Doppler broadening is
576 MHz at 400 K (28 776×, recoverable with Doppler-free geometry) but 2492 MHz
at 7500 K (124 602×, not recoverable). There is no atomic coherence in a cutting
plasma. The irreducible residual is therefore not a missing mechanism but a
temperature — but only *at a single instant*.

**Section 4b-4** tests both escapes. **Time**: pulse the plasma above flicker
fusion (50 Hz). The cost is the delay-bandwidth limit, not the pulsing — a 20 ms
cycle caps the pulse at 20 ms, so v_g goes 0.503 → 25.1 m/s (a 50× penalty, still
1.19×10⁷ below *c*). The hot phase blows the column apart (29 m/cycle), so it must
be re-seeded — at **6.0 µg/hour**, which is negligible. **Route A works.**
**Space**: a cold core in a hot sheath fails, and not from radiation (a dilute
vapour is optically thin off-resonance) but from convective mixing, which closes a
1 mm gap in **0.68 µs**. So hold-*and*-cut is a **duty cycle**, not an
impossibility — priced at 50× slowing and 6 µg/hr of vapour.

**Section 4b-5 / `--audit`** then walks the brief clause by clause, naming for
each the mechanism, the computing function, and its value: **14/14 met, 0 gaps.**

---

## 4. Photon binding — "can slowed light become a solid?" (Section 4b)

This is the heart of the tool and the most-requested detail. Photons are
massless and non-interacting in vacuum; to bind them into a mass with stiffness
you need, **in sequence**, a mass, an interaction, a low enough temperature, and
crystalline order. `LS.py` computes each step with real physics:

1. **Mass from slow light** — `m = (E_photon/c²)·n_g`. A group index n_g = 50
   (real photonic-crystal / EIT slow light) gives an effective photon mass of
   1.38×10⁻³⁴ kg. Slowing the light literally makes it heavier.

2. **Interaction via a medium** — photons ignore each other in vacuum. The
   **Rydberg-EIT blockade** (`rydberg_blockade_radius_m`) is the strongest real
   photon-photon force — it produced actual bound photon pairs in the lab
   (Firstenberg et al., *Nature* 2013); the model reproduces the ~13 µm blockade
   radius. Alternatively a Kerr χ³ medium. The interaction sets a chemical
   potential (blueshift) µ ~ 3 meV.

3. **The "hold" (compressive stiffness)** — the interacting photon fluid has a
   speed of sound `c_s = √(µ/m)`, a healing length `ξ = ℏ/√(2mµ)`, and a **bulk
   modulus `B = µ·n`**. Result: **B ≈ 2.4 Pa — softer than air, ~10¹¹× softer
   than steel.** A 10 % squeeze pushes back with just 0.17 mN across the whole
   blade face.

4. **Holding resistance (superfluid dynamics)** — this is the physics of *how it
   responds to being pushed*:
   - **Landau critical velocity** `v_c = c_s ≈ 1865 km/s`. Any object slower
     than v_c sheds no excitations and passes through **frictionlessly** — a
     superfluid cannot grip a slow (25 m/s) sword swing.
   - **Deborah number** `De = τ_heal/τ_strike ≈ 10⁻¹¹ ≪ 1`. The fluid's healing
     time is sub-picosecond, so on any strike timescale it behaves as a
     **liquid** — it parts around the blade instead of stopping it. It cannot hit
     or be hit.

5. **Static shear (the parry)** — resisting a sideways block needs a shear
   modulus. A superfluid's static shear modulus is **exactly zero**. Only a
   **supersolid** (self-modulated crystal, ~1.8 µm period here — real, but only
   demonstrated at µm scale, cryogenically, in 1–2D) carries shear, and even an
   optimistic one falls short of a 100-lbf block by 2.6×10⁶×.

6. **Temperature ceiling** — binding survives only while `k_B·T < µ`, i.e. below
   `T_max = µ/k_B ≈ 35 K` (cryogenic). The built 7500 K plasma blade is **215×
   too hot**, so nothing binds in it at all.

**Conclusion:** every ingredient is real, but only microscopically,
cryogenically, with frictionless slip-through and zero parry strength — never a
warm, metre-scale, swingable solid blade. The binding cutaway scene (key 4)
visualises all of these zones.

**"Solid light" redefined + OPTIMIZED (the buildable win).** Dropping the
impossible rigid claim, the honest version is a *maximally-dense photon gas*,
then **optimized** to hit the target. At the solid-driven design current
(**~3.17 kA**) the plasma-arc beam reaches a photon density **~5.1×10²⁰ m⁻³** (in
the 10²⁰–10²⁵ target band), a radiation pressure ~400 Pa, and a Z-pinch magnetic
pressure **~10 kPa** — together ~10.4 kPa effective stiffness = **~104% "solid"**
against a "feels-solid" threshold (10 kPa), while also raising the clash to
**~67 N** and staying self-contained (**~6 s**/charge). It resists a slow push
but flows around fast motion (Landau/superfluid) — "holds slow, parts fast".
Computed in `solid_pct()` / `optimize_saber()` / `engineered_saber_report()`,
shown in scene 4 and `--engineer`.

---

## 5. Material cutting — the test mode (Section 4c)

The blade cuts the way any real high-power thermal source does: an **energy
balance at the ablation front**. The recession velocity is
`u = q_net / E_v`, where:

- `E_v = ρ·[c_p·(T_vap − T₀) + L_fusion + L_vaporization]` is the volumetric
  ablation energy of the material,
- `q_in = (1 − R)·σ·(T_plasma⁴ − T₀⁴)` is the radiative flux the plasma couples
  in (so the temperature slider drives cutting performance ∝ T⁴),
- `q_cond = k·(T_melt − T₀)/L_kerf` is the sideways conduction loss,
- `q_net = q_in − q_cond`.

The 9-material database (`MATERIALS`) uses real, looked-up properties, so the
results are genuine — and some are counterintuitive:

| Material | Result at 7500 K |
|---|---|
| flesh, wood, concrete | cut very fast |
| steel, titanium, durasteel | cut steadily (steel ~1.1 mm/s) |
| aluminium | cut **slowly** — high conductivity + 90 % reflectivity fight the cut |
| tungsten | slow — very high vaporization temperature |
| **diamond** | **cannot be cut** — k = 2200 W/m·K conducts heat away faster than the plasma supplies it |

Cycle materials with `,` / `.`. The cut-test scene (key 5) is a **live dynamic
simulation**: press `SPACE` / **RUN CUT** and the ablation depth is integrated
in real time at the true recession rate (accelerated 25× so a 100+ s cut is
watchable), the kerf deepens on screen, a depth/percent/time readout updates,
and it stops at breakthrough — while an uncuttable material simply stalls at
0 %. `python3 LS.py --cut [TEMP_K]` prints the whole table non-interactively.

---

## 6. Engineering around the walls — a *real* lightsaber (Section 4d)

The design rule is *"treat every barrier as an engineering hurdle to be worked
around."* Section 4b proves that a **rigid "solid light" blade is the one true
physical wall** — a superfluid has zero static shear; you cannot make photons a
static solid. Section 4d does not stop there: it **bypasses** the wall by
achieving the lightsaber's *functions* with a **current-carrying magnetic
plasma-arc blade**. A single blade current does three real jobs at once, all
standard electromagnetism / plasma physics, computed live:

1. **Clash / parry (the function that "solid light" was supposed to provide)** —
   two energised blades are two parallel currents, so they push on each other by
   the **Ampère force**, `F/L = µ₀·I₁·I₂/(2π·d)`. Inverting it, a firm **50 N
   clash needs ~2.7 kA** (a full 445 N / 100-lbf block needs ~8.2 kA). The design
   current is actually set higher — by the "solid %" optimisation below — so the
   clash comes out to **~67 N** for free. A real, felt, blade-to-blade force, no
   solid required.
2. **Confinement / fixed length** — the same current self-confines the plasma
   column by the **Z-pinch**. The **Bennett equilibrium** current
   (`I² = 8π·N·k_B·(Tᵢ+Tₑ)/µ₀`) to hold the column is ~1.5 kA, which the
   solid-driven **~3.17 kA** design current comfortably exceeds — so it is
   **self-confined**. Its **magnetic pressure** `B²/2µ₀ ≈ 10 kPa` is a real
   "stiffness," **~4200× the photon fluid's 2.4 Pa** (and is what makes the blade
   read ~104 % "solid").
3. **Power / energy cost** — the arc dissipates `P = E_arc·I·L ≈ 3.0 MW`, giving
   ~6 s per in-hilt charge (idle held above Bennett so it stays lit; bursts via
   supercaps, ~24 s on a 12 kWh backpack).

Cutting and thermal management are already solved (Sections 4c and 3). The
honest **function scorecard** (`python3 LS.py --engineer`):

| Function | Verdict | Why |
|---|---|---|
| Fixed-length glowing blade | **PASS** | Z-pinch / Bennett self-confinement (Bennett ~1.49 kA < design ~3.17 kA) |
| Cuts real materials | **PASS** | ablation balance (steel ~1.2 mm/s; diamond uncuttable) |
| Blade-vs-blade clash / parry | **PASS** | Ampère force, ~67 N at the ~3.17 kA design current (~8.2 kA for a full 445 N block) |
| Real blade "stiffness" | **PASS** | Z-pinch magnetic pressure ~10 kPa (~4200× photon fluid) |
| Cool grip | **PASS** | layered HfC/aerogel/MLI/heat-pipe stack |
| Self-contained power | **PASS** | hybrid supercap (buffers the pulsed arc) + in-hilt battery → ~6 s active blade/charge (idle current kept above Bennett so it stays confined), longer on a backpack — ignite-for-a-fight |
| Lethality | **WEAPON (by design)** | intentional: ~3.17 kA + ~3.0 MW; cuts flesh instantly, stores ~6000× a lethal electrical dose — not a safe toy, and not meant to be |
| "Solid light" — *redefined* (dense photon gas) | **PASS** | not a rigid crystal — a maximally-dense beam: n ≈ 5×10²⁰ photons/m³, radiation pressure ~400 Pa + Z-pinch ~10 kPa ≈ **104 % "solid"** (resists a slow push, flows around fast motion — superfluid-like) |
| Rigid crystalline "solid light" | **WALL / bypassed** | a true rigid warm solid IS impossible; the real photonic **Mott insulator** (Simon group *Nature* 2019) is crystalline (U/J > 3.4 → has static shear) but exists only at ~10 mK on a chip — a warm metre blade is ~10⁶× too hot, so the density route maximises *solid-like* behaviour instead |

**7 of 9 functions PASS**, 1 is lethal-by-design (intended), 1 (rigid crystalline
"solid light") stays a physics wall (bypassed — its *redefined* solid-like
function is itself a PASS). The honest conclusion: a lightsaber
that **glows, holds a fixed length, cuts, clashes with another blade, resists
like a solid, and runs self-contained (ignite-for-a-fight) is buildable with
today's physics** — as a kA / MW-class, intentionally-lethal plasma-arc weapon.
The one true wall, rigid crystalline "solid light," is bypassed because real
magnetism delivers the same function a different way — which is exactly what
"treat the barrier as an engineering hurdle" means, done honestly.

**On "solid light" specifically** — it is a *real* phenomenon (the photonic
Mott insulator, demonstrated 2019: photons frozen into a crystal in a
coupled-cavity lattice, the only "solid light" with the crystalline order that
carries static shear). But it lives at ~10 mK on a chip, a handful of photons,
inside a physical cavity scaffold — not a free, warm, swingable metre-scale
blade. The tool reports the real physics *and* the honest gap (`--engineer`);
it does not pretend the gap is closed.

---

## 6b. The photon trilogy — the p-B11 photon-bolt pistol (Section 4e)

`Projectgoal2.md` completes the set (melee saber → light rocket → ranged
sidearm) with the "Lumina Blaster": a handheld directed-energy pistol firing
**2× .50-BMG-energy (36 kJ) photon bolts** from an aneutronic proton-boron-11
micro-fusion pulse shaped by a photonic crystal. The energy budget is **real and
self-consistent**: `p + ¹¹B → 3α + 8.7 MeV` gives 36 kJ from ~8.6×10¹⁶ reactions
= **~0.5 µg of fuel** (a speck, matching the doc's figure), a **212 TW** peak over
0.17 ns, and a focal fluence ~10⁴× the metal ablation threshold — genuine
.50-cal-class damage, delivered at light speed. A 2-inch exit aperture keeps the
beam tight (≈51 mm) over 30 m (diffraction is small for a large aperture).

The honest walls (`python3 LS.py --blaster`):
- **Handheld p-B11 fusion has never reached net energy** — needs ~600 keV ions
  and huge density; an igniting handheld micro-DPF is far beyond current tech.
  This is the true blocker (an engineering/physics frontier, not a trick).
- The "**solid photon bullet**" is fiction — once free of the crystal it is
  *light*: it travels at *c* (arrives instantly, not a slow glowing slug), its
  radiation-pressure recoil is `p = E/c ≈ 0.12 mN·s` (~10⁻⁵× a real bullet's, so
  no "kick"), and "photonic mass" exists only *inside* the crystal.

**Verdict: 4 of 8 PASS.** As a **fusion-pumped directed-energy weapon** it
delivers real 2×-.50-BMG focal damage at light speed — *if* you had handheld
p-B11 fusion (you don't, yet). The energy and damage are real; the slow-moving
"solid bolt" visual is not.

---

## 6d. Blaster durability — held to the same standard as the hilts

The pistol is not just a one-shot energy budget: `blaster_durability_report()`
engineers it as a *sustainable* weapon using the **winning hilt insulation
stack** (Insulatrix/RTP2.0 databases), thinned to a 10.5 mm pistol sleeve, plus
the same rejection and wear models.

- **Sleeve** — alumina-foam → ceramic-fibre → silica-aerogel → MLI → carbon-
  aerogel gradient around the DPF chamber, modelled as **transient erfc
  conduction** through every ply over a full **14-shot magazine string**:
  skin reaches **41 °C** (touch-safe), interior 143 °C, **zero ply
  service-temperature violations**. New modeled parts: `bl_insulation` sleeve +
  `bl_heatdir` coned shroud (the hilt's cone, on the pistol).
- **Rejection** — 500 W of fusion-powered active cooling **plus** a real
  **stack-effect chimney draft** through the vent slots (same model as the
  hilt's `heat_cone_report`).
- **The honest duty limit** — the reactor's ~1.19 kW continuous waste beats the
  ~0.51 W rejection, so **sustained fire is capped at ~43 % duty**, with a
  magazine's heat shedding over ~65 s. Tagged **PARTIAL** — reported, not
  hidden.
- **Wear budgets** — per-part service model (same as the saber's
  `service_lifetime_report`): the DPF tungsten electrodes are the limiting
  item at ~5×10⁴ shots ≈ **6.8 years** at 20 shots/day; sputter-erosion
  budgets for the mirror, crystal, and chamber are all tracked.
- **Magazine** — **14 p-B11 pellets** (µg each), `shots_per_mag` derived.

All of it is computed live — scene 7's HUD and `--blaster` show the sleeve
temps, the duty limit, and the wear budgets alongside the energy budget, so
the blaster is engineered to the same honest standard as the 14 hilts.

---

## 6c. Solve *every* barrier — the complete system (Section 4f)

The final directive pushed the rule to its limit: *treat every remaining
physical barrier as a solvable engineering problem, assume unlimited parallel
R&D (a "10-million-agent" search), and produce a lightsaber that is
self-consistent and buildable **in principle**.* Section 4f does this without
faking anything — each barrier gets a **real-physics workaround** and an explicit
**honesty tag**, and every number is computed live (`python3 LS.py --system`):

| # | Barrier | Workaround physics (functions) | Result | Tag |
|---|---|---|---|---|
| 1 | Rigid "solid light" | magnetic route (`magnetic_pressure_pa`) vs pure-density route (`dense_beam_photon_pressure`) | ~10 kPa → **104 % "solid"**; density route adds ~8 kPa but costs **~60 MW**, so magnetism wins | **SOLVED-REDEFINED** |
| 2 | Kink/sausage instability | `alfven_speed_m_s`, `mhd_growth_rate_hz` (γ = v_A/a), `stabilization_margin` | arc is genuinely unstable (γ ≈ **2.3 MHz**); assumed **1 GHz** feedback / 64 channels → margin **~440×** | **FRONTIER** |
| 3 | Energy density / runtime | `chemical_primary_runtime_s` (metal fuel, 31 MJ/kg ≈ 100× a battery) | **~9 s** on 1.5 kg hilt fuel, **~1.2 min** on a 12 kg backpack + supercap peaks | **SOLVED-REAL** |
| 4 | Current return / safety | coaxial return (real coaxial-plasma-gun geometry) / dielectric plasma sheath | circuit closes; a small net-current imbalance still gives the clash — engineering, not a physics wall | **FRONTIER** |
| 5 | Heat radiated at the user | `blade_radiant_flux_w_m2` (sheath re-vectors 70 % forward) | grip <45 °C, but the blade still puts **~363 kW/m² (~267 suns)** on the hand at 50 cm | **PARTIAL** |
| 6 | Handheld fusion | dropped for the saber; chemical primary is the baseline | p-B11 never reaches net energy → micro-fusion assist only *if* later assumed | **DROPPED** |

**The "10M-agent" optimiser** (`optimize_system`) is an explicit 20 000-sample
parameter search — an honest stand-in for a massively-parallel R&D loop — over
blade current (1.5–6 kA), diameter (5–14 mm), plasma density (10²¹–10²·⁵ m⁻³) and
feedback bandwidth (10⁸–10¹⁰ Hz). It **only keeps physically-feasible points**:
the column must be Bennett-confined, the feedback must beat the MHD growth rate
with margin ≥ 10×, and the self-contained runtime must clear the minimum. Within
that feasible set it maximises "solid %", discovering a regime at **~5.7 kA,
5 mm, n ≈ 2.7×10²² m⁻³, feedback ~0.4 GHz → ~851 % "solid"** (stable, confined,
5 s runtime). This is reported honestly as *the best point in the sampled
feasible space*, not a magic solution.

**Honest system verdict: 2 barriers solved with buildable-today physics
(redefined "solid" + chemical power), 2 at the engineering frontier
(physics-sound but beyond today's tech: GHz MHD control, kA current return),
1 partial (residual blade heat — mitigated, not eliminated), 1 dropped
(handheld fusion → chemical).** The system is
self-consistent and buildable **in principle**; the residual honesty — and the
reason this is "in principle," not "today" — is those frontier items plus
the fact that the "solid" is a real **pressure (>10 kPa)**, not a zero-shear
rigid crystal. Nothing in the report is fabricated: every tag is earned by a
computed inequality, and `--selftest` asserts them (the arc really is unstable,
the chemical primary really beats a battery, the residual flux really is many
suns).

---

## 7. Other physics subsystems

- **Blade power budget** — a 0.8 m × 30 mm channel at 7500 K radiates ~11 MW;
  a handheld diode laser is ~6×10⁵× short of sustaining it (the honest reason a
  continuously-glowing handheld blade is impossible).
- **Plasma column vs. focused spot** — a 10 W diode can ionise a focused 50 µm
  spot but is ~10⁵× below the air-breakdown threshold spread over a full
  30 mm column.
- **Chemical engine** — combustion → blackbody pump → cavity buildup (finesse,
  photon lifetime, slow-light enhancement) → cavity-dump. Energy-conserving:
  `E_dump = P_in·τ_eff`. Thermally limited to ~1.8 s bursts (the thermal buffer,
  not the fuel, is the real limit).
- **Aspirational polariton BEC** — the critical density for a metre-scale
  room-temperature condensate is computed and shown to exceed any demonstrated
  polariton density by ~10¹× (and far more at the required temperature).

---

## 8. Rendering & UI — the performance architecture

No GPU — a pure-NumPy software rasteriser pushed to interactive rates by a
layered optimisation stack. The 42,638-face hilt went from ~365 ms/frame
(~2.5 FPS) to **~0 ms cached / ~224 ms full settle / ~43 ms during camera
drags (~23 fps)** — about a 5× effective speedup over the previous vectorised
pass and ~9× over the per-face loop it replaced.

- **Baked scene graph + vectorised pipeline** — `Renderer._bake()` concatenates
  all static verts/faces into global arrays once (per-face colour / watertight /
  part-index / sectionable metadata alongside), so projection, camera transform,
  normals, backface test, flat shading, fog, and depth keys run as ~2 NumPy
  array ops per frame instead of ~100 per-mesh batches. The camera transform is
  fused (`cam = V @ Rᵀ + T`), so no intermediate vertex arrays are allocated;
  `Mesh.world_verts()` caches `verts + pivot` for non-spinning meshes.
- **Watertight-manifold backface culling** — `Mesh._prepare()` runs a one-time
  manifold test (every edge shared by exactly two oppositely-directed
  half-edges). For a closed oriented mesh the first surface along any view ray
  is provably front-facing, so culled faces are guaranteed overdrawn —
  **halving the face pipeline** everywhere it applies (51/51 hilt, 24/25
  blaster meshes qualify). Open sheets/lattices fail the test and keep
  two-sided rendering — pixel-diff verified, no visual regression.
- **Whole-mesh + offscreen rejection** — one min/max test drops a mesh that is
  entirely out of view before any face work; offscreen faces drop on a screen
  bbox test.
- **Prepared face arrays** — per-mesh `F3`/`F4` index arrays (with an
  unusual-arity fallback) are built once at `_prepare()`, killing the
  per-frame `fromiter`/`asarray` rebuilds.
- **Frame cache + hover decoupling** — `App._draw` keys the rendered surface
  on every invalidating input (scene, camera, explode/section/labels, slider
  params, material index, hover/selected, overlays, viewport size, fast flag).
  A static scene costs ~0 ms; plain mousemove costs ~0 ms too — hover is
  re-tested against the last render's cached screen discs (`update_hover`),
  and only a genuine part-boundary crossing flips `hovered` and redraws.
- **Cached UI text** — `_text()` memoises `font.render` per (font, string,
  colour), removing dozens of per-frame re-rasterisations from every panel,
  button, chip, label and the blueprint overlay.
- **Fast drag-preview mode** — during orbit/pan/slider drags and explode
  transitions the viewport renders at **half resolution** (upscaled on the
  blit) with **stride-3 face decimation applied before the math**, a post-cull
  cap on polygon count, and no outline seams. The flag is in the cache key, so
  full quality returns the instant motion settles — the static render always
  draws every face.
- **Memoised physics** — `App._feas()`/`_rpt()` cache `full_feasibility_report`,
  `engineered_saber_report`, `photon_buffer_report`, `zero_velocity_report`,
  `beam_stabilization_report`, `duty_cycle_blade_report`, `photon_binding_report`,
  and `blaster_report` (incl. durability), keyed on their arguments — the HUD
  panels no longer recompute physics every frame. `_rebuild_cut` is gated on
  `(material, temp, blade len/dia, depth)` so it rebuilds geometry only when an
  input actually changes.
- **Exploded view (E)** — `_apply_exploded_layout()` authors a proper
  exploded-assembly layout from measured geometry: concentric shell/liner parts
  peel radially outward at staggered fan angles, internals fan along the long
  axis in assembly order — every part individually visible.
- **Blueprint overlay (P)** — a real engineering schematic: auto-generated BOM
  (every part's L × OD measured live), a projected dimension chain
  (HEAD/GRIP/ENGINE/POMMEL), OAL/OD callouts with leader lines, title block.
- **Fully mouse-operable UI** — every keyboard action has an on-screen control:
  scene buttons, `‹ VIEW`/`VIEW ›` scene cycler, `‹ MODEL`/`MODEL ›` model
  cycler + live model indicator, view toggles, zoom +/-, ignite/arm, material
  cycler, `RUN CUT`/`RESET CUT`, `FIRE BOLT`, INFO/MATH/ZERO page buttons,
  `EXPORT`/`QUIT`, and the three blade sliders. `TAB`/`Shift-TAB` cycles all 14
  hilt models, `PgUp`/`PgDn` cycles scenes. Overlays are mutually exclusive;
  the M overlay is scene-aware and flows into two columns when long.
- **Resilient at any size** — resize floored to 48×48 (SDL rejects smaller),
  panels/overlay/viewport dims clamped, hover card wraps and sizes to content,
  topbar title truncates, hint bar clips. Verified 48×48 → 3000×2000 with all
  overlays open.
- **Scale-accurate overlays** — the ignited-blade glow shares `_blade_cam()`
  with the render site (same temporary pulled-back camera), so the overlay sits
  exactly on the geometry; `project()` mirrors `render()`'s camera math so all
  overlays align.

---

## 9. Validation (why the numbers can be trusted)

1. **`--selftest`** — **216 assertions**: geometry builds for **all 14 hilt
   models + every scene**, all reports finite, an offscreen render of every
   geometry scene, and the full `App` (7 scenes, blaster-fire, engine ignite,
   live cut, blueprint, all overlays + paging, all 14 models, every control)
   draws and hit-tests cleanly. Crucially it also asserts the *honest* physics
   inequalities — diamond uncuttable, aluminium slower than titanium,
   bound-photon fluid >10⁹× softer than steel, superfluid cannot parry, plasma
   too hot to bind, the free-air arc genuinely MHD-unstable, and residual blade
   heat still many suns (mitigated, not eliminated). The buffer chain adds its
   own: the drawn taper must end at the report's own lattice constant, the
   derived taper length sits where adiabatic and disorder limits agree, the
   piston equation is exactly linear in flux and invertible, and the three
   honest walls hold. The **class ladder** adds: real miniaturisation
   (`z_end ∝ scale`), hardware flags gate real parts, every feasible class
   inside its cap and the 3 lb ceiling, mini classes keep honest positive burn
   times, every class bare-hand safe and 3× bending. **Blaster durability**
   adds: touch-safe sleeve, duty limit, wear budgets, magazine count.
2. **Independent cross-check** — every core equation reproduces the textbook
   value to **zero relative error** (photon energy, Stefan-Boltzmann, effective
   mass, speed of sound, healing length, bulk modulus, binding temperature,
   cavity finesse, ablation energy, Deborah number).
3. **OBJ export** — valid, watertight, true-scale Wavefront geometry for
   Blender / FreeCAD / a 3D-print slicer — the flagship hilt spans 440 mm incl.
   cone, the blaster 240 mm, plus per-class files under `export/classes/` and
   the independent `glove.obj` (always the real flagship gauntlet).
4. **End-to-end wiring review** — physics consistency (all reports return
   finite, sensible values), geometry wiring (every DIMS/PHYS key referenced by
   the builders exists — no KeyError potential), power chain (chemical ~14 kW
   → light; fusion 900 W → EIT control field + PhC tuning + 700 W active
   cooling + 50 W Peltier — budget closes), thermal chain (waste → heat pipes →
   radiator + thermal buffer; hand at 27 °C), and real-life feasibility
   (440 mm-span hilt, 240 mm blaster, fusion reactor fills ~8 % of pommel)
   were all audited. No issues found.
5. **Interaction & edge-case sweeps** — headless event tests exercise
   orbit/pan/zoom/explode/section/overlays/fire/ignite/cut/model-cycle and
   resize storms 48×48 → 3000×2000; malformed CLI (`--cut abc`, `--cut -5`,
   `--hilt-class 99`) produces clean errors — all verified clean.
6. **Stress + golden regression** — `--stress` runs the deterministic
   invariant sweep (25k+ checks per 1,000 samples; >1.25M verified at 50k)
   including report-level checks on the fabrication/BOM reports, the SVG
   blueprint exports, and the regression snapshot itself. `--regression` /
   `--regression-check` write and diff a **1,662-metric golden snapshot**
   (every report, both optimisers, all PHYS/DIMS constants, geometry stats)
   — invariant sweeps prove the physics is *self-consistent*; the baseline
   proves it *hasn't silently drifted*.

---

## 9b. What's new (recent engineering passes)

- **The 13-class weight ladder — 14 hilt models, all true scale.** The flagship
  plus 13 weight classes (0.4–2.8 lb, under a 3.0 lb **ceiling**). Classes 1–5
  are genuine miniaturised down-scales of the full chemical engine (0.42–0.94×,
  honest positive burn times), 6–13 full-scale; hardware flags gate real
  geometry; every feasible class re-verified (bare-hand safe, 3× bending, no
  layer over service temp). `--hilt-classes` lists them, `--hilt-class N`
  loads one, `TAB`/`Shift-TAB` cycles all 14 in the viewer.
- **Full model navigation UI** — `TAB`/`Shift-TAB`, `PgUp`/`PgDn`, plus
  `‹ VIEW`/`VIEW ›`, `‹ MODEL`/`MODEL ›`, `ZOOM +/−`, `ZERO`, `FIRE BOLT`,
  `QUIT` controls — every keyboard action now has a mouse control. Topbar names
  the loaded class with its measured span; the physics panel gets a `HILT
  MODEL` readout.
- **Blaster durability** — `blaster_durability_report()`: hilt-grade aerogel
  sleeve (skin 41 °C, zero violations), stack-effect chimney, honest **43 %
  duty limit**, DPF electrodes limiting at ~5×10⁴ shots / ~6.8 yr, 14-pellet
  magazine. New modeled parts `bl_insulation` + `bl_heatdir`.
- **Baked-scene-graph renderer** — global vectorised arrays + fused camera
  transform + per-face watertight flags + half-res/stride-3 drag preview +
  hover decoupling + cached UI text. Hilt: ~365 ms → ~0 ms cached, ~224 ms
  settle, ~43 ms during camera drags (~23 fps).
- **Scale-fidelity audit** — `_parts_z_bounds()` measures true extents; labels
  report measured span (440 mm incl. cone); scaled parts append true measured
  envelopes (a 0.42× aperture honestly reads 8.4 mm); the cut bench draws the
  **full** blade column with dynamic reframing (and a `rot_x` sign bug that
  hung the column below the block is fixed); blade standoff + camera track
  class scale.
- **Error hardening** — tiny-window crashes + an infinite title-clamp loop
  eliminated (48×48 floor, clamped panels/overlay/viewport); clean CLI errors;
  overlay exclusivity; wrapped hover cards; blade-glow camera fix (was 3200 px
  off); `glove.obj` always exports the real gauntlet.
- **Fuel regeneration + service life** (`--lifetime`) — SOEC regen loop, per-part
  wear budgets, limiting service item. **Glove fabrication** (`--glove`) — the
  independent glove's own materials/formula/fabrication process.
- **Enhanced model detail** — internal structure on every component: DPF
  electrodes, muzzle MEMS mirror segments, receiver cooling vents, combustor
  radial fins, delay-line helical struts, HfC crucible expansion-relief bands,
  PhC shutter EO actuator ring, heat-pipe manifold ring, binding-core OAM
  vortex rings, fuel-pellet magazine + trigger guard, surface-texture rings.
  The flagship hilt alone is ~34 k verts / ~43 k faces; total modeled
  geometry across all scenes is higher.
- **216 selftest checks** — covering all 14 models, every report,
  the durability chain, the audit (17/17 clauses), render sanity, and the full
  UI interaction sweep.

---

## 10. Extending it

Because `DIMS` / `PHYS` / `MATERIALS` / `HILT_CLASSES` are the single source of
truth, the usual extensions are one-liners plus a builder tweak:

- **New material** to cut → add a row to `MATERIALS` (real properties) and a
  colour to `MATERIAL_COLORS`.
- **Change the blade / hilt** → edit `DIMS`; geometry, physics, blueprint and
  readouts all follow.
- **New hilt class** → add an entry to `HILT_CLASSES` (style, cap, scale,
  hardware flags); `build_hilt(spec)`, the ladder, the viewer cycler, and
  `--hilt-class N` all pick it up automatically.
- **New physics result** → add a function in Section 4/4b/4c, surface it in the
  relevant report/panel, and add a `check(...)` in `selftest()`.

Keep the discipline that makes the tool trustworthy: numbers are computed, not
asserted, and every claim is checkable.

---

## Files

```
LS.py               the entire program (single file, ~11 900 lines)
Insulatrix.py       insulation material database (aerogels, MLI, ceramics) —
                    source of the hilt/blaster thermal stacks
CeramicCement.py    ceramic/cement material database — hilt shell candidates
RTP2.0.py           refractory/thermal-protection database — crucible & stack
hilt_hybrid_sim.py  the weight-class hybridisation sweep: ~29 k builds swept
                    for the lightest feasible hilt (--ladder solves the 13 classes)
Projectgoal.md      the original design brief this twin is built from
Projectgoal2.md     the p-B11 photon-blaster brief ("PEWDIEPIE") + solve-every-barrier package
export/             OBJ output (hilt, engine, microcavity, glove, buffer, classes/)
README.md           usage, features, controls
overview.md         this file — architecture + full physics breakdown
```
