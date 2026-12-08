# Review request for Gemini Neon (2026-12-08)

Please write your answer to `docs/NEON_RESPONSE.md` in this same folder, in English, at most ~1,000 words. Do not change any other file.

## Project
This is a single-person exercise simulator for finding the most efficient exercise postures and techniques. Realism matters more than speed.
- **Model:** MuJoCo MyoFullBody with 416 Hill muscles.
- **Controller (`musclegym/controller.py`):** static-optimisation QP with a box active-set solver.
  - Stage 1 tracks a planned joint trajectory using PD plus inverse dynamics.
  - Stage 2 minimises metabolic cost while keeping the achieved generalised force.
- **Metabolic model (`musclegym/physiology.py`):** Umberger-style.
  - Activation heat: 1.4 × (1.28·FT% + 25) W/kg.
  - Positive fibre work costs ×2.5 and negative work ×0.3.
- **Supports:**
  - Feet are four corner point forces inside a friction pyramid (μ 0.8).
  - Pedals, seat and handles are equality constraints.
- `README.md` (Korean) documents everything. The section that starts at "자전거 에너지 흐름 진단" covers this cycle.

## This cycle (commit "Coupled-dof damping/solref fix, knee ROM 140")
1. **Bike energy flow at 100 W and 60 rpm, cycle-averaged.**
   - Active muscle work: +216 W positive, −67 W negative.
   - Losses: brake 90 W, joint damping 31 W, soft-constraint dissipation about 27 W.
   - Damping was double-counted: 51 coupled (slave) dofs had their own damping. These include the knee beta rotation and translations, the lumbar segments and the shoulder girdle.
   - Fix (`model.fix_coupled_dofs`):
     - Slave-dof damping set to 0.
     - Coupling-equality solref 0.02 → 0.005 s.
     - Knee flexion range 120 → 140° (the knee hit its limit at top dead centre).
   - Result: metabolic 868 → 802 W; gross efficiency 10.4 → 11.3 %. Regression results unchanged: 16 pass, 7 warn, 0 fail.
2. **Remaining big loss: negative muscle work of −65 W**, spread over adductors, tibialis posterior, arms and soleus.
   - Joint powers on the right side: hip +80 / −11 W, knee +38 / −45 W.
   - Heat is 320 W; the top heat producers are rectus femoris, gluteus maximus 2/3, semimembranosus and biceps femoris long head.
3. **Experiment:** a cycle-aware shadow price on negative work in the *controller* cost only (`ctrl.ecc_cost`).
   - 1.0 → efficiency 12.0 %; 2.4 → 12.6 %; 2.8 → the crank stalls.
   - At 0 W, even 1.5 stalls the crank, so it is not the default.
4. **Floor deadlift with knee ROM 140:** every candidate still collapses (0 reps).

## Questions
(a) Concrete bugs in `controller.py`, `world.py`, `bike.py`, `physiology.py` or `model.py`. Give file:line, why it is wrong and the fix. Prioritise energy-accounting and indexing errors that bias results.

(b) The bike efficiency gap: about 11–13 % in the model vs 20–25 % in people.
- Is the negative-work shadow price principled?
- How do we keep the crank from stalling at dead centres (for example a crank-velocity task, or an inertia-aware horizon)?
- What else in this architecture explains about 1.9× excess positive work?
- Propose one discriminating measurement.

(c) Floor deadlift: what concrete start-posture or model change would make it liftable at 20 kg? The trunk extensor demand at the start is about 92 % of the model's maximum.

(d) Rank the next five improvements for the project goal. Give each a short implementation plan grounded in the existing code.
