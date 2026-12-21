# DESIGN.md — PravahaQ Companion Showcase & Hardware Proof Instrument

> Mandatory pre-code design contract per `ui-craft` Step 2 and `D:\Coding_Work\_AGENT_MEMORY\FULLSTACK_AND_UI_PLAYBOOK.md`. Updated before any frontend CSS/TS/UI work.

---

## 1. Brief, Stakeholder Lenses & Surface
- **Subject / Product:** **PravahaQ (`v0.1.0`)** — an open-source hybrid quantum-classical optimization engine (3-body HUBO compiler, `BF-DCQO`, `Multistage PCE`, GPU `MPS`, and MILP feasibility repair) benchmarked live on IBM Heron r2 (`ibm_marrakesh` 6Q, `ibm_fez` 10Q), IQM Resonance (`garnet` 6Q), and NVIDIA Tesla T4 GPUs (up to `N=27`, `24A` 3-body portfolio, `N=20 chi=128` MPS).
- **Surface Type:** `interactive explainer` + `data dashboard` (Companion Showcase for an open-source Python CLI/SDK — **explicitly NOT** a fake multi-tenant SaaS or hosted BYOK QPU login dashboard).
- **Stakeholder Lenses (2 Complementary Modes + 3 Visitor Paths):**
  - **Plain English Lens (`audience = "plain"`):** First-time engineers, hiring managers, founders, and non-quantum technical visitors. Zero acronym walls; every headline states real stakes (preventing server thermal violations & penalty traps, cutting cost, honest hardware limits).
  - **Quantum & Math Lens (`audience = "technical"`):** Quantum researchers, Qiskit Advocates, and HPC engineers. Surfaces exact Hamiltonians ($H_C$), Paulihedral IR gate counts, live QPU Job IDs, `p_2Q` ZNE saturation bounds, and CuPy vs. Xeon scaling tables.
- **N-Scenario & N-Artifact Scale Plan (Zero Single-Demo Toy Feel):**
  - **Playground (`4` Contrasting One-Click Scenarios):** (1) *Balanced Load* (clean feasible pass), (2) *Peak AI Traffic* (high utilization pressure), (3) *3-Body Cubic Thermal Spike* (activates 3-local cubic coupling `T_ijk` directly), and (4) *Thermal Overload* (`PROVEN_INFEASIBLE` honest rejection). Plus optional live `localhost:8000` FastAPI health-probed sync.
  - **Hardware Proof (`4` Verbatim Sub-Tabs across `6` Committed JSON Artifacts):** Cross-Vendor QPUs (IBM `ibm_marrakesh` 6Q + IQM `garnet` 6Q + interactive IBM `ibm_fez` 10Q validator-vs-blind comparator), Tesla T4 GPU Scaling (`N=16..27`, `16A/20A/24A` Portfolio, `N=16 chi=192` & `N=20 chi=128` MPS, 3-seed variance), 5-Seed Multi-Scale Ablations, and Hardware-Calibrated ZNE Noise Limits.
- **Primary Job (1 sentence):** Let any visitor verify PravahaQ's live IBM/IQM/Tesla T4 hardware evidence and feel why deterministic feasibility verification matters in under 30 seconds — with zero login wall — then copy a verified 60-second CLI/Python command.
- **Stack:** Modular Vite 5 + React 18 + TypeScript + scoped CSS token sheets (`obsidian-design-system.css` + `track2-polish.css`) + cohesive `1.5px` stroke `lucide-react` SVG icons (zero raw Unicode arrows or emoji chrome).

---

## 2. Aesthetic Direction & Grounding
- **Chosen Direction:** **Architectural Light Grid (`stripe.com` discipline) × Interactive Technical Paper (`ciechanow.ski` clarity)** — precision scientific instrument on clean alabaster paper with hairline borders, tabular numerals, and obsidian terminal/circuit wells.
- **Bespoke Visual Asset:** Custom 16:9 studio editorial hardware cover (`frontend/public/og-pravahaq.png`, generated via Nano Banana in our exact `#FAFAFA` / `#0F172A` / `#0F766E` / `#D97706` palette) used for LinkedIn/X/Reddit Open Graph previews (`og:image` + `twitter:image`).

---

## 3. Token System
- **Color Palette (4-step luminance hierarchy + strictly 1 chromatic brand accent):**
  - Ground: `#FAFAFA` (warm alabaster paper)
  - Surface / Card: `#FFFFFF` (with `1px solid rgba(15, 23, 42, 0.08)` hairline + `inset 0 1px 0 rgba(255, 255, 255, 0.9)` top optical edge)
  - Subtle / Control Well: `#F4F4F6`
  - Dark Telemetry / Code Well: `#0F172A` (with `inset 0 1px 0 rgba(255, 255, 255, 0.08)` crisp specular top rim)
  - Primary / Secondary / Muted Ink: `#0F172A` / `#475569` / `#64748B`
  - Primary Brand Accent: `#0F766E` (Deep Scientific Teal; hover `#115E59`, soft tint `#F0FDFA`)
  - Semantic Status (strictly status only): Emerald `#059669` (valid/pass), Amber `#D97706` (heuristic/caution), Rose `#E11D48` (infeasible/error/penalty trap)
- **Typography:**
  - Display / Headings: `Plus Jakarta Sans` (`600/700/800`, `-0.03em` optical tracking on H1, `<= 2` lines above the fold)
  - Body: `Inter` (`15–16px`, `1.55–1.60` line-height, `<= 64ch` prose measure, `-webkit-font-smoothing: antialiased`)
  - Telemetry / Code / Job IDs / Metrics: `JetBrains Mono` with mandatory `font-variant-numeric: tabular-nums` and `translate="no"`
- **Corner Radius Language:** Architectural `8px` (`--radius-sm` controls/chips), `12px` (`--radius-md` panels/inner cells), `16px` (`--radius-lg` outer containers) — respecting concentric inner radii (`inner = outer - padding`).
- **Depth Strategy:** `1px` translucent hairlines (`rgba(15, 23, 42, 0.08)`) and luminance contrast; subtle two-layer elevation shadows reserved for active interactive cards and drawers.

---

## 4. Layout Concept, Anti-Clutter Budget & Wireframe
- **Hard Clutter Budget:**
  - Top Nav: single-tier (`<= 64px` desktop, `position: static` on `<768px`), 4 workspace tabs (`Overview`, `Playground`, `Hardware Proof`, `Quickstart & CLI`), `Plain English / Quantum & Math` lens toggle, `GitHub` link.
  - Hero (`1440×900`): H1 `<= 2` lines, **strictly `<= 2` hero CTAs** (1 filled primary + 1 quiet secondary), 4 headline KPI cards (max 4, `tabular-nums`, pulled verbatim from `VERIFIED_HARDWARE_BENCHMARKS`).
  - Interactive 4-Step Pipeline: plain numerals `1`–`4` (never `STEP 01` template boilerplate) coupled to the live `PipelineStageInspector` Master–Detail panel.
  - Every card capped to `<= 2` concise lines of prose; every wide hardware comparison table wrapped in `overflow-x: auto` with mobile scroll hint; every long QPU Job ID carries 1-click Copy with inline `Check` confirmation.
- **ASCII Wireframe (Overview Above the Fold, `1440×900`):**
```text
+------------------------------------------------------------------------+
| [Q] PravahaQ v0.1.0   Overview | Playground | Hardware | Quickstart   |
|                                       [Plain English | Quantum] GitHub |
+------------------------------------------------------------------------+
|                                                                        |
|  Solve hard scheduling & portfolio    +-------------+  +-------------+ |
|  limits across GPUs and real QPUs.    | 4.15x/-37%  |  |   23.67x    | |
|  Plain-English stakes & honest proof. | ibm_fez 10Q |  | 3-Seed T4   | |
|                                       +-------------+  +-------------+ |
|  [Explore Hardware Proof] [Playground]+-------------+  +-------------+ |
|                                       |  24A / N=27 |  |   -73.1%    | |
|                                       | HUBO & MPS  |  | ZNE Limit   | |
|                                       +-------------+  +-------------+ |
+------------------------------------------------------------------------+
```

---

## 5. Signature Moment, Motion Personality & All 5 States
- **The ONE Signature Interactive Moment:** The live **`ibm_fez` 10-Qubit Validator Post-Selection vs. Blind `argmin(E_ising)` Comparator** inside `Hardware Proof` — toggling between the two real hardware strategies visibly proves why an infeasible bitstring (`0101011010`, `E_ising = 3.091`) beats the true global optimum (`0101011001`, `E_ising = 6.041`) under unbalanced penalties, and why independent feasibility filtering cuts real operational cost by `-37.0%` (`10.107 → 6.367`).
- **Motion Personality (`ui-craft/references/motion-system.md`):**
  - Custom curves: `--ease-out: cubic-bezier(0.23, 1, 0.32, 1)` (`150–220ms` crisp settle), `--ease-in-out: cubic-bezier(0.77, 0, 0.175, 1)`.
  - **ZERO `transition: all`** anywhere; compositor-only animations (`transform`, `opacity`, `color`, `border-color`, `background-color`); hover styles guarded inside `@media (hover: hover)`; tactile `:active { transform: scale(0.97) }`; guarded `document.startViewTransition` on tab switch; mandatory `@media (prefers-reduced-motion: reduce)` inside every stylesheet defining `@keyframes`.
  - WAI-ARIA `role="tablist"` keyboard navigation (`ArrowLeft`, `ArrowRight`, `Home`, `End`) on top workspace tabs and Hardware Proof sub-tabs.
- **All 5 States Accounted For:**
  - *Loaded:* Pre-loaded with deterministic `Balanced Load` scenario + verbatim committed QPU/GPU JSON artifacts (zero signup wall).
  - *Infeasible / Empty-Solution State:* `Thermal Overload` preset triggers explicit `PROVEN_INFEASIBLE` rejection state with clear recovery guidance.
  - *Loading / Probing:* `Connect Local FastAPI` shows `"Probing localhost:8000…"` disabled state during the `2.5s` `AbortController` health probe.
  - *Live / Streaming Animation:* Playground `Animate Flow` steps through pipeline stages cleanly with reduced-motion respect.
  - *Error + Retry:* Unreachable `localhost:8000` stays honestly disconnected with an accessible `role="alert"` banner, exact `uvicorn` command, `Retry Connection`, and `Dismiss`.

---

## 6. Explicit Refuse-List
- Zero purple/violet/indigo hexes (`#6366f1`, `#8b5cf6`, `#a855f7`, `#4f46e5`, `#4338ca`, `#7c3aed`, including favicon SVGs!), zero `blur-3xl` glow orbs, zero gradient text, zero sparkle badges.
- Zero `transition: all` and zero unguarded `@keyframes`.
- Zero hype words (`Unlock`, `Supercharge`, `Revolutionize`, `Seamless`, `Next-gen AI`, `Elevate`, `Game-changer`).
- Zero fake login walls, zero BYOK QPU key submission forms, and zero unverified/hardcoded duplicate KPI numbers (every hardware number must derive from `VERIFIED_HARDWARE_BENCHMARKS`).

---

## 7. Default Test (Self-Revision Record)
- **Question:** *"If I changed the product name to a different domain, would this plan still look 90% the same?"*
- **What we specifically revised for PravahaQ:** Instead of a generic SaaS feature grid or cream+terracotta editorial blog, we centered the experience around (1) a dual `Plain English / Quantum & Math` lens for mixed recruiter/physicist readers, (2) 4 contrasting domain-specific physics scenarios including 3-body cubic thermal spikes and certified `PROVEN_INFEASIBLE` overload rejection, (3) 1-click Copy on raw IBM/IQM hardware Job IDs, and (4) the interactive `ibm_fez` 10Q unbalanced-penalty misranking comparator backed by verbatim JSON artifacts.
