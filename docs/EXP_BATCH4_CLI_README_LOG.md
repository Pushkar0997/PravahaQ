# Batch 4 — TASK 1 Verification Log (Domain-Agnostic HUBO, CLI, SDK, and README Overhaul)

- **Branch:** `exp/batch4-domain-agnostic-cli-sdk-readme` (branched from `origin/main` @ `b2c7d72`)
- **Author:** Pushkar Kumar
- **Scope (6 Exclusively Owned Files):**
  1. `src/pravaha_q/domain/generic_hubo.py` (new)
  2. `src/pravaha_q/sdk/client.py` (updated)
  3. `src/pravaha_q/cli.py` (updated)
  4. `README.md` (overhauled)
  5. `tests/unit/test_batch4_cli_sdk_generic_hubo.py` (new)
  6. `docs/EXP_BATCH4_CLI_README_LOG.md` (new)

---

## 1. Summary of Changes

1. **Domain-Agnostic HUBO Builders (`src/pravaha_q/domain/generic_hubo.py`)**:
   - **Portfolio Optimization HUBO (`build_portfolio_hubo`, `evaluate_portfolio_bitstring`, `generate_sample_portfolio`)**: Markowitz risk-return objective ($\frac{1}{2}\gamma x^T \Sigma x - \mu^T x$), Montanez-Barrera slack-free unbalanced budget penalty for $\sum_i x_i \le K$, and optional 3-body cubic skewness / sector-triad terms $\sum_{(i,j,k)} c_{ijk} x_i x_j x_k$, with strict input validation and deterministic evaluation.
   - **Weighted Max-Cut HUBO (`build_maxcut_hubo`, `evaluate_maxcut_bitstring`, `generate_sample_maxcut`)**: Weighted undirected graph Max-Cut formulated as minimization of $-\sum_{(u,v)\in E} w_{uv}(x_u + x_v - 2 x_u x_v)$ with exact cut-weight evaluator.
   - **Strict-Validated JSON HUBO Loader (`load_hubo_from_json`)**: Validates `num_variables`, `constant`, `linear`, `quadratic`, and `cubic` keys, rejects out-of-range indices, non-finite values, or malformed JSON with `HUBOCompilationError`.

2. **Domain-Agnostic Python SDK (`src/pravaha_q/sdk/client.py`)**:
   - Upgraded `PravahaClient` with `solve_ising(...)`, `solve_hubo(...)`, and `optimize_portfolio(...)` supporting `algorithm` in `{"bf_dcqo", "pce", "iqo_bnb", "mps"}` and `sdk` in `{"native", "qiskit", "cirq", "pennylane"}`.
   - Kept `optimize_cluster(...)` 100% backward-compatible with all existing callers and tests.

3. **Researcher-Ready CLI (`src/pravaha_q/cli.py`)**:
   - `pravaha-q optimize`: Supports `--domain {edge_ai,portfolio,maxcut,json}`, `--nodes`, `--tasks`, `--power-states`, `--assets`, `--budget`, `--input-json`, `--algorithm {bf_dcqo,pce,iqo_bnb,mps}`, `--sdk {native,qiskit,cirq,pennylane}`, `--qubits`, `--shots`, `--mitigation {none,cvar,zne_cvar}`, `--seed`, and `--json-out`.
   - `pravaha-q compile`: Supports `--nodes`, `--tasks`, `--power-states`, `--target {openqasm3,cudaq}`, `--topology {heavy_hex,grid,all_to_all}`, `--seed`, and `--out`, exporting Paulihedral-routed OpenQASM 3.0 or NVIDIA CUDA-Q kernels with QIR Base Profile metadata.

4. **README.md Overhaul (`README.md`)**:
   - Added verified cross-vendor live QPU results table: IBM Heron r2 (`ibm_marrakesh`, job `dcbrknco36ts73d685m0`, `512` shots, raw valid optimal `"010101"` `24/512 = 4.7%`, `F(x) = 7.167322`, `hamming = 0`) and IQM Resonance (`garnet`, job `01a254c8-8f80-724c-b84c-0c87d9f11e2e`, `256` shots, `#1` mode raw valid optimal `"010101"` `24/256 = 9.4%`, `F(x) = 7.167322`, `hamming = 0`).
   - Added verified Tyrone Tesla T4 GPU crossover tables (`N=27` BF-DCQO `63.23 s`, `21.33x` speedup at `N=22`, `22.03x` dense-MPS speedup at `N=16, chi=128`, `chi=192` in `31.91 s`, 5-seed PCE `#1` on `48V/6Q` `67.720`, `73.1%` ZNE bias reduction at `p_2q = 0.001`).
   - Documented honest limitations & negative results, fixed paper link (`paper/main.tex`), fixed citations (`Usuki et al. (2026) arXiv:2609.09718` and `Sciorilli et al. (2025) Nature Communications 16, 476`), removed startup/AI hype, and included tested 5-line Python + CLI quickstarts.

5. **Unit & Integration Test Suite (`tests/unit/test_batch4_cli_sdk_generic_hubo.py`)**:
   - 6 test functions verifying Portfolio 3-body HUBO + budget penalty + evaluator, Max-Cut HUBO + brute-force exact optimum equivalence, strict JSON HUBO loader validation, `PravahaClient` (`solve_hubo`, `solve_ising`, `optimize_portfolio`, `optimize_cluster` backward compatibility across `bf_dcqo`, `pce`, `iqo_bnb`, `mps`), every CLI command shown in `README.md` plus `--domain json`, and `README.md` citation/job-ID/link integrity.

---

## 2. Verification Gate Results

### Pytest (`python3 -m pytest -q`)
```text
68 passed, 1 warning in 8.62s
```
- All 62 pre-existing tests + 6 new Batch 4 tests pass.
- **0 COBYLA warnings** (only warning is upstream `fastapi.testclient` `StarletteDeprecationWarning`).

### Ruff (`python3 -m ruff check src/pravaha_q/domain/generic_hubo.py src/pravaha_q/sdk/client.py src/pravaha_q/cli.py tests/unit/test_batch4_cli_sdk_generic_hubo.py`)
```text
All checks passed!
```

### Code Hygiene Audit
- `0` bare `except:` blocks across all 4 Python files.
- `0` `TODO`, `FIXME`, or `NotImplementedError` placeholders across all 4 Python files.

### End-to-End Execution of Every `README.md` CLI Command & Python Snippet

1. `pravaha-q optimize --domain edge_ai --nodes 2 --tasks 3 --algorithm bf_dcqo --sdk qiskit --mitigation zne_cvar`
   - Output: `Best: 010101 | Energy: 9.386137 | Time: 17.73ms | is_feasible: true | operational_cost_f: 7.167322 | hamming_distance: 0 | cvar_expectation: 10.038829 | zne_extrapolated_expectation: 15.715242`
2. `pravaha-q optimize --domain portfolio --assets 6 --budget 3 --algorithm bf_dcqo --sdk native`
   - Output: `Best: 100001 | Energy: -0.584947 | Time: 17.32ms | selected_assets: [0, 5] | is_valid: true | expected_return: 0.4349 | objective_value: -0.362725`
3. `pravaha-q compile --nodes 2 --tasks 3 --target openqasm3 --topology heavy_hex`
   - Output: `Qubits: 6 | CX: 90 -> 90 (0.0% canceled) | Routed 2Q: 165 | OPENQASM 3.0 (242 lines)`
4. `pravaha-q optimize --domain maxcut --nodes 6 --algorithm bf_dcqo --sdk native`
   - Output: `Best: 101100 | Energy: -11.128000 | Time: 8.18ms | num_edges: 10 | cut_weight: 11.128`
5. `pravaha-q optimize --domain edge_ai --nodes 4 --tasks 4 --algorithm pce --qubits 4 --sdk native`
   - Output: `Best: 1000010001000001 | Energy: 14.629175 | Time: 238.98ms | is_feasible: true | operational_cost_f: 13.239616 | hamming_distance: 0`
6. `pravaha-q compile --nodes 2 --tasks 3 --target cudaq --topology grid`
   - Output: `Qubits: 6 | CX: 90 -> 90 (0.0% canceled) | Routed 2Q: 163 | QIR-Base-Profile-v1.0 (228 lines)`
7. `README.md` 5-line Python Quickstart (`PravahaClient().optimize_portfolio(...)`)
   - Output: `PortfolioEvaluation(bitstring='001001', selected_assets=(2, 5), selected_count=2, budget_k=3, is_valid=True, expected_return=0.4, portfolio_variance=0.1, cubic_penalty_value=0.0, objective_value=-0.35)`
