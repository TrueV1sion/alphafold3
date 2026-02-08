# AlphaFold3 Code Assessment

**Version**: 3.0.1
**Date**: 2026-02-08
**Repository**: AlphaFold3 — Biomolecular Structure Prediction

---

## Executive Summary

AlphaFold3 is a high-quality, production-grade codebase for predicting biomolecular
structures. It demonstrates strong software engineering practices including modern
Python typing, secure deserialization, well-organized modules, and solid C++ bindings.
Key areas for improvement include test coverage (only integration-level tests exist),
CI completeness (no GPU tests, no linting), and data/model module coupling.

**Overall Rating: Strong** — The codebase is well-suited for its research and
production inference use case. The recommendations below are improvements that would
raise it from good to excellent.

---

## 1. Project Overview

| Attribute | Details |
|-----------|---------|
| Language | Python 3.12+ (primary), C++20 (performance-critical) |
| ML Framework | JAX 0.8.1 + dm-haiku 0.0.16 |
| Build System | scikit-build-core + CMake 3.28+ |
| Package Manager | uv (with uv.lock for reproducibility) |
| License | CC-BY-NC-SA 4.0 (source), separate terms for weights |
| Entry Point | `run_alphafold.py` |
| Source Files | ~100 Python files, ~20 C++ files |
| Test Files | 2 integration test files (8 test methods total) |

### Architecture Layers

```
run_alphafold.py          (Orchestrator — CLI entry point)
       │
       ├── data/          (Data pipeline — MSA, templates, featurisation)
       ├── model/         (Neural network — Evoformer, diffusion, scoring)
       │   └── network/   (Network modules — attention, transformer, heads)
       ├── structure/     (Protein structure representation and I/O)
       ├── constants/     (Chemical data, residue definitions)
       ├── common/        (Utilities, config, safe_pickle)
       ├── jax/           (JAX geometry utilities)
       └── parsers/       (C++ bindings for CIF/FASTA parsing)
```

---

## 2. Code Quality

### 2.1 Type Annotations — Rating: 9/10

- Comprehensive use of modern Python type hints across all modules
- `TypeAlias` for complex types (e.g., `structure.py:79-80`)
- `NamedTuple` and frozen `dataclasses` for immutable data structures
- `Final` for constants
- `.pyi` stub files for C++ bindings
- Minimal use of `cast()` (only where type narrowing is necessary)

### 2.2 Error Handling — Rating: 8/10

**Strengths:**
- Specific exception types used throughout (not bare `except`)
- Proper input validation in constructors (`folding_input.py:169-176`)
- Custom exceptions for domain-specific errors (`rdkit_utils.MolFromMmcifError`)

**Issues:**
- `run_alphafold.py:858` uses `AssertionError` for control flow validation;
  should be `ValueError`

### 2.3 Documentation — Rating: 9/10

- Comprehensive Google-style docstrings on all major classes and functions
- Detailed parameter and return documentation
- 7 documentation files in `docs/` covering installation, input/output format,
  performance, and model parameters
- Module-level documentation at the start of each file

### 2.4 Code Complexity — Rating: 7/10

**Largest files:**

| File | Lines | Notes |
|------|-------|-------|
| `structure/structure.py` | 3,304 | Core data structure, justified complexity |
| `model/features.py` | ~2,400 | Feature processing, largest model file |
| `common/folding_input.py` | ~1,700 | Input parsing, complex JSON schema |
| `run_alphafold.py` | 998 | Entry point orchestrator |
| `data/pipeline.py` | 594 | Data pipeline coordination |

Longest individual function: `Structure.filter()` at 156 lines. While long, it is
well-documented and handles complex filtering logic. Most functions stay under 60 lines.

### 2.5 Magic Numbers

Some hardcoded values could be named constants:

- **`folding_input.py:73-81`**: Compression format magic bytes (`b'\x1f\x8b'` for gzip,
  etc.) — should be named constants
- **`run_alphafold.py:876-883`**: GPU compute capability thresholds (`6.0`, `7.0`, `8.0`)
  — should be named constants
- **`features.py:1602`**: `1 << 31` as random seed bound — could use `MAX_INT32`

### 2.6 Code Duplication

- **MSA pipeline in `pipeline.py:86-114`**: ThreadPoolExecutor pattern repeated for
  uniref90, mgnify, small_bfd, and uniprot MSA searches. Could be refactored into a
  helper function.
- Overall duplication is minimal — the codebase makes good use of shared utilities.

---

## 3. Architecture

### 3.1 Module Organization — Rating: 8/10

Clear separation of concerns with well-defined module boundaries:
- `common/` and `constants/` are pure utility layers with no upstream dependencies
- `structure/` is self-contained for protein structure representation
- `jax/` provides geometry utilities independently

### 3.2 Module Coupling — Issue: Data/Model Bidirectional Dependency

The `data/` and `model/` modules have circular imports:
- `data/featurisation.py:19-20` imports from `alphafold3.model.features` and
  `alphafold3.model.pipeline`
- `model/features.py:26-28` imports from `alphafold3.data.msa`, `alphafold3.data.templates`,
  and `alphafold3.data.tools.rdkit_utils`

**Recommendation**: Extract shared feature definitions into a separate interface module
to break the circular dependency.

### 3.3 Configuration Management — Rating: 8/10

- Metaclass-based configuration system (`common/base_config.py:64-80`) with automatic
  type coercion
- Frozen dataclass-based configs for immutability
- Runtime configuration via absl flags in `run_alphafold.py`
- Model config in `model/model_config.py`, MSA config in `data/msa_config.py`

### 3.4 Model Parameters

- Custom binary format (NOT pickle) for runtime parameter loading (`model/params.py`)
- Zstandard compression for efficient storage
- `_MultiFileIO` abstraction for multi-file parameter sets
- Memory-efficient generator pattern via `read_records()`

---

## 4. Security

### 4.1 Overall Rating: 9/10

**Pickle Handling — Excellent:**
- `common/safe_pickle.py` implements `_RestrictedUnpickler` with a strict whitelist
  of only 10 safe builtins (`NoneType, bool, bytes, dict, float, frozenset, int, list,
  set, str, tuple`)
- Used exclusively for loading pre-built constant data (chemical component dictionaries)
- No unsafe `pickle.load()` calls in the codebase

**Subprocess Handling — Safe:**
- All external tool invocations (`subprocess_utils.py:86-92`) use list-based arguments
  (`Sequence[str]`), never `shell=True`
- Binary paths validated via `check_binary_exists()`
- Output truncation prevents log flooding

**No Unsafe Patterns Found:**
- Zero `eval()`, `exec()`, or `compile()` calls in application code
- No `os.system()` or `os.popen()` calls
- No hardcoded credentials, API keys, or tokens
- File paths constructed via `pathlib.Path` throughout

### 4.2 Minor Security Notes

- Docker container runs as root (no non-root user configured)
- HMMER download URL uses HTTP (eddylab.org), though hash verification is performed

---

## 5. C++ Code Quality — Rating: 9/10

- Modern C++20 with position-independent code
- Memory safety via smart pointers (`std::unique_ptr`), RAII (`ScopedPyObject`), and
  STL containers — no manual `new`/`delete`
- Error handling via `absl::StatusOr<T>` result types
- Abseil library integration (`absl::flat_hash_map`, `absl::StrCat`, `absl::Span`)
- pybind11 bindings are clean with proper type stubs

---

## 6. Testing

### 6.1 Coverage — Rating: 4/10

**What IS Tested (integration level):**

| Test File | Methods | Coverage |
|-----------|---------|----------|
| `run_alphafold_data_test.py` | 5 | Data pipeline config, featurisation, JSON I/O |
| `run_alphafold_test.py` | 3 | End-to-end inference, parameterized buckets |

Total: **8 test methods** across 2 files.

**What IS NOT Tested (88 source files with no unit tests):**
- Individual model components (`model/network/`, `model/scoring/`, `model/atom_layout/`)
- Data processing modules (`data/msa.py`, `data/templates.py`, `data/parsers.py`)
- Structure operations (`structure/` module, 23 files)
- JAX geometry utilities (`jax/geometry/`)
- Constants and converters
- Error handling paths and edge cases

### 6.2 Test Quality

**Strengths:**
- Golden reference outputs enable regression testing
- Miniature databases (subsampled to ~1000 sequences) for reproducibility
- RMSD validation with tolerance bounds
- Parameterized tests for different configurations

**Weaknesses:**
- Only 1 negative test case (`assertRaisesRegex`) across all tests
- No boundary condition testing
- No mock/stub testing — external HMMER binaries always required
- No property-based testing
- Golden files in pickle format limit debugging visibility

### 6.3 Test Infrastructure Gaps

- No `conftest.py` or shared fixtures
- No pytest configuration in `pyproject.toml`
- No code coverage tracking
- Testing utilities exist (`structure/test_utils.py`, `common/testing/data.py`) but
  are underutilized

---

## 7. CI/CD

### 7.1 Current Pipeline (`.github/workflows/ci.yaml`)

```
Triggers: push to main, PRs, manual dispatch
├── Ubuntu latest, Python 3.12
├── Install uv, HMMER
├── uv sync --frozen --all-groups
├── uv run build_data
└── uv run python run_alphafold_data_test.py  (CPU-only)
```

### 7.2 What's Missing

| Gap | Severity | Notes |
|-----|----------|-------|
| GPU inference tests not in CI | Critical | `run_alphafold_test.py` never runs in CI |
| No linting/formatting (ruff, black) | High | No style enforcement |
| No type checking (mypy) | High | Complex JAX/numpy code unchecked |
| No code coverage metrics | Medium | Unknown actual test coverage |
| No security scanning | Medium | No dependency vulnerability checks |
| Single Python version (3.12 only) | Low | No forward-compatibility testing |
| Single OS (Ubuntu only) | Low | Linux-only project, acceptable |

---

## 8. Docker — Rating: 7/10

**Base**: `nvidia/cuda:12.6.3-base-ubuntu24.04`

**Good Practices:**
- Layer caching optimization (HMMER built before code copy)
- Hash verification for HMMER tarball
- Frozen dependency installation (`--frozen` flag)
- XLA/JAX environment variable configuration

**Missing Best Practices:**
- No non-root user (security concern for production)
- No `HEALTHCHECK` instruction
- No multi-stage build (could reduce final image size)
- No `LABEL` metadata
- Build dependencies not cleaned after installation
- System packages not version-pinned

---

## 9. Build & Dependencies — Rating: 8/10

**Strengths:**
- `uv.lock` (476 KB) ensures fully reproducible builds
- All transitive dependencies pinned
- C++ dependencies fetched via CMake `FetchContent` with version pins
- `cibuildwheel` configured for distribution

**Concerns:**
- `dm-haiku==0.0.16` is pinned to exact version (maintenance risk if JAX updates)
- `jax==0.8.1` exact pin — may need updates for new GPU architectures
- Large dependency tree (476 KB lock file)

---

## 10. Documentation — Rating: 8/10

| File | Purpose | Quality |
|------|---------|---------|
| `README.md` | Overview, installation, citation | Good |
| `docs/installation.md` | Detailed setup (GCP/AWS/Docker) | Comprehensive |
| `docs/input.md` | JSON input format specification | Thorough (38 KB) |
| `docs/output.md` | Output files and formats | Good |
| `docs/performance.md` | GPU requirements, optimization | Useful |
| `docs/model_parameters.md` | Weight details and access | Detailed |
| `docs/known_issues.md` | Bugs and limitations | Brief |
| `docs/contributing.md` | Contribution guidelines | Minimal |

**Missing:** Architecture documentation, developer onboarding guide, API reference docs.

---

## 11. Technical Debt

Only one tracked technical debt item found in the codebase:

- `structure/structure.py:326`: Comment referencing bug `b/345221494` for variable
  rename when structure_v1 compatibility code is removed.

This is a positive signal — the codebase is relatively clean of accumulated debt.

---

## 12. Summary of Recommendations

### Critical Priority
1. **Add GPU inference tests to CI** — The model inference path is completely untested
   in CI, meaning regressions could ship undetected
2. **Add unit tests for core modules** — 88 Python source files have zero unit test
   coverage; focus on `model/network/`, `data/`, and `structure/` first

### High Priority
3. **Configure ruff for linting** — No automated style or quality enforcement exists
4. **Configure mypy for type checking** — The codebase has excellent type annotations
   but they're never validated
5. **Break data/model circular dependency** — Extract shared feature definitions into
   an interface module
6. **Add code coverage tracking** — Establish a baseline and set coverage targets

### Medium Priority
7. **Add negative test cases** — Only 1 error-path test exists across the entire suite
8. **Replace magic numbers with named constants** — GPU thresholds, compression magic
   bytes, random seed bounds
9. **Add non-root user to Dockerfile** — Security best practice for containerized
   deployments
10. **Add dependency vulnerability scanning** — No security scanning in CI

### Low Priority
11. **Refactor MSA pipeline duplication** — `pipeline.py:86-114` repeats executor pattern
12. **Add architecture documentation** — Complex module interactions not documented
13. **Add multi-stage Docker build** — Reduce final image size
14. **Fix `AssertionError` usage** — `run_alphafold.py:858` should use `ValueError`
