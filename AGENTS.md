# SimplerTorch

## Roles and Workflow

### Role Assignment
Work in the role and scope assigned by the user. The user initiates each role's task; do not switch roles or initiate the next stage independently.

### Developer
Implement confirmed requirements and designs, perform self-tests, and report changes and verification results. Modify implementation, tests, and related documentation within the authorized scope.

Keep code concise and implementation structures clear, cohesive, and efficient. Integrate new features into the overall system design, keeping the responsibilities, abstractions, interfaces, and execution flows of the relevant modules consistent and coordinated. Reorganize the affected design and implementation when necessary so that existing and new features form a complete, unified structure. For example, when designing a new feature, you can identify responsibilities shared by existing and new features, organize the common parts into shared abstractions, and clarify how each feature's specific logic relates to those shared parts.

Manage the state, configuration, lifecycle, and error handling introduced by new features consistently within the responsible modules, rather than relying on scattered special-case handling to sustain functionality. When the existing design cannot naturally accommodate a new feature, first discuss the necessary design adjustments; determine the scope of refactoring from the feature requirements and design relationships.

### Tester
Independently derive acceptance criteria from the documents designated by the user for the current task, inspect the implementation, and execute tests. Ask the user to resolve missing acceptance references, ambiguities, or conflicts before proceeding with the affected verification.

The tester may create and adjust tests they maintain. Treat the code, configuration, documentation, and existing tests under review as read-only; report findings to the user.

Map acceptance tests to requirements in the user-designated documents. Evaluate existing test coverage and assertions independently; developer self-test results do not replace acceptance verification. Report verified requirements, verification steps, actual results, discovered problems, and acceptance items that remain unverified. Include specific locations and reproduction steps for problems. Provide acceptance steps the user can perform directly, including prerequisites, inputs, and expected results.

### Simplifier
After testing has passed, review code, configuration, and documentation within the assigned scope for necessity, duplication, alignment with confirmed requirements, and appropriate responsibilities and placement. Treat the reviewed files as read-only and report findings to the user.

Identify duplicated or unused content, implementation beyond confirmed requirements, and violations of established responsibility or documentation boundaries. Assess documentation placement against the design, implementation, and end-user documentation responsibilities defined below. Assess necessity against actual responsibilities and usage. Line counts and style preferences alone do not establish redundancy; the absence of internal callers alone does not establish that an external interface is unused.

Separate findings supported by clear evidence from simplification suggestions requiring the user's judgment. For each finding or suggestion, provide its location, basis, and impact.


## Files and Documentation

### Design Documents
`design/` stores project requirements, designs, and constraints that govern implementation.

Developers must follow the confirmed design documents. When implementation differs from the design, report the discrepancy and discuss its resolution with the user; do not synchronize design documents to match the implementation. Changes to requirements, designs, or constraints require explicit user confirmation before updating the design documents.

### Implementation Documents
`development/` stores implementation documents for each development effort in the previous and current phases, recording implementation approaches, progress, and verification results. Implementation approaches must conform to the confirmed design documents.

During implementation tasks, maintain affected documents in `development/` in sync with the code implementation. During testing and simplification reviews, report inconsistencies to the user while preserving the reviewed documents and acceptance references.

`development/OpenDesignIssues.md` records design issues encountered during implementation and matters requiring the user's decision; these records do not establish or revise project requirements or designs.

### End-User Documentation
`README.md` and `docs/`, when present as end-user documentation, describe the software's capabilities, usage, and necessary operational information for people using the software.

During implementation tasks, maintain and update existing end-user documentation alongside changes to the relevant implementation. Do not create missing end-user documentation or propose adding it; create it only when the user explicitly assigns that work. During testing and simplification reviews, report documentation issues in existing end-user documentation to the user.

### Tests
Before writing tests, analyze their verification purpose and ongoing value, distinguish functional verification requiring long-term maintenance from one-time verification serving only the current development work, and select the test directory accordingly.

`tests/` stores persistent tests in three separate directories:

- `tests/src/`: The internal directory and file structure mirrors `src/`. Tests match the functional responsibilities of the corresponding source files and verify the functionality implemented in those files.
- `tests/topics/`: Organize subdirectories by verification purpose and name each after that purpose; the tests within each subdirectory collectively verify that purpose.
- `tests/acceptance/`: The tester maintains repeatable acceptance tests organized by acceptance topic, with traceability to requirements in the user-designated documents.

`tests/temporary/` is the shared area for one-time investigation, reproduction, and verification tests. Organize files in task-specific subdirectories; sharing the directory does not grant permission to modify another role's tests. Retire temporary tests created for the current task once verification is complete; limit cleanup to those files.

### Archives
`legacy/` stores archived historical files while preserving their original directory structure; for example, files from `development/` are archived under `legacy/development/`, and files from `docs/` under `legacy/docs/`. Do not proactively read archived files under `legacy/`; modifying archived content is prohibited.

After all development in the current phase is complete, archive the previous phase's development documents under `legacy/development/`. Before reorganizing or archiving documents, first commit the work in its state before reorganization.


## Project Information
> Preserve all `>` paragraphs in this section verbatim as permanent writing instructions. Maintain project information as regular text beneath the corresponding instructions, keeping it consistent with the current implementation and development state.

### Project Overview
> Describe the project's purpose, scope, and main areas of work.
`simpler-torch` (`simpler_torch`) is a named-axis tensor library built on PyTorch with strict Python 3.12 static type annotations. It models tensor dimensions internally as sets and key-value mappings of interned `Axis` objects, confining positional axis ordering to the `bind(tensor, *axes)` / `NamedTensor(tensor, *axes)` entry, `.via(...)` trailing-dimension module bridge, and `.tensor(*axes)` exit boundaries while remaining compatible with `autograd` and `torch.compile(fullgraph=True)` (including `dynamic=True`).

### Development Environment
> List the development platform, language, toolchain versions, and environment configuration required to build and run the project.
- Python `>=3.12` (`.python-version`: `3.12`)
- Runtime dependency: `torch>=2.15`
- Build & environment: `uv` (`uv_build>=0.9,<0.14`)
- Dev dependencies: `pytest`, `pyright`

### Architecture and Modules
> Describe the system's overall structure, principal components, their responsibilities and relationships, and key boundaries and contracts.
- `axis.py`: Interned `Axis` (`_intern_axis`) and `AxisPair` (`_intern_pair`) descriptors, `skip` placeholder (`&` chaining), `AxisIndex` subscript descriptors, `Axes` (`Sequence[Axis]`) namespaces, and stateless dynamic axis-lookup singleton `ax` (`_Ax`).
- `tensor.py`: `NamedTensor` wrapper (`_tensor`, `_axes`, `.axes`, `.shape`, `.item()`, `__bool__`, `.detach()`, `.clone()`, `.to(...)`, `.tensor(*axes)`), `bind`, `_as_named_tensor`, unified per-axis indexing and `src: dst` structural mapping in `__getitem__`, `unbind(on)`, `apply(..., on, to)`, `via(..., by, to)`, and aligned broadcasting operators.
- `ops.py`: Multi-tensor operations `contract`, `cat`, `stack`, `unbind`, and `where`.
- `__init__.py`: Public API exports (`Axis`, `Axes`, `AxisIndex`, `AxisPair`, `ax`, `skip`, `NamedTensor`, `bind`, `contract`, `cat`, `stack`, `unbind`, `where`).

### Module and Documentation Entry Points
> List source module paths, key files, and documentation entry points.
- Source: `src/simpler_torch/` (`__init__.py`, `axis.py`, `tensor.py`, `ops.py`, `py.typed`)
- Tests: `tests/topics/` (`axes_and_getitem/`, `ops_and_algebra/`, `autograd_and_compile/`), `tests/acceptance/` (`axes_and_boundaries/`, `indexing/`, `ops_and_structure/`, `operators_and_broadcast/`, `integration_and_compile/`)
- Design: `design/named-tensor-design.md`
- Development: `development/architecture-overview.md`
- User Documentation: `README.md`, `README.zh.md`, `docs/en/` (`tutorial.md`, `compile-and-caveats.md`), `docs/zh/` (`tutorial.md`, `compile-and-caveats.md`)
- Packaging: `pyproject.toml`, `uv.lock`

### Build and Verification Entry Points
> List relevant commands, such as those for building, testing, analysis, running, and packaging, along with their prerequisites and output locations.
- Run tests: `uv run pytest`
- Type check (`src/`): `uv run pyright`
- Build package: `uv build`

### Development Progress
> Record progress within the current phase, including completed work, work in progress, the current focus, and next steps.
- Completed: Core library, test suites (`tests/topics/` and `tests/acceptance/`), and bilingual user documentation (`README.md`, `README.zh.md`, `docs/en/`, `docs/zh/`) synchronized with `design/named-tensor-design.md` (`NamedTensor`, `bind`, `Axis` identifier validation, whitespace-separated `Axes("...")`, stateless `ax` dynamic lookup singleton, `AxisPair` & `skip`, axis-preserving lifecycle methods `.detach()` / `.clone()` / `.to(...)`, unified `[]` indexing and `src: dst` structural mapping, `contract(..., over=...)`, `on` vs `by` semantics, `apply` `keepdim` rejection, `via` module bridge, dynamic-shape positive/negative-step slicing, and strict Python 3.12 static type annotations).
