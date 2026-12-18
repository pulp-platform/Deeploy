# Library Structure

This repository contains the following folders:

```
deeploy
├── cmake
├── deeploy
├── stdlib_kernels
├── TargetLibraries
├── DeeployTest
├── docs
├── install
├── scripts
└── toolchain
```

The core abstractions and framework of Deeploy is contained in `deeploy`. The folder `TargetLibraries` contains the platform-specific C kernels and runtime hooks; the reference kernels and their common headers live in `stdlib_kernels` (see [C libraries](#c-libraries)). `DeeployTest` contains the testing framework for Deeploy. The folders `install` and `toolchain` are used for local installations of the required compilation toolchain and its dependencies. `scripts` contains some helper scripts, mostly for code formatting. The `cmake` folder contains CMake configuration files which are used by the testing infrastructure to configure compiler flags and simulator targets.

## deeploy

The `deeploy` folder contains the core abstractions of Deeploy. The intermediate representation (`ir`), the network deployers and the type checkers are exported from `deeploy` itself; `data_types`, `passes` and `codegen` hold the data types, the pass framework and the code transformation passes. The remainder of the folder structure contains several extensions to Deeploy's core flow, the reference backend `stdlib` and the `targets` folder, and appears as follows:

```
deeploy
├── deeploy
	├── ir
	├── network_deployers
	├── type_checkers
	├── data_types
	├── passes
	├── codegen
	├── logging.py
	├── engines
	├── futures
	├── memory_hierarchy
	├── tiling
	├── stdlib
	└── targets
```

### stdlib

The `stdlib` folder is the reference backend that the targets build on: the operator parsers, layers, type checkers, templates and bindings of the Generic platform, the concrete topology passes, the reference tile constraints and the reference buffers; its templates call the C kernels in `stdlib_kernels` (see [C libraries](#c-libraries)). It is imported by area, e.g. `from deeploy.stdlib.parsers import AddParser`:

```
deeploy
├── deeploy
	├── stdlib
		├── bindings
		├── buffers.py
		├── layers
		├── parsers
		├── passes
		├── templates
		├── tile_constraints
		└── type_checkers
```

### Targets

The `targets` folder contains the Deeploy models and code generation infrastructure for a specific platform; currently, Deeploy supports the following targets:

```
deeploy
├── deeploy
	├── targets
		├── chimera
		├── cortexm
		├── gap9
		├── generic
		├── mempool
		├── neureka
		├── pulpopen
		├── snitch
		├── softhier
		├── xdna2
		└── xheep
```

Each of these target folders is internally structured as follows:

```
deeploy
├── deeploy
	├── targets
		├── pulpopen
			├── bindings.py
			├── data_types.py
			├── deployer.py
			├── layers.py
			├── parsers.py
			├── platform.py
			├── type_checkers.py
			├── tiler.py
			├── tile_constraints
			├── code_transformation_passes
			├── topology_optimization_passes
			└── templates
```

Where, by convention, files ending with `.py` are implementations of either classes exported from `deeploy` and `deeploy.data_types`, or of one of the extensions; most build on the `stdlib` ones. For new platform contributions, please follow this general folder structure.

### Extensions

The extension folders (`engines`, `futures`, `memory_hierarchy` and `tiling`) contain widely reusable abstractions; they are internally structured like targets, using names like `bindings.py`, `data_types.py`, `deployer.py`, `layers.py`, `parsers.py`, `platform.py` and `type_checkers.py` for extensions concerning the appropriate base Deeploy abstraction. They may further add new filenames according to the need of the extension. For example, `memory_hierarchy` is structured like this:

```
deeploy
├── deeploy
	├── memory_hierarchy
		├── memory_levels.py
		├── network_deployers
		└── optimization_passes
```

When adding new extensions, please try to structure them similiarly to the structure used for `targets` and the existing extensions.

## C libraries

The generated code builds against two layers of C libraries:

```
deeploy
├── stdlib_kernels
└── TargetLibraries
	├── Generic
	├── PULPOpen
	└── ...
```

- `stdlib_kernels` holds the C side of the `deeploy.stdlib` templates.
    - The common headers (header-only CMake target `deeployruntime`). `#include "deeploy/runtime.h"` provides the standard integer headers, `float32_t`/`float64_t`, `MIN`/`MAX`/`CLAMP`, the empty `SINGLE_CORE` defaults and the declarations of the hooks `deeploy_malloc`, `deeploy_free` and `deeploy_log`. A platform that uses the reference templates or kernels defines these hooks, by convention in `TargetLibraries/<Platform>/src/utils.c`.
    - The reference kernels (`deeploystdlib`). Their umbrella header `DeeployBasicMath.h` includes the common headers and every kernel header.
    - The `deeploy-core` wheel ships the folder as `deeploy.stdlib.kernels`. Outside the repository, `importlib.resources.files("deeploy.stdlib.kernels")` gives the folder to pass to CMake's `add_subdirectory`. Some kernels call the C math library, which the project links itself (e.g. `m` with GCC on Linux), as each platform in this repository does.
- `TargetLibraries/<Platform>` holds the platform's own kernels and hooks. Its umbrella header (e.g. `DeeployPULPMath.h`) includes `DeeployBasicMath.h`, or only `deeploy/runtime.h` if the platform calls no reference kernel. Generic and X-HEEP have no umbrella header and include `DeeployBasicMath.h` directly.
