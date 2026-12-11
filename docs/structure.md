# Library Structure

This repository contains the following folders:

```
deeploy
├── cmake
├── deeploy
├── TargetLibraries
├── DeeployTest
├── docs
├── install
├── scripts
└── toolchain
```

The core abstractions and framework of Deeploy is contained in `deeploy`. The folder `TargetLibraries` contains C microkernels for these platforms. `DeeployTest` contains the testing framework for Deeploy. The folders `install` and `toolchain` are used for local installations of the required compilation toolchain and its dependencies. `scripts` contains some helper scripts, mostly for code formatting. The `cmake` folder contains CMake configuration files which are used by the testing infrastructure to configure compiler flags and simulator targets.

## deeploy

The `deeploy` folder mainly contains the `deeploy_types.py` and `abstract_data_types.py` files, which, in turn, contain the core abstractions of Deeploy. The remainder of the folder structure contains the `targets` folder and several extensions to `Deeploy`'s core flow, and appears as follows:

```
deeploy
├── deeploy
	├── deeploy_types.py
	├── abstract_data_types.py
	├── common
	├── engines
	├── futures
	├── memory_hierarchy
	├── targets
	└── tiling
```

### Targets

The `targets` folder contains the Deeploy models and code generation infrastructure for a specific platform; currently, Deeploy supports the following targets:

```
deeploy
├── deeploy
	├── targets
		├── cortexm
		├── generic
		├── mempool
		├── neureka
		└── pulpopen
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

Where, by convention, files ending with `.py` are implementations of either classes in `deeploy_types.py`, `abstract_data_types.py`, or one of the extensions. For new platform contributions, please follow this general folder structure.

### Extensions

The extension folders (`common`, `engines`, `futures`, `memory_hierarchy` and `tiling`) contain widely reusable abstractions; they are internally structured like targets, using names like `bindings.py`, `data_types.py`, `deployer.py`, `layers.py`, `parsers.py`, `platform.py` and `type_checkers.py` for extensions concerning the appropriate base Deeploy abstraction. They may further add new filenames according to the need of the extension. For example, `memory_hierarchy` is structured like this:

```
deeploy
├── deeploy
	├── memory_hierarchy
		├── memory_levels.py
		├── network_deployers
		└── optimization_passes
```

When adding new extensions, please try to structure them similiarly to the structure used for `targets` and the existing extensions.
