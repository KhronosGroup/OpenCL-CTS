# OpenCL Conformance Test Suite (CTS)

This is the OpenCL CTS for all versions of the Khronos
[OpenCL](https://www.khronos.org/opencl/) standard.

## Building the CTS

The CTS supports Linux, Windows, macOS, and Android platforms. In particular,
GitHub Actions CI builds against Ubuntu 20.04, Windows-latest, and
macos-latest.

Compiling the CTS requires the following CMake configuration options to be set:

* `CL_INCLUDE_DIR` Points to the unified
  [OpenCL-Headers](https://github.com/KhronosGroup/OpenCL-Headers).
* `SPIRV_INCLUDE_DIR` Points to the unified
  [SPIRV-Headers](https://github.com/KhronosGroup/SPIRV-Headers).
* `CL_LIB_DIR` Directory containing the OpenCL library to build against.
* `SPIRV_TOOLS_TARGET_DIR` (Optional) Directory containing the target
  SPIRV-Tools CMake package used to link tests against the SPIRV-Tools library
  (e.g. `cl_khr_cooperative_matrix`). SPIRV-Tools is discovered in the
  following order (preferring `SPIRV-Tools-static`, then `SPIRV-Tools`, then
  `SPIRV-Tools-shared` when CMake targets are available):
  1. Existing CMake targets already defined in the build (e.g. when building
     the CTS via `add_subdirectory`).
  2. A `SPIRV-Tools` CMake package via `SPIRV_TOOLS_TARGET_DIR` or standard
     CMake package search paths.
  3. `pkg-config` (`SPIRV-Tools`) as a fallback.
* `SPIRV_TOOLS_DIR` Directory containing the `spirv-as` and `spirv-val` binaries
  to be used in the CTS build process. Alternatively, the location to these
  binaries can be provided via the `PATH` variable.
* `OPENCL_LIBRARIES` Name of the OpenCL library to link.

It is advised that the [OpenCL ICD-Loader](https://github.com/KhronosGroup/OpenCL-ICD-Loader)
is used as the OpenCL library to build against. Where `CL_LIB_DIR` points to a
build of the ICD loader and `OPENCL_LIBRARIES` is "OpenCL".

### Building CTS on Linux

This section provides an example of building CTS on a Linux platform. It includes steps for
cloning the necessary dependencies from GitHub, setting up the build configuration, and compiling
the project.

```sh
git clone https://github.com/KhronosGroup/OpenCL-CTS.git
git clone https://github.com/KhronosGroup/OpenCL-Headers.git
git clone https://github.com/KhronosGroup/SPIRV-Headers.git
git clone https://github.com/KhronosGroup/OpenCL-ICD-Loader.git
git clone https://github.com/KhronosGroup/SPIRV-Tools.git
git clone https://github.com/KhronosGroup/SPIRV-Headers.git SPIRV-Tools/external/spirv-headers
git clone https://github.com/google/effcee.git SPIRV-Tools/external/effcee
git clone https://github.com/google/re2.git SPIRV-Tools/external/re2


mkdir OpenCL-ICD-Loader/build
cmake -S OpenCL-ICD-Loader -B OpenCL-ICD-Loader/build \
      -DOPENCL_ICD_LOADER_HEADERS_DIR=$PWD/OpenCL-Headers
cmake --build ./OpenCL-ICD-Loader/build --config Release

mkdir SPIRV-Tools/build
cmake -S SPIRV-Tools -B SPIRV-Tools/build \
      -DCMAKE_INSTALL_PREFIX=$PWD/SPIRV-Tools/install \
      -DSPIRV_SKIP_TESTS=ON
cmake --build SPIRV-Tools/build --config Release
cmake --install SPIRV-Tools/build

mkdir OpenCL-CTS/build
cmake -S OpenCL-CTS -B OpenCL-CTS/build \
      -DCL_INCLUDE_DIR=$PWD/OpenCL-Headers \
      -DSPIRV_INCLUDE_DIR=$PWD/SPIRV-Headers \
      -DCL_LIB_DIR=$PWD/OpenCL-ICD-Loader/build \
      -DSPIRV_TOOLS_TARGET_DIR=$PWD/SPIRV-Tools/install/lib/cmake/SPIRV-Tools \
      -DSPIRV_TOOLS_DIR=$PWD/SPIRV-Tools/build/tools/ \
      -DOPENCL_LIBRARIES=OpenCL
cmake --build OpenCL-CTS/build --config Release
```
### Building CTS on Windows

On Windows, CTS can be built with the MSVC compiler by following the same instructions as for
Linux. However, certain math-related subtests are known to have issues when built with MSVC due
to precision limitations. For example, some `FP64` tests may fail because `long double` is treated
as equivalent to `double` in MSVC.

To avoid these issues, CTS can also be built using [MSYS2](https://www.msys2.org/) with MinGW-w64 (GCC) and Ninja.

When using GCC, all commands must be run from an MSYS2 MinGW64 shell. The required steps are:

  1. Install the required MSYS2 packages
  2. Clone source and dependencies
  3. Build the OpenCL-ICD-Loader
  4. Build SPIRV-Tools
  5. Build the OpenCL-CTS

An example of these steps can be found in the [github CI workflow](https://github.com/KhronosGroup/OpenCL-CTS/blob/main/.github/workflows/presubmit.yml) (job: `build-windows-msys2`).

## Running the CTS

A build of the CTS contains multiple executables representing the directories in
the `test_conformance` folder. Each of these executables contains sub-tests, and
possibly smaller granularities of testing within the sub-tests.

See the `--help` output on each executable for the list of sub-tests available,
as well as other options for configuring execution.

If the OpenCL library built against is the ICD Loader, and the vendor library to
be tested is not registered in the
[default ICD Loader location](https://github.com/KhronosGroup/OpenCL-ICD-Loader#registering-icds)
then the [OCL_ICD_FILENAMES](https://github.com/KhronosGroup/OpenCL-ICD-Loader#table-of-debug-environment-variables)
environment variable will need to be set for the ICD Loader to detect the OpenCL
library to use at runtime. For example, to run the basic tests on a Linux
platform:

```sh
OCL_ICD_FILENAMES=/path/to/vendor_lib.so ./test_basic
```

On Windows with GCC (MSYS2), the compiled executables must be run from a Windows
Command Prompt (cmd.exe) or PowerShell session. Running them directly from the
MSYS2 shell is not supported, as MSYS2 Bash may fail to launch the executables
(exit code 127) due to a known interoperability issue with PE binaries that
depend on system DLLs such as `OpenCL.dll`.

From cmd.exe:

```cmd
set PATH=C:\msys64\mingw64\bin;%PATH%
cd OpenCL-CTS\build\test_conformance\math_brute_force
test_bruteforce.exe
```

Alternatively, launch from the MSYS2 shell:

```sh
export PATH=/c/msys64/mingw64/bin:$PATH
cd ./OpenCL-CTS/build/test_conformance/math_brute_force
./test_bruteforce.exe
```

### Offline Compilation

Testing OpenCL drivers which do not have a runtime compiler can be done by using
additional command line arguments provided by the test harness for tests which
require compilation, these are:

* `--compilation-mode` Selects if OpenCL-C source code should be compiled using
  an external tool before being passed on to the OpenCL driver in that form for
  testing. Online is the default mode, but also accepts the values `spir-v`, and
  `binary`.

* `--compilation-cache-mode` Controls how the compiled OpenCL-C source code
  should be cached on disk.

* `--compilation-cache-path` Accepts a path to a directory where the compiled
  binary cache should be stored on disk.

* `--compilation-program` Accepts a path to an executable (default:
   cl_offline_compiler) invoked by the test harness to perform offline
   compilation of OpenCL-C source code.  This executable must match the
   [interface description](test_common/harness/cl_offline_compiler-interface.txt).

## Generating a Conformance Report

The Khronos [Conformance Process Document](https://members.khronos.org/document/dl/911)
details the steps required for a conformance submission.
In this repository [opencl_conformance_tests_full.csv](test_conformance/opencl_conformance_tests_full.csv)
defines the full list of tests which must be run for conformance. The output log
of which must be included alongside a filled in
[submission details template](test_conformance/submission_details_template.txt).

Utility script [run_conformance.py](test_conformance/run_conformance.py) can be
used to help generating the submission log, although it is not required.

Some rows in the test lists are conditional on the device type under test. Such
a row starts with a device type name, for example `CL_DEVICE_TYPE_CPU, Images
(Kernel CL_FILTER_LINEAR),...`, and is only required when a device of that type
is being tested. `run_conformance.py` skips these rows for other device types,
and a submission produced with any other tooling is expected to apply the same
rule. At present this applies to the `CL_FILTER_LINEAR` image tests, which are
required for CPU devices only.

Git [tags](https://github.com/KhronosGroup/OpenCL-CTS/tags) are used to define
the version of the repository conformance submissions are made against.

## Contributing

Contributions are welcome to the project from Khronos members and non-members
alike via GitHub Pull Requests (PR). Alternatively, if you've found a bug or have
a question please file an issue in the GitHub project. First time contributors
will be required to sign the Khronos Contributor License Agreement (CLA) before
their PR can be merged.

PRs to the repository are required to be `clang-format` clean to pass CI.
Developers can either use the `git-clang-format` tool locally to verify this
before contributing, or update their PR based on the diff provided by a failing
CI job.

## Running Targeted CI Tests on Pull Requests

To help verify fixes or check for regressions without running the entire
conformance test suite, our continuous integration pipeline allows contributors
to trigger specific tests on Pull Requests against supported OpenCL drivers
(such as `pocl`, `rusticl`, and `clvk`).

### How to Trigger Tests

Testing is triggered by adding a special tag to either your
**Pull Request description** or in any of your **commit messages**.

The CI parses the text for the following syntax:
- `[run-test: <command>]` - runs the test command across all drivers.
- `[run-test-<driver>: <command>]` - runs the test command only for the specified driver (e.g. `[run-test-pocl: <command>]`, `[run-test-rusticl: <command>]`, or `[run-test-clvk: <command>]`).

Multiple tags for a single Pull Request are supported.

### Examples

Run a test against all drivers:
```text
[run-test: test_bruteforce exp -w -1]
```

Run tests targeting specific drivers:
```text
[run-test-pocl: test_bruteforce exp -w -1]
[run-test-rusticl: test_basic simple_add]
[run-test-clvk: test_computeinfo]
```

### How Results Are Reported

For each triggered command, CI builds and runs the tests for both the PR and its
base commit against each requested driver (caching the base results per PR to
avoid rerunning the baseline on subsequent pushes) and compares the subtest
results directly:

- A bot posts a new PR comment for each run (referencing the PR HEAD and base
  commit SHAs) with a per-platform summary of regressions, fixes, added tests,
  and crashes (linking to each platform's execution logs) plus the full list of
  executed tests collapsed inside a `<details>` section.
- Test runs are indicative and keep the CI job green even when regressions,
  failing new tests, or test crashes occur.
