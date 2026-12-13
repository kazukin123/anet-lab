<!-- translated-from: 011_source_layout.jp.md blob:23705bdd4784baea2ede4115f01bf4d0930b25b5 date:2026-12-13 progress:done -->
# Source Layout and Library Boundaries

## Libraries and Applications

| Location | Responsibilities and dependencies |
|---|---|
| `src/core/base/` | Contracts and shared implementations for Agent, Env, NN, ReplayBuffer, and Observer. Its direct dependencies are external libraries |
| `src/env/` | Implementations and initialization functions for each environment. They use the public headers of the base library |
| `src/env/` | Implementations and initialization functions for each environment. They use the public headers of the base library |
| `src/apps/runner/` | Build inputs for Runner. Runner calls the base library, each Agent family, and the public initialization functions of the Envs |
| `src/apps/metrics-viewer/` | Metrics Viewer sources and Maven build inputs |

The contracts of the public headers placed in `include/anet/` are listed in the [extension point table](010_framework_overview.en.md#43-extension-points). Each library's `src/` holds its implementation and internal headers.

## Adding Envs and Agents from an external build

A build that includes anet-lab with `add_subdirectory` can add its own Envs and Agents to Runner by setting these three variables before including the project.

| Variable | Value |
|---|---|
| `ANET_RUNNER_EXTRA_LIBS` | List of libraries (targets) to link into Runner |
| `ANET_RUNNER_EXTRA_INIT_HEADER` | Header declaring the registration function. Use a name reachable through the public include paths of those libraries |
| `ANET_RUNNER_EXTRA_INIT` | Name of the registration function. It takes no arguments and may be namespace-qualified |

Runner calls this function once after the public initialization functions for the framework, each Agent family and the Envs. Set all three variables together. Setting only some of them causes CMake configuration to fail.

```cmake
set(ANET_RUNNER_EXTRA_LIBS my-modules)
set(ANET_RUNNER_EXTRA_INIT_HEADER "my/modules.hpp")
set(ANET_RUNNER_EXTRA_INIT my::InitModules)
add_subdirectory(anet-lab)
```

In this build, Runner is written to `apps/runner/bin/<configuration>/` in the top-level project. Runner reads configuration from `apps/runner/config/` and data from `data/` in that project.

## Tests

Unit tests are placed in the library they test. When a test uses another library, it goes through that library's public headers and test-only interface.
Headers for the test-only interface live in `src/core/base/include/anet/test/`, and its implementation lives in `src/core/base/src_testing/`.
`anet-core-testing` defines `ANET_TEST_SUPPORT` for the tests that link it, and provides small Network assembly, reference computations, and stand-in Agents.

A test that uses multiple libraries is placed in the library that is its subject, with the other parties composed of stand-ins. When the combination itself is the subject, a dedicated test application is placed under `src/apps/`. Shipped configuration and validation resources are readable from the repository root.

Check target and include dependencies with the [RFD0182 validation resources](../../src/core/base/testdata/rfd0182/README.md#%E3%83%A9%E3%82%A4%E3%83%96%E3%83%A9%E3%83%AA%E3%81%AE%E4%BE%9D%E5%AD%98).

Check data migration and placement with the [RFD0182 migration validation](../../src/core/base/testdata/rfd0182/README.md#%E5%AE%9F%E6%A9%9F%E3%81%AE%E3%83%87%E3%83%BC%E3%82%BF%E3%82%92%E7%A7%BB%E3%81%99%E5%89%8D%E3%81%AE%E7%A2%BA%E8%AA%8D).

## Output Locations

CMake and Maven intermediate files are placed in `out/build/`. Unit test executables and shared DLLs are written to `out/test/<configuration>/`.
Runner and GUI tests are written to `apps/runner/bin/<configuration>/`, and the Metrics Viewer jar is written to `apps/metrics-viewer/bin/`.
