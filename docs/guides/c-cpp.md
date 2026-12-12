# Using Quintrit from C and C++

The library exposes a C99 ABI (`include/quintrit.h`) and a header-only C++11 wrapper (`include/quintrit.hpp`) over it.
The reference of every function is the header; this guide shows how to get the library, build against it and use it.
Full details are in the [`quintrit-c` README](../../rust/crates/quintrit-c/README.md).

There are two ways to get the library:

| | Prebuilt library of a release | Build from source |
|---|---|---|
| You need | a C or C++ compiler | Rust 1.98 or newer, a C or C++ compiler, CMake 3.14 or newer (optional) |
| Platforms | Linux x86-64 and ARM64 (glibc 2.35 or newer), Windows x86-64 | the same; macOS is not tested yet |
| NVIDIA GPU | no | yes, with the cargo feature `cuda` ([`gpu.md`](gpu.md)) |

## Use the prebuilt library

Download `quintrit-c-<platform>.tar.gz` (`.zip` for Windows) from the
[releases](https://github.com/velurex-labs/quintrit/releases) and unpack it. The archive holds:

| Path | Content |
|---|---|
| `README.txt` | the commands of this section, for the platform of the archive |
| `include/` | `quintrit.h` and `quintrit.hpp` |
| `lib/` | the shared and the static library |
| `lib/cmake/quintrit/` | the package file for `find_package(quintrit)` |
| `lib/pkgconfig/` | `quintrit.pc` for pkg-config (not on Windows) |
| `examples/` | the C and C++ examples with a `CMakeLists.txt` and, except on Windows, a `Makefile` |

The archives of release 0.2.0 hold only the headers and the libraries; the other files come with release 0.3.0 and later.

### Try the examples

On Linux, with a C and C++ compiler and GNU make:

```bash
curl -L https://github.com/velurex-labs/quintrit/releases/latest/download/quintrit-c-linux-x86_64.tar.gz | tar xz
cd quintrit-c-linux-x86_64/examples
make test                                       # builds everything and runs the two kernel examples
curl -L -o model.gguf https://huggingface.co/prism-ml/Ternary-Bonsai-1.7B-gguf/resolve/main/Ternary-Bonsai-1.7B-Q2_0.gguf
build/c_generate model.gguf                     # asks the model a question
build/cpp_generate model.gguf "Why is the sky blue?"
```

`make STATIC=1` links the static library instead and puts the programs into `build-static/`.

On Windows, with the MSVC compiler and CMake, in the directory of the unpacked archive (a model file as above):

```bat
cmake -S examples -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
build\Release\c_generate.exe model.gguf
```

CMake builds the same way on Linux. `-DQUINTRIT_STATIC=ON` links the examples with the static library. (`ctest
--test-dir` needs CMake 3.20 or newer; with an older version run `ctest` inside `build`.)

### Link your own program

In the commands below `$QUINTRIT` is the directory of the unpacked archive and `app.c` is your program.

**By hand, Linux:**

```bash
# shared library; the rpath lets the program find it when it starts
cc app.c -I"$QUINTRIT/include" -L"$QUINTRIT/lib" -lquintrit_c -Wl,-rpath,"$QUINTRIT/lib" -o app
# static library
cc app.c -I"$QUINTRIT/include" "$QUINTRIT/lib/libquintrit_c.a" -lpthread -ldl -lm -o app
# C++
c++ -std=c++11 app.cpp -I"$QUINTRIT/include" -L"$QUINTRIT/lib" -lquintrit_c -Wl,-rpath,"$QUINTRIT/lib" -o app
```

**By hand, Windows** (in an "x64 Native Tools Command Prompt"; `%QUINTRIT%` is the directory of the archive):

```bat
rem DLL: copy it next to the program, or put its directory on the PATH
cl /O2 /I"%QUINTRIT%\include" app.c "%QUINTRIT%\lib\quintrit_c.dll.lib"
copy "%QUINTRIT%\lib\quintrit_c.dll" .
rem static library
cl /O2 /I"%QUINTRIT%\include" app.c "%QUINTRIT%\lib\quintrit_c.lib" kernel32.lib ntdll.lib userenv.lib ws2_32.lib dbghelp.lib synchronization.lib
```

Add `/EHsc` for C++.

**Makefile** (GNU make; the recipe is the built-in rule of make):

```make
QUINTRIT := /opt/quintrit-c-linux-x86_64
CPPFLAGS := -I$(QUINTRIT)/include
LDFLAGS  := -L$(QUINTRIT)/lib -Wl,-rpath,$(QUINTRIT)/lib
LDLIBS   := -lquintrit_c

app: app.c
```

**CMake** (configure with `-DCMAKE_PREFIX_PATH=<directory of the archive>`):

```cmake
cmake_minimum_required(VERSION 3.14)
project(my_project C)

find_package(quintrit CONFIG REQUIRED)

add_executable(app app.c)
target_link_libraries(app PRIVATE quintrit::quintrit)      # or quintrit::quintrit_static

if(WIN32)                                                  # the DLL must be next to the program
  add_custom_command(TARGET app POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:quintrit::quintrit>" "$<TARGET_FILE_DIR:app>")
endif()
```

**pkg-config** (Linux):

```bash
export PKG_CONFIG_PATH="$QUINTRIT/lib/pkgconfig"
cc app.c $(pkg-config --cflags --libs quintrit) -Wl,-rpath,"$(pkg-config --variable=libdir quintrit)" -o app
```

The prebuilt library is built so that an internal error ends a call with `QUINTRIT_ERR_INTERNAL` instead of ending your
process.

## Build from source

The CMake project in [`rust/crates/quintrit-c`](../../rust/crates/quintrit-c/CMakeLists.txt) runs `cargo` and imports
the library as the targets `quintrit::quintrit` (shared) and `quintrit::quintrit_static`, the same names as those of
the prebuilt package. The `cargo` executable must be in the `PATH` (for example after `source ~/.cargo/env` when you use
rustup), or be passed with `-DQUINTRIT_CARGO=/path/to/cargo`.

```cmake
cmake_minimum_required(VERSION 3.14)
project(my_project CXX)

set(QUINTRIT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory(path/to/rust/crates/quintrit-c quintrit_c)

add_executable(app app.cpp)
target_compile_features(app PRIVATE cxx_std_11)
target_link_libraries(app PRIVATE quintrit::quintrit)  # or quintrit::quintrit_static
```

> [!NOTE]
> The first invocation of `cmake --build` compiles the Rust crates with Cargo (typically 1 to 2 minutes). Later builds
> are incremental, and Cargo returns almost at once when no Rust source has changed.

Without CMake, `cargo build --release -p quintrit-c` in `rust/` produces `quintrit_c.dll` (Windows),
`libquintrit_c.so` (Linux) or `libquintrit_c.dylib` (macOS) and the static library; `include/` of the crate holds the
headers.

The release profile of the workspace aborts on a panic. If your application must survive an internal error (the call
then returns `QUINTRIT_ERR_INTERNAL`), build with `--profile release-unwind`.

The examples of the repository build either way: from source, or against an unpacked release archive
(`-DQUINTRIT_PREBUILT=<directory>` with CMake, `make QUINTRIT=<directory>` with the Makefile).

```bash
cd examples
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

## Conventions

- Every function that can fail returns a status code; `QUINTRIT_OK` is 0. After a failure,
  `quintrit_last_error_message()` returns a message for the calling thread. `quintrit_status_string(code)` names the code.
- Handles are opaque and freed with the matching `_free`/`_close` function; freeing `NULL` is allowed.
- Structs have a `struct_size` field that you set to `sizeof` before the call, so that later versions can add fields.
- Check `quintrit_abi_version() == QUINTRIT_ABI_VERSION` once at start-up when you load the library dynamically.
- Loading a model is silent unless you pass `QUINTRIT_MODEL_OPEN_VERBOSE`.
- A session is used by one thread at a time; a model can be shared by several sessions.

## Kernel level: a matrix-vector product

In C99 using `quintrit.h`:

```c
#include "quintrit.h"

int32_t kernel;
size_t bytes;
quintrit_kernel_resolve(QUINTRIT_KERNEL_AUTO, &kernel);              /* best kernel of this CPU */
quintrit_tiled_size(kernel, rows, cols, &bytes);
uint8_t* packed = malloc(bytes);
quintrit_pack_matrix(kernel, trits, rows * cols, rows, cols, packed, bytes);   /* trits: int8 in {-1, 0, +1} */
quintrit_gemv_i32(kernel, packed, bytes, rows, cols, acts, cols, out, rows, /* threads */ 0);   /* exact */
```

In C++ using `quintrit.hpp`:

```cpp
#include "quintrit.hpp"

// trits: std::vector<int8_t> with values in {-1, 0, +1}; acts: std::vector<int8_t>
auto kernel = quintrit::resolve_kernel(quintrit::Kernel::Auto);
std::vector<uint8_t> packed = quintrit::pack_matrix(kernel, trits, rows, cols);
std::vector<int32_t> out = quintrit::gemv_i32(kernel, packed, rows, cols, acts);   // exact
```

`quintrit_gemv_f32` (and `quintrit::gemv_f32` in C++) returns `scale * (W·x)` as floats.
[`examples/c/gemv.c`](../../examples/c/gemv.c) and [`examples/cpp/gemv.cpp`](../../examples/cpp/gemv.cpp) are complete
programs with error handling and checks against a plain integer product.

## Format level: GGUF files

`quintrit_gguf_open` opens a file (bounds-checked); `quintrit_gguf_info`, `quintrit_gguf_tensor_at` and
`quintrit_gguf_tensor_find` describe it, `quintrit_gguf_metadata_string` and `_u64` read metadata, and
`quintrit_gguf_convert_tensor` converts a ternary tensor into the tiled layout of a kernel.

## Runtime level: generate text

```cpp
#include <iostream>
#include <string>

#include "quintrit.hpp"

int main() {
    quintrit::Model model("model.gguf");                  // throws quintrit::Error on failure
    quintrit::Session session = model.create_session();
    quintrit::GenerateOptions options;                    // greedy by default
    options.max_tokens = 64;
    const std::string prompt = model.format_chat({{"user", "What is ternary computing?"}});
    session.generate(prompt, options,
                     [](const char* text, std::size_t len) { std::cout.write(text, len); return true; });
}
```

Every model family has its own chat format: build the prompt with `format_chat` (`quintrit_model_format_chat` in C).
A generation ends at the end-of-sequence token of the model. The format of the `llama` architecture
(`quintrit_model_info`) instead goes on to the next turn, which starts with `###`: pass `###` as a stop sequence.
`options.keep_context` (`QUINTRIT_GENERATE_KEEP_CONTEXT`) continues the conversation of the session.

The C equivalent uses `quintrit_model_open`, `quintrit_session_create` and `quintrit_session_generate` with a callback
that returns 0 to continue. See [`examples/c/generate.c`](../../examples/c/generate.c) and
[`examples/cpp/generate.cpp`](../../examples/cpp/generate.cpp). `quintrit_model_tokenize` and
`quintrit_model_detokenize` convert between text and token ids.

On an NVIDIA GPU use `quintrit_model_open_gpu` (C; pass `QUINTRIT_GPU_EXACT` in `flags` for opt-in `Exact` mode, or `0`
for default `Fast` mode) or `quintrit::Model::open_gpu` (C++; `exact = true` for `Exact` mode) in place of `quintrit_model_open` /
`quintrit::Model`; the library must be built with GPU support, otherwise the call reports `QUINTRIT_ERR_UNSUPPORTED`.
The C interface runs the `I2_S` models on a GPU ([`gpu.md`](gpu.md)).
