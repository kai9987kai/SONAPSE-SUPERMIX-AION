# Windows x64 & Windows ARM64 Native Memory-Mapped Runtime (`runtimes/windows`)

`runtimes/c99/aion_pico_runtime.c` compiles natively on Windows x64 and Windows ARM64 using Win32 read-only file mapping (`CreateFileW` + `CreateFileMappingW(PAGE_READONLY)` + `MapViewOfFile(FILE_MAP_READ)`) and Win32 performance/memory telemetry (`QueryPerformanceCounter`, `GetProcessMemoryInfo`).

## Build on Windows PowerShell

```powershell
# Using MSYS2 UCRT64 GCC or Clang:
gcc -std=c99 -O2 runtimes/c99/aion_pico_runtime.c runtimes/c99/aion_pico_cli.c -o runtimes/windows/aion_pico_cli.exe -lpsapi
.\runtimes\windows\aion_pico_cli.exe selftest models/upstream_baselines/ascent_core28_5k.pico
```

## Build Freestanding WebAssembly (`runtimes/wasm`)

```powershell
& "C:\Program Files\LLVM\bin\clang.exe" --target=wasm32 -std=c99 -O2 -nostdlib -DAION_WASM_FREESTANDING "-Wl,--no-entry" "-Wl,--export-dynamic" -o runtimes/wasm/aion_pico.wasm runtimes/c99/aion_pico_runtime.c
```
