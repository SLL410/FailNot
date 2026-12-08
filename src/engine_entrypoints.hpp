#pragma once

#if defined(_WIN32)
#  if defined(G4_ENGINE_BUILDING_DLL)
#    define G4_ENGINE_API __declspec(dllexport)
#  else
#    define G4_ENGINE_API __declspec(dllimport)
#  endif
#else
#  define G4_ENGINE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

G4_ENGINE_API int failnot_infer_main(int argc, char** argv);
G4_ENGINE_API int failnot_server_main(int argc, char** argv);
G4_ENGINE_API int failnot_engine_bench_main(int argc, char** argv);

#ifdef __cplusplus
}
#endif
