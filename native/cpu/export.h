#ifndef ALKALICHI_CPU_EXPORT_H
#define ALKALICHI_CPU_EXPORT_H

// The library builds with hidden visibility (CMakeLists.txt); the C ABI functions opt back in.
#define AK_EXPORT __attribute__((visibility("default")))

#endif // ALKALICHI_CPU_EXPORT_H
