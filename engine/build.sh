#!/bin/sh
# Builds the fast engine. The add-on carries both files inside itself (ENGINE_FILES).
# Windows (from any system, with Zig: pip install ziglang)
python3 -m ziglang cc -target x86_64-windows-gnu -O3 -s -shared -o cp77_engine.dll cp77_engine.c
# Linux
gcc -O3 -march=x86-64-v2 -s -fPIC -shared -o cp77_engine.so cp77_engine.c -lpthread -lm
