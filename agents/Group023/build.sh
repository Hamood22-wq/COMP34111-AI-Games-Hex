
#!/bin/bash

set -e

cd "$(dirname "$0")"

echo "Building Group023 MCTS agent..."

g++ -std=c++17 -O3 -Wall -Wextra -Wpedantic \
    cpp/HexBoard.cpp \
    cpp/Heuristics.cpp \
    cpp/MCTS.cpp \
    cpp/main.cpp \
    -o cpp/hex_engine

echo "Build completed successfully."
