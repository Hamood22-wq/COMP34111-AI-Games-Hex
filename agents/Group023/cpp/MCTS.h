#ifndef MCTS_H
#define MCTS_H

#include "HexBoard.h"

#include <cstdint>
#include <random>

class MCTS {
public:
    explicit MCTS(
        int simulations = 2000,
        std::uint32_t seed = 42
    );

    HexMove choose_move(
        const HexBoard& board,
        int colour
    );

private:
    int simulations_;
    std::uint32_t seed_;
    std::mt19937 rng_;
};

#endif
