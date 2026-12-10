#ifndef HEURISTICS_H
#define HEURISTICS_H

#include "HexBoard.h"

#include <vector>

struct ScoredMove {
    HexMove move;
    double score;
};

namespace Heuristics {

    // Find a move that wins immediately, if one exists.
    bool find_winning_move(
        const HexBoard& board,
        int colour,
        HexMove& result
    );

    // Find the opponent's only immediate winning move.
    // Returns true only when there is exactly one threat to block.
    bool find_forced_block(
        const HexBoard& board,
        int colour,
        HexMove& result
    );

    // Evaluate the strategic value of a candidate move.
    double evaluate_move(
        const HexBoard& board,
        const HexMove& move,
        int colour
    );

    // Return legal moves ordered from strongest to weakest.
    std::vector<ScoredMove> rank_moves(
        const HexBoard& board,
        int colour
    );
}

#endif
