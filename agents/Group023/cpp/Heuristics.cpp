#include "Heuristics.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace Heuristics {

bool find_winning_move(
    const HexBoard& board,
    int colour,
    HexMove& result
) {
    for (const HexMove& move : board.legal_moves()) {
        HexBoard test = board;

        if (test.play(move, colour) &&
            test.has_connection(colour)) {
            result = move;
            return true;
        }
    }

    return false;
}

bool find_forced_block(
    const HexBoard& board,
    int colour,
    HexMove& result
) {
    int opponent = (colour == HexBoard::RED)
        ? HexBoard::BLUE
        : HexBoard::RED;

    int threats = 0;

    for (const HexMove& move : board.legal_moves()) {
        HexBoard test = board;

        if (test.play(move, opponent) &&
            test.has_connection(opponent)) {

            result = move;
            ++threats;

            if (threats > 1) {
                return false;
            }
        }
    }

    return threats == 1;
}

double evaluate_move(
    const HexBoard& board,
    const HexMove& move,
    int colour
) {
    if (!board.is_legal(move)) {
        return -1e9;
    }

    const int opponent = (colour == HexBoard::RED)
        ? HexBoard::BLUE
        : HexBoard::RED;

    const int own_before = board.shortest_path_cost(colour);
    const int opp_before = board.shortest_path_cost(opponent);

    HexBoard next = board;

    if (!next.play(move, colour)) {
        return -1e9;
    }

    // An immediate win is always the best move.
    if (next.has_connection(colour)) {
        return 1e8;
    }

    const int own_after = next.shortest_path_cost(colour);
    const int opp_after = next.shortest_path_cost(opponent);

    // Reward moves that improve our route and obstruct theirs.
    double score = 0.0;

    score += 5.0 * (own_before - own_after);
    score += 4.0 * (opp_after - opp_before);

    // Reward connections with existing friendly stones.
    // Penalise moves placed next to enemy stones only slightly:
    // these can still be important defensive moves.
    int friendly_neighbours = 0;
    int enemy_neighbours = 0;

    for (const HexMove& neighbour :
         next.neighbours(move.x, move.y)) {

        int value = next.at(neighbour.x, neighbour.y);

        if (value == colour) {
            ++friendly_neighbours;
        } else if (value == opponent) {
            ++enemy_neighbours;
        }
    }

    score += 0.65 * friendly_neighbours;
    score += 0.15 * enemy_neighbours;

    // Small positional preference for the central region.
    // This is deliberately weak: connection strategy matters more.
    double centre_x = (HexBoard::SIZE - 1) / 2.0;
    double centre_y = (HexBoard::SIZE - 1) / 2.0;

    double distance_from_centre =
        std::abs(move.x - centre_x) +
        std::abs(move.y - centre_y);

    score -= 0.025 * distance_from_centre;

    return score;
}

std::vector<ScoredMove> rank_moves(
    const HexBoard& board,
    int colour
) {
    std::vector<ScoredMove> ranked;

    for (const HexMove& move : board.legal_moves()) {
        ranked.push_back({
            move,
            evaluate_move(board, move, colour)
        });
    }

    std::sort(
        ranked.begin(),
        ranked.end(),
        [](const ScoredMove& a, const ScoredMove& b) {
            return a.score > b.score;
        }
    );

    return ranked;
}

}
