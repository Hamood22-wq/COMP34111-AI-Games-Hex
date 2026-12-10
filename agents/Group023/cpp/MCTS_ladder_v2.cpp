#include "MCTS.h"
#include "Heuristics.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

constexpr double EXPLORATION = 1.41421356237;
constexpr int LADDER_DEPTH = 4;
constexpr double RANDOM_PROBABILITY = 0.70;
constexpr double DEFENSIVE_WEIGHT = 0.5;
constexpr int ROLLOUT_CANDIDATES = 5;

int opponent_of(int colour) {
    return colour == HexBoard::RED
        ? HexBoard::BLUE
        : HexBoard::RED;
}

struct Node {
    HexMove move;
    int player_just_moved;

    int visits = 0;
    double wins = 0.0;

    Node* parent = nullptr;

    std::vector<HexMove> untried_moves;
    std::vector<std::unique_ptr<Node>> children;

    Node(
        const HexBoard& board,
        HexMove move,
        int player_just_moved,
        Node* parent
    )
        : move(move),
          player_just_moved(player_just_moved),
          parent(parent),
          untried_moves(board.legal_moves()) {
    }
};

double uct_score(
    const Node& parent,
    const Node& child
) {
    if (child.visits == 0) {
        return 1e9;
    }

    double win_rate =
        child.wins / child.visits;

    double exploration =
        EXPLORATION *
        std::sqrt(
            std::log(
                static_cast<double>(parent.visits)
            ) / child.visits
        );

    return win_rate + exploration;
}

Node* best_child(Node& node) {
    Node* best = nullptr;
    double best_score = -1e100;

    for (const auto& child : node.children) {
        double score = uct_score(node, *child);

        if (score > best_score) {
            best_score = score;
            best = child.get();
        }
    }

    return best;
}

int edge_distance(HexMove move, int colour) {
    int position;

    if (colour == HexBoard::RED) {
        position = move.x;
    } else {
        position = move.y;
    }

    return std::min(
        position,
        HexBoard::SIZE - 1 - position
    );
}

enum class LadderResult {
    ESCAPE,
    BLOCKED,
    UNKNOWN
};

LadderResult ladder_search(
    const HexBoard& board,
    HexMove tip,
    int colour,
    int depth
) {
    if (board.at(tip.x, tip.y) != colour) {
        return LadderResult::UNKNOWN;
    }

    if (edge_distance(tip, colour) == 0) {
        return LadderResult::ESCAPE;
    }

    if (edge_distance(tip, colour) != 1) {
        return LadderResult::UNKNOWN;
    }

    int opponent = opponent_of(colour);

    std::vector<HexMove> exits;

    // Find possible connections to the edge.
    for (const HexMove& neighbour :
         board.neighbours(tip.x, tip.y)) {

        if (edge_distance(neighbour, colour) != 0) {
            continue;
        }

        int value = board.at(
            neighbour.x,
            neighbour.y
        );

        if (value == colour) {
            return LadderResult::ESCAPE;
        }

        if (value == HexBoard::EMPTY) {
            exits.push_back(neighbour);
        }
    }

    // Opponent cannot block both exits in one turn.
    if (exits.size() >= 2) {
        return LadderResult::ESCAPE;
    }

    // No remaining immediate edge connection.
    if (exits.empty()) {
        return LadderResult::BLOCKED;
    }

    if (depth <= 0) {
        return LadderResult::UNKNOWN;
    }

    // Simulate the opponent blocking the only exit.
    HexBoard blocked_board = board;

    HexMove blocked_cell = exits.front();

    blocked_board.play(blocked_cell, opponent);

    bool unknown_found = false;

    // Try extending sideways along the second row.
    for (const HexMove& next :
         blocked_board.neighbours(tip.x, tip.y)) {

        if (edge_distance(next, colour) != 1) {
            continue;
        }

        if (!blocked_board.is_legal(next)) {
            continue;
        }

        HexBoard extended_board = blocked_board;

        extended_board.play(next, colour);

        LadderResult result = ladder_search(
            extended_board,
            next,
            colour,
            depth - 1
        );

        if (result == LadderResult::ESCAPE) {
            return LadderResult::ESCAPE;
        }

        if (result == LadderResult::UNKNOWN) {
            unknown_found = true;
        }
    }

    if (unknown_found) {
        return LadderResult::UNKNOWN;
    }

    return LadderResult::BLOCKED;
}

double ladder_score(
    const HexBoard& board,
    HexMove move,
    int colour
) {
    if (!board.is_legal(move)) {
        return 0.0;
    }

    int distance = edge_distance(move, colour);

    if (distance > 1) {
        return 0.0;
    }

    int friendly_chain = 0;
    int friendly_edge = 0;
    int empty_edge = 0;

    for (const HexMove& neighbour :
         board.neighbours(move.x, move.y)) {

        int value = board.at(
            neighbour.x,
            neighbour.y
        );

        int neighbour_distance =
            edge_distance(neighbour, colour);

        if (value == colour &&
            neighbour_distance == 1) {

            friendly_chain++;
        }

        if (neighbour_distance == 0) {

            if (value == colour) {
                friendly_edge++;
            }

            if (value == HexBoard::EMPTY) {
                empty_edge++;
            }
        }
    }

    // Ignore moves unrelated to an existing chain.
    if (friendly_chain == 0) {
        return 0.0;
    }

    // Complete a direct edge connection.
    if (distance == 0) {
        return 3.0;
    }

    // Already connects to a friendly edge stone.
    if (friendly_edge > 0) {
        return 2.0;
    }

    // Two exits form a locally secure connection.
    if (empty_edge >= 2) {
        return 2.0;
    }

    // No immediate escape route.
    if (empty_edge == 0) {
        return -2.0;
    }

    // One exit: investigate the forced ladder.
    HexBoard test_board = board;

    test_board.play(move, colour);

    LadderResult result = ladder_search(
        test_board,
        move,
        colour,
        LADDER_DEPTH
    );

    switch (result) {

        case LadderResult::ESCAPE:
            return 4.0;

        case LadderResult::BLOCKED:
            return -3.0;

        case LadderResult::UNKNOWN:
            return 0.0;
    }

    return 0.0;
}

double evaluate_ladder_move(
    const HexBoard& board,
    HexMove move,
    int colour
) {
    double attack_score = ladder_score(
        board,
        move,
        colour
    );

    double opponent_score = ladder_score(
        board,
        move,
        opponent_of(colour)
    );

    double defence_score =
        std::max(0.0, opponent_score);

    return attack_score +
           DEFENSIVE_WEIGHT * defence_score;
}

HexMove rollout_move(
    const HexBoard& board,
    int colour,
    std::mt19937& rng
) {
    std::vector<HexMove> moves =
        board.legal_moves();

    if (moves.empty()) {
        return {-1, -1};
    }

    std::uniform_int_distribution<int> distribution(
        0,
        static_cast<int>(moves.size()) - 1
    );

    std::bernoulli_distribution random_move(
        RANDOM_PROBABILITY
    );

    if (random_move(rng)) {
        return moves[distribution(rng)];
    }

    HexMove best_move = moves[distribution(rng)];

    double best_score = evaluate_ladder_move(
        board,
        best_move,
        colour
    );

    for (int i = 1; i < ROLLOUT_CANDIDATES; ++i) {

        HexMove candidate = moves[distribution(rng)];

        double score = evaluate_ladder_move(
            board,
            candidate,
            colour
        );

        if (score > best_score) {
            best_score = score;
            best_move = candidate;
        }
    }

    return best_move;
}

int simulate_game(
    HexBoard board,
    int colour_to_move,
    std::mt19937& rng
) {
    while (board.empty_count() > 0) {
        HexMove move = rollout_move(board, colour_to_move, rng);

        if (move.x < 0 ||
            !board.play(move, colour_to_move)) {
            break;
        }

        if (board.has_connection(colour_to_move)) {
            return colour_to_move;
        }

        colour_to_move = opponent_of(colour_to_move);
    }

    return HexBoard::EMPTY;
}

}

MCTS::MCTS(int simulations, std::uint32_t seed)
    : simulations_(simulations),
      seed_(seed) {

    if (simulations_ <= 0) {
        throw std::invalid_argument(
            "MCTS simulations must be positive"
        );
    }
}

HexMove MCTS::choose_move(
    const HexBoard& board,
    int colour
) {
    if (colour != HexBoard::RED &&
        colour != HexBoard::BLUE) {
        throw std::invalid_argument("Invalid player colour");
    }

    std::vector<HexMove> legal = board.legal_moves();

    if (legal.empty()) {
        return {-1, -1};
    }

    HexMove tactical_move;

    if (Heuristics::find_winning_move(
            board, colour, tactical_move)) {
        return tactical_move;
    }

    if (Heuristics::find_forced_block(
            board, colour, tactical_move)) {
        return tactical_move;
    }

    std::mt19937 rng(seed_);

    Node root(
        board,
        {-1, -1},
        opponent_of(colour),
        nullptr
    );

    for (int iteration = 0;
         iteration < simulations_;
         ++iteration) {

        HexBoard simulation_board = board;

        Node* node = &root;
        int player_to_move = colour;

        while (node->untried_moves.empty() &&
               !node->children.empty()) {

            node = best_child(*node);

            if (!simulation_board.play(
                    node->move,
                    node->player_just_moved)) {
                break;
            }

            player_to_move =
                opponent_of(node->player_just_moved);

            if (simulation_board.winner() != HexBoard::EMPTY) {
                break;
            }
        }

        if (!node->untried_moves.empty() &&
            simulation_board.winner() == HexBoard::EMPTY) {

            std::uniform_int_distribution<int> distribution(
                0,
                static_cast<int>(
                    node->untried_moves.size()
                ) - 1
            );

            int selected = distribution(rng);

            HexMove move = node->untried_moves[selected];

            node->untried_moves.erase(
                node->untried_moves.begin() + selected
            );

            simulation_board.play(move, player_to_move);

            auto child = std::make_unique<Node>(
                simulation_board,
                move,
                player_to_move,
                node
            );

            Node* child_pointer = child.get();

            node->children.push_back(std::move(child));

            node = child_pointer;
            player_to_move = opponent_of(player_to_move);
        }

        int result = simulation_board.winner();

        if (result == HexBoard::EMPTY) {
            result = simulate_game(
                simulation_board,
                player_to_move,
                rng
            );
        }

        while (node != nullptr) {
            ++node->visits;

            if (result == node->player_just_moved) {
                node->wins += 1.0;
            } else if (result == HexBoard::EMPTY) {
                node->wins += 0.5;
            }

            node = node->parent;
        }
    }

    Node* best = nullptr;

    for (const auto& child : root.children) {
        if (best == nullptr ||
            child->visits > best->visits) {
            best = child.get();
        }
    }

    return best != nullptr ? best->move : legal.front();
}