
#include "MCTS.h"
#include "Heuristics.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

constexpr double EXPLORATION = 1.41421356237;

#ifndef LADDER_WEIGHT
#define LADDER_WEIGHT 3.0
#endif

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

// -----------------------------------------------------------------------------
// First-pass ladder move guidance.
// This is a move-prioritisation heuristic, not a proven ladder solver.
// -----------------------------------------------------------------------------

int forward_escape_options(
    const HexBoard& board,
    const HexMove& target,
    int target_colour
) {
    int count = 0;

    // RED connects top-to-bottom (x axis); BLUE connects left-to-right (y).
    const bool toward_low_edge =
        target_colour == HexBoard::RED
            ? target.x <= (HexBoard::SIZE - 1) / 2
            : target.y <= (HexBoard::SIZE - 1) / 2;

    for (const HexMove& n : board.neighbours(target.x, target.y)) {
        if (board.at(n.x, n.y) != HexBoard::EMPTY) {
            continue;
        }

        bool advances = false;

        if (target_colour == HexBoard::RED) {
            advances = toward_low_edge ? n.x < target.x : n.x > target.x;
        } else {
            advances = toward_low_edge ? n.y < target.y : n.y > target.y;
        }

        if (advances) {
            ++count;
        }
    }

    return count;
}

double ladder_pressure_score(
    const HexBoard& board,
    const HexMove& candidate,
    int colour
) {
    if (!board.is_legal(candidate)) {
        return 0.0;
    }

    const int enemy = opponent_of(colour);

    HexBoard after = board;

    if (!after.play(candidate, colour)) {
        return 0.0;
    }

    double score = 0.0;

    for (const HexMove& n : after.neighbours(candidate.x, candidate.y)) {
        if (after.at(n.x, n.y) != enemy) {
            continue;
        }

        const int escapes = forward_escape_options(after, n, enemy);

        if (escapes == 0) {
            score += 0.15;
        } else if (escapes == 1) {
            score += 0.10;
        } else if (escapes == 2) {
            score += 0.035;
        }
    }

    return score;
}

int select_root_move_with_ladder_bias(
    const Node& node,
    const HexBoard& board,
    int colour,
    std::mt19937& rng
) {
    std::vector<double> weights;
    weights.reserve(node.untried_moves.size());

    double total = 0.0;

    for (const HexMove& move : node.untried_moves) {
        const double weight =
            1.0 + LADDER_WEIGHT * ladder_pressure_score(board, move, colour);

        weights.push_back(weight);
        total += weight;
    }

    std::uniform_real_distribution<double> distribution(0.0, total);

    double draw = distribution(rng);

    for (std::size_t i = 0; i < weights.size(); ++i) {
        draw -= weights[i];

        if (draw <= 0.0) {
            return static_cast<int>(i);
        }
    }

    return static_cast<int>(weights.size()) - 1;
}

HexMove rollout_move(
    const HexBoard& board,
    std::mt19937& rng
) {
    std::vector<HexMove> moves = board.legal_moves();

    if (moves.empty()) {
        return {-1, -1};
    }

    std::uniform_int_distribution<int> distribution(
        0,
        static_cast<int>(moves.size()) - 1
    );

    return moves[distribution(rng)];
}

int simulate_game(
    HexBoard board,
    int colour_to_move,
    std::mt19937& rng
) {
    while (board.empty_count() > 0) {
        HexMove move = rollout_move(board, rng);

        if (move.x < 0 || !board.play(move, colour_to_move)) {
            break;
        }

        if (board.has_connection(colour_to_move)) {
            return colour_to_move;
        }

        colour_to_move = opponent_of(colour_to_move);
    }

    return HexBoard::EMPTY;
}

// Constructor now matches MCTSBase.cpp exactly.
MCTS::MCTS(int simulations, std::uint32_t seed)
    : simulations_(simulations),
      seed_(std::random_device{}()),
      rng_(seed_) {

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
    HexMove tactical_move;

    if (Heuristics::find_winning_move(
            board, colour, tactical_move)) {
        return tactical_move;
    }

    if (Heuristics::find_forced_block(
            board, colour, tactical_move)) {
        return tactical_move;
    }

    // Uses the persistent RNG, just like the base implementation.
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

            int selected;

            if (node == &root) {
                selected = select_root_move_with_ladder_bias(
                    *node, board, colour, rng_
                );
            } else {
                std::uniform_int_distribution<int> distribution(
                    0,
                    static_cast<int>(node->untried_moves.size()) - 1
                );

                selected = distribution(rng_);
            }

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
                rng_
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

    std::vector<HexMove> legal = board.legal_moves();

    return best != nullptr ? best->move : legal.front();
}
