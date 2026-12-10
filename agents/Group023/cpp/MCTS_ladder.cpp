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

    int opponent = opponent_of(colour);

    int friendly_chain = 0;
    int friendly_edge = 0;
    int blocked_edge = 0;
    int empty_edge = 0;

    for (const HexMove& neighbour :
         board.neighbours(move.x, move.y)) {

        int value = board.at(
            neighbour.x,
            neighbour.y
        );

        int neighbour_distance =
            edge_distance(neighbour, colour);

        if (neighbour_distance == 0) {
            if (value == opponent) {
                blocked_edge++;
            } else if (value == colour) {
                friendly_edge++;
            } else {
                empty_edge++;
            }
        }

        if (neighbour_distance == 1 &&
            value == colour) {
            friendly_chain++;
        }
    }

    double score = 0.0;

    // Connect an existing second-row chain
    // directly to the target edge.
    if (distance == 0 && friendly_chain > 0) {
        score += 5.0;
    }

    // Evaluate a second-row extension.
    if (distance == 1 && friendly_chain > 0) {

        if (friendly_edge > 0) {
            score += 4.0;
        } else if (empty_edge >= 2) {
            score += 3.0;
        } else if (empty_edge == 1) {
            score += 1.0;
        } else if (blocked_edge > 0) {
            score -= 2.0;
        }
    }

    return score;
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

    // 30% probability of a purely random move.
    std::bernoulli_distribution random_move(0.30);

    if (random_move(rng)) {
        return moves[distribution(rng)];
    }

    // Start with one random candidate.
    HexMove best_move = moves[distribution(rng)];

    double best_score =
        ladder_score(board, best_move, colour);

    // Evaluate four additional random candidates.
    for (int i = 0; i < 4; ++i) {

        HexMove candidate =
            moves[distribution(rng)];

        double score =
            ladder_score(board, candidate, colour);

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