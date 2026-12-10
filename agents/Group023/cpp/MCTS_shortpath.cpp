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

// Rank root moves only by changes in connection costs.
// Cap unreachable costs at one more than the number of board cells.
int bounded_path_cost(const HexBoard& board, int colour) {
    return std::min(board.shortest_path_cost(colour),
                    HexBoard::SIZE * HexBoard::SIZE + 1);
}

void rank_root_moves(const HexBoard& board, int colour,
                     std::vector<HexMove>& moves, std::mt19937& rng) {
    const int opponent = opponent_of(colour);
    const int own_before = bounded_path_cost(board, colour);
    const int opp_before = bounded_path_cost(board, opponent);

    // Randomise ties rather than systematically preferring one board edge.
    std::shuffle(moves.begin(), moves.end(), rng);
    std::vector<ScoredMove> ranked;
    ranked.reserve(moves.size());
    for (const HexMove& move : moves) {
        HexBoard next = board;
        next.play(move, colour);
        const double score =
            5.0 * (own_before - bounded_path_cost(next, colour)) +
            4.0 * (bounded_path_cost(next, opponent) - opp_before);
        ranked.push_back({move, score});
    }
    std::stable_sort(ranked.begin(), ranked.end(),
        [](const ScoredMove& a, const ScoredMove& b) {
            return a.score > b.score;
        });
    moves.clear();
    for (const ScoredMove& entry : ranked) {
        moves.push_back(entry.move);
    }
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

    rank_root_moves(board, colour, root.untried_moves, rng);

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

            // Ranked expansion at the root; random expansion elsewhere.
            int selected = 0;
            if (node != &root) {
                std::uniform_int_distribution<int> distribution(
                    0, static_cast<int>(node->untried_moves.size()) - 1);
                selected = distribution(rng);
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
