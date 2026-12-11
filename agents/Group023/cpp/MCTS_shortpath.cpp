
#include "MCTS.h"
#include "Heuristics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

constexpr double EXPLORATION = 1.41421356237;
constexpr double ATTACK_WEIGHT = 5.0;
constexpr double DEFENCE_WEIGHT = 4.0;
constexpr double PROGRESSIVE_BIAS = 0.25;

using RootScores = std::array<double, HexBoard::SIZE * HexBoard::SIZE>;

int cell_index(const HexMove& move) {
    return move.x * HexBoard::SIZE + move.y;
}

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

    // Only root children receive a nonzero heuristic score.
    double heuristic_score = 0.0;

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

    // Progressive bias guides early visits and decreases
    // as more simulation evidence becomes available.
    const double bias =
        PROGRESSIVE_BIAS * child.heuristic_score /
        (child.visits + 1.0);

    return win_rate + exploration + bias;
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

// Cap unreachable path costs at one more than
// the total number of cells on the board.
int bounded_path_cost(
    const HexBoard& board,
    int colour
) {
    return std::min(
        board.shortest_path_cost(colour),
        HexBoard::SIZE * HexBoard::SIZE + 1
    );
}

// Calculate, rank and normalise shortest-path scores
// for every legal root move.
RootScores rank_root_moves(
    const HexBoard& board,
    int colour,
    std::vector<HexMove>& moves,
    std::mt19937& rng
) {
    RootScores scores{};

    const int opponent = opponent_of(colour);

    const int own_before =
        bounded_path_cost(board, colour);

    const int opp_before =
        bounded_path_cost(board, opponent);

    // Randomise ties to avoid favouring a board edge.
    std::shuffle(moves.begin(), moves.end(), rng);

    std::vector<ScoredMove> ranked;
    ranked.reserve(moves.size());

    for (const HexMove& move : moves) {
        HexBoard next = board;
        next.play(move, colour);

        const int own_after =
            bounded_path_cost(next, colour);

        const int opp_after =
            bounded_path_cost(next, opponent);

        const double attack =
            ATTACK_WEIGHT *
            (own_before - own_after);

        const double defence =
            DEFENCE_WEIGHT *
            (opp_after - opp_before);

        const double score = attack + defence;

        ranked.push_back({move, score});
    }

    // Sort moves from highest to lowest heuristic score.
    std::stable_sort(
        ranked.begin(),
        ranked.end(),
        [](const ScoredMove& a, const ScoredMove& b) {
            return a.score > b.score;
        }
    );

    if (ranked.empty()) {
        return scores;
    }

    // Min-max normalisation.
    const double max_score = ranked.front().score;
    const double min_score = ranked.back().score;

    const double range = max_score - min_score;

    moves.clear();

    for (const ScoredMove& entry : ranked) {
        moves.push_back(entry.move);

        // Convert the raw heuristic score to [0, 1].
        // If all moves have equal scores, leave bias at zero.
        if (range > 0.0) {
            scores[cell_index(entry.move)] =
                (entry.score - min_score) / range;
        }
    }

    return scores;
}

// Standard random rollout policy.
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

} // namespace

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
        throw std::invalid_argument(
            "Invalid player colour"
        );
    }

    std::vector<HexMove> legal = board.legal_moves();

    if (legal.empty()) {
        return {-1, -1};
    }

    HexMove tactical_move;

    // Play an immediate winning move if available.
    if (Heuristics::find_winning_move(
            board, colour, tactical_move)) {
        return tactical_move;
    }

    // Block an immediate opponent winning move.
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

    // Rank root moves and retain their normalised scores.
    const RootScores root_scores =
        rank_root_moves(
            board,
            colour,
            root.untried_moves,
            rng
        );

    for (int iteration = 0;
         iteration < simulations_;
         ++iteration) {

        HexBoard simulation_board = board;

        Node* node = &root;
        int player_to_move = colour;

        // 1. SELECTION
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

            if (simulation_board.winner() !=
                HexBoard::EMPTY) {
                break;
            }
        }

        // 2. EXPANSION
        if (!node->untried_moves.empty() &&
            simulation_board.winner() == HexBoard::EMPTY) {

            // Expand ranked moves at the root.
            // Use random expansion for deeper nodes.
            int selected = 0;

            if (node != &root) {
                std::uniform_int_distribution<int> distribution(
                    0,
                    static_cast<int>(
                        node->untried_moves.size()
                    ) - 1
                );

                selected = distribution(rng);
            }

            HexMove move = node->untried_moves[selected];

            node->untried_moves.erase(
                node->untried_moves.begin() + selected
            );

            simulation_board.play(
                move,
                player_to_move
            );

            auto child = std::make_unique<Node>(
                simulation_board,
                move,
                player_to_move,
                node
            );

            // Store the normalised shortest-path score
            // in each root child for progressive bias.
            //
            // Deeper nodes retain a score of zero because
            // the board and player perspective have changed.
            if (node == &root) {
                child->heuristic_score =
                    root_scores[cell_index(move)];
            }

            Node* child_pointer = child.get();

            node->children.push_back(
                std::move(child)
            );

            node = child_pointer;

            player_to_move =
                opponent_of(player_to_move);
        }

        // 3. SIMULATION
        int result = simulation_board.winner();

        if (result == HexBoard::EMPTY) {
            result = simulate_game(
                simulation_board,
                player_to_move,
                rng
            );
        }

        // 4. BACKPROPAGATION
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

    // Select the most visited root child.
    Node* best = nullptr;

    for (const auto& child : root.children) {
        if (best == nullptr ||
            child->visits > best->visits) {
            best = child.get();
        }
    }

    return best != nullptr
        ? best->move
        : legal.front();
}
