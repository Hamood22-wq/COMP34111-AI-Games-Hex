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
constexpr double RAVE_BIAS = 0.5;

int opponent_of(int colour) {
    return colour == HexBoard::RED
        ? HexBoard::BLUE
        : HexBoard::RED;
}

int cell_index(const HexMove& move) {
    return move.x * HexBoard::SIZE + move.y;
}

struct PlayedMove {
    HexMove move;
    int colour;
};

struct Node {
    HexMove move;
    int player_just_moved;
    int history_size_at_creation;

    int visits = 0;
    double wins = 0.0;

    std::array<int, HexBoard::SIZE * HexBoard::SIZE>
        amaf_visits{};

    std::array<double, HexBoard::SIZE * HexBoard::SIZE>
        amaf_wins{};

    Node* parent = nullptr;

    std::vector<HexMove> untried_moves;
    std::vector<std::unique_ptr<Node>> children;

    Node(
        const HexBoard& board,
        HexMove move,
        int player_just_moved,
        Node* parent,
        int history_size
    )
        : move(move),
          player_just_moved(player_just_moved),
          history_size_at_creation(history_size),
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

    // The parent is choosing a move for the opponent
    // of the player who just made the child's move.
    double normal_win_rate =
        1.0 - (child.wins / child.visits);

    int id = cell_index(child.move);

    int rave_visits = parent.amaf_visits[id];

    double beta = 0.0;
    double rave_win_rate = normal_win_rate;

    if (rave_visits > 0) {
        rave_win_rate =
            1.0 - (
                parent.amaf_wins[id] / rave_visits
            );

        double v = child.visits;
        double a = rave_visits;
        double bias = RAVE_BIAS;

        beta = a / (
            v + a + 4.0 * v * a * bias * bias
        );
    }

    double blended_win_rate =
        (1.0 - beta) * normal_win_rate +
        beta * rave_win_rate;

    double exploration =
        EXPLORATION *
        std::sqrt(
            std::log(
                static_cast<double>(parent.visits)
            ) / child.visits
        );

    return blended_win_rate + exploration;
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

double local_move_score(
    const HexBoard& board,
    const HexMove& move,
    int colour
) {
    int opponent = opponent_of(colour);
    double score = 0.0;

    for (const HexMove& neighbour :
         board.neighbours(move.x, move.y)) {

        int value = board.at(neighbour.x, neighbour.y);

        if (value == colour) {
            score += 1.5;
        } else if (value == opponent) {
            score += 0.7;
        }
    }

    double centre = (HexBoard::SIZE - 1) / 2.0;

    double distance =
        std::abs(move.x - centre) +
        std::abs(move.y - centre);

    score -= 0.03 * distance;

    return score;
}


HexMove rollout_move(
    const HexBoard& board,
    int colour,
    std::mt19937& rng
) {
    std::vector<HexMove> moves = board.legal_moves();

    if (moves.empty()) {
        return {-1, -1};
    }

    std::shuffle(moves.begin(), moves.end(), rng);

    int candidate_count =
        std::min(8, static_cast<int>(moves.size()));

    HexMove best_move = moves[0];
    double best_score = -1e100;

    std::uniform_real_distribution<double> noise(-1.0, 1.0);

    for (int i = 0; i < candidate_count; ++i) {
        double score = local_move_score(
            board, moves[i], colour
        );

        score += noise(rng);

        if (score > best_score) {
            best_score = score;
            best_move = moves[i];
        }
    }

    return best_move;
}


int simulate_game(
    HexBoard board,
    int colour_to_move,
    std::mt19937& rng,
    std::vector<PlayedMove>& history
) {
    while (board.empty_count() > 0) {
        HexMove move = rollout_move(
            board, colour_to_move, rng
        );

        if (move.x < 0 ||
            !board.play(move, colour_to_move)) {
            break;
        }

        history.push_back({move, colour_to_move});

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
        nullptr,
        0
    );

    // Rank opening moves using our connection heuristics.
    std::vector<ScoredMove> root_ranking =
        Heuristics::rank_moves(board, colour);

    root.untried_moves.clear();

    for (const ScoredMove& scored : root_ranking) {
        root.untried_moves.push_back(scored.move);
    }

    for (int iteration = 0;
         iteration < simulations_;
         ++iteration) {

        HexBoard simulation_board = board;
        std::vector<PlayedMove> history;

        Node* node = &root;
        int player_to_move = colour;

        // 1. Selection
        while (node->untried_moves.empty() &&
               !node->children.empty()) {

            node = best_child(*node);

            if (!simulation_board.play(
                    node->move,
                    node->player_just_moved)) {
                break;
            }

            history.push_back({
                node->move,
                node->player_just_moved
            });

            player_to_move =
                opponent_of(node->player_just_moved);

            if (simulation_board.winner() != HexBoard::EMPTY) {
                break;
            }
        }

        // 2. Expansion
        if (!node->untried_moves.empty() &&
            simulation_board.winner() == HexBoard::EMPTY) {

        int selected = 0;

        // Expand the highest-ranked root move first.
        // Keep random expansion for deeper tree nodes.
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

            simulation_board.play(move, player_to_move);

            history.push_back({move, player_to_move});

            auto child = std::make_unique<Node>(
                simulation_board,
                move,
                player_to_move,
                node,
                static_cast<int>(history.size())
            );

            Node* child_pointer = child.get();

            node->children.push_back(std::move(child));

            node = child_pointer;
            player_to_move = opponent_of(player_to_move);
        }

        // 3. Simulation
        int result = simulation_board.winner();

        if (result == HexBoard::EMPTY) {
            result = simulate_game(
                simulation_board,
                player_to_move,
                rng,
                history
            );
        }

        // 4. Backpropagation, including RAVE statistics
        while (node != nullptr) {
            ++node->visits;

            if (result == node->player_just_moved) {
                node->wins += 1.0;
            } else if (result == HexBoard::EMPTY) {
                node->wins += 0.5;
            }

            // At this node, the next player to move is
            // the opponent of the player who just moved.
            int amaf_colour =
                opponent_of(node->player_just_moved);

            for (int i = node->history_size_at_creation;
                 i < static_cast<int>(history.size());
                 ++i) {

                if (history[i].colour != amaf_colour) {
                    continue;
                }

                int id = cell_index(history[i].move);

                ++node->amaf_visits[id];

                if (result == amaf_colour) {
                    node->amaf_wins[id] += 1.0;
                } else if (result == HexBoard::EMPTY) {
                    node->amaf_wins[id] += 0.5;
                }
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

    return best != nullptr ? best->move : legal.front();
}
