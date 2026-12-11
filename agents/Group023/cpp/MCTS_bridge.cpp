#include "MCTS.h"
#include "Heuristics.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

constexpr double EXPLORATION = 1.41421356237; //root 2

constexpr double BRIDGE_PRESERVE = -10;
constexpr double BRIDGE_COMPLETE = 10;
constexpr double OP_BRIDGE_AVOID = -5;
constexpr double OP_BRIDGE_BLOCK = 5;

struct Bridge {
    HexMove endpoint1;
    HexMove endpoint2;
    HexMove gap1;
    HexMove gap2;
    int colour;
};

int opponent_of(int colour) {
    return colour == HexBoard::RED
        ? HexBoard::BLUE
        : HexBoard::RED;
}

std::vector<Bridge> find_bridges(const HexBoard& board) {
    std::vector<Bridge> found;

    for (int x = 0; x < HexBoard::SIZE; x++) {
        for (int y = 0; y < HexBoard::SIZE; y++) {
            int colour = board.at(x, y);

            if (colour == HexBoard::EMPTY) {
                continue;
            }

            for (const HexMove& endpoint : board.bridges(x, y)) {
                int ex = endpoint.x;
                int ey = endpoint.y;

                if (board.at(ex, ey) != colour) {
                    continue;
                }

                //this avoids using both directions of bridge detection
                int first_index = x * HexBoard::SIZE + y;
                int second_index = ex * HexBoard::SIZE + ey;

                if (first_index >= second_index) {
                    continue;
                }

                std::vector<HexMove> common;

                const auto& neighbours1 = board.neighbours(x, y);
                const auto& neighbours2 = board.neighbours(ex, ey);

                //finds gaps for bridge using neighbour overlap
                for (const HexMove& n1 : neighbours1) {
                    for (const HexMove& n2 : neighbours2) {
                        if (n1.x == n2.x && n1.y == n2.y) {
                            common.push_back(n1);
                            break;
                        }
                    }
                }

                if (common.size() != 2) {
                    continue;
                }

                //add to list of bridges
                found.push_back({
                    {x, y},
                    {ex, ey},
                    common[0],
                    common[1],
                    colour
                });
            }
        }
    }

    return found;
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

double uct_score(const Node& parent, const Node& child) {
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

double bridge_move_score(const HexBoard& board, const HexMove& move, int player_to_move, const std::vector<Bridge>& bridges) {
    double score = 0.0;

    for (const Bridge& bridge : bridges) {
        bool is_gap1 =
            move.x == bridge.gap1.x &&
            move.y == bridge.gap1.y;

        bool is_gap2 =
            move.x == bridge.gap2.x &&
            move.y == bridge.gap2.y;

        if (!is_gap1 && !is_gap2) {
            continue;
        }

        const HexMove& other_gap =
            is_gap1 ? bridge.gap2 : bridge.gap1;

        int other_colour = board.at(
            other_gap.x,
            other_gap.y
        );

        if (bridge.colour == player_to_move) {
            if (other_colour == opponent_of(player_to_move)) {
                score += BRIDGE_COMPLETE;
            } else if (other_colour == HexBoard::EMPTY) {
                score += BRIDGE_PRESERVE;
            }
        } else {
            if (other_colour == player_to_move) {
                score += OP_BRIDGE_BLOCK;
            } else if (other_colour == HexBoard::EMPTY) {
                score += OP_BRIDGE_AVOID;
            }
        }
    }

    return score;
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

            std::vector<Bridge> bridges =
                find_bridges(simulation_board);

            double best_score = -1e100;
            std::vector<int> best_indices;

            for (int i = 0;
                i < static_cast<int>(node->untried_moves.size());
                ++i) {

                double score = bridge_move_score(
                    simulation_board,
                    node->untried_moves[i],
                    player_to_move,
                    bridges
                );

                if (score > best_score) {
                    best_score = score;
                    best_indices.clear();
                    best_indices.push_back(i);
                } else if (score == best_score) {
                    best_indices.push_back(i);
                }
            }

            std::uniform_int_distribution<int> distribution(
                0,
                static_cast<int>(best_indices.size()) - 1
            );

            int selected = best_indices[distribution(rng_)];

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