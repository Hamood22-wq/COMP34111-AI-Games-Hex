
#include "MCTS.h"
#include "Heuristics.h"

#include <algorithm>
#include <array>
#include <deque>
#include <cmath>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>
#include <bitset>
#include <cstdlib>

namespace {

constexpr double EXPLORATION = 0.5;
constexpr double PRIOR_WEIGHT = 0.35;
constexpr double BRIDGE_BIAS = 0.1;
constexpr double RAVE_BIAS_DEFAULT = 0.00025;

double RAVE_BIAS = RAVE_BIAS_DEFAULT;

constexpr double BRIDGE_PRESERVE = -10.0;
constexpr double BRIDGE_COMPLETE = 10.0;
constexpr double OP_BRIDGE_AVOID = -5.0;
constexpr double OP_BRIDGE_BLOCK = 5.0;

constexpr double ATTACK_WEIGHT = 5.0;
constexpr double DEFENCE_WEIGHT = 4.0;
constexpr double MOBILITY_WEIGHT = 0.25;
constexpr double RESISTANCE_WEIGHT = 2.0;
constexpr double TWO_WEIGHT = 1.0;

constexpr double WIDENING_CONSTANT = 2.0;
constexpr double DEEP_WIDENING = 2.0;
constexpr int DEEP_LEVELS = 2;

constexpr int ROLLOUT_PLIES = 0;
constexpr int ROLLOUT_SAMPLE = 6;

constexpr double FRIENDLY_CONDUCTIVITY = 8.0;
constexpr double EMPTY_CONDUCTIVITY = 1.0;
constexpr double IMMEDIATE_WIN_SCORE = 1e6;
constexpr double IMMEDIATE_BLOCK_SCORE = 1e5;

static_assert(ROLLOUT_SAMPLE > 0 && ROLLOUT_PLIES >= 0 && DEEP_LEVELS >= 0);

constexpr int SIZE = HexBoard::SIZE;
constexpr int CELLS = SIZE * SIZE;
constexpr int INF = CELLS + 1;

using Field = std::array<int, CELLS>;

struct PlayedMove {
    HexMove move;
    int colour;
};

struct Bridge {
    HexMove endpoint1;
    HexMove endpoint2;
    HexMove gap1;
    HexMove gap2;
    int colour;
};

int index_of(const HexMove& move) {
    return move.x * SIZE + move.y;
}

int opponent_of(int colour) {
    return colour == HexBoard::RED
        ? HexBoard::BLUE
        : HexBoard::RED;
}

std::vector<Bridge> find_bridges(const HexBoard& board) {
    std::vector<Bridge> found;

    for (int x = 0; x < SIZE; ++x) {
        for (int y = 0; y < SIZE; ++y) {
            const int colour = board.at(x, y);
            if (colour == HexBoard::EMPTY) {
                continue;
            }

            for (const HexMove& endpoint : board.bridges(x, y)) {
                const int ex = endpoint.x;
                const int ey = endpoint.y;

                if (board.at(ex, ey) != colour) {
                    continue;
                }

                const int first_index = x * SIZE + y;
                const int second_index = ex * SIZE + ey;
                if (first_index >= second_index) {
                    continue;
                }

                std::vector<HexMove> common;
                const auto& neighbours1 = board.neighbours(x, y);
                const auto& neighbours2 = board.neighbours(ex, ey);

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

double bridge_move_score(
    const HexBoard& board,
    const HexMove& move,
    int player_to_move,
    const std::vector<Bridge>& bridges
) {
    double score = 0.0;

    for (const Bridge& bridge : bridges) {
        const bool gap1 = move.x == bridge.gap1.x && move.y == bridge.gap1.y;
        const bool gap2 = move.x == bridge.gap2.x && move.y == bridge.gap2.y;
        if (!gap1 && !gap2) {
            continue;
        }

        const HexMove& other_gap = gap1 ? bridge.gap2 : bridge.gap1;
        const int other_colour = board.at(other_gap.x, other_gap.y);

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


struct Node {
    HexMove move;
    int player_just_moved;
    int history_size_at_creation;

    int visits = 0;
    double wins = 0.0;
    double prior = 0.0;
    double bridge_score = 0.0;

    std::array<double, CELLS> priors{};
    std::array<int, CELLS> amaf_visits{};
    std::array<double, CELLS> amaf_wins{};

    Node* parent;
    int depth;
    bool ranked = false;

    std::vector<HexMove> untried_moves;
    std::vector<std::unique_ptr<Node>> children;

    Node(
        const HexBoard& board,
        HexMove move,
        int player_just_moved,
        Node* parent,
        int history_size,
        double bridge_score
    )
        : move(move),
          player_just_moved(player_just_moved),
          history_size_at_creation(history_size),
          bridge_score(bridge_score),
          parent(parent),
          depth(parent ? parent->depth + 1 : 0),
          untried_moves(board.legal_moves()) {
    }
};

bool can_expand(const Node& node) {
    if (node.untried_moves.empty()) {
        return false;
    }

    const double k =
        node.depth == 0
            ? WIDENING_CONSTANT
            : node.depth <= DEEP_LEVELS
                ? DEEP_WIDENING
                : 0.0;

    if (k <= 0.0) {
        return true;
    }

    const int limit = std::max(
        1,
        static_cast<int>(
            k * std::sqrt(node.visits + 1.0)
        )
    );

    return static_cast<int>(
        node.children.size()
    ) < limit;
}
double uct_score(const Node& parent, const Node& child) {
    if (child.visits == 0) {
        return 1e9;
    }

    const double normal_win_rate = child.wins / child.visits;
    const int id = index_of(child.move);
    const int rave_visits = parent.amaf_visits[id];

    double beta = 0.0;
    double rave_win_rate = normal_win_rate;

    if (rave_visits > 0) {
        rave_win_rate = parent.amaf_wins[id] / rave_visits;
        const double v = child.visits;
        const double a = rave_visits;
        beta = a / (a + v + a * v * RAVE_BIAS);
    }

    const double blended_win_rate =
        (1.0 - beta) * normal_win_rate + beta * rave_win_rate;

    const double exploration = EXPLORATION * std::sqrt(
        std::log(static_cast<double>(parent.visits)) / child.visits
    );

    const double prior_bias =
        PRIOR_WEIGHT * child.prior / (1.0 + child.visits);

    const double bridge_bias =
        BRIDGE_BIAS * child.bridge_score / (child.visits + 1.0);

    return blended_win_rate + exploration + prior_bias + bridge_bias;
}

Node* best_child(Node& node) {
    Node* best = nullptr;
    double best_score = -1e100;

    for (const auto& child : node.children) {
        const double score =
            uct_score(node, *child);

        if (score > best_score) {
            best_score = score;
            best = child.get();
        }
    }

    return best;
}

int bounded_path_cost(
    const HexBoard& board,
    int colour
) {
    return std::min(
        board.shortest_path_cost(colour),
        INF
    );
}

Field distance_field(
    const HexBoard& board,
    const Field& costs,
    int colour,
    bool far_edge
) {
    Field dist;
    dist.fill(INF);

    std::deque<int> queue;

    const int edge =
        far_edge ? SIZE - 1 : 0;

    for (int i = 0; i < SIZE; ++i) {
        const int id =
            colour == HexBoard::RED
                ? edge * SIZE + i
                : i * SIZE + edge;

        if (costs[id] == INF) {
            continue;
        }

        dist[id] = costs[id];

        if (costs[id] == 0) {
            queue.push_front(id);
        } else {
            queue.push_back(id);
        }
    }

    while (!queue.empty()) {
        const int id = queue.front();
        queue.pop_front();

        for (const auto& next : board.neighbours(id / SIZE, id % SIZE)) {

            const int j = index_of(next);

            if (costs[j] == INF) {
                continue;
            }

            const int candidate =
                dist[id] + costs[j];

            if (candidate >= dist[j]) {
                continue;
            }

            dist[j] = candidate;

            if (costs[j] == 0) {
                queue.push_front(j);
            } else {
                queue.push_back(j);
            }
        }
    }

    return dist;
}

struct PathInfo {
    int distance = INF;
    Field through{};
    double mobility = 0.0;
};

PathInfo analyse_paths(
    const HexBoard& board,
    int colour
) {
    Field costs;

    for (int i = 0; i < CELLS; ++i) {
        const int value =
            board.at(i / SIZE, i % SIZE);

        costs[i] =
            value == colour
                ? 0
                : value == HexBoard::EMPTY
                    ? 1
                    : INF;
    }

    const Field start =
        distance_field(board, costs, colour, false);

    const Field finish =
        distance_field(board, costs, colour, true);

    PathInfo info;
    info.through.fill(INF);

    for (int i = 0; i < SIZE; ++i) {
        const int id =
            colour == HexBoard::RED
                ? (SIZE - 1) * SIZE + i
                : i * SIZE + SIZE - 1;

        info.distance = std::min(
            info.distance,
            start[id]
        );
    }

    if (info.distance == INF) {
        return info;
    }

    for (int i = 0; i < CELLS; ++i) {
        if (start[i] == INF ||
            finish[i] == INF) {
            continue;
        }

        info.through[i] = std::min(
            INF,
            start[i] + finish[i] - costs[i]
        );

        if (costs[i] != 1) {
            continue;
        }

        const int slack =
            info.through[i] - info.distance;

        if (slack == 0) {
            info.mobility += 1.0;
        } else if (slack == 1) {
            info.mobility += 0.5;
        } else if (slack == 2) {
            info.mobility += 0.25;
        }
    }

    info.mobility /= CELLS;

    return info;
}

double conductance(
    const HexBoard& board,
    int colour
) {
    using RealField = std::array<double, CELLS>;

    RealField g{};
    RealField diagonal{};
    RealField rhs{};
    RealField voltage{};
    RealField residual{};
    RealField direction{};
    RealField ap{};

    for (int i = 0; i < CELLS; ++i) {

        const int value =
            board.at(i / SIZE, i % SIZE);

        if (value == colour) {
            g[i] = FRIENDLY_CONDUCTIVITY;
        } else if (value == HexBoard::EMPTY) {
            g[i] = EMPTY_CONDUCTIVITY;
        } else {
            g[i] = 0.0;
        }
    }

    auto edge_g = [&](int i, int j) {

        if (g[i] == 0.0 || g[j] == 0.0) {
            return 0.0;
        }

        return g[i] * g[j] /
               (g[i] + g[j]);
    };

    for (int i = 0; i < CELLS; ++i) {

        const int axis =
            colour == HexBoard::RED
                ? i / SIZE
                : i % SIZE;

        if (axis == 0) {
            diagonal[i] += g[i];
            rhs[i] = g[i];
        }

        if (axis == SIZE - 1) {
            diagonal[i] += g[i];
        }

        for (const auto& neighbour : board.neighbours(i / SIZE, i % SIZE)) {

            diagonal[i] += edge_g(
                i,
                index_of(neighbour)
            );
        }
    }

    auto multiply = [&](
        const RealField& x,
        RealField& out
    ) {
        for (int i = 0; i < CELLS; ++i) {

            out[i] = diagonal[i] * x[i];

            for (const auto& neighbour : board.neighbours(i / SIZE, i % SIZE)) {

                const int j =
                    index_of(neighbour);

                out[i] -= edge_g(i, j) * x[j];
            }
        }
    };

    auto dot = [](
        const RealField& a,
        const RealField& b
    ) {
        double sum = 0.0;

        for (int i = 0; i < CELLS; ++i) {
            sum += a[i] * b[i];
        }

        return sum;
    };

    residual = rhs;
    direction = residual;

    double rr = dot(residual, residual);

    for (
        int step = 0;
        step < 2 * CELLS && rr > 1e-14;
        ++step
    ) {
        multiply(direction, ap);

        const double denom =
            dot(direction, ap);

        if (denom <= 1e-20) {
            break;
        }

        const double alpha = rr / denom;

        for (int i = 0; i < CELLS; ++i) {

            voltage[i] +=
                alpha * direction[i];

            residual[i] -=
                alpha * ap[i];
        }

        const double next =
            dot(residual, residual);

        for (int i = 0; i < CELLS; ++i) {

            direction[i] =
                residual[i] +
                (next / rr) * direction[i];
        }

        rr = next;
    }

    double current = 0.0;

    for (int k = 0; k < SIZE; ++k) {

        const int i =
            colour == HexBoard::RED
                ? k
                : k * SIZE;

        current +=
            g[i] * (1.0 - voltage[i]);
    }

    return std::max(1e-6, current);
}

struct TwoInfo {
    int distance = 2 * INF;
    int potential = 0;
};

TwoInfo two_distance(
    const HexBoard& board,
    int colour
) {
    constexpr int NEAR = CELLS;
    constexpr int FAR = CELLS + 1;
    constexpr int N = CELLS + 2;

    std::array<int, N> parent{};

    for (int i = 0; i < N; ++i) {
        parent[i] = i;
    }

    auto find = [&](int a) {

        while (parent[a] != a) {

            parent[a] = parent[parent[a]];
            a = parent[a];
        }

        return a;
    };

    auto join = [&](int a, int b) {

        parent[find(a)] = find(b);
    };

    Field cells{};

    for (int i = 0; i < CELLS; ++i) {
        cells[i] =
            board.at(i / SIZE, i % SIZE);
    }

    for (int i = 0; i < CELLS; ++i) {

        if (cells[i] != colour) {
            continue;
        }

        const int axis =
            colour == HexBoard::RED
                ? i / SIZE
                : i % SIZE;

        if (axis == 0) {
            join(i, NEAR);
        }

        if (axis == SIZE - 1) {
            join(i, FAR);
        }

        for (const auto& neighbour : board.neighbours(i / SIZE, i % SIZE)) {

            const int j =
                index_of(neighbour);

            if (cells[j] == colour) {
                join(i, j);
            }
        }
    }

    if (find(NEAR) == find(FAR)) {
        return {0, 0};
    }

    using Bits = std::bitset<CELLS>;

    std::array<Bits, N> boundary{};
    std::array<Bits, CELLS> adjacency{};

    for (int i = 0; i < CELLS; ++i) {

        if (cells[i] != HexBoard::EMPTY) {
            continue;
        }

        const int axis =
            colour == HexBoard::RED
                ? i / SIZE
                : i % SIZE;

        if (axis == 0) {
            boundary[find(NEAR)].set(i);
        }

        if (axis == SIZE - 1) {
            boundary[find(FAR)].set(i);
        }

        for (const auto& neighbour : board.neighbours(i / SIZE, i % SIZE)) {

            const int j =
                index_of(neighbour);

            if (cells[j] == HexBoard::EMPTY) {

                adjacency[i].set(j);

            } else if (cells[j] == colour) {

                boundary[find(j)].set(i);
            }
        }
    }

    for (const auto& group : boundary) {

        if (!group.any()) {
            continue;
        }

        for (int i = 0; i < CELLS; ++i) {

            if (group.test(i)) {
                adjacency[i] |= group;
            }
        }
    }

    for (int i = 0; i < CELLS; ++i) {
        adjacency[i].reset(i);
    }

    auto field = [&](int side) {

        Field d;
        Field seen{};

        d.fill(INF);

        std::array<int, CELLS> queue{};

        int head = 0;
        int tail = 0;

        const auto& seeds =
            boundary[find(side)];

        for (int i = 0; i < CELLS; ++i) {

            if (seeds.test(i)) {

                d[i] = 1;
                queue[tail++] = i;
            }
        }

        while (head < tail) {

            const int i = queue[head++];

            for (int j = 0; j < CELLS; ++j) {

                if (
                    adjacency[i].test(j) &&
                    d[j] == INF
                ) {
                    ++seen[j];

                    if (seen[j] == 2) {

                        d[j] = d[i] + 1;

                        queue[tail++] = j;
                    }
                }
            }
        }

        return d;
    };

    const Field near = field(NEAR);
    const Field far = field(FAR);

    TwoInfo result;

    for (int i = 0; i < CELLS; ++i) {

        if (
            cells[i] == HexBoard::EMPTY &&
            near[i] < INF &&
            far[i] < INF
        ) {
            const int sum =
                near[i] + far[i] - 1;

            if (sum < result.distance) {

                result.distance = sum;
                result.potential = 1;

            } else if (sum == result.distance) {

                ++result.potential;
            }
        }
    }

    return result;
}

double two_value(const TwoInfo& info) {

    return -std::min(
        info.distance,
        2 * SIZE
    ) + 0.25 * std::log1p(info.potential);
}

void rank_root_moves(
    const HexBoard& board,
    int colour,
    std::vector<HexMove>& moves,
    std::mt19937& rng,
    std::array<double, CELLS>& priors
) {
    const int opponent =
        opponent_of(colour);

    const int own_before =
        bounded_path_cost(board, colour);

    const int opp_before =
        bounded_path_cost(board, opponent);

    std::shuffle(
        moves.begin(),
        moves.end(),
        rng
    );

    std::vector<ScoredMove> ranked;
    ranked.reserve(moves.size());

    for (const HexMove& move : moves) {
        HexBoard next = board;
        next.play(move, colour);

        double score;

        if (MOBILITY_WEIGHT == 0.0) {
            
            score =
                ATTACK_WEIGHT *
                (own_before -
                 bounded_path_cost(next, colour))

                + DEFENCE_WEIGHT *
                (bounded_path_cost(next, opponent)
                 - opp_before);

        } else {
            const PathInfo own =
                analyse_paths(next, colour);

            const PathInfo opp =
                analyse_paths(next, opponent);

            const double attack =
                ATTACK_WEIGHT *
                (own_before - own.distance);

            const double defence =
                DEFENCE_WEIGHT *
                (opp.distance - opp_before);

            const double mobility =
                MOBILITY_WEIGHT *
                (own.mobility - opp.mobility);

            score =
                attack +
                defence +
                mobility;
        }

if (RESISTANCE_WEIGHT != 0.0) {

    const double own_conductance =
        conductance(next, colour);

    const double opp_conductance =
        conductance(next, opponent);

    score += RESISTANCE_WEIGHT * (
        std::log(own_conductance) -
        std::log(opp_conductance)
    );
}

if (TWO_WEIGHT != 0.0) {

    const TwoInfo own_two =
        two_distance(next, colour);

    const TwoInfo opp_two =
        two_distance(next, opponent);

    score += TWO_WEIGHT * (
        two_value(own_two) -
        two_value(opp_two)
    );
}

ranked.push_back({move, score});

    }

    std::stable_sort(
        ranked.begin(),
        ranked.end(),
        [](const ScoredMove& a,
           const ScoredMove& b) {
            return a.score > b.score;
        }
    );

if (ranked.empty()) {
    return;
}

const double highest =
    ranked.front().score;

const double lowest =
    ranked.back().score;

const double span =
    highest - lowest;

for (std::size_t i = 0;
     i < ranked.size();
     ++i) {

    moves[i] = ranked[i].move;

    const int id =
        index_of(moves[i]);

    if (span > 1e-12) {

        priors[id] =
            (ranked[i].score - lowest) /
            span;

    } else {

        priors[id] = 0.0;
    }
}
}

double path_pressure(
    const PathInfo& info,
    int id
) {
    if (info.distance == INF ||
        info.through[id] == INF) {
        return 0.0;
    }

    return 1.0 / (
        1.0 + std::max(
            0,
            info.through[id] - info.distance
        )
    );
}

double quick_score(
    const HexMove& move,
    const PathInfo& own,
    const PathInfo& opp
) {
    const int id = index_of(move);

    if (own.through[id] == 1) {
        return IMMEDIATE_WIN_SCORE;
    }

    if (opp.through[id] == 1) {
        return IMMEDIATE_BLOCK_SCORE;
    }

    return
        ATTACK_WEIGHT *
        path_pressure(own, id)

        + DEFENCE_WEIGHT *
        path_pressure(opp, id);
}

void rank_deep_moves(
    const HexBoard& board,
    int colour,
    std::vector<HexMove>& moves,
    std::mt19937& rng
) {
    const PathInfo own =
        analyse_paths(board, colour);

    const PathInfo opp =
        analyse_paths(
            board,
            opponent_of(colour)
        );

    std::shuffle(
        moves.begin(),
        moves.end(),
        rng
    );

    std::array<double, CELLS> scores{};

    for (const HexMove& move : moves) {

        scores[index_of(move)] =
            quick_score(move, own, opp);
    }

    std::stable_sort(
        moves.begin(),
        moves.end(),
        [&](const HexMove& a,
            const HexMove& b) {

            return scores[index_of(a)] >
                   scores[index_of(b)];
        }
    );
}

int simulate_game(
    HexBoard& board,
    int colour_to_move,
    std::mt19937& rng,
    std::vector<PlayedMove>& history
) {
    std::vector<HexMove> moves =
        board.legal_moves();

    std::shuffle(
        moves.begin(),
        moves.end(),
        rng
    );

    for (int ply = 0;
         ply < ROLLOUT_PLIES &&
         !moves.empty();
         ++ply) {

        const PathInfo own =
            analyse_paths(
                board,
                colour_to_move
            );

        const PathInfo opp =
            analyse_paths(
                board,
                opponent_of(colour_to_move)
            );

        int best = 0;

        const int count = std::min(
            ROLLOUT_SAMPLE,
            static_cast<int>(moves.size())
        );

        for (int i = 1; i < count; ++i) {
            if (quick_score(moves[i], own, opp) >
                quick_score(moves[best], own, opp)) {
                best = i;
            }
        }

        std::swap(
            moves[best],
            moves.back()
        );

        if (!board.play(
                moves.back(),
                colour_to_move)) {
            throw std::logic_error(
                "Illegal guided move"
            );
        }

        history.push_back({moves.back(), colour_to_move});
        moves.pop_back();

        if (board.has_connection(
                colour_to_move)) {
            return colour_to_move;
        }

        colour_to_move =
            opponent_of(colour_to_move);

        std::shuffle(
            moves.begin(),
            moves.end(),
            rng
        );
    }

    for (const HexMove& move : moves) {
        if (!board.play(
                move,
                colour_to_move)) {
            throw std::logic_error(
                "Illegal simulated move"
            );
        }

        history.push_back({move, colour_to_move});
        colour_to_move = opponent_of(colour_to_move);
    }

    return board.winner();
}

} 

MCTS::MCTS(
    int simulations,
    std::uint32_t seed
)
    : simulations_(simulations),
      seed_(std::random_device{}()),
      rng_(seed_) {
    static_cast<void>(seed);
    if (simulations_ <= 0) {
        throw std::invalid_argument("MCTS simulations must be positive");
    }

    const char* bias_env = std::getenv("RAVE_BIAS");
    if (bias_env != nullptr) {
        char* end = nullptr;
        const double bias = std::strtod(bias_env, &end);
        if (end == bias_env || *end != '\0' || !std::isfinite(bias) || bias < 0.0) {
            throw std::invalid_argument("Invalid RAVE_BIAS environment variable");
        }
        RAVE_BIAS = bias;
    }
}

HexMove MCTS::choose_move(
    const HexBoard& board,
    int colour
) {
    if (colour != HexBoard::RED && colour != HexBoard::BLUE) {
        throw std::invalid_argument("Invalid player colour");
    }

    const std::vector<HexMove> legal = board.legal_moves();
    if (legal.empty() || board.winner() != HexBoard::EMPTY) {
        return {-1, -1};
    }

    HexMove tactical_move;
    if (Heuristics::find_winning_move(board, colour, tactical_move)) {
        return tactical_move;
    }
    if (Heuristics::find_forced_block(board, colour, tactical_move)) {
        return tactical_move;
    }

    Node root(board, {-1, -1}, opponent_of(colour), nullptr, 0, 0.0);
    rank_root_moves(board, colour, root.untried_moves, rng_, root.priors);
    root.ranked = true;

    for (int iteration = 0; iteration < simulations_; ++iteration) {
        HexBoard simulation_board = board;
        std::vector<PlayedMove> history;
        Node* node = &root;
        int player_to_move = colour;
        int result = HexBoard::EMPTY;

        while (result == HexBoard::EMPTY &&
               !can_expand(*node) &&
               !node->children.empty()) {
            node = best_child(*node);

            if (!simulation_board.play(node->move, node->player_just_moved)) {
                throw std::logic_error("Illegal tree move");
            }

            history.push_back({node->move, node->player_just_moved});
            player_to_move = opponent_of(node->player_just_moved);

            if (simulation_board.has_connection(node->player_just_moved)) {
                result = node->player_just_moved;
            }
        }

        if (result == HexBoard::EMPTY && can_expand(*node)) {
            if (!node->ranked && node->depth <= DEEP_LEVELS) {
                rank_deep_moves(
                    simulation_board,
                    player_to_move,
                    node->untried_moves,
                    rng_
                );
                node->ranked = true;
            }

            int selected = 0;
            if (!node->ranked) {
                std::uniform_int_distribution<int> distribution(
                    0,
                    static_cast<int>(node->untried_moves.size()) - 1
                );
                selected = distribution(rng_);
            }

            const HexMove move = node->untried_moves[selected];
            const std::vector<Bridge> bridges = find_bridges(simulation_board);
            const double bridge_score = bridge_move_score(
                simulation_board,
                move,
                player_to_move,
                bridges
            );

            node->untried_moves.erase(node->untried_moves.begin() + selected);

            if (!simulation_board.play(move, player_to_move)) {
                throw std::logic_error("Illegal expansion move");
            }

            history.push_back({move, player_to_move});

            auto child = std::make_unique<Node>(
                simulation_board,
                move,
                player_to_move,
                node,
                static_cast<int>(history.size()),
                bridge_score
            );

            Node* child_pointer = child.get();
            child->prior = node->priors[index_of(move)];
            node->children.push_back(std::move(child));
            node = child_pointer;

            if (simulation_board.has_connection(player_to_move)) {
                result = player_to_move;
            }
            player_to_move = opponent_of(player_to_move);
        }

        if (result == HexBoard::EMPTY) {
            result = simulate_game(
                simulation_board,
                player_to_move,
                rng_,
                history
            );
        }

        while (node != nullptr) {
            ++node->visits;

            if (result == node->player_just_moved) {
                node->wins += 1.0;
            } else if (result == HexBoard::EMPTY) {
                node->wins += 0.5;
            }

            const int amaf_colour = opponent_of(node->player_just_moved);
            for (int i = node->history_size_at_creation;
                 i < static_cast<int>(history.size());
                 ++i) {
                if (history[i].colour != amaf_colour) {
                    continue;
                }

                const int id = index_of(history[i].move);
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

    Node* best = nullptr;
    for (const auto& child : root.children) {
        if (best == nullptr || child->visits > best->visits) {
            best = child.get();
        }
    }

    return best != nullptr ? best->move : legal.front();
}
