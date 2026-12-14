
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

// Configurable parameters for experiments.
#ifndef SP_WIDENING
#define SP_WIDENING 2.0
#endif

#ifndef SP_EXPLORATION
#define SP_EXPLORATION 0.5
#endif

#ifndef SP_ATTACK
#define SP_ATTACK 5.0
#endif

#ifndef SP_DEFENCE
#define SP_DEFENCE 4.0
#endif

#ifndef SP_MOBILITY
#define SP_MOBILITY 0.25
#endif

#ifndef SP_DEEP_LEVELS
#define SP_DEEP_LEVELS 2
#endif

#ifndef SP_DEEP_WIDENING
#define SP_DEEP_WIDENING 2.0
#endif

#ifndef SP_ROLLOUT_PLIES
#define SP_ROLLOUT_PLIES 0
#endif

#ifndef SP_ROLLOUT_SAMPLE
#define SP_ROLLOUT_SAMPLE 6
#endif
#ifndef SP_RESISTANCE
#define SP_RESISTANCE 2.0
#endif

#ifndef SP_PRIOR
#define SP_PRIOR 0.35
#endif

#ifndef SP_TWODISTANCE
#define SP_TWODISTANCE 1.0
#endif

constexpr double RESISTANCE_WEIGHT = SP_RESISTANCE;
constexpr double PRIOR_WEIGHT = SP_PRIOR;
constexpr double TWO_WEIGHT = SP_TWODISTANCE;
constexpr double WIDENING_CONSTANT = SP_WIDENING;
constexpr double EXPLORATION = SP_EXPLORATION;
constexpr double ATTACK_WEIGHT = SP_ATTACK;
constexpr double DEFENCE_WEIGHT = SP_DEFENCE;
constexpr double MOBILITY_WEIGHT = SP_MOBILITY;

constexpr int DEEP_LEVELS = SP_DEEP_LEVELS;
constexpr double DEEP_WIDENING = SP_DEEP_WIDENING;

constexpr int ROLLOUT_PLIES = SP_ROLLOUT_PLIES;
constexpr int ROLLOUT_SAMPLE = SP_ROLLOUT_SAMPLE;

static_assert(
    ROLLOUT_SAMPLE > 0 &&
    ROLLOUT_PLIES >= 0 &&
    DEEP_LEVELS >= 0
);

constexpr int SIZE = HexBoard::SIZE;
constexpr int CELLS = SIZE * SIZE;
constexpr int INF = CELLS + 1;

using Field = std::array<int, CELLS>;

int index_of(const HexMove& move) {
    return move.x * SIZE + move.y;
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
    double prior = 0.0;
    std::array<double, CELLS> priors{};

    Node* parent;

    int depth;
    bool ranked = false;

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
          depth(parent ? parent->depth + 1 : 0),
          untried_moves(board.legal_moves()) {
    }
};

// Progressive widening at the root and selected
// deeper levels of the search tree.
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
double uct_score(
    const Node& parent,
    const Node& child
) {
    if (child.visits == 0) {
        return 1e9;
    }

    const double win_rate =
        child.wins / child.visits;

    const double exploration =
        EXPLORATION *
        std::sqrt(
            std::log(
                static_cast<double>(parent.visits)
            ) / child.visits
        );

    const double heuristic_bias =
        PRIOR_WEIGHT * child.prior /
        (1.0 + child.visits);

    return win_rate +
           exploration +
           heuristic_bias;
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

// Calculate distances from one target edge using
// 0-1 BFS.
//
// Friendly stones cost zero.
// Empty cells cost one.
// Enemy stones cannot be traversed.
Field distance_field(
    const Field& costs,
    int colour,
    bool far_edge
) {
    Field dist;
    dist.fill(INF);

    std::deque<int> queue;

    const int edge =
        far_edge ? SIZE - 1 : 0;

    // Initialise the starting edge.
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

        for (const auto& next :
             HexBoard::NEIGHBOUR_TABLE
                 [id / SIZE][id % SIZE]) {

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

// Connection information for one player.
struct PathInfo {
    int distance = INF;
    Field through{};
    double mobility = 0.0;
};

// Calculate ordinary shortest-path distances from
// both target edges.
//
// This measures connection potential and mobility.
// It is not the full Queenbee two-distance algorithm.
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
        distance_field(costs, colour, false);

    const Field finish =
        distance_field(costs, colour, true);

    PathInfo info;
    info.through.fill(INF);

    // Find the cheapest connection between edges.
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

    // Evaluate the connection potential of each cell.
    for (int i = 0; i < CELLS; ++i) {
        if (start[i] == INF ||
            finish[i] == INF) {
            continue;
        }

        // Subtract the current cell cost because
        // it is included in both distance fields.
        info.through[i] = std::min(
            INF,
            start[i] + finish[i] - costs[i]
        );

        // Only empty cells represent future moves.
        if (costs[i] != 1) {
            continue;
        }

        const int slack =
            info.through[i] - info.distance;

        // Reward cheap and nearly cheap
        // connecting opportunities.
        if (slack == 0) {
            info.mobility += 1.0;
        } else if (slack == 1) {
            info.mobility += 0.5;
        } else if (slack == 2) {
            info.mobility += 0.25;
        }
    }

    // Keep mobility on a comparable scale.
    info.mobility /= CELLS;

    return info;
}

/*
 * Electrical-network evaluation inspired by
 * resistance-based Hex evaluation.
 *
 * Friendly stones have high conductivity.
 * Empty cells have lower conductivity.
 * Opponent stones do not conduct.
 *
 * We solve the electrical network using
 * the conjugate gradient method.
 */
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

    // Assign conductivity to each cell.
    for (int i = 0; i < CELLS; ++i) {

        const int value =
            board.at(i / SIZE, i % SIZE);

        if (value == colour) {
            g[i] = 8.0;
        } else if (value == HexBoard::EMPTY) {
            g[i] = 1.0;
        } else {
            g[i] = 0.0;
        }
    }

    // Conductance between neighbouring cells.
    auto edge_g = [&](int i, int j) {

        if (g[i] == 0.0 || g[j] == 0.0) {
            return 0.0;
        }

        return g[i] * g[j] /
               (g[i] + g[j]);
    };

    // Construct the electrical system.
    for (int i = 0; i < CELLS; ++i) {

        const int axis =
            colour == HexBoard::RED
                ? i / SIZE
                : i % SIZE;

        // Connect the first target edge
        // to a voltage of 1.
        if (axis == 0) {
            diagonal[i] += g[i];
            rhs[i] = g[i];
        }

        // Connect the opposite edge
        // to a voltage of 0.
        if (axis == SIZE - 1) {
            diagonal[i] += g[i];
        }

        for (const auto& neighbour :
             HexBoard::NEIGHBOUR_TABLE
                 [i / SIZE][i % SIZE]) {

            diagonal[i] += edge_g(
                i,
                index_of(neighbour)
            );
        }
    }

    // Multiply the network matrix by a vector.
    auto multiply = [&](
        const RealField& x,
        RealField& out
    ) {
        for (int i = 0; i < CELLS; ++i) {

            out[i] = diagonal[i] * x[i];

            for (const auto& neighbour :
                 HexBoard::NEIGHBOUR_TABLE
                     [i / SIZE][i % SIZE]) {

                const int j =
                    index_of(neighbour);

                out[i] -= edge_g(i, j) * x[j];
            }
        }
    };

    // Calculate a vector dot product.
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

    // Initialise conjugate gradient solver.
    residual = rhs;
    direction = residual;

    double rr = dot(residual, residual);

    // Solve for the voltage at each cell.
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

    // Measure the current entering the board
    // from the first target edge.
    double current = 0.0;

    for (int k = 0; k < SIZE; ++k) {

        const int i =
            colour == HexBoard::RED
                ? k
                : k * SIZE;

        current +=
            g[i] * (1.0 - voltage[i]);
    }

    // Prevent log(0) during evaluation.
    return std::max(1e-6, current);
}

/*
 * Queenbee-inspired two-distance evaluation.
 *
 * Connected friendly stones are contracted
 * into groups. Empty cells that touch the same
 * group are treated as neighbours.
 *
 * A cell is reached through two distinct
 * neighbouring opportunities rather than
 * just one.
 */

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

    // Union-Find: locate the representative
    // of a connected component.
    auto find = [&](int a) {

        while (parent[a] != a) {

            parent[a] = parent[parent[a]];
            a = parent[a];
        }

        return a;
    };

    // Merge two connected components.
    auto join = [&](int a, int b) {

        parent[find(a)] = find(b);
    };

    Field cells{};

    for (int i = 0; i < CELLS; ++i) {
        cells[i] =
            board.at(i / SIZE, i % SIZE);
    }

    // Merge neighbouring friendly stones
    // and connect stones to their target edges.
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

        for (const auto& neighbour :
             HexBoard::NEIGHBOUR_TABLE
                 [i / SIZE][i % SIZE]) {

            const int j =
                index_of(neighbour);

            if (cells[j] == colour) {
                join(i, j);
            }
        }
    }

    // Already connected.
    if (find(NEAR) == find(FAR)) {
        return {0, 0};
    }

    using Bits = std::bitset<CELLS>;

    std::array<Bits, N> boundary{};
    std::array<Bits, CELLS> adjacency{};

    // Construct the reduced connection graph.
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

        for (const auto& neighbour :
             HexBoard::NEIGHBOUR_TABLE
                 [i / SIZE][i % SIZE]) {

            const int j =
                index_of(neighbour);

            if (cells[j] == HexBoard::EMPTY) {

                adjacency[i].set(j);

            } else if (cells[j] == colour) {

                boundary[find(j)].set(i);
            }
        }
    }

    // Empty cells touching the same friendly
    // component are treated as neighbours.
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

    // Remove self-connections.
    for (int i = 0; i < CELLS; ++i) {
        adjacency[i].reset(i);
    }

    // Calculate two-distance from one edge.
    auto field = [&](int side) {

        Field d;
        Field seen{};

        d.fill(INF);

        std::array<int, CELLS> queue{};

        int head = 0;
        int tail = 0;

        const auto& seeds =
            boundary[find(side)];

        // Cells next to the target edge
        // have an initial distance of one.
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

                    // Require two distinct
                    // neighbouring opportunities.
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

    // Combine distances from both edges.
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

// Rank root moves using attack, defence
// and connection mobility.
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

    // Randomise equal-scoring moves.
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
            // Original shortest-path evaluation.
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

// Electrical-network evaluation.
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

// Queenbee-inspired two-distance evaluation.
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

// Measure how relevant a cell is to a
// player's cheapest connection.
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

// Cheaper evaluation for deeper nodes
// and guided rollout moves.
double quick_score(
    const HexMove& move,
    const PathInfo& own,
    const PathInfo& opp
) {
    const int id = index_of(move);

    // Prioritise immediate winning moves.
    if (own.through[id] == 1) {
        return 1e6;
    }

    // Prioritise blocking immediate wins.
    if (opp.through[id] == 1) {
        return 1e5;
    }

    return
        ATTACK_WEIGHT *
        path_pressure(own, id)

        + DEFENCE_WEIGHT *
        path_pressure(opp, id);
}

// Rank moves deeper in the MCTS tree
// without evaluating every hypothetical board.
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

    // Evaluate each candidate once.
    for (const HexMove& move : moves) {

        scores[index_of(move)] =
            quick_score(move, own, opp);
    }

    // Sort using cached evaluations.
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

// Optional shortest-path-guided rollout prefix,
// followed by fast random full-board simulation.
int simulate_game(
    HexBoard& board,
    int colour_to_move,
    std::mt19937& rng
) {
    std::vector<HexMove> moves =
        board.legal_moves();

    std::shuffle(
        moves.begin(),
        moves.end(),
        rng
    );

    // Guide the first few simulated moves.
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

        // Sample candidates instead of evaluating
        // every possible rollout move.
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

    // Complete the remaining rollout randomly.
    // Hex connections cannot be destroyed by
    // placing additional stones.
    for (const HexMove& move : moves) {
        if (!board.play(
                move,
                colour_to_move)) {
            throw std::logic_error(
                "Illegal simulated move"
            );
        }

        colour_to_move =
            opponent_of(colour_to_move);
    }

    return board.winner();
}

} // namespace

MCTS::MCTS(
    int simulations,
    std::uint32_t seed
)
    : simulations_(simulations),
      seed_(seed),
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
    if (colour != HexBoard::RED &&
        colour != HexBoard::BLUE) {
        throw std::invalid_argument(
            "Invalid player colour"
        );
    }

    const std::vector<HexMove> legal =
        board.legal_moves();

    if (legal.empty() ||
        board.winner() != HexBoard::EMPTY) {
        return {-1, -1};
    }

    HexMove tactical_move;

    // Play an immediate winning move.
    if (Heuristics::find_winning_move(
            board,
            colour,
            tactical_move)) {
        return tactical_move;
    }

    // Block an immediate opponent win.
    if (Heuristics::find_forced_block(
            board,
            colour,
            tactical_move)) {
        return tactical_move;
    }

    Node root(
        board,
        {-1, -1},
        opponent_of(colour),
        nullptr
    );
    rank_root_moves(
        board,
        colour,
        root.untried_moves,
        rng_,
        root.priors
    );

    root.ranked = true;

    for (int iteration = 0;
         iteration < simulations_;
         ++iteration) {

        HexBoard simulation_board = board;

        Node* node = &root;

        int player_to_move = colour;
        int result = HexBoard::EMPTY;

        // 1. SELECTION
        while (
            result == HexBoard::EMPTY &&
            !can_expand(*node) &&
            !node->children.empty()
        ) {
            node = best_child(*node);

            if (!simulation_board.play(
                    node->move,
                    node->player_just_moved)) {
                throw std::logic_error(
                    "Illegal tree move"
                );
            }

            player_to_move =
                opponent_of(
                    node->player_just_moved
                );

            if (simulation_board.has_connection(
                    node->player_just_moved)) {
                result =
                    node->player_just_moved;
            }
        }

        // 2. EXPANSION
        if (result == HexBoard::EMPTY &&
            can_expand(*node)) {

            // Evaluate promising moves at
            // selected deeper tree levels.
            if (!node->ranked &&
                node->depth <= DEEP_LEVELS) {

                rank_deep_moves(
                    simulation_board,
                    player_to_move,
                    node->untried_moves,
                    rng_
                );

                node->ranked = true;
            }

            int selected = 0;

            // Use random expansion beyond
            // the guided tree levels.
            if (!node->ranked) {
                std::uniform_int_distribution<int>
                    distribution(
                        0,
                        static_cast<int>(
                            node->untried_moves.size()
                        ) - 1
                    );

                selected = distribution(rng_);
            }

            const HexMove move =
                node->untried_moves[selected];

            node->untried_moves.erase(
                node->untried_moves.begin()
                + selected
            );

            if (!simulation_board.play(
                    move,
                    player_to_move)) {
                throw std::logic_error(
                    "Illegal expansion move"
                );
            }

            auto child =
                std::make_unique<Node>(
                    simulation_board,
                    move,
                    player_to_move,
                    node
                );

            Node* child_pointer =
                child.get();

            child->prior =
                node->priors[index_of(move)];

            node->children.push_back(
                std::move(child)
            );

            node = child_pointer;

            if (simulation_board.has_connection(
                    player_to_move)) {
                result = player_to_move;
            }

            player_to_move =
                opponent_of(player_to_move);
        }

        // 3. SIMULATION
        if (result == HexBoard::EMPTY) {
            result = simulate_game(
                simulation_board,
                player_to_move,
                rng_
            );
        }

        // 4. BACKPROPAGATION
        while (node != nullptr) {
            ++node->visits;

            if (result ==
                node->player_just_moved) {
                node->wins += 1.0;

            } else if (
                result == HexBoard::EMPTY
            ) {
                node->wins += 0.5;
            }

            node = node->parent;
        }
    }

    // Return the most visited root child.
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
