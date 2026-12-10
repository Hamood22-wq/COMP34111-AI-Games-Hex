#include "HexBoard.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <queue>
#include <stdexcept>
#include <sstream>

HexBoard::HexBoard()
    : cells_(SIZE * SIZE, EMPTY) {
}

int HexBoard::index(int x, int y) const {
    return x * SIZE + y;
}

bool HexBoard::in_bounds(int x, int y) const {
    return x >= 0 && x < SIZE && y >= 0 && y < SIZE;
}

int HexBoard::at(int x, int y) const {
    if (!in_bounds(x, y)) {
        throw std::out_of_range("Hex board coordinates out of range");
    }

    return cells_[index(x, y)];
}

bool HexBoard::is_legal(const HexMove& move) const {
    return in_bounds(move.x, move.y) &&
           at(move.x, move.y) == EMPTY;
}

bool HexBoard::play(const HexMove& move, int colour) {
    if (colour != RED && colour != BLUE) {
        return false;
    }

    if (!is_legal(move)) {
        return false;
    }

    cells_[index(move.x, move.y)] = colour;
    return true;
}

std::vector<HexMove> HexBoard::neighbours(int x, int y) const {
    static const int dx[6] = {-1, -1, 0, 1, 1, 0};
    static const int dy[6] = {0, 1, 1, 0, -1, -1};

    std::vector<HexMove> result;
    result.reserve(6);

    for (int i = 0; i < 6; ++i) {
        int nx = x + dx[i];
        int ny = y + dy[i];

        if (in_bounds(nx, ny)) {
            result.push_back({nx, ny});
        }
    }

    return result;
}

std::vector<HexMove> HexBoard::legal_moves() const {
    std::vector<HexMove> moves;
    moves.reserve(empty_count());

    for (int x = 0; x < SIZE; ++x) {
        for (int y = 0; y < SIZE; ++y) {
            if (at(x, y) == EMPTY) {
                moves.push_back({x, y});
            }
        }
    }

    return moves;
}

bool HexBoard::has_connection(int colour) const {
    if (colour != RED && colour != BLUE) {
        return false;
    }

    std::vector<bool> visited(SIZE * SIZE, false);
    std::queue<HexMove> queue;

    // Red connects top to bottom.
    // Blue connects left to right.
    for (int i = 0; i < SIZE; ++i) {
        int x = (colour == RED) ? 0 : i;
        int y = (colour == RED) ? i : 0;

        if (at(x, y) == colour) {
            queue.push({x, y});
            visited[index(x, y)] = true;
        }
    }

    while (!queue.empty()) {
        HexMove current = queue.front();
        queue.pop();

        if (colour == RED && current.x == SIZE - 1) {
            return true;
        }

        if (colour == BLUE && current.y == SIZE - 1) {
            return true;
        }

        for (const HexMove& next :
             neighbours(current.x, current.y)) {

            int next_index = index(next.x, next.y);

            if (!visited[next_index] &&
                at(next.x, next.y) == colour) {

                visited[next_index] = true;
                queue.push(next);
            }
        }
    }

    return false;
}

int HexBoard::winner() const {
    if (has_connection(RED)) {
        return RED;
    }

    if (has_connection(BLUE)) {
        return BLUE;
    }

    return EMPTY;
}

int HexBoard::shortest_path_cost(int colour) const {
    if (colour != RED && colour != BLUE) {
        return std::numeric_limits<int>::max() / 4;
    }

    const int INF = std::numeric_limits<int>::max() / 4;

    std::vector<int> distance(SIZE * SIZE, INF);

    using QueueItem = std::pair<int, int>;

    std::priority_queue<
        QueueItem,
        std::vector<QueueItem>,
        std::greater<QueueItem>
    > queue;

    // Own stones cost 0.
    // Empty cells cost 1.
    // Opponent stones cannot be crossed.
    auto cell_cost = [&](int x, int y) {
        int value = at(x, y);

        if (value == colour) {
            return 0;
        }

        if (value == EMPTY) {
            return 1;
        }

        return INF;
    };

    // Initialise the appropriate starting edge.
    for (int i = 0; i < SIZE; ++i) {
        int x = (colour == RED) ? 0 : i;
        int y = (colour == RED) ? i : 0;

        int cost = cell_cost(x, y);

        if (cost < INF) {
            int id = index(x, y);
            distance[id] = cost;
            queue.push({cost, id});
        }
    }

    while (!queue.empty()) {
        auto [current_cost, current_index] = queue.top();
        queue.pop();

        if (current_cost != distance[current_index]) {
            continue;
        }

        int x = current_index / SIZE;
        int y = current_index % SIZE;

        // Reached the opposite edge.
        if ((colour == RED && x == SIZE - 1) ||
            (colour == BLUE && y == SIZE - 1)) {
            return current_cost;
        }

        for (const HexMove& next : neighbours(x, y)) {
            int next_index = index(next.x, next.y);
            int cost = cell_cost(next.x, next.y);

            if (cost >= INF) {
                continue;
            }

            int new_cost = current_cost + cost;

            if (new_cost < distance[next_index]) {
                distance[next_index] = new_cost;
                queue.push({new_cost, next_index});
            }
        }
    }

    return INF;
}

int HexBoard::empty_count() const {
    return static_cast<int>(
        std::count(cells_.begin(), cells_.end(), EMPTY)
    );
}

std::string HexBoard::to_string() const {
    std::ostringstream output;

    for (int x = 0; x < SIZE; ++x) {
        for (int y = 0; y < SIZE; ++y) {
            int value = at(x, y);

            char symbol = '0';

            if (value == RED) {
                symbol = 'R';
            } else if (value == BLUE) {
                symbol = 'B';
            }

            output << symbol;
        }

        if (x != SIZE - 1) {
            output << ',';
        }
    }

    return output.str();
}

HexBoard HexBoard::from_protocol(const std::string& input) {
    HexBoard board;

    std::stringstream rows(input);
    std::string row;
    int x = 0;

    while (std::getline(rows, row, ',')) {
        if (x >= SIZE) {
            throw std::runtime_error("Too many board rows");
        }

        if (static_cast<int>(row.size()) != SIZE) {
            throw std::runtime_error("Invalid board row length");
        }

        for (int y = 0; y < SIZE; ++y) {
            char symbol = row[y];

            if (symbol == 'R') {
                board.cells_[board.index(x, y)] = RED;
            } else if (symbol == 'B') {
                board.cells_[board.index(x, y)] = BLUE;
            } else if (symbol == '0') {
                board.cells_[board.index(x, y)] = EMPTY;
            } else {
                throw std::runtime_error("Invalid board character");
            }
        }

        ++x;
    }

    if (x != SIZE) {
        throw std::runtime_error("Invalid number of board rows");
    }

    return board;
}
