#ifndef HEXBOARD_H
#define HEXBOARD_H

#include <string>
#include <vector>

struct HexMove {
    int x;
    int y;
};

class HexBoard {
public:
    static constexpr int SIZE = 11;

    // Cell values
    static constexpr int EMPTY = 0;
    static constexpr int RED = 1;
    static constexpr int BLUE = 2;

    HexBoard();

    // Read a board supplied by the Python game engine
    static HexBoard from_protocol(const std::string& input);

    // Board access
    int at(int x, int y) const;
    bool is_legal(const HexMove& move) const;
    bool play(const HexMove& move, int colour);

    // Move generation
    std::vector<HexMove> legal_moves() const;
    std::vector<HexMove> neighbours(int x, int y) const;

    // Game state
    bool has_connection(int colour) const;
    int winner() const;

    // Heuristic evaluation
    int shortest_path_cost(int colour) const;

    // Utility
    int empty_count() const;
    std::string to_string() const;

private:
    std::vector<int> cells_;

    int index(int x, int y) const;
    bool in_bounds(int x, int y) const;
};

#endif
