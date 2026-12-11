#ifndef HEXBOARD_H
#define HEXBOARD_H

#include <string>
#include <array>
#include <vector>

struct HexMove {
    int x;
    int y;
};

class HexBoard {
public:
    static constexpr int SIZE = 11;

    static constexpr int EMPTY = 0;
    static constexpr int RED = 1;
    static constexpr int BLUE = 2;

    //define neighbours for all possible positions
    inline static const std::array<std::array<std::vector<HexMove>, SIZE>, SIZE> NEIGHBOUR_TABLE = [] 
    {
        std::array<std::array<std::vector<HexMove>, SIZE>, SIZE> table{};

        constexpr int dx[6] = {-1, -1, 0, 1, 1, 0};
        constexpr int dy[6] = {0, 1, 1, 0, -1, -1};

        for (int x = 0; x < SIZE; ++x) {
            for (int y = 0; y < SIZE; ++y) {
                for (int i = 0; i < 6; ++i) {
                    int nx = x + dx[i];
                    int ny = y + dy[i];

                    if (nx >= 0 && nx < SIZE && ny >= 0 && ny < SIZE) {
                        table[x][y].push_back({nx, ny});
                    }
                }
            }
        }

        return table;
    }();

    //define possible bridge positions for each board possition
    inline static const std::array<std::array<std::vector<HexMove>, SIZE>, SIZE> BRIDGE_TABLE = [] 
    {
        std::array<std::array<std::vector<HexMove>, SIZE>, SIZE> table{};

        constexpr int dx[6] = {1, 2, 1, -1, -2, -1};
        constexpr int dy[6] = {1, -1, -2, -1, 1, 2};

        for (int x = 0; x < SIZE; ++x) {
            for (int y = 0; y < SIZE; ++y) {
                for (int i = 0; i < 6; ++i) {
                    int nx = x + dx[i];
                    int ny = y + dy[i];

                    if (nx >= 0 && nx < SIZE && ny >= 0 && ny < SIZE) {
                        table[x][y].push_back({nx, ny});
                    }
                }
            }
        }

        return table;
    }();


    HexBoard();

    static HexBoard from_protocol(const std::string& input);

    int at(int x, int y) const;
    bool is_legal(const HexMove& move) const;
    bool play(const HexMove& move, int colour);

    std::vector<HexMove> legal_moves() const;
    const std::vector<HexMove>& neighbours(int x, int y) const;
    const std::vector<HexMove>& bridges(int x, int y) const;

    bool has_connection(int colour) const;
    int winner() const;

    int shortest_path_cost(int colour) const;

    int empty_count() const;

private:
    std::vector<int> cells_;

    int index(int x, int y) const;
    bool in_bounds(int x, int y) const;
};

#endif
