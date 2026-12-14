
#include "HexBoard.h"
#include "MCTS.h"
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <random>

int main() {
std::uint32_t seed = 42;

if (const char* value = std::getenv("HEX_SEED")) {

    if (*value) {
        seed = static_cast<std::uint32_t>(
            std::stoull(value)
        );
    }
}

int simulations = 10000;

if (const char* value =
        std::getenv("SP_SIMULATIONS")) {

    simulations = std::stoi(value);
}

MCTS agent(simulations, seed);

std::mt19937 opening_rng(
    seed ^ 0x9e3779b9u
);

    std::string line;

    while (std::getline(std::cin, line)) {
        try {
            // Python sends:
            // COMMAND;OPPONENT_MOVE;BOARD;TURN;COLOUR;
            std::stringstream stream(line);
            std::vector<std::string> fields;
            std::string field;

            while (std::getline(stream, field, ';')) {
                fields.push_back(field);
            }

            if (fields.size() < 5) {
                std::cerr << "Invalid input: " << line << '\n';
                continue;
            }

            // Read the board and current player colour.
            HexBoard board = HexBoard::from_protocol(fields[2]);
            int colour = std::stoi(fields[4]);

            if (colour != HexBoard::RED &&
                colour != HexBoard::BLUE) {
                std::cerr << "Invalid player colour\n";
                continue;
            }

            // Choose a move that either won't be swappe, or only offers a small advantage, on turn 1

            if(std::stoi(fields[3]) == 1 && board.empty_count() == 121){
                const std::vector<HexMove> opening_moves = {
                    {10,0}, {2,1}, {8,1}, {0,2}, {5,2}, {10,2}, {0,3}, {10,3}, {10,4}, {0,5}, {10,5}, {0,6}, {0,7}, {10,7}, {0,8}, {5,8}, {10,8}, {2,9}, {8,9}, {0,10}
                };

                HexMove open = opening_moves[
                    std::uniform_int_distribution<int>(
                        0,
                        static_cast<int>(
                            opening_moves.size()
                        ) - 1
                    )(opening_rng)
                ];
                
                std::cout << open.x << "," << open.y << std::endl;
                continue;
            }

            // Choose whether to swap before searching for a move
            std::cerr << "Command: " << fields[0]
                    << " Opponent move: " << fields[1]
                    << " Turn: " << fields[3]
                    << " Colour: " << fields[4] << '\n';

            bool swap = false;

            if(fields[0] == "CHANGE" && std::stoi(fields[3]) == 2) {
                const std::vector<HexMove> swap_moves = {
                    {9,1}, {10,1}, {1,2}, {2,2}, {3,2}, {4,2}, {5,2}, {6,2}, {7,2}, {8,2}, {9,2}, {0,3}, {1,3}, {2,3}, {3,3}, {4,3}, {5,3},
                    {6,3}, {7,3}, {8,3}, {9,3}, {10,3}, {0,4}, {1,4}, {2,4}, {3,4}, {4,4}, {5,4}, {6,4}, {7,4}, {8,4}, {9,4}, {10,4}, {0,5},
                    {1,5}, {2,5}, {3,5}, {4,5}, {5,5}, {6,5}, {7,5}, {8,5}, {9,5}, {10,5}, {0,6}, {1,6}, {2,6}, {3,6}, {4,6}, {5,6}, {6,6},
                    {7,6}, {8,6}, {9,6}, {10,6}, {0,7}, {1,7}, {2,7}, {3,7}, {4,7}, {5,7}, {6,7}, {7,7}, {8,7}, {9,7}, {10,7}, {1,8}, {2,8},
                    {3,8}, {4,8}, {5,8}, {6,8}, {7,8}, {8,8}, {9,8}, {0,9}, {1,9}
                };

                    int x = -1;
                    int y = -1;
                std::stringstream move_stream(fields[1]);
                move_stream >> x;
                move_stream.ignore();
                move_stream >> y;

                for (const HexMove& move : swap_moves) {
                    if (move.x == x &&
                        move.y == y) {
                        swap = true;
                        break;
                    }
                }
            }

            if(swap) {
                std::cout << "-1,-1" << std::endl;
            }
            else {
                // Choose a move using MCTS.
                HexMove move = agent.choose_move(board, colour);

                // Safety check: never return an illegal move.
                if (!board.is_legal(move)) {
                    std::vector<HexMove> legal = board.legal_moves();

                    if (legal.empty()) {
                        std::cerr << "No legal moves available\n";
                        continue;
                    }

                    move = legal.front();
                }

                // IMPORTANT: stdout must contain only the move.
                std::cout << move.x << "," << move.y << std::endl;
            }
            
        }
        catch (const std::exception& error) {
            std::cerr << "Agent error: " << error.what() << '\n';
        }
    }

    return 0;
}
