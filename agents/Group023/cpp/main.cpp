
#include "HexBoard.h"
#include "MCTS.h"

#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main() {
    // Keep one MCTS agent alive while the game sends multiple requests.
    MCTS agent(2000, 42);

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

            // Choose whether to swap before searching for a move
            bool swap = false;

            if(fields[0] == "CHANGE" && std::stoi(fields[3]) == 1) {
                const std::vector<HexMove> swap_moves = {
                    {2, 3},
                    {3, 2},
                    {3, 3}
                };

                int x;
                int y;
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
                std::cout << "SWAP" << std::endl;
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
