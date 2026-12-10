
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
        catch (const std::exception& error) {
            std::cerr << "Agent error: " << error.what() << '\n';
        }
    }

    return 0;
}
