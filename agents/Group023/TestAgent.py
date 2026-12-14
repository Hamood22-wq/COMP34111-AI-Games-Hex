
import subprocess
from pathlib import Path

from src.Colour import Colour
from src.AgentBase import AgentBase
from src.Move import Move
from src.Board import Board


class MCTSAgent(AgentBase):

    EXECUTABLE = "hex_engine"

    def __init__(self, colour: Colour):
        super().__init__(colour)

        executable = (
            Path(__file__).resolve().parent
            / "cpp"
            / self.EXECUTABLE
        )

        if not executable.is_file():
            raise FileNotFoundError(
                f"MCTS executable not found: {executable}"
            )

        self.agent_process = subprocess.Popen(
            [str(executable)],
            stdout=subprocess.PIPE,
            stdin=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1
        )

    def make_move(
        self,
        turn: int,
        board: Board,
        opp_move: Move | None
    ) -> Move:

        board_string = board.to_protocol_string()

        if opp_move is None:
            command = f"START;;{board_string};{turn};"
        elif opp_move.x == -1 and opp_move.y == -1:
            command = f"SWAP;;{board_string};{turn};"
        else:
            command = (
                f"CHANGE;{opp_move.x},{opp_move.y};"
                f"{board_string};{turn};"
            )

        colour = (
            1 if self.colour == Colour.RED else 2
        )

        command += f"{colour};"

        self.agent_process.stdin.write(command + "\n")
        self.agent_process.stdin.flush()

        response = self.agent_process.stdout.readline().strip()

        if not response:
            raise RuntimeError(
                "C++ MCTS engine returned no move."
            )

        x, y = map(int, response.split(","))

        return Move(x, y)


#add new class here for each bot made, compile into hex_heuristic and add below in same format

class MCTSBase(MCTSAgent):
    EXECUTABLE = "hex_base"


class MCTSRave(MCTSAgent):
    EXECUTABLE = "hex_rave"


class MCTSBridge(MCTSAgent):
    EXECUTABLE = "hex_bridge"

class MCTSShortPath(MCTSAgent):
    EXECUTABLE = "hex_shortpath"


class MCTSLocal(MCTSAgent):
    EXECUTABLE = "hex_local"

class MCTSLadders(MCTSAgent):
    EXECUTABLE = "hex_ladders"
    

class MCTSLadder025(MCTSAgent):
    EXECUTABLE = "hex_ladder_025"


class MCTSLadder05(MCTSAgent):
    EXECUTABLE = "hex_ladder_05"


class MCTSLadder1(MCTSAgent):
    EXECUTABLE = "hex_ladder_1"


class MCTSLadder5(MCTSAgent):
    EXECUTABLE = "hex_ladder_5"


class MCTSLadder10(MCTSAgent):
    EXECUTABLE = "hex_ladder_10"

class MCTSLadder30(MCTSAgent):
    EXECUTABLE = "hex_ladder_30"

class MCTSShortPathReference(MCTSAgent):
    EXECUTABLE = "hex_shortpath_reference"


class MCTSShortPathPlus(MCTSAgent):
    EXECUTABLE = "hex_shortpath_plus"


class MCTSShortPathTwo(MCTSAgent):
    EXECUTABLE = "hex_shortpath_two"

class MCTSShortPathTwoOnly(MCTSAgent):
    EXECUTABLE = "hex_shortpath_two_only"