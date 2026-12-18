#include <iostream>

#include "chessgo/uci_engine.hpp"

int main() {
    std::ios::sync_with_stdio(false);
    chessgo::uci::UciEngine engine(std::cin, std::cout);
    engine.run();
    return 0;
}
